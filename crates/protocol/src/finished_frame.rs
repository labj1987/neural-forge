//! Protocol v1 wire for the finished-frame consumer: one JSON object per AF_UNIX
//! SOCK_SEQPACKET packet, at most 16 KiB and three SCM_RIGHTS descriptors. Parse is strict:
//! unknown types and fields, wrong ranges, truncation, unexpected ancillary data and wrong
//! FD counts are errors. Send and receive never block and never sleep; a full socket is
//! `ErrorKind::WouldBlock`, and a send reporting it leaves the caller's descriptors open and
//! reusable. Received descriptors are CLOEXEC and are closed on every error path.

use rustix::net::{self, RecvAncillaryBuffer, RecvAncillaryMessage, SendAncillaryBuffer, SendAncillaryMessage};
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::ffi::CString;
use std::io::{self, ErrorKind, IoSlice, IoSliceMut};
use std::mem::MaybeUninit;
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};

/// Largest packet on the wire; a bigger SEQPACKET message arrives truncated and is refused.
pub const WIRE_MAX_PACKET: usize = 16 * 1024;
/// Most SCM_RIGHTS descriptors one packet carries (SYNC).
pub const WIRE_MAX_FDS: usize = 3;
/// Most bytes of `reason` in END/ERROR.
pub const REASON_MAX_BYTES: usize = 256;
/// Most entries in HELLO's `formats`/`color_spaces` lists.
const MAX_LIST: usize = 64;

const FORMAT_B8G8R8A8_UNORM: i32 = 44;
const FORMAT_R8G8B8A8_UNORM: i32 = 37;
const COLOR_SPACE_SRGB_NONLINEAR: i32 = 0;

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Header {
    version: u64,
    #[serde(rename = "type")]
    type_: &'static str,
    session: u64,
    generation: u64,
}

pub fn header(type_: &'static str, session: u64, generation: u64) -> Header {
    Header { version: 1, type_, session, generation }
}

impl Header {
    /// The packet's session and generation identifiers.
    pub fn ids(&self) -> (u64, u64) {
        (self.session, self.generation)
    }
}

macro_rules! message {
    ($name:ident, $tag:literal; $($field:ident: $ty:ty),* $(,)?) => {
        #[derive(Serialize, Clone, Debug, PartialEq)]
        pub struct $name {
            #[serde(flatten)]
            pub h: Header,
            $(pub $field: $ty,)*
        }
        impl $name {
            fn ids(&self) -> (u64, u64) {
                (self.h.session, self.h.generation)
            }
        }
    };
}

message!(Hello, "HELLO"; device_uuid: String, driver_uuid: String, formats: Vec<i32>, color_spaces: Vec<i32>);
message!(Config, "CONFIG"; device_uuid: String, driver_uuid: String, width: u32, height: u32, format: i32, color_space: i32, image_count: u32, image_type: &'static str, depth: u32, mip_levels: u32, array_layers: u32, samples: u32, tiling: &'static str, usage: u32, flags: u32, sharing: &'static str, memory_handle: &'static str, dedicated: bool, bind_offset: u64, external_layout: &'static str, external_family: &'static str, semaphore_handle: &'static str, semaphore_type: &'static str, ready_initial: u64, released_initial: u64);
message!(Image, "IMAGE"; index: u32, allocation_size: u64, memory_type_index: u32);
message!(Sync, "SYNC";);
message!(Ready, "READY";);
message!(Frame, "FRAME"; index: u32, source_present: u64, sequence: u64, ready_value: u64, release_value: u64);
message!(Retire, "RETIRE"; last_sequence: u64);
message!(Retired, "RETIRED"; last_sequence: u64);
message!(End, "END"; reason: String);
message!(Error, "ERROR"; code: u32, reason: String);

impl Config {
    /// The v1 image tuple is fixed apart from the six variable fields; the constants live here.
    #[rustfmt::skip]
    pub fn new(h: Header, device_uuid: String, driver_uuid: String, width: u32, height: u32, format: i32, usage: u32) -> Self {
        Self { h, device_uuid, driver_uuid, width, height, format, color_space: COLOR_SPACE_SRGB_NONLINEAR, image_count: 3, image_type: "2D", depth: 1, mip_levels: 1, array_layers: 1, samples: 1, tiling: "OPTIMAL", usage, flags: 0, sharing: "EXCLUSIVE", memory_handle: "OPAQUE_FD", dedicated: true, bind_offset: 0, external_layout: "GENERAL", external_family: "EXTERNAL", semaphore_handle: "OPAQUE_FD", semaphore_type: "TIMELINE", ready_initial: 0, released_initial: 0 }
    }
}

/// One wire packet: the union of the v1 table. Serialization emits exactly the struct's fields.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(untagged)]
pub enum Packet {
    Hello(Hello),
    Config(Config),
    Image(Image),
    Sync(Sync),
    Ready(Ready),
    Frame(Frame),
    Retire(Retire),
    Retired(Retired),
    End(End),
    Error(Error),
}

impl Packet {
    /// The exact SCM_RIGHTS descriptor count this type carries.
    pub fn fd_count(&self) -> usize {
        match self {
            Packet::Image(_) => 1,
            Packet::Sync(_) => 2,
            _ => 0,
        }
    }

    fn ids(&self) -> (u64, u64) {
        macro_rules! ids {
            ($($v:ident),*) => {
                match self { $(Packet::$v(m) => m.ids(),)* }
            };
        }
        ids!(Hello, Config, Image, Sync, Ready, Frame, Retire, Retired, End, Error)
    }

    /// Serializes for the wire; refuses a packet that would exceed the 16 KiB bound.
    pub fn to_bytes(&self) -> io::Result<Vec<u8>> {
        let bytes = serde_json::to_vec(self).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
        (bytes.len() <= WIRE_MAX_PACKET).then_some(bytes).ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "packet exceeds 16 KiB"))
    }
}

fn bad<T>(msg: impl Into<String>) -> io::Result<T> {
    Err(io::Error::new(ErrorKind::InvalidData, msg.into()))
}

fn u64f(o: &Map<String, Value>, key: &str) -> io::Result<u64> {
    o.get(key).and_then(Value::as_u64).ok_or_else(|| io::Error::new(ErrorKind::InvalidData, format!("missing/non-integer {key}")))
}

fn u32f(o: &Map<String, Value>, key: &str) -> io::Result<u32> {
    u64f(o, key)?.try_into().map_err(|_| io::Error::new(ErrorKind::InvalidData, format!("{key} out of u32 range")))
}

fn textf<'a>(o: &'a Map<String, Value>, key: &str) -> io::Result<&'a str> {
    o.get(key).and_then(Value::as_str).ok_or_else(|| io::Error::new(ErrorKind::InvalidData, format!("missing/non-string {key}")))
}

fn uuid(o: &Map<String, Value>, key: &str) -> io::Result<String> {
    let s = textf(o, key)?;
    (s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()))
        .then_some(s.to_owned())
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, format!("{key} is not 32 lowercase hex digits")))
}

fn reason(o: &Map<String, Value>, key: &str) -> io::Result<String> {
    let s = textf(o, key)?.to_owned();
    (s.len() <= REASON_MAX_BYTES).then_some(s).ok_or_else(|| io::Error::new(ErrorKind::InvalidData, format!("{key} exceeds {REASON_MAX_BYTES} bytes")))
}

fn list(o: &Map<String, Value>, key: &str) -> io::Result<Vec<i32>> {
    let a = o.get(key).and_then(Value::as_array).ok_or_else(|| io::Error::new(ErrorKind::InvalidData, format!("missing/non-array {key}")))?;
    (a.len() <= MAX_LIST).then_some(()).ok_or_else(|| io::Error::new(ErrorKind::InvalidData, format!("{key} exceeds {MAX_LIST} entries")))?;
    a.iter()
        .map(|v| v.as_i64().and_then(|n| i32::try_from(n).ok()).ok_or_else(|| io::Error::new(ErrorKind::InvalidData, format!("{key} entry out of i32 range"))))
        .collect()
}

fn keys_exact(o: &Map<String, Value>, extra: &[&str]) -> io::Result<()> {
    let mut want: Vec<&str> = ["version", "type", "session", "generation"].into_iter().chain(extra.iter().copied()).collect();
    let mut got: Vec<&str> = o.keys().map(String::as_str).collect();
    want.sort_unstable();
    got.sort_unstable();
    (want == got).then_some(()).ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "unknown or missing field"))
}

/// The v1 tuple constants CONFIG must carry literally (symbolic names on the wire).
#[rustfmt::skip]
fn config_consts() -> [(&'static str, Value); 18] {
    [("image_count", json!(3)), ("image_type", json!("2D")), ("depth", json!(1)), ("mip_levels", json!(1)), ("array_layers", json!(1)), ("samples", json!(1)),
     ("tiling", json!("OPTIMAL")), ("flags", json!(0)), ("sharing", json!("EXCLUSIVE")), ("memory_handle", json!("OPAQUE_FD")), ("dedicated", json!(true)), ("bind_offset", json!(0)),
     ("external_layout", json!("GENERAL")), ("external_family", json!("EXTERNAL")), ("semaphore_handle", json!("OPAQUE_FD")), ("semaphore_type", json!("TIMELINE")), ("ready_initial", json!(0)), ("released_initial", json!(0))]
}

/// Strict parse of one packet's payload plus the received descriptor count. `fd_count` is the
/// number of SCM_RIGHTS descriptors that arrived with the bytes.
pub fn parse(bytes: &[u8], fd_count: usize) -> io::Result<Packet> {
    let v: Value = serde_json::from_slice(bytes).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
    let o = v.as_object().ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "packet is not a JSON object"))?;
    if u64f(o, "version")? != 1 {
        return bad("version must be 1");
    }
    let t = textf(o, "type")?.to_owned();
    let session = u64f(o, "session")?;
    let generation = u64f(o, "generation")?;
    // END and ERROR may precede CONFIG, when no session exists yet; the Handshake confines them
    // to session/generation 0 until CONFIG has been seen.
    if !matches!(t.as_str(), "HELLO" | "END" | "ERROR") && session == 0 {
        return bad("session must be nonzero after HELLO");
    }
    let h = |tag: &'static str| header(tag, session, generation);
    let packet = match t.as_str() {
        "HELLO" => {
            keys_exact(o, &["color_spaces", "device_uuid", "driver_uuid", "formats"])?;
            if session != 0 || generation != 0 {
                return bad("HELLO uses session/generation 0");
            }
            // Any i32 values pass; a viewer that also supports HDR lists them and
            // [`pick_v1_pair`] chooses what v1 can use. CONFIG stays strict.
            let formats = list(o, "formats")?;
            let color_spaces = list(o, "color_spaces")?;
            Packet::Hello(Hello { h: h("HELLO"), device_uuid: uuid(o, "device_uuid")?, driver_uuid: uuid(o, "driver_uuid")?, formats, color_spaces })
        }
        "CONFIG" => {
            let mut extra: Vec<&str> = vec!["color_space", "device_uuid", "driver_uuid", "format", "height", "usage", "width"];
            extra.extend(config_consts().iter().map(|(k, _)| *k));
            keys_exact(o, &extra)?;
            for (k, want) in &config_consts() {
                if o.get(*k) != Some(want) {
                    return bad(*k);
                }
            }
            let format = o.get("format").and_then(Value::as_i64).and_then(|n| i32::try_from(n).ok());
            let format = match format {
                Some(f @ (FORMAT_B8G8R8A8_UNORM | FORMAT_R8G8B8A8_UNORM)) => f,
                _ => return bad("format"),
            };
            let color_space = u32f(o, "color_space")?;
            if color_space != COLOR_SPACE_SRGB_NONLINEAR as u32 {
                return bad("color_space");
            }
            let width = u32f(o, "width")?;
            let height = u32f(o, "height")?;
            if width == 0 || width > crate::MAX_W || height == 0 || height > crate::MAX_H {
                return bad("extent");
            }
            Packet::Config(Config::new(h("CONFIG"), uuid(o, "device_uuid")?, uuid(o, "driver_uuid")?, width, height, format, u32f(o, "usage")?))
        }
        "IMAGE" => {
            keys_exact(o, &["allocation_size", "index", "memory_type_index"])?;
            let index = u32f(o, "index")?;
            if index >= 3 {
                return bad("index");
            }
            Packet::Image(Image { h: h("IMAGE"), index, allocation_size: u64f(o, "allocation_size")?, memory_type_index: u32f(o, "memory_type_index")? })
        }
        "SYNC" => {
            keys_exact(o, &[])?;
            Packet::Sync(Sync { h: h("SYNC") })
        }
        "READY" => {
            keys_exact(o, &[])?;
            Packet::Ready(Ready { h: h("READY") })
        }
        "FRAME" => {
            keys_exact(o, &["index", "ready_value", "release_value", "sequence", "source_present"])?;
            let index = u32f(o, "index")?;
            let sequence = u64f(o, "sequence")?;
            if index >= 3 || sequence == 0 || u64f(o, "ready_value")? != sequence || u64f(o, "release_value")? != sequence {
                return bad("FRAME sequence/values");
            }
            Packet::Frame(Frame { h: h("FRAME"), index, source_present: u64f(o, "source_present")?, sequence, ready_value: sequence, release_value: sequence })
        }
        "RETIRE" | "RETIRED" => {
            keys_exact(o, &["last_sequence"])?;
            let last_sequence = u64f(o, "last_sequence")?;
            if t == "RETIRE" {
                Packet::Retire(Retire { h: h("RETIRE"), last_sequence })
            } else {
                Packet::Retired(Retired { h: h("RETIRED"), last_sequence })
            }
        }
        "END" => {
            keys_exact(o, &["reason"])?;
            Packet::End(End { h: h("END"), reason: reason(o, "reason")? })
        }
        "ERROR" => {
            keys_exact(o, &["code", "reason"])?;
            let code = u32f(o, "code")?;
            if !(1..=5).contains(&code) {
                return bad("code");
            }
            Packet::Error(Error { h: h("ERROR"), code, reason: reason(o, "reason")? })
        }
        _ => return bad("unknown type"),
    };
    (fd_count == packet.fd_count()).then_some(()).ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "wrong FD count"))?;
    Ok(packet)
}

/// The first (format, colour space) pair from HELLO's lists that v1 accepts — a v1 format
/// (B8G8R8A8_UNORM/R8G8B8A8_UNORM) with SRGB_NONLINEAR — or `None` when the lists share none.
pub fn pick_v1_pair(formats: &[i32], color_spaces: &[i32]) -> Option<(i32, i32)> {
    formats
        .iter()
        .flat_map(|f| color_spaces.iter().map(move |s| (*f, *s)))
        .find(|(f, s)| matches!(*f, FORMAT_B8G8R8A8_UNORM | FORMAT_R8G8B8A8_UNORM) && *s == COLOR_SPACE_SRGB_NONLINEAR)
}

/// The design compares peer credentials and socket/directory ownership against the effective UID.
fn euid() -> u32 {
    // SAFETY: geteuid() takes no arguments and cannot fail.
    unsafe { libc::geteuid() }
}

fn seq_socket() -> io::Result<OwnedFd> {
    net::socket_with(net::AddressFamily::UNIX, net::SocketType::SEQPACKET, net::SocketFlags::CLOEXEC | net::SocketFlags::NONBLOCK, None)
        .map_err(io::Error::from)
}

/// Sends one packet with its descriptors, nonblocking. `ErrorKind::WouldBlock` means the socket
/// is full: nothing was sent, the caller's `OwnedFd`s stay open and reusable.
pub fn send(socket: &OwnedFd, packet: &Packet, fds: &[OwnedFd]) -> io::Result<()> {
    if fds.len() != packet.fd_count() {
        return bad("wrong FD count for packet type");
    }
    let bytes = packet.to_bytes()?;
    let borrowed: Vec<_> = fds.iter().map(AsFd::as_fd).collect();
    let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(WIRE_MAX_FDS))];
    let mut control = SendAncillaryBuffer::new(&mut space);
    if !fds.is_empty() && !control.push(SendAncillaryMessage::ScmRights(&borrowed)) {
        return bad("ancillary capacity");
    }
    let n = net::sendmsg(socket, &[IoSlice::new(&bytes)], &mut control, net::SendFlags::NOSIGNAL | net::SendFlags::DONTWAIT)?;
    (n == bytes.len()).then_some(()).ok_or_else(|| io::Error::new(ErrorKind::WriteZero, "short packet"))
}

/// Receives one packet, nonblocking: `ErrorKind::WouldBlock` when empty, `UnexpectedEof` when
/// the peer closed. Every received descriptor is CLOEXEC and closed on every error path.
pub fn recv(socket: &OwnedFd) -> io::Result<(Packet, Vec<OwnedFd>)> {
    let mut bytes = [0u8; WIRE_MAX_PACKET];
    let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(WIRE_MAX_FDS))];
    let mut control = RecvAncillaryBuffer::new(&mut space);
    let msg = net::recvmsg(socket, &mut [IoSliceMut::new(&mut bytes)], &mut control, net::RecvFlags::CMSG_CLOEXEC | net::RecvFlags::DONTWAIT)?;
    let mut fds = Vec::new();
    let mut unexpected = false;
    for ancillary in control.drain() {
        match ancillary {
            RecvAncillaryMessage::ScmRights(rights) => fds.extend(rights),
            _ => unexpected = true,
        }
    }
    if unexpected || msg.flags.intersects(net::ReturnFlags::TRUNC | net::ReturnFlags::CTRUNC) {
        return bad("truncated packet/FDs or unexpected ancillary data");
    }
    if msg.bytes == 0 {
        return Err(io::Error::new(ErrorKind::UnexpectedEof, "peer closed"));
    }
    let packet = parse(&bytes[..msg.bytes], fds.len())?;
    Ok((packet, fds))
}

/// The peer's credentials must carry this process's effective UID (SO_PEERCRED is the authority;
/// nothing in a packet is).
pub fn check_peer_uid(fd: &OwnedFd) -> io::Result<()> {
    let cred = net::sockopt::socket_peercred(fd)?;
    if cred.uid.as_raw() != euid() {
        return Err(io::Error::new(ErrorKind::PermissionDenied, "peer UID is not this user's"));
    }
    Ok(())
}

fn fstat_checked(fd: &OwnedFd) -> io::Result<libc::stat> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `fd` is an open descriptor and `st` a valid out-parameter.
    let rc = unsafe { libc::fstat(fd.as_raw_fd(), &mut st) };
    (rc == 0).then_some(st).ok_or_else(io::Error::last_os_error)
}

/// Connects to the consumer's listener, refusing anything but an absolute path whose parent is
/// a private (0700, this-UID) directory reached without a symlink and whose final component is
/// a socket owned by this user. The socket is nonblocking; connect errors are the caller's.
pub fn connect_producer(path: &str) -> io::Result<OwnedFd> {
    if !path.starts_with('/') {
        return Err(io::Error::new(ErrorKind::InvalidInput, "socket path must be absolute"));
    }
    let slash = path.rfind('/').unwrap();
    let dir = if slash == 0 { "/" } else { &path[..slash] };
    let name = &path[slash + 1..];
    let c_dir = CString::new(dir).map_err(|_| io::Error::new(ErrorKind::InvalidInput, "bad directory"))?;
    // SAFETY: `c_dir` is a valid NUL-terminated C string for the call's duration.
    let raw = unsafe { libc::open(c_dir.as_ptr(), libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC) };
    if raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` was just returned by a successful `open()` and is owned nowhere else.
    let dir_fd = unsafe { OwnedFd::from_raw_fd(raw) };
    let st = fstat_checked(&dir_fd)?;
    if (st.st_mode & libc::S_IFMT) != libc::S_IFDIR || st.st_uid != euid() || st.st_mode & 0o077 != 0 {
        return Err(io::Error::new(ErrorKind::PermissionDenied, "parent directory is not private to this user"));
    }
    let c_name = CString::new(name).map_err(|_| io::Error::new(ErrorKind::InvalidInput, "bad file name"))?;
    // SAFETY: `dir_fd` is an open directory descriptor and `c_name` a valid C string.
    let raw = unsafe { libc::openat(dir_fd.as_raw_fd(), c_name.as_ptr(), libc::O_PATH | libc::O_NOFOLLOW | libc::O_CLOEXEC) };
    if raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` was just returned by a successful `openat()` and is owned nowhere else.
    let node = unsafe { OwnedFd::from_raw_fd(raw) };
    let st = fstat_checked(&node)?;
    if (st.st_mode & libc::S_IFMT) != libc::S_IFSOCK || st.st_uid != euid() {
        return Err(io::Error::new(ErrorKind::InvalidInput, "not a socket owned by this user"));
    }
    drop(node);
    let sock = seq_socket()?;
    net::connect(&sock, &net::SocketAddrUnix::new(path)?)?;
    check_peer_uid(&sock)?;
    Ok(sock)
}

/// Binds the consumer's listener at `path` (mode 0600, in a directory verified private by
/// [`crate::private_dir::ensure_private_parent_dir`]). An existing endpoint is unlinked only when
/// it is a socket owned by this user and nothing listens on it; a live listener or any other file
/// is left in place and reported as [`ErrorKind::AddrInUse`] (or the probe's own error).
pub fn listen_consumer(path: &str) -> io::Result<OwnedFd> {
    if !path.starts_with('/') {
        return Err(io::Error::new(ErrorKind::InvalidInput, "socket path must be absolute"));
    }
    if !crate::private_dir::ensure_private_parent_dir(path) {
        return Err(io::Error::new(ErrorKind::PermissionDenied, "parent directory is not private to this user"));
    }
    let c_path = CString::new(path).map_err(|_| io::Error::new(ErrorKind::InvalidInput, "bad path"))?;
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `c_path` is a valid NUL-terminated C string and `st` a valid out-parameter.
    let rc = unsafe { libc::lstat(c_path.as_ptr(), &mut st) };
    if rc == 0 {
        if (st.st_mode & libc::S_IFMT) != libc::S_IFSOCK || st.st_uid != euid() {
            return Err(io::Error::new(ErrorKind::AddrInUse, "endpoint exists and is not this user's socket"));
        }
        // A live listener accepts the probe; a stale socket refuses it (ECONNREFUSED). EAGAIN
        // means the listener's backlog is full, which also proves someone is listening.
        let probe = seq_socket()?;
        match net::connect(&probe, &net::SocketAddrUnix::new(path)?) {
            Ok(()) => return Err(io::Error::new(ErrorKind::AddrInUse, "a listener is already bound at the path")),
            Err(e) if e == rustix::io::Errno::CONNREFUSED => {
                // SAFETY: `c_path` is a valid NUL-terminated C string naming a stale socket of ours.
                if unsafe { libc::unlink(c_path.as_ptr()) } != 0 {
                    return Err(io::Error::last_os_error());
                }
            }
            Err(e) => return Err(e.into()),
        }
    } else {
        let e = io::Error::last_os_error();
        if e.raw_os_error() != Some(libc::ENOENT) {
            return Err(e);
        }
    }
    let sock = seq_socket()?;
    net::bind(&sock, &net::SocketAddrUnix::new(path)?)?;
    // SAFETY: `c_path` is a valid NUL-terminated C string in the directory just verified
    // private; a pathname-bound unix socket's fd names a different inode than its directory
    // entry, so the mode must be set through the path. The umask is never touched. The result is
    // checked: a listener whose mode we could not set would be world-connectable.
    if unsafe { libc::chmod(c_path.as_ptr(), 0o600) } != 0 {
        return Err(io::Error::last_os_error());
    }
    net::listen(&sock, 1)?;
    Ok(sock)
}

/// Accepts one connection, refuses a peer whose UID is not this user's, and returns it
/// nonblocking and CLOEXEC (set atomically by `accept4`). `ErrorKind::WouldBlock` when no
/// connection is pending.
pub fn accept_consumer(listener: &OwnedFd) -> io::Result<OwnedFd> {
    let fd = net::accept_with(listener, net::SocketFlags::CLOEXEC | net::SocketFlags::NONBLOCK)?;
    check_peer_uid(&fd)?;
    Ok(fd)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Consumer,
    Producer,
}

/// Where one generation is in the fixed v1 order: CONFIG, IMAGE ×3, SYNC, READY, FRAME
/// (repeated), RETIRE.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Images,
    Sync,
    Ready,
    Frames,
}

/// One live generation's state.
#[derive(Clone, Copy, Debug)]
struct Gen {
    session: u64,
    generation: u64,
    phase: Phase,
    /// IMAGEs seen so far; the next must carry this index.
    images: u32,
    /// The last FRAME's sequence (0 when none was sent).
    last_sequence: u64,
}

/// A generation whose RETIRE has been seen but whose RETIRED has not arrived yet. RETIRED may
/// come at any later moment, exactly once; a READY for it that was already on its way is
/// accepted once and is not an error.
#[derive(Clone, Copy, Debug)]
struct Retiring {
    session: u64,
    generation: u64,
    last_sequence: u64,
    late_ready: bool,
}

/// The side that sends each packet type; END and ERROR come from either.
fn sender(packet: &Packet) -> Option<Side> {
    Some(match packet {
        Packet::Hello(_) | Packet::Ready(_) | Packet::Retired(_) => Side::Consumer,
        Packet::Config(_) | Packet::Image(_) | Packet::Sync(_) | Packet::Frame(_) | Packet::Retire(_) => Side::Producer,
        Packet::End(_) | Packet::Error(_) => return None,
    })
}

/// Order, direction, sequence and resize check for one connection, driven by [`Handshake::sent`]
/// and [`Handshake::received`]. Each type has one sending side: HELLO, READY and RETIRED from
/// the consumer; CONFIG, IMAGE, SYNC, FRAME and RETIRE from the producer; END and ERROR from
/// either. Within a generation the three IMAGEs carry indexes 0, 1, 2 without repeats, FRAME
/// sequences start at 1 and rise by exactly 1, and RETIRE/RETIRED carry the last FRAME's
/// sequence (0 when none was sent). A resize retires generation N and starts generation N+1
/// with a CONFIG of strictly higher generation in the same session, without waiting for N's
/// RETIRED; at most two generations are live at once. END and ERROR are terminal at any point
/// and, before CONFIG, must use session/generation 0.
pub struct Handshake {
    side: Side,
    hello_seen: bool,
    config_ids: Option<(u64, u64)>,
    gen: Option<Gen>,
    /// Awaiting their RETIRED; at most two, bounding the live generations to two.
    retiring: [Option<Retiring>; 2],
    ended: bool,
}

impl Handshake {
    pub fn new(side: Side) -> Self {
        Self { side, hello_seen: false, config_ids: None, gen: None, retiring: [None, None], ended: false }
    }

    pub fn side(&self) -> Side {
        self.side
    }

    /// The session and generation on the wire now: CONFIG's, or `(0, 0)` before one has been sent.
    pub fn ids(&self) -> (u64, u64) {
        self.config_ids.unwrap_or((0, 0))
    }

    /// A packet this side puts on the wire: its sending side must be `self.side`.
    pub fn sent(&mut self, packet: &Packet) -> io::Result<()> {
        if let Some(s) = sender(packet).filter(|s| *s != self.side) {
            return bad(format!("handshake: {s:?} sends this packet type, not {:?}", self.side));
        }
        self.step(packet)
    }

    /// A packet read from the wire: its sending side must be the peer's.
    pub fn received(&mut self, packet: &Packet) -> io::Result<()> {
        if let Some(s) = sender(packet).filter(|s| *s == self.side) {
            return bad(format!("handshake: this side sends {s:?} packets, it cannot receive them"));
        }
        self.step(packet)
    }

    fn step(&mut self, packet: &Packet) -> io::Result<()> {
        if self.ended {
            return bad("handshake: message after terminal packet");
        }
        let ids = packet.ids();
        match packet {
            Packet::End(_) | Packet::Error(_) => {
                match self.config_ids {
                    Some(want) if ids != want => return bad(format!("handshake: terminal packet ids {ids:?} do not echo CONFIG {want:?}")),
                    None if ids != (0, 0) => return bad("handshake: a terminal packet before CONFIG uses session/generation 0"),
                    _ => {}
                }
                self.ended = true;
                Ok(())
            }
            Packet::Hello(_) => {
                if self.hello_seen || self.config_ids.is_some() || self.gen.is_some() || self.retiring.iter().any(Option::is_some) {
                    return bad("handshake: HELLO must be first");
                }
                self.hello_seen = true;
                Ok(())
            }
            Packet::Config(m) => {
                let (session, generation) = m.ids();
                if !self.hello_seen {
                    return bad("handshake: HELLO must come before CONFIG");
                }
                if self.gen.is_some() {
                    return bad("handshake: RETIRE must end the live generation before a new CONFIG");
                }
                if self.retiring.iter().all(Option::is_some) {
                    return bad("handshake: two generations await RETIRED; the third would exceed the budget");
                }
                if let Some((old_session, old_generation)) = self.config_ids {
                    if session != old_session || generation <= old_generation {
                        return bad(format!("handshake: CONFIG must raise the generation within session {old_session}"));
                    }
                }
                self.config_ids = Some((session, generation));
                self.gen = Some(Gen { session, generation, phase: Phase::Images, images: 0, last_sequence: 0 });
                Ok(())
            }
            Packet::Image(m) => {
                let mut g = self.live(ids)?;
                if g.phase != Phase::Images {
                    return bad("handshake: IMAGE outside the image phase");
                }
                if m.index != g.images || g.images >= 3 {
                    return bad("handshake: the three IMAGEs carry indexes 0, 1, 2 without repeats");
                }
                g.images += 1;
                if g.images == 3 {
                    g.phase = Phase::Sync;
                }
                self.gen = Some(g);
                Ok(())
            }
            Packet::Sync(_) => {
                let mut g = self.live(ids)?;
                if g.phase != Phase::Sync {
                    return bad("handshake: SYNC must follow the three IMAGEs");
                }
                g.phase = Phase::Ready;
                self.gen = Some(g);
                Ok(())
            }
            Packet::Ready(_) => {
                if let Some(g) = self.gen.as_mut().filter(|g| (g.session, g.generation) == ids) {
                    if g.phase != Phase::Ready {
                        return bad("handshake: READY must follow SYNC");
                    }
                    g.phase = Phase::Frames;
                    return Ok(());
                }
                // A READY for a retired generation that was already on its way when RETIRE was
                // sent is not an error; one late READY per generation at most.
                for r in self.retiring.iter_mut().flatten() {
                    if (r.session, r.generation) == ids {
                        if r.late_ready {
                            return bad("handshake: duplicate READY for the retired generation");
                        }
                        r.late_ready = true;
                        return Ok(());
                    }
                }
                bad("handshake: READY without a matching generation")
            }
            Packet::Frame(m) => {
                let mut g = self.live(ids)?;
                if g.phase != Phase::Frames {
                    return bad("handshake: no FRAME before READY");
                }
                let next = g.last_sequence.checked_add(1).ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "handshake: FRAME sequence overflow"))?;
                if m.sequence != next {
                    return bad("handshake: FRAME sequences start at 1 and rise by exactly 1");
                }
                g.last_sequence = m.sequence;
                g.phase = Phase::Frames;
                self.gen = Some(g);
                Ok(())
            }
            Packet::Retire(m) => {
                let g = self.live(ids)?;
                if g.phase != Phase::Ready && g.phase != Phase::Frames {
                    return bad("handshake: RETIRE before READY");
                }
                if m.last_sequence != g.last_sequence {
                    return bad("handshake: RETIRE carries the last FRAME's sequence (0 when none was sent)");
                }
                // A READY already seen leaves none to come late.
                let late_ready = g.phase == Phase::Frames;
                let slot =
                    self.retiring.iter_mut().position(|s| s.is_none()).ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "handshake: no room to retire"))?;
                self.retiring[slot] = Some(Retiring { session: g.session, generation: g.generation, last_sequence: g.last_sequence, late_ready });
                self.gen = None;
                Ok(())
            }
            Packet::Retired(m) => {
                let slot = self
                    .retiring
                    .iter()
                    .position(|r| r.as_ref().is_some_and(|r| (r.session, r.generation) == ids))
                    .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "handshake: RETIRED without a matching RETIRE, or already received"))?;
                let want = self.retiring[slot].as_ref().unwrap().last_sequence;
                if m.last_sequence != want {
                    return bad("handshake: RETIRED carries the last FRAME's sequence (0 when none was sent)");
                }
                self.retiring[slot] = None;
                Ok(())
            }
        }
    }

    fn live(&self, ids: (u64, u64)) -> io::Result<Gen> {
        self.gen
            .filter(|g| (g.session, g.generation) == ids)
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, format!("handshake: {ids:?} has no live generation (a FRAME after RETIRE is refused)")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// The leak test counts this process's /dev/null descriptors and the EAGAIN test fills a
    /// socket buffer; both are disturbed by concurrent tests, so the socket tests share one lock.
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    // Poison is ignored so one failing test does not cascade into its neighbours.
    fn lock() -> std::sync::MutexGuard<'static, ()> {
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn pair(nonblock: bool) -> (OwnedFd, OwnedFd) {
        let flags = net::SocketFlags::CLOEXEC | if nonblock { net::SocketFlags::NONBLOCK } else { net::SocketFlags::empty() };
        net::socketpair(net::AddressFamily::UNIX, net::SocketType::SEQPACKET, flags, None).unwrap()
    }

    fn null_fd() -> OwnedFd {
        std::fs::File::open("/dev/null").unwrap().into()
    }

    fn fds_for(p: &Packet) -> Vec<OwnedFd> {
        (0..p.fd_count()).map(|_| null_fd()).collect()
    }

    fn raw_send(sock: &OwnedFd, bytes: &[u8], fds: &[OwnedFd]) {
        let borrowed: Vec<_> = fds.iter().map(AsFd::as_fd).collect();
        let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(3))];
        let mut control = SendAncillaryBuffer::new(&mut space);
        if !fds.is_empty() {
            assert!(control.push(SendAncillaryMessage::ScmRights(&borrowed)));
        }
        assert_eq!(net::sendmsg(sock, &[IoSlice::new(bytes)], &mut control, net::SendFlags::NOSIGNAL).unwrap(), bytes.len());
    }

    fn devnull_fds() -> usize {
        std::fs::read_dir("/proc/self/fd")
            .unwrap()
            .filter_map(|e| std::fs::read_link(e.unwrap().path()).ok())
            .filter(|t| t == std::path::Path::new("/dev/null"))
            .count()
    }

    const UUID: &str = "0123456789abcdef0123456789abcdef";

    fn hello() -> Packet {
        Packet::Hello(Hello { h: header("HELLO", 0, 0), device_uuid: UUID.into(), driver_uuid: UUID.into(), formats: vec![37, 44], color_spaces: vec![0] })
    }

    fn config_g(session: u64, generation: u64) -> Packet {
        Packet::Config(Config::new(header("CONFIG", session, generation), UUID.into(), UUID.into(), 64, 48, 44, 0xF))
    }

    fn image_g(session: u64, generation: u64, index: u32) -> Packet {
        Packet::Image(Image { h: header("IMAGE", session, generation), index, allocation_size: 4096, memory_type_index: 3 })
    }

    fn sync_g(session: u64, generation: u64) -> Packet {
        Packet::Sync(Sync { h: header("SYNC", session, generation) })
    }

    fn ready_g(session: u64, generation: u64) -> Packet {
        Packet::Ready(Ready { h: header("READY", session, generation) })
    }

    fn frame_g(session: u64, generation: u64, sequence: u64) -> Packet {
        Packet::Frame(Frame {
            h: header("FRAME", session, generation),
            index: 0,
            source_present: u64::MAX,
            sequence,
            ready_value: sequence,
            release_value: sequence,
        })
    }

    fn retire_g(session: u64, generation: u64, last_sequence: u64) -> Packet {
        Packet::Retire(Retire { h: header("RETIRE", session, generation), last_sequence })
    }

    fn retired_g(session: u64, generation: u64, last_sequence: u64) -> Packet {
        Packet::Retired(Retired { h: header("RETIRED", session, generation), last_sequence })
    }

    fn end_g(session: u64, generation: u64) -> Packet {
        Packet::End(End { h: header("END", session, generation), reason: "bye".into() })
    }

    fn error_g(session: u64, generation: u64) -> Packet {
        Packet::Error(Error { h: header("ERROR", session, generation), code: 3, reason: "no".into() })
    }

    fn config(session: u64) -> Packet {
        config_g(session, 1)
    }

    fn image(session: u64) -> Packet {
        image_g(session, 1, 0)
    }

    fn sync() -> Packet {
        sync_g(1, 1)
    }

    fn ready() -> Packet {
        ready_g(1, 1)
    }

    fn frame(sequence: u64) -> Packet {
        frame_g(1, 1, sequence)
    }

    fn retire() -> Packet {
        retire_g(1, 1, 7)
    }

    fn retired() -> Packet {
        retired_g(1, 1, 7)
    }

    fn end() -> Packet {
        end_g(1, 1)
    }

    fn error() -> Packet {
        error_g(1, 1)
    }

    #[test]
    fn round_trip_every_type() {
        let _lock = lock();
        let (a, b) = pair(true);
        // 2^53+1 and u64::MAX in the same packet: exact JSON integers, no float round trip.
        let packets = [hello(), config(1), image(1), sync(), ready(), frame(9007199254740993), retire(), retired(), end(), error()];
        for p in &packets {
            send(&a, p, &fds_for(p)).unwrap();
            let (got, fds) = recv(&b).unwrap();
            assert_eq!(&got, p);
            assert_eq!(fds.len(), p.fd_count());
            for fd in &fds {
                assert!(rustix::io::fcntl_getfd(fd).unwrap().contains(rustix::io::FdFlags::CLOEXEC), "received FD lacks CLOEXEC");
            }
        }
    }

    #[test]
    fn wrong_fd_count_is_an_error() {
        let bytes = hello().to_bytes().unwrap();
        assert!(parse(&bytes, 1).is_err());
        let ib = image(1).to_bytes().unwrap();
        assert!(parse(&ib, 0).is_err());
        assert!(parse(&ib, 2).is_err());
        let sb = sync().to_bytes().unwrap();
        assert!(parse(&sb, 1).is_err());
        let (a, _b) = pair(true);
        assert!(send(&a, &image(1), &[]).is_err());
        assert!(send(&a, &ready(), &[null_fd()]).is_err());
    }

    #[test]
    fn oversized_and_truncated_packets_are_errors() {
        let _lock = lock();
        let (a, b) = pair(true);
        let pad = vec!["44"; 6000].join(",");
        let raw = format!(
            r#"{{"version":1,"type":"HELLO","session":0,"generation":0,"device_uuid":"{UUID}","driver_uuid":"{UUID}","formats":[{pad}],"color_spaces":[0]}}"#
        );
        assert!(raw.len() > WIRE_MAX_PACKET);
        raw_send(&a, raw.as_bytes(), &[]);
        assert!(recv(&b).is_err(), "a packet over 16 KiB must be refused, not read partially");
        // Complete JSON inside the first 16 KiB plus an oversized tail of spaces: the prefix would
        // parse fine, so only MSG_TRUNC can reveal that the packet was cut.
        let mut padded = hello().to_bytes().unwrap();
        padded.resize(WIRE_MAX_PACKET + 4096, b' ');
        raw_send(&a, &padded, &[]);
        assert!(recv(&b).is_err(), "an oversized tail must be refused, not the valid prefix read");
        let full = hello().to_bytes().unwrap();
        raw_send(&a, &full[..full.len() - 10], &[]);
        assert!(recv(&b).is_err(), "truncated JSON must be refused");
        raw_send(&a, br#"{"version":1,"# /* no closing brace, boundary keeps it whole */, &[]);
        assert!(recv(&b).is_err());
    }

    #[test]
    fn unknown_field_type_and_floats_are_refused() {
        let mut o: Map<String, Value> = serde_json::from_slice(&hello().to_bytes().unwrap()).unwrap();
        o.insert("extra".into(), json!(1));
        assert!(parse(&serde_json::to_vec(&o).unwrap(), 0).is_err());
        let bytes = String::from_utf8(hello().to_bytes().unwrap()).unwrap();
        assert!(parse(bytes.replace("\"HELLO\"", "\"WAT\"").as_bytes(), 0).is_err());
        assert!(parse(bytes.replace("\"session\":0", "\"session\":0.0").as_bytes(), 0).is_err());
        assert!(parse(bytes.replace("\"version\":1", "\"version\":2").as_bytes(), 0).is_err());
        // a CONFIG that drops one of its fixed constants
        let cb = String::from_utf8(config(1).to_bytes().unwrap()).unwrap();
        assert!(parse(cb.replace("\"tiling\":\"OPTIMAL\"", "\"tiling\":\"LINEAR\"").as_bytes(), 0).is_err());
        assert!(parse(cb.replace("\"image_count\":3", "\"image_count\":4").as_bytes(), 0).is_err());
    }

    #[test]
    fn eagain_on_a_full_socket_and_the_fds_stay_usable() {
        let _lock = lock();
        // A BLOCKING socketpair: only send()'s own DONTWAIT keeps this from hanging, and only
        // recv()'s DONTWAIT keeps the drain loop from blocking on an empty queue.
        let (a, b) = pair(false);
        let mut queued = 0;
        loop {
            match send(&a, &ready(), &[]) {
                Ok(()) => queued += 1,
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) => panic!("{e}"),
            }
            assert!(queued < 100_000, "socket never filled");
        }
        assert!(queued > 0);
        let held = null_fd();
        assert_eq!(send(&a, &image(1), std::slice::from_ref(&held)).unwrap_err().kind(), ErrorKind::WouldBlock);
        assert!(rustix::io::fcntl_getfd(&held).is_ok(), "an EAGAIN send must keep the caller's FD open");
        recv(&b).unwrap(); // make room for exactly one more packet
        send(&a, &image(1), std::slice::from_ref(&held)).unwrap();
        let (mut got, mut fds) = recv(&b).unwrap();
        while got != image(1) {
            (got, fds) = recv(&b).unwrap();
        }
        assert_eq!(got, image(1));
        assert_eq!(fds.len(), 1);
    }

    #[test]
    fn error_paths_close_every_received_fd() {
        if std::env::var_os("NF_FF_LEAK_CHILD").is_none() {
            // The /proc/self/fd count below is disturbed by every other test in this process,
            // so the counting runs in a child that executes only this test; its output must show
            // that it really ran.
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "finished_frame::tests::error_paths_close_every_received_fd", "--nocapture"])
                .env("NF_FF_LEAK_CHILD", "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(stdout.contains("test result: ok. 1 passed"), "the child must really run the test:\n{stdout}{stderr}");
            assert!(out.status.success(), "{stdout}{stderr}");
            return;
        }
        let (a, b) = pair(true);
        // HELLO refuses 1 FD; each queued packet carries one that must be closed on the error path.
        for _ in 0..32 {
            raw_send(&a, hello().to_bytes().unwrap().as_slice(), &[null_fd()]);
        }
        let truncated = hello().to_bytes().unwrap();
        raw_send(&a, &truncated[..truncated.len() - 5], &[null_fd()]);
        let before = devnull_fds();
        for _ in 0..33 {
            assert!(recv(&b).is_err());
        }
        assert_eq!(devnull_fds(), before, "every error path must close its received FDs");
    }

    #[test]
    fn handshake_refuses_the_wrong_order() {
        let mut c = Handshake::new(Side::Consumer);
        assert!(c.received(&ready()).is_err(), "HELLO must come first");
        c.sent(&hello()).unwrap();
        assert!(c.received(&frame(1)).is_err(), "CONFIG must follow HELLO");
        c.received(&config(1)).unwrap();
        assert!(c.received(&retire()).is_err(), "IMAGE must follow CONFIG");
        for i in 0..3 {
            c.received(&image_g(1, 1, i)).unwrap();
        }
        c.received(&sync()).unwrap();
        c.sent(&ready()).unwrap();
        c.received(&frame(1)).unwrap();
        c.received(&frame(2)).unwrap();
        c.received(&retire_g(1, 1, 2)).unwrap();
        c.sent(&retired_g(1, 1, 2)).unwrap();
        assert!(c.sent(&hello()).is_err(), "the session is complete");

        let mut p = Handshake::new(Side::Producer);
        assert!(p.sent(&config(1)).is_err(), "HELLO must come first");
        p.received(&hello()).unwrap();
        assert!(p.received(&config(1)).is_err(), "CONFIG must be sent next");
        p.sent(&config(1)).unwrap();
        for i in 0..3 {
            p.sent(&image_g(1, 1, i)).unwrap();
        }
        p.sent(&sync()).unwrap();
        p.received(&ready()).unwrap();
        p.sent(&frame(1)).unwrap();
        p.sent(&frame(2)).unwrap();
        p.sent(&retire_g(1, 1, 2)).unwrap();
        p.received(&retired_g(1, 1, 2)).unwrap();
        assert!(p.received(&retired_g(1, 1, 2)).is_err());

        // session/generation are fixed by CONFIG and echoed after it
        let mut e = Handshake::new(Side::Consumer);
        e.sent(&hello()).unwrap();
        e.received(&config_g(7, 1)).unwrap();
        assert!(e.received(&image_g(8, 1, 0)).is_err(), "session changed after CONFIG");
        e.received(&image_g(7, 1, 0)).unwrap();

        // END/ERROR are terminal at any point, once each; before CONFIG they use session 0
        let mut t = Handshake::new(Side::Producer);
        t.sent(&end_g(0, 0)).unwrap();
        assert!(t.received(&error_g(0, 0)).is_err());
    }

    #[test]
    fn handshake_knows_who_sends_what() {
        // The consumer sends HELLO, READY and RETIRED and receives everything else.
        let mut c = Handshake::new(Side::Consumer);
        c.sent(&hello()).unwrap();
        assert!(c.sent(&config(1)).is_err(), "CONFIG is the producer's packet");
        assert!(c.sent(&sync()).is_err(), "SYNC is the producer's packet");
        assert!(c.sent(&frame(1)).is_err(), "FRAME is the producer's packet");
        c.received(&config(1)).unwrap();
        assert!(c.received(&hello()).is_err(), "HELLO is the consumer's packet");
        assert!(c.received(&ready()).is_err(), "READY is the consumer's packet");
        for i in 0..3 {
            c.received(&image_g(1, 1, i)).unwrap();
        }
        c.received(&sync()).unwrap();
        c.sent(&ready()).unwrap();
        c.received(&frame(1)).unwrap();
        c.received(&retire_g(1, 1, 1)).unwrap();
        assert!(c.received(&retired_g(1, 1, 1)).is_err(), "RETIRED is the consumer's packet");
        c.sent(&retired_g(1, 1, 1)).unwrap();

        // The producer mirrors it; END and ERROR come from either side.
        let mut p = Handshake::new(Side::Producer);
        p.received(&hello()).unwrap();
        assert!(p.sent(&hello()).is_err());
        assert!(p.sent(&ready()).is_err());
        assert!(p.sent(&retired_g(1, 1, 1)).is_err(), "RETIRED is the consumer's packet");
        p.sent(&config(1)).unwrap();
        assert!(p.received(&config(1)).is_err(), "CONFIG is the producer's packet");
        for i in 0..3 {
            p.sent(&image_g(1, 1, i)).unwrap();
        }
        p.sent(&sync()).unwrap();
        p.received(&ready()).unwrap();
        p.sent(&frame(1)).unwrap();
        p.sent(&retire_g(1, 1, 1)).unwrap();
        p.received(&retired_g(1, 1, 1)).unwrap();
        p.sent(&error_g(1, 1)).unwrap();
    }

    #[test]
    fn a_config_never_replaces_a_live_generation_and_ready_comes_once() {
        let config = |g| Packet::Config(Config::new(header("CONFIG", 7, g), "0".repeat(32), "1".repeat(32), 64, 64, FORMAT_B8G8R8A8_UNORM, 1));
        let mut h = Handshake::new(Side::Producer);
        h.received(&Packet::Hello(Hello {
            h: header("HELLO", 0, 0),
            device_uuid: "0".repeat(32),
            driver_uuid: "1".repeat(32),
            formats: vec![],
            color_spaces: vec![],
        }))
        .unwrap();
        h.sent(&config(1)).unwrap();
        assert!(h.sent(&config(2)).is_err(), "generation 1 is still live");
        for index in 0..3 {
            h.sent(&Packet::Image(Image { h: header("IMAGE", 7, 1), index, allocation_size: 1, memory_type_index: 0 })).unwrap();
        }
        h.sent(&Packet::Sync(Sync { h: header("SYNC", 7, 1) })).unwrap();
        let ready = Packet::Ready(Ready { h: header("READY", 7, 1) });
        h.received(&ready).unwrap();
        h.sent(&Packet::Retire(Retire { h: header("RETIRE", 7, 1), last_sequence: 0 })).unwrap();
        assert!(h.received(&ready).is_err(), "its READY was already here before RETIRE");
        h.sent(&config(2)).unwrap();
    }

    #[test]
    fn handshake_resizes_without_waiting_for_retired() {
        let mut c = Handshake::new(Side::Consumer);
        c.sent(&hello()).unwrap();
        c.received(&config_g(1, 1)).unwrap();
        for i in 0..3 {
            c.received(&image_g(1, 1, i)).unwrap();
        }
        c.received(&sync()).unwrap();
        c.sent(&ready()).unwrap();
        c.received(&frame_g(1, 1, 1)).unwrap();
        c.received(&frame_g(1, 1, 2)).unwrap();
        c.received(&retire_g(1, 1, 2)).unwrap();
        assert!(c.sent(&ready_g(1, 1)).is_err(), "generation 1 had its READY before RETIRE");
        assert!(c.received(&frame_g(1, 1, 3)).is_err(), "FRAME for N after RETIRE is refused");
        assert!(c.received(&image_g(1, 1, 0)).is_err(), "IMAGE for N after RETIRE is refused");
        // The new generation starts without waiting for RETIRED.
        assert!(c.received(&config_g(1, 1)).is_err(), "the same generation again");
        assert!(c.received(&config_g(2, 2)).is_err(), "the session must not change");
        c.received(&config_g(1, 2)).unwrap();
        for i in 0..3 {
            c.received(&image_g(1, 2, i)).unwrap();
        }
        c.received(&sync_g(1, 2)).unwrap();
        c.sent(&ready_g(1, 2)).unwrap();
        c.received(&frame_g(1, 2, 1)).unwrap();
        c.received(&retire_g(1, 2, 1)).unwrap();
        // Two generations now await RETIRED; a third CONFIG exceeds the budget.
        assert!(c.received(&config_g(1, 3)).is_err(), "at most two live generations");
        // RETIRED for generation 1 arrives at any later moment, exactly once.
        c.sent(&retired_g(1, 1, 2)).unwrap();
        assert!(c.sent(&retired_g(1, 1, 2)).is_err(), "RETIRED exactly once");
        c.received(&config_g(1, 3)).unwrap();
        for i in 0..3 {
            c.received(&image_g(1, 3, i)).unwrap();
        }
        c.received(&sync_g(1, 3)).unwrap();
        // A READY for generation 3 that was already on its way when RETIRE came is not an error, once.
        c.received(&retire_g(1, 3, 0)).unwrap();
        c.sent(&ready_g(1, 3)).unwrap();
        assert!(c.sent(&ready_g(1, 3)).is_err(), "one late READY per retired generation");
        c.sent(&retired_g(1, 2, 1)).unwrap();
        c.sent(&retired_g(1, 3, 0)).unwrap();
    }

    #[test]
    fn handshake_checks_indexes_sequences_and_last_sequence() {
        let mut c = Handshake::new(Side::Consumer);
        c.sent(&hello()).unwrap();
        c.received(&config_g(1, 1)).unwrap();
        assert!(c.received(&image_g(1, 1, 1)).is_err(), "IMAGE indexes start at 0");
        c.received(&image_g(1, 1, 0)).unwrap();
        assert!(c.received(&image_g(1, 1, 0)).is_err(), "IMAGE indexes do not repeat");
        c.received(&image_g(1, 1, 1)).unwrap();
        c.received(&image_g(1, 1, 2)).unwrap();
        c.received(&sync()).unwrap();
        c.sent(&ready()).unwrap();
        assert!(c.received(&frame_g(1, 1, 2)).is_err(), "FRAME sequences start at 1");
        c.received(&frame_g(1, 1, 1)).unwrap();
        assert!(c.received(&frame_g(1, 1, 3)).is_err(), "FRAME sequences rise by exactly 1");
        c.received(&frame_g(1, 1, 2)).unwrap();
        assert!(c.received(&retire_g(1, 1, 1)).is_err(), "RETIRE carries the last FRAME's sequence");
        c.received(&retire_g(1, 1, 2)).unwrap();
        assert!(c.sent(&retired_g(1, 1, 1)).is_err(), "RETIRED echoes the last FRAME's sequence");
        c.sent(&retired_g(1, 1, 2)).unwrap();

        // A generation that sent no FRAME retires with last_sequence 0.
        let mut p = Handshake::new(Side::Producer);
        p.received(&hello()).unwrap();
        p.sent(&config_g(1, 1)).unwrap();
        for i in 0..3 {
            p.sent(&image_g(1, 1, i)).unwrap();
        }
        p.sent(&sync()).unwrap();
        p.received(&ready()).unwrap();
        assert!(p.sent(&retire_g(1, 1, 1)).is_err(), "no FRAME means last_sequence 0");
        p.sent(&retire_g(1, 1, 0)).unwrap();
        p.received(&retired_g(1, 1, 0)).unwrap();
    }

    #[test]
    fn end_and_error_work_before_config_with_session_zero() {
        // A GPU mismatch during setup must be reportable with no session yet.
        assert_eq!(parse(&end_g(0, 0).to_bytes().unwrap(), 0).unwrap(), end_g(0, 0));
        assert_eq!(parse(&error_g(0, 0).to_bytes().unwrap(), 0).unwrap(), error_g(0, 0));
        assert!(parse(&frame_g(0, 0, 1).to_bytes().unwrap(), 0).is_err(), "session 0 stays refused elsewhere");

        let mut c = Handshake::new(Side::Consumer);
        c.sent(&end_g(0, 0)).unwrap();
        assert!(c.received(&end_g(0, 0)).is_err(), "terminal only once");

        let mut p = Handshake::new(Side::Producer);
        p.received(&hello()).unwrap();
        assert!(p.sent(&error_g(1, 1)).is_err(), "before CONFIG a terminal packet uses session/generation 0");
        p.sent(&error_g(0, 0)).unwrap();

        let mut p2 = Handshake::new(Side::Producer);
        p2.received(&hello()).unwrap();
        p2.sent(&config(1)).unwrap();
        assert!(p2.sent(&end_g(0, 0)).is_err(), "after CONFIG the terminal packet must echo the session");
        p2.sent(&end_g(1, 1)).unwrap();
    }

    #[test]
    fn hello_carries_any_formats_and_v1_picks_a_pair() {
        // An HDR-capable viewer lists formats and colour spaces v1 does not use.
        let mut h = hello();
        if let Packet::Hello(m) = &mut h {
            m.formats = vec![44, 226, -7];
            m.color_spaces = vec![0, 2, 9];
        }
        assert_eq!(parse(&h.to_bytes().unwrap(), 0).unwrap(), h);
        assert_eq!(pick_v1_pair(&[70, 44, 37], &[5, 0]), Some((44, 0)));
        assert_eq!(pick_v1_pair(&[37, 44], &[0]), Some((37, 0)));
        assert_eq!(pick_v1_pair(&[], &[0]), None);
        assert_eq!(pick_v1_pair(&[44], &[]), None);
        assert_eq!(pick_v1_pair(&[70, 226], &[0, 2]), None);
    }

    #[test]
    fn effective_uid_is_the_only_uid_source() {
        // Real and effective UID differ only for a setuid process, untestable without root;
        // the design says effective UID, so the source itself is the guard.
        let src = include_str!("finished_frame.rs");
        // The needle is built at runtime so this assert's own line does not match it.
        let real_uid = format!("libc::getuid{}", "()");
        assert!(!src.contains(&real_uid), "the design compares against the effective UID everywhere");
        assert!(src.contains("libc::geteuid()"));
    }

    #[test]
    fn listener_and_path_checks() {
        let _lock = lock();
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = format!("/tmp/nf-ff-path-{}-{n}", std::process::id());
        std::fs::create_dir(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let path = format!("{dir}/viewer.sock");
        let l = listen_consumer(&path).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        let c = connect_producer(&path).unwrap();
        check_peer_uid(&c).unwrap();
        let a = accept_consumer(&l).unwrap();
        check_peer_uid(&a).unwrap();
        drop(c);
        drop(a);
        assert!(connect_producer("viewer.sock").is_err(), "a relative path must be refused");
        std::os::unix::fs::symlink(&path, format!("{dir}/link.sock")).unwrap();
        assert!(connect_producer(&format!("{dir}/link.sock")).is_err(), "a symlinked socket must be refused");
        std::fs::write(format!("{dir}/plain"), b"x").unwrap();
        assert!(connect_producer(&format!("{dir}/plain")).is_err(), "a non-socket must be refused");
        let open_dir = format!("{dir}/open");
        std::fs::create_dir(&open_dir).unwrap();
        std::fs::set_permissions(&open_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        let s2 = seq_socket().unwrap();
        let xsock = net::SocketAddrUnix::new(format!("{open_dir}/x.sock")).unwrap();
        net::bind(&s2, &xsock).unwrap();
        net::listen(&s2, 4).unwrap();
        // Refused by the parent-directory check itself, not by a failed connect: the socket is
        // listening and would accept, so only PermissionDenied proves the check ran.
        let err = connect_producer(&format!("{open_dir}/x.sock")).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::PermissionDenied, "a non-private parent must be refused");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn listen_consumer_only_removes_a_stale_socket_of_its_own() {
        let _lock = lock();
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = format!("/tmp/nf-ff-listen-{}-{n}", std::process::id());
        std::fs::create_dir(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let path = format!("{dir}/viewer.sock");
        // A live listener of another viewer is left alone and reported as AddrInUse.
        let live = seq_socket().unwrap();
        net::bind(&live, &net::SocketAddrUnix::new(&path).unwrap()).unwrap();
        net::listen(&live, 4).unwrap();
        let err = listen_consumer(&path).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::AddrInUse, "the live listener must survive: {err}");
        let c = connect_producer(&path).unwrap();
        let a = accept_consumer(&live).unwrap();
        check_peer_uid(&c).unwrap();
        check_peer_uid(&a).unwrap();
        drop(c);
        drop(a);
        drop(live);
        // With the listener gone the path still names a bound socket nobody listens on: stale,
        // so it is removed and rebound.
        let l = listen_consumer(&path).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        let c = connect_producer(&path).unwrap();
        let a = accept_consumer(&l).unwrap();
        drop(c);
        drop(a);
        drop(l);
        // A regular file is left alone.
        std::fs::remove_file(&path).unwrap();
        std::fs::write(&path, b"x").unwrap();
        let err = listen_consumer(&path).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::AddrInUse, "a regular file must survive: {err}");
        assert!(std::fs::metadata(&path).is_ok(), "the regular file must not be removed");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn peer_uid_of_a_same_user_socket_passes() {
        let (a, _b) = pair(true);
        check_peer_uid(&a).unwrap();
    }
}
