//! The nf-spike controller helper's command protocol, in Rust with evdev's
//! uinput owner. Self-tests record events: they never create an input device.
use crate::sh::{self, Fail, Res};
use evdev::{uinput::VirtualDevice, AbsInfo, AbsoluteAxisCode as Axis, AttributeSet, BusType, EventType, InputEvent, InputId, KeyCode as Key, UinputAbsSetup};
use std::{
    ffi::CString,
    io::{Read, Write},
    os::fd::AsRawFd,
    path::{Path, PathBuf},
    process::ExitCode,
};

const BUTTONS: &[(&str, Key)] = &[
    ("A", Key::BTN_SOUTH),
    ("B", Key::BTN_EAST),
    ("X", Key::BTN_NORTH),
    ("Y", Key::BTN_WEST),
    ("LB", Key::BTN_TL),
    ("RB", Key::BTN_TR),
    ("BACK", Key::BTN_SELECT),
    ("START", Key::BTN_START),
    ("GUIDE", Key::BTN_MODE),
    ("LS", Key::BTN_THUMBL),
    ("RS", Key::BTN_THUMBR),
];
fn fail(e: impl std::fmt::Display) -> Fail {
    Fail::new(1, format!("pad: {e}"))
}
pub fn fifo_path() -> PathBuf {
    PathBuf::from(neural_forge_protocol::shm_runtime_dir()).join("pad.fifo")
}

trait Output {
    fn emit(&mut self, events: &[InputEvent]) -> Res<()>;
    fn wait(&mut self, seconds: f64) -> Res<()>;
    fn say(&mut self, message: &str) -> Res<()>;
}
fn number(words: &[&str], index: usize) -> Res<f64> {
    let s = words.get(index).ok_or_else(|| fail("missing command argument"))?;
    let n: f64 = s.parse().map_err(fail)?;
    if !n.is_finite() {
        return Err(fail("command argument is not finite"));
    }
    Ok(n)
}
fn duration(words: &[&str], index: usize) -> Res<f64> {
    let seconds = number(words, index)?;
    std::time::Duration::try_from_secs_f64(seconds).map_err(fail)?;
    Ok(seconds)
}
fn event(kind: EventType, code: u16, value: i32) -> InputEvent {
    InputEvent::new(kind.0, code, value)
}
fn press(out: &mut impl Output, name: &str, seconds: f64) -> Res<()> {
    let name = name.to_uppercase();
    let key = BUTTONS.iter().find(|(s, _)| *s == name).map(|(_, key)| (EventType::KEY, key.code(), 1));
    let hat = match name.as_str() {
        "UP" => Some((EventType::ABSOLUTE, Axis::ABS_HAT0Y.0, -1)),
        "DOWN" => Some((EventType::ABSOLUTE, Axis::ABS_HAT0Y.0, 1)),
        "LEFT" => Some((EventType::ABSOLUTE, Axis::ABS_HAT0X.0, -1)),
        "RIGHT" => Some((EventType::ABSOLUTE, Axis::ABS_HAT0X.0, 1)),
        _ => None,
    };
    let Some((kind, code, value)) = key.or(hat) else {
        return out.say(&format!("unknown {name}"));
    };
    out.emit(&[event(kind, code, value)])?;
    let waited = out.wait(seconds);
    out.emit(&[event(kind, code, 0)])?;
    waited
}
/// True requests shutdown. Exactly the old uppercase control words are special;
/// ordinary button words remain case-insensitive and retain the 250 ms gap.
fn command(line: &str, out: &mut impl Output) -> Res<bool> {
    let w: Vec<_> = line.split_whitespace().collect();
    let Some(&first) = w.first() else {
        return Ok(false);
    };
    match first {
        "QUIT" => return Ok(true),
        "WAIT" => out.wait(duration(&w, 1)?)?,
        "HOLD" => press(out, w.get(1).ok_or_else(|| fail("missing button"))?, duration(&w, 2)?)?,
        "STICK" | "RSTICK" => {
            let x = number(&w, 1)? * 32767.0;
            let y = number(&w, 2)? * 32767.0;
            let seconds = duration(&w, 3)?;
            if [x, y].iter().any(|v| *v < f64::from(i32::MIN) || *v > f64::from(i32::MAX)) {
                return Err(fail("stick value exceeds the input event's range"));
            }
            let (ax, ay) = if first == "STICK" { (Axis::ABS_X, Axis::ABS_Y) } else { (Axis::ABS_RX, Axis::ABS_RY) };
            out.emit(&[event(EventType::ABSOLUTE, ax.0, x as i32), event(EventType::ABSOLUTE, ay.0, y as i32)])?;
            let waited = out.wait(seconds);
            out.emit(&[event(EventType::ABSOLUTE, ax.0, 0), event(EventType::ABSOLUTE, ay.0, 0)])?;
            waited?;
        }
        _ => {
            for name in w {
                press(out, name, 0.12)?;
                out.wait(0.25)?;
            }
        }
    }
    Ok(false)
}

struct Hardware(VirtualDevice);
impl Hardware {
    fn new() -> Res<Self> {
        let keys: AttributeSet<Key> = BUTTONS.iter().map(|(_, key)| *key).collect();
        let mut builder = VirtualDevice::builder()
            .map_err(fail)?
            .name("Microsoft X-Box 360 pad")
            .input_id(InputId::new(BusType::BUS_USB, 0x045e, 0x028e, 0x110))
            .with_keys(&keys)
            .map_err(fail)?;
        for (axes, info) in [
            (&[Axis::ABS_X, Axis::ABS_Y, Axis::ABS_RX, Axis::ABS_RY][..], AbsInfo::new(0, -32768, 32767, 16, 128, 0)),
            (&[Axis::ABS_Z, Axis::ABS_RZ][..], AbsInfo::new(0, 0, 255, 0, 0, 0)),
            (&[Axis::ABS_HAT0X, Axis::ABS_HAT0Y][..], AbsInfo::new(0, -1, 1, 0, 0, 0)),
        ] {
            for &axis in axes {
                builder = builder.with_absolute_axis(&UinputAbsSetup::new(axis, info)).map_err(fail)?;
            }
        }
        Ok(Self(builder.build().map_err(fail)?))
    }
}
impl Output for Hardware {
    fn emit(&mut self, events: &[InputEvent]) -> Res<()> {
        self.0.emit(events).map_err(fail)
    }
    fn wait(&mut self, seconds: f64) -> Res<()> {
        sh::sleep(seconds)
    }
    fn say(&mut self, message: &str) -> Res<()> {
        writeln!(std::io::stdout(), "{message}").and_then(|_| std::io::stdout().flush()).map_err(fail)
    }
}

struct Fifo {
    parent: std::os::fd::OwnedFd,
    name: CString,
    file: std::fs::File,
    _lock: std::fs::File,
}
impl Fifo {
    fn open(path: &Path) -> Res<Self> {
        use neural_forge_protocol::private_dir::{open_private_file, open_private_parent_dir};
        use std::os::{fd::FromRawFd, unix::ffi::OsStrExt};
        let text = path.to_str().ok_or_else(|| fail("FIFO path is not UTF-8"))?;
        let parent = open_private_parent_dir(text).ok_or_else(|| fail("FIFO parent is not a private directory owned by this user"))?;
        let lock_path = path.with_extension("lock");
        let lock = open_private_file(lock_path.to_str().ok_or_else(|| fail("lock path is not UTF-8"))?, libc::O_RDWR | libc::O_CREAT, 0o600)
            .ok_or_else(|| fail("cannot open the controller lock"))?;
        let lock: std::fs::File = lock.into();
        lock.try_lock().map_err(|e| fail(format!("controller already running or lock unavailable: {e}")))?;
        let name = CString::new(path.file_name().ok_or_else(|| fail("FIFO has no file name"))?.as_bytes()).map_err(fail)?;
        // SAFETY: checked owned parent descriptor and a plain NUL-terminated name.
        let created = unsafe { libc::mkfifoat(parent.as_raw_fd(), name.as_ptr(), 0o600) };
        if created != 0 && std::io::Error::last_os_error().kind() != std::io::ErrorKind::AlreadyExists {
            return Err(fail(std::io::Error::last_os_error()));
        }
        // Reuse only an owned FIFO left by this helper, never a symlink or file.
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: writable stat and live checked parent; no symlink is followed.
        let ok = unsafe { libc::fstatat(parent.as_raw_fd(), name.as_ptr(), &mut st, libc::AT_SYMLINK_NOFOLLOW) } == 0;
        if !ok || st.st_mode & libc::S_IFMT != libc::S_IFIFO || st.st_uid != unsafe { libc::getuid() } || st.st_mode & 0o077 != 0 {
            return Err(fail("controller path is not an owned private FIFO"));
        }
        // NONBLOCK lets the server observe signals without a FIFO writer. Keep
        // the read end open between clients, and flush partial lines at EOF.
        // SAFETY: checked live parent descriptor and a valid plain file name.
        let raw = unsafe { libc::openat(parent.as_raw_fd(), name.as_ptr(), libc::O_RDONLY | libc::O_NONBLOCK | libc::O_NOFOLLOW | libc::O_CLOEXEC) };
        if raw < 0 {
            return Err(fail(std::io::Error::last_os_error()));
        }
        // SAFETY: successful openat transfers this one descriptor to the file.
        let file = unsafe { std::fs::File::from_raw_fd(raw) };
        Ok(Self { parent, name, file, _lock: lock })
    }
}
impl Drop for Fifo {
    fn drop(&mut self) {
        // SAFETY: this helper holds its lock and checked directory descriptor;
        // remove its own FIFO before releasing the lock on every exit.
        unsafe { libc::unlinkat(self.parent.as_raw_fd(), self.name.as_ptr(), 0) };
    }
}

fn serve() -> Res<ExitCode> {
    sh::trap_signals();
    let mut fifo = Fifo::open(&fifo_path())?;
    let mut output = Hardware::new()?;
    let node = output.0.enumerate_dev_nodes_blocking().map_err(fail)?.next().transpose().map_err(fail)?;
    output.say(&format!("controller up {}", node.map_or_else(String::new, |p| p.display().to_string())))?;
    let mut pending = Vec::new();
    loop {
        sh::interrupted()?;
        let mut bytes = [0; 4096];
        let eof = match fifo.file.read(&mut bytes) {
            Ok(0) => true,
            Ok(n) => {
                pending.extend_from_slice(&bytes[..n]);
                false
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                sh::sleep(0.02)?;
                false
            }
            Err(e) => return Err(fail(e)),
        };
        if drain_commands(&mut pending, eof, &mut output)? {
            return Ok(ExitCode::SUCCESS);
        }
        if pending.len() > 65536 {
            return Err(fail("controller command exceeds 64 KiB"));
        }
        if eof {
            sh::sleep(0.02)?;
        }
    }
}

fn drain_commands(pending: &mut Vec<u8>, eof: bool, output: &mut impl Output) -> Res<bool> {
    while let Some(end) = pending.iter().position(|&b| b == b'\n') {
        let line = std::str::from_utf8(&pending[..end]).map_err(fail)?;
        if command(line, output)? {
            return Ok(true);
        }
        pending.drain(..=end);
    }
    // Python's file iterator executes the last line even without a newline.
    if eof && !pending.is_empty() {
        let quit = command(std::str::from_utf8(pending).map_err(fail)?, output)?;
        pending.clear();
        return Ok(quit);
    }
    Ok(false)
}

#[derive(Default)]
struct Recorded {
    events: Vec<Vec<(u16, u16, i32)>>,
    waits: Vec<f64>,
    messages: Vec<String>,
}
impl Output for Recorded {
    fn emit(&mut self, events: &[InputEvent]) -> Res<()> {
        self.events.push(events.iter().map(|e| (e.event_type().0, e.code(), e.value())).collect());
        Ok(())
    }
    fn wait(&mut self, seconds: f64) -> Res<()> {
        self.waits.push(seconds);
        Ok(())
    }
    fn say(&mut self, message: &str) -> Res<()> {
        self.messages.push(message.into());
        Ok(())
    }
}
fn self_test() -> Res<ExitCode> {
    let mut out = Recorded::default();
    command("a UP", &mut out)?;
    assert_eq!(
        out.events,
        vec![vec![(1, Key::BTN_SOUTH.code(), 1)], vec![(1, Key::BTN_SOUTH.code(), 0)], vec![(3, Axis::ABS_HAT0Y.0, -1)], vec![(3, Axis::ABS_HAT0Y.0, 0)]]
    );
    assert_eq!(out.waits, [0.12, 0.25, 0.12, 0.25]);
    out = Recorded::default();
    command("HOLD X 1.5", &mut out)?;
    command("STICK 0.5 -0.5 0.4", &mut out)?;
    command("RSTICK -1 1 0", &mut out)?;
    command("WAIT 0.5", &mut out)?;
    assert_eq!(out.events[0][0], (1, Key::BTN_NORTH.code(), 1));
    assert_eq!(out.events[2], [(3, Axis::ABS_X.0, 16383), (3, Axis::ABS_Y.0, -16383)]);
    assert_eq!(out.events[3], [(3, Axis::ABS_X.0, 0), (3, Axis::ABS_Y.0, 0)]);
    assert_eq!(out.events[4], [(3, Axis::ABS_RX.0, -32767), (3, Axis::ABS_RY.0, 32767)]);
    assert_eq!(out.waits, [1.5, 0.4, 0.0, 0.5]);
    for line in ["WAIT -1", "HOLD A NaN", "STICK 0 0", "RSTICK inf 0 1"] {
        assert!(command(line, &mut out).is_err());
    }
    assert!(command("QUIT", &mut out)?);
    let mut fragmented = b"HOLD A 0".to_vec();
    out = Recorded::default();
    assert!(!drain_commands(&mut fragmented, false, &mut out)?);
    assert!(out.events.is_empty());
    fragmented.extend_from_slice(b".5\nRSTICK 0 -1 0");
    assert!(!drain_commands(&mut fragmented, false, &mut out)?);
    assert_eq!(out.waits, [0.5]);
    assert!(!drain_commands(&mut fragmented, true, &mut out)?);
    assert!(fragmented.is_empty());
    assert_eq!(out.events[2], [(3, Axis::ABS_RX.0, 0), (3, Axis::ABS_RY.0, -32767)]);
    let dir = sh::mktemp()?;
    let path = dir.path().join("pad.fifo");
    {
        let _fifo = Fifo::open(&path)?;
        assert!(Fifo::open(&path).is_err());
    }
    assert!(!path.exists());
    std::fs::write(&path, "sentinel").map_err(fail)?;
    assert!(Fifo::open(&path).is_err());
    assert_eq!(std::fs::read_to_string(&path).map_err(fail)?, "sentinel");
    sh::say("pad: self-test OK");
    Ok(ExitCode::SUCCESS)
}
pub fn main(args: &[String]) -> ExitCode {
    match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["serve"] => sh::finish(serve()),
        ["--self-test"] => sh::finish(self_test()),
        _ => {
            sh::say(
                "cargo xtask pad serve\nVirtual Xbox 360 controller. Commands: A B X Y START BACK LB RB UP DOWN LEFT RIGHT; HOLD A 1.5; WAIT 0.5; STICK x y secs; RSTICK x y secs; QUIT.\nFIFO: /tmp/neural-forge-<uid>/pad.fifo",
            );
            ExitCode::SUCCESS
        }
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn protocol_and_private_fifo_without_an_input_device() {
        assert_eq!(super::self_test().unwrap(), std::process::ExitCode::SUCCESS);
    }
}
