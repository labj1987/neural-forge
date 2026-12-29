//! Test-only access to the frozen, unchanged C++ build. It is never a runtime
//! backend: the comparison requires an explicit external oracle library.
use ash::vk;
use neural_forge_native::{Frame, OpenInfo};
use std::ffi::{c_char, c_void, CStr};

#[path = "cpp_golden/model_file.rs"]
mod model_file;

fn library() -> &'static libloading::Library {
    static LIBRARY: std::sync::OnceLock<libloading::Library> = std::sync::OnceLock::new();
    LIBRARY.get_or_init(|| {
        let path = std::env::var_os("NEURAL_FORGE_NATIVE_CPP_GOLDEN").expect("set the explicit frozen C++ oracle library path");
        // SAFETY: an explicitly selected trusted local reference build. The
        // library remains loaded until process exit, including every owner.
        unsafe { libloading::Library::new(path) }.expect("load frozen C++ oracle")
    })
}

#[repr(C)]
struct Open {
    gipa: vk::PFN_vkGetInstanceProcAddr,
    instance: vk::Instance,
    physical: vk::PhysicalDevice,
    device: vk::Device,
    queue_family: u32,
    queue_index: u32,
    frame_family: u32,
    model: *const model_file::View,
    chain: u32,
    fence_timeout_ms: u32,
    init_dispatchable: Option<neural_forge_native::InitDispatchable>,
    init_user: *mut c_void,
    queue_lock: Option<neural_forge_native::QueueLock>,
    queue_user: *mut c_void,
    buffer_device_address_ext: u32,
}

macro_rules! functions {
    ($($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)*) => {$(
        unsafe fn $name($($arg: $ty),*) -> $ret {
            // SAFETY: the ABI is frozen alongside this library. All parameters
            // retain the original native API contract at the call site.
            let function = unsafe { library().get::<unsafe extern "C" fn($($ty),*) -> $ret>(concat!(stringify!($name), "\0").as_bytes()) }
                .expect("frozen C++ oracle export");
            // SAFETY: forwarded from this wrapper's caller.
            unsafe { function($($arg),*) }
        }
    )*};
}
functions! {
    nf_golden_abi_version() -> u32;
    nf_golden_open(open: *const Open, stalled: *mut u32, err: *mut c_char, len: usize) -> *mut c_void;
    nf_golden_build(n: *mut c_void, width: u32, height: u32, err: *mut c_char, len: usize) -> u32;
    nf_golden_frame(n: *const c_void, frame: *mut Frame) -> u32;
    nf_golden_graph_commands(n: *const c_void) -> vk::CommandBuffer;
    nf_golden_record_graph(n: *mut c_void, cmd: vk::CommandBuffer, err: *mut c_char, len: usize) -> u32;
    nf_golden_chain_timeouts(n: *const c_void, at: *mut c_char, len: usize) -> u32;
    nf_golden_set_captures(n: *mut c_void, boundaries: u32, intermediates: u32) -> ();
    nf_golden_captures(n: *const c_void, slot: u32, out: *mut c_char, len: usize) -> ();
    nf_golden_capture(n: *mut c_void, slot: u32, name: *const c_char, out: *mut c_void, bytes: usize, err: *mut c_char, len: usize) -> u32;
    nf_golden_close(n: *mut c_void) -> ();
}

fn message(err: &[c_char]) -> String {
    // SAFETY: the original API terminates its zero-initialized error buffer.
    unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned()
}

pub struct Network<'a> {
    raw: *mut c_void,
    _model: model_file::ModelFile,
    device: &'a ash::Device,
}
impl<'a> Network<'a> {
    pub fn set_captures(&mut self, boundaries: bool, intermediates: bool) {
        // SAFETY: live frozen owner; changes only its next-build options.
        unsafe { nf_golden_set_captures(self.raw, u32::from(boundaries), u32::from(intermediates)) };
    }
    pub fn captures(&self, slot: u32) -> Vec<neural_forge_native::Capture> {
        let mut out = vec![0; 1 << 20];
        // SAFETY: live owner and the whole writable buffer.
        unsafe { nf_golden_captures(self.raw, slot, out.as_mut_ptr(), out.len()) };
        message(&out)
            .lines()
            .map(|line| {
                let mut fields = line.split('\t');
                neural_forge_native::Capture {
                    name: fields.next().unwrap().to_owned(),
                    bytes: fields.next().unwrap().parse().unwrap(),
                    buffer_bytes: fields.next().unwrap().parse().unwrap(),
                }
            })
            .collect()
    }
    /// # Safety
    /// All executions using this build have completed on every queue.
    pub unsafe fn capture(&mut self, slot: u32, name: &str) -> Result<Vec<u8>, String> {
        let bytes = self.captures(slot).into_iter().find(|c| c.name == name).ok_or("missing C++ capture")?.bytes;
        let name = std::ffi::CString::new(name).map_err(|e| e.to_string())?;
        let mut out = vec![0; bytes as usize];
        let mut err = [0; 512];
        // SAFETY: completed producer, live name and appropriately sized output.
        if unsafe { nf_golden_capture(self.raw, slot, name.as_ptr(), out.as_mut_ptr().cast(), out.len(), err.as_mut_ptr(), err.len()) } == 1 {
            Ok(out)
        } else {
            Err(message(&err))
        }
    }
    /// # Safety
    /// The original native OpenInfo contract applies, and device is exactly
    /// info.device. This guard drains outstanding work before destroying C++.
    pub unsafe fn open(info: &OpenInfo, device: &'a ash::Device) -> Result<Self, String> {
        // SAFETY: no arguments, and the trusted oracle is retained by library().
        if unsafe { nf_golden_abi_version() } != 7 {
            return Err("the frozen C++ oracle has an unexpected ABI".into());
        }
        let model = model_file::ModelFile::load(info.model_dir)?;
        let view = model.view();
        let open = Open {
            gipa: info.gipa,
            instance: info.instance,
            physical: info.physical,
            device: info.device,
            queue_family: info.queue_family,
            queue_index: info.queue_index,
            frame_family: info.frame_family,
            model: &view,
            chain: u32::from(info.chain),
            fence_timeout_ms: info.fence_timeout_ms,
            init_dispatchable: info.init_dispatchable,
            init_user: std::ptr::null_mut(),
            queue_lock: info.queue_lock,
            queue_user: info.queue_user,
            buffer_device_address_ext: u32::from(info.buffer_device_address_ext),
        };
        let mut err = [0; 512];
        let mut stalled = 0;
        // SAFETY: exact original ABI; the retained model owns all view operands.
        let raw = unsafe { nf_golden_open(&open, &mut stalled, err.as_mut_ptr(), err.len()) };
        if raw.is_null() {
            Err(message(&err))
        } else {
            Ok(Self { raw, _model: model, device })
        }
    }
    /// # Safety
    /// No previous graph execution is pending, as for native Network::build.
    pub unsafe fn build(&mut self, width: u32, height: u32) -> Result<Frame, String> {
        let mut err = [0; 512];
        // SAFETY: the live owner and completed-work contract are forwarded.
        if unsafe { nf_golden_build(self.raw, width, height, err.as_mut_ptr(), err.len()) } != 1 {
            return Err(message(&err));
        }
        let mut frame = Frame::default();
        // SAFETY: the successful build produced the frame, output is writable.
        if unsafe { nf_golden_frame(self.raw, &mut frame) } != 1 {
            return Err("no C++ frame after build".into());
        }
        Ok(frame)
    }
    pub fn graph_commands(&self) -> vk::CommandBuffer {
        // SAFETY: this owner retains the completed build.
        unsafe { nf_golden_graph_commands(self.raw) }
    }
    pub fn chain_timeout_count(&self) -> u32 {
        // SAFETY: the rig completed its submission before reading status.
        unsafe { nf_golden_chain_timeouts(self.raw, std::ptr::null_mut(), 0) }
    }
    /// # Safety
    /// cmd is recording, on this device, with previous work completed.
    pub unsafe fn record_graph(&mut self, cmd: vk::CommandBuffer) -> Result<(), String> {
        let mut err = [0; 512];
        // SAFETY: the rig forwards the original native recording contract.
        if unsafe { nf_golden_record_graph(self.raw, cmd, err.as_mut_ptr(), err.len()) } == 1 {
            Ok(())
        } else {
            Err(message(&err))
        }
    }
}
impl Drop for Network<'_> {
    fn drop(&mut self) {
        // SAFETY: the borrowed device survives this guard; retain C++ resources
        // if completion cannot be established, including unwinding failures.
        if unsafe { self.device.device_wait_idle() }.is_ok() {
            unsafe { nf_golden_close(self.raw) };
        }
    }
}
