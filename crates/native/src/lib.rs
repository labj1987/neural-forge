//! Neural Forge's native network on the game's borrowed Vulkan device.
//! The Rust graph and kernels retain OpenDLSS-NR's MIT notice in crates/network.
//! This application adapter is AGPL-3.0-or-later. There is no runtime backend switch.
use ash::vk;
use neural_forge_network::{device::Context, profiler::Profile, runtime::Runtime};
use std::{ffi::c_void, path::Path, sync::Arc};

pub use neural_forge_network::{
    device::InitDispatchable, device::QueueLock, device_contract::device_extend, device_contract::device_launch, device_contract::device_supported,
    device_contract::DeviceExtension, launch::Kind as LaunchKind, ModelFile,
};

/// Independent inline holds retain immutable descriptors on their graph.
pub const HOLD_SLOTS: u32 = 32;

/// Buffers written before and read after each serial network execution.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Frame {
    pub field_width: u32,
    pub field_height: u32,
    /// f32 `[field_height][field_width][16]`.
    pub features: vk::Buffer,
    pub features_bytes: vk::DeviceSize,
    /// f32 `[field_height][field_width][4]`: RGB residual and blend logit.
    pub head: vk::Buffer,
    pub head_bytes: vk::DeviceSize,
    pub blend_scale: f32,
    pub chained: u32,
}
impl Frame {
    fn from_graph(frame: neural_forge_network::Frame, chained: bool) -> Self {
        Self {
            field_width: frame.field_width,
            field_height: frame.field_height,
            features: frame.features,
            features_bytes: frame.features_bytes,
            head: frame.head,
            head_bytes: frame.head_bytes,
            blend_scale: frame.blend_scale,
            chained: u32::from(chained),
        }
    }
}

/// Logical GPU buffer bytes, excluding allocation padding. Raw tensors are
/// compacted on the CPU before uploading; raw_loaded counts only uploaded bytes.
#[derive(Clone, Copy, Debug, Default)]
pub struct WeightBytes {
    pub raw_loaded: u64,
    pub raw: u64,
    pub matrices: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capture {
    pub name: String,
    pub bytes: u64,
    pub buffer_bytes: u64,
}

pub struct OpenInfo<'a> {
    pub gipa: vk::PFN_vkGetInstanceProcAddr,
    pub instance: vk::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: vk::Device,
    /// Own queue, or one protected by queue_lock for every submit/wait.
    pub queue_family: u32,
    pub queue_index: u32,
    pub frame_family: u32,
    pub model_dir: &'a Path,
    /// Writable Neural Forge-owned transformed-weight storage, independent of
    /// the model directory. Tests must supply a private scratch directory.
    pub cache_dir: &'a Path,
    pub chain: bool,
    pub fence_timeout_ms: u32,
    pub init_dispatchable: Option<InitDispatchable>,
    pub queue_lock: Option<QueueLock>,
    pub queue_user: *mut c_void,
    pub buffer_device_address_ext: bool,
}

#[derive(Debug, Clone)]
pub struct OpenError {
    pub message: String,
    pub stalled: bool,
}
impl std::fmt::Display for OpenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// Per-device owner. No process-global loader or single-network restriction.
/// Profiles are destroyed before the graph whose commands write them.
pub struct Network {
    profile: Option<Profile>,
    runtime: Runtime,
    _ctx: Arc<Context>,
}
/// Read-only accounting retained across an owner's close, for offscreen proof.
/// This holds no owned Vulkan object and never destroys the borrowed device.
#[doc(hidden)]
pub struct MemoryProbe(Arc<Context>);
impl MemoryProbe {
    pub fn live_bytes(&self) -> u64 {
        self.0.allocation_stats().live_bytes
    }
}
impl Network {
    #[doc(hidden)]
    pub fn memory_probe(&self) -> MemoryProbe {
        MemoryProbe(self._ctx.clone())
    }
    /// Load and verify weights and compile kernels on this device.
    ///
    /// # Safety
    /// Handles belong together and stay live until this owner is dropped. gipa
    /// is the next layer's loader; device_extend's features are enabled. The
    /// caller drains all work that uses any returned buffer/command before
    /// rebuild or drop, including early returns and panic unwinding. Executions
    /// sharing this owner's activations never overlap, across queue families too.
    pub unsafe fn open(info: &OpenInfo<'_>) -> Result<Self, OpenError> {
        // SAFETY: the borrowed-device contract is forwarded without a loader
        // lookup through the layer itself. Null init_user matches the layer ABI.
        let ctx = unsafe {
            Context::borrow(&neural_forge_network::device::Open {
                gipa: info.gipa,
                instance: info.instance,
                physical: info.physical,
                device: info.device,
                queue_family: info.queue_family,
                queue_index: info.queue_index,
                frame_family: info.frame_family,
                fence_timeout_ms: info.fence_timeout_ms,
                init_dispatchable: info.init_dispatchable,
                init_user: std::ptr::null_mut(),
                queue_lock: info.queue_lock,
                queue_user: info.queue_user,
                buffer_device_address_ext: info.buffer_device_address_ext,
            })
        }
        .map_err(|message| OpenError { message, stalled: false })?;
        // SAFETY: ctx retains this exact borrowed device and every submission
        // either completes or latches stalled before its resources are released.
        let runtime =
            unsafe { Runtime::open(&ctx, info.model_dir, info.cache_dir, info.chain) }.map_err(|message| OpenError { message, stalled: ctx.stalled() })?;
        Ok(Self { profile: None, runtime, _ctx: ctx })
    }

    /// # Safety
    /// All commands using any previous build have completed.
    pub unsafe fn build(&mut self, width: u32, height: u32) -> Result<Frame, String> {
        // SAFETY: same completion contract as build_sizes.
        unsafe { self.build_sizes(&[(width, height)]) }?.into_iter().next().ok_or_else(|| "built, but no frame".into())
    }
    /// Build serial sizes sharing weights and scratch; invalid sizes keep the
    /// current graph. A completed watchdog timeout rebuilds with barriers.
    ///
    /// # Safety
    /// All commands using any previous build have completed.
    pub unsafe fn build_sizes(&mut self, sizes: &[(u32, u32)]) -> Result<Vec<Frame>, String> {
        let sizes: Vec<_> = sizes.iter().map(|&(w, h)| [w, h]).collect();
        let shared = neural_forge_protocol::env::var("NEURAL_FORGE_NATIVE_SHARED_ACTIVATIONS").is_none_or(|v| v != "0");
        // SAFETY: caller drained previous graph and profiling writes.
        let frames = unsafe { self.runtime.build_sizes(&sizes, shared) }?;
        self.profile = None;
        let chained = self.runtime.graph().is_some_and(|g| g.chained());
        Ok(frames.into_iter().map(|frame| Frame::from_graph(frame, chained)).collect())
    }
    pub fn frame_at(&self, slot: u32) -> Option<Frame> {
        Some(Frame::from_graph(self.runtime.frame_at(slot as usize)?, self.runtime.graph()?.chained()))
    }
    pub fn frame(&self) -> Option<Frame> {
        self.frame_at(0)
    }
    pub fn graph_commands_at(&self, slot: u32) -> vk::CommandBuffer {
        self.runtime.graph().map_or(vk::CommandBuffer::null(), |g| g.commands_at(slot as usize, false))
    }
    pub fn graph_commands_own_at(&self, slot: u32) -> vk::CommandBuffer {
        self.runtime.graph().map_or(vk::CommandBuffer::null(), |g| g.commands_at(slot as usize, true))
    }
    pub fn graph_commands(&self) -> vk::CommandBuffer {
        self.graph_commands_at(0)
    }
    pub fn graph_commands_own(&self) -> vk::CommandBuffer {
        self.graph_commands_own_at(0)
    }
    /// Record directly in the application's primary. Descriptor sets are
    /// immutable and retained for the whole build, including all hold slots.
    ///
    /// # Safety
    /// primary is recording outside a render pass on frame_family. No graph
    /// execution overlaps another, and all operands survive completion.
    pub unsafe fn record_graph(&mut self, primary: vk::CommandBuffer) -> Result<(), String> {
        // SAFETY: the same recording contract as record_graph_at.
        unsafe { self.record_graph_at(0, 0, primary) }
    }
    /// # Safety
    /// As record_graph; the profile must be read only after primary completes.
    pub unsafe fn record_graph_profiled(&mut self, primary: vk::CommandBuffer, max_dispatches: u32) -> Result<(), String> {
        let graph = self.runtime.graph().ok_or("the network is not built")?;
        // SAFETY: primary and retained resources meet record_graph's contract.
        self.profile = Some(unsafe { graph.record_profiled_at(0, primary, true, max_dispatches) }?);
        Ok(())
    }
    /// Last profiling recording's labels and GPU milliseconds. Call only after
    /// the recording completes. An unreadied query returns no samples.
    pub fn profile(&mut self) -> Vec<(String, f64)> {
        // SAFETY: the caller's profiling contract requires completed writes.
        self.profile.take().and_then(|p| unsafe { p.results() }.ok()).unwrap_or_default()
    }
    /// # Safety
    /// As record_graph. hold is in 0..HOLD_SLOTS; no prior execution of this
    /// graph may still run, regardless of which hold/family recorded it.
    pub unsafe fn record_graph_at(&mut self, slot: u32, hold: u32, primary: vk::CommandBuffer) -> Result<(), String> {
        if hold >= HOLD_SLOTS {
            return Err("no such hold slot".into());
        }
        let graph = self.runtime.graph().ok_or("the network is not built")?;
        // SAFETY: same borrowed-buffer and recording lifetime, no pool resets.
        unsafe { graph.record_at(slot as usize, primary, true) }
    }
    pub fn stalled(&self) -> bool {
        self.runtime.stalled()
    }
    pub fn weight_bytes(&self) -> WeightBytes {
        let (raw, matrices) = self.runtime.weight_bytes();
        WeightBytes { raw_loaded: raw, raw, matrices }
    }
    /// Caller has completed work that writes the coherent watchdog status.
    pub fn chain_timeout_count(&self) -> u32 {
        // SAFETY: the frame path checks only after its completed fence.
        unsafe { self.runtime.chain_timeouts() }.0
    }
    pub fn chain_timeouts(&self) -> (u32, String) {
        // SAFETY: caller's status-reading contract requires completion.
        unsafe { self.runtime.chain_timeouts() }
    }
    pub fn reset_chain_timeouts(&mut self) {
        // SAFETY: caller resets only after graph completion.
        unsafe { self.runtime.reset_chain_timeouts() }
    }
    #[doc(hidden)]
    pub fn fake_chain_timeout(&mut self, in_warm_up: bool) {
        self.runtime.fake_chain_timeout(in_warm_up);
    }
    #[doc(hidden)]
    pub fn set_captures(&mut self, boundaries: bool) {
        self.runtime.set_captures(boundaries);
    }
    #[doc(hidden)]
    pub fn captures(&self, slot: u32) -> Vec<Capture> {
        self.runtime
            .graph()
            .map_or_else(Vec::new, |g| g.captures(slot as usize).into_iter().map(|(name, bytes, buffer_bytes)| Capture { name, bytes, buffer_bytes }).collect())
    }
    /// # Safety
    /// Every recording with this build has completed, including other slots.
    #[doc(hidden)]
    pub unsafe fn capture(&mut self, slot: u32, name: &str) -> Result<Vec<u8>, String> {
        // SAFETY: readback submits only after every producer completed.
        unsafe { self.runtime.graph().ok_or("the network is not built")?.capture(slot as usize, name) }
    }
    /// # Safety
    /// Every recording with this build has completed.
    pub unsafe fn fall_back_to_barriers(&mut self) {
        self.profile = None;
        // SAFETY: no work can still reference recordings/operands being freed.
        unsafe { self.runtime.fall_back_to_barriers() }
    }
}
pub fn forget_fall_back() {
    neural_forge_network::runtime::forget_fall_back();
}

#[cfg(test)]
mod tests {
    use super::*;
    unsafe extern "system" fn no_functions(_: vk::Instance, _: *const std::ffi::c_char) -> vk::PFN_vkVoidFunction {
        None
    }
    #[test]
    fn an_instance_older_than_1_3_is_refused_before_any_loader_call() {
        for api in [0, vk::API_VERSION_1_0, vk::API_VERSION_1_1, vk::API_VERSION_1_2] {
            // SAFETY: version rejection happens before using these null handles.
            let why = unsafe { device_supported(no_functions, vk::Instance::null(), api, vk::PhysicalDevice::null()) }.unwrap_err();
            assert!(why.starts_with("the application's instance asks for Vulkan") && why.contains("1.3"), "{why}");
        }
    }
    #[test]
    fn the_frame_adapter_keeps_every_buffer_and_the_actual_sync_mode() {
        use ash::vk::Handle;
        let frame = neural_forge_network::Frame {
            field_width: 640,
            field_height: 384,
            features: vk::Buffer::from_raw(11),
            features_bytes: 15728640,
            head: vk::Buffer::from_raw(12),
            head_bytes: 3932160,
            blend_scale: 0.5,
        };
        for chain in [false, true] {
            let got = Frame::from_graph(frame, chain);
            assert_eq!(
                (got.field_width, got.field_height, got.features, got.features_bytes, got.head, got.head_bytes, got.blend_scale, got.chained),
                (640, 384, frame.features, 15728640, frame.head, 3932160, 0.5, u32::from(chain))
            );
        }
    }
}
