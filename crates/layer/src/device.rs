//! Per-device state and the [`DeviceHooks`] implementation: `vkCreateSwapchainKHR`/
//! `vkDestroySwapchainKHR` track swapchains, `vkGetDeviceQueue`/`vkGetDeviceQueue2`
//! learn which queue family a queue belongs to, `vkQueuePresentKHR` is where the real
//! capture/transport/write-back round trip (`crate::capture::run`) happens now.

use std::collections::{HashMap, HashSet};
use std::ffi::CStr;
use std::sync::{Arc, Mutex};

use ash::vk;
use vulkan_layer::{DeviceHooks, DeviceInfo, LayerResult, LayerVulkanCommand as VulkanCommand};

use crate::capture;
use crate::shm::ShmClient;
use crate::swapchain::{self, SwapchainState};
use neural_forge_protocol::Slot;

/// The one swapchain (across every device in this process) allowed to drive the
/// shared-memory channel. A process can present more than one swapchain -- the game
/// window and the Steam overlay, or, mid-resize, the old and new windows at once.
/// Routing all of them through one channel would make the model server rebuild its feature on
/// every size switch, and could hand one swapchain another's answer; the largest by
/// area is assumed to be the game, and the rest present untouched.
struct Primary {
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    area: u64,
}

static PRIMARY: Mutex<Option<Primary>> = Mutex::new(None);

/// Whether `swapchain` of `device` is the primary one: the swapchain the finished-frame path works on.
fn is_primary(device: vk::Device, swapchain: vk::SwapchainKHR) -> bool {
    PRIMARY.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref().is_some_and(|p| p.device == device && p.swapchain == swapchain)
}

fn claim_primary(device: vk::Device, swapchain: vk::SwapchainKHR, width: u32, height: u32) -> bool {
    claim(&mut PRIMARY.lock().unwrap_or_else(std::sync::PoisonError::into_inner), device, swapchain, width, height)
}

fn claim(primary: &mut Option<Primary>, device: vk::Device, swapchain: vk::SwapchainKHR, width: u32, height: u32) -> bool {
    let area = u64::from(width) * u64::from(height);
    match &*primary {
        Some(p) if p.device == device && p.swapchain == swapchain => true,
        Some(p) if area <= p.area => false,
        _ => {
            *primary = Some(Primary { device, swapchain, area });
            true
        }
    }
}

/// A swapchain created with `oldSwapchain` replaces it: the old one is retired (it can present no
/// more), though the application may keep it alive for a few frames until its presents complete, or
/// never destroy it. When the retired one holds the primary claim, the claim follows to the new one
/// (with its own size; a pass-through swapchain may hold it too, through the render tap). Without this,
/// a recreation at the same size is refused the claim for as long as the retired swapchain lives, and
/// its presents go out untouched.
fn succeed_primary(device: vk::Device, old: vk::SwapchainKHR, new: vk::SwapchainKHR, width: u32, height: u32) {
    succeed(&mut PRIMARY.lock().unwrap_or_else(std::sync::PoisonError::into_inner), device, old, new, width, height);
}

fn succeed(primary: &mut Option<Primary>, device: vk::Device, old: vk::SwapchainKHR, new: vk::SwapchainKHR, width: u32, height: u32) {
    if old != vk::SwapchainKHR::null() && matches!(&*primary, Some(p) if p.device == device && p.swapchain == old) {
        *primary = Some(Primary { device, swapchain: new, area: u64::from(width) * u64::from(height) });
    }
}

/// The family `queue` was taken from, read under the queue table's own lock (never the device
/// state's, which the present holds through its wait).
fn family_of(families: &std::sync::RwLock<HashMap<vk::Queue, u32>>, queue: vk::Queue) -> Option<u32> {
    families.read().unwrap_or_else(|e| e.into_inner()).get(&queue).copied()
}

/// Whether a barrier hook must take the render tap's lock: only with image barriers and a known tap
/// source (`tap_sources`); otherwise it returns at once.
fn barriers_tracked(tap_sources: &std::sync::atomic::AtomicBool, image_barriers: usize) -> bool {
    image_barriers > 0 && tap_sources.load(std::sync::atomic::Ordering::Acquire)
}

/// A present's engagement over its swapchains: engaged when any of them renders steadily. A
/// swapchain that does not (an overlay, one still warming up) never hides the one that does.
fn engaged_so_far(so_far: Option<bool>, engaged: bool) -> bool {
    so_far.unwrap_or(false) || engaged
}

/// Whether `swapchain` holds the session's primary claim or would take it (nothing larger holds it):
/// the swapchain a capture request is about, when it cannot be captured.
fn would_be_primary(device: vk::Device, swapchain: vk::SwapchainKHR, width: u32, height: u32) -> bool {
    let guard = PRIMARY.lock().unwrap_or_else(|e| e.into_inner());
    match &*guard {
        Some(p) if p.device == device && p.swapchain == swapchain => true,
        Some(p) => u64::from(width) * u64::from(height) > p.area,
        None => true,
    }
}

/// Whether an image's create info chains an external-memory structure: its memory is shared with
/// another API or process, which agreed to exactly the usage the application asked for.
fn shares_memory(info: &vk::ImageCreateInfo) -> bool {
    let mut next = info.p_next.cast::<vk::BaseInStructure>();
    while !next.is_null() {
        // SAFETY: a valid create info's pNext chain is a list of valid structures starting with
        // `sType`/`pNext`.
        let s = unsafe { &*next };
        if matches!(s.s_type, vk::StructureType::EXTERNAL_MEMORY_IMAGE_CREATE_INFO | vk::StructureType::EXTERNAL_MEMORY_IMAGE_CREATE_INFO_NV) {
            return true;
        }
        next = s.p_next;
    }
    false
}

/// The create info an application's image is actually created with on a device with the pre-upscaler
/// tracking: the transfer usage `preupscale::added_usage` asks for added, where the memory is not
/// shared. `None`: created as asked. Also what a memory-requirements query for such an image is
/// answered from (`vkGetDeviceImage*MemoryRequirements`), so memory placed by those numbers fits.
fn copyable_create_info<'a>(info: &vk::ImageCreateInfo<'a>) -> Option<vk::ImageCreateInfo<'a>> {
    let added = crate::preupscale::added_usage(info);
    (!added.is_empty() && !shares_memory(info)).then(|| vk::ImageCreateInfo { usage: info.usage | added, ..*info })
}

/// Whether the pre-upscaler dump (`NEURAL_FORGE_PREUPSCALE=dump`) serves one-shot capture requests:
/// it writes DLSS's input for each one (docs/PRE_UPSCALER_DESIGN.md), and is then their one owner.
fn dump_owns_one_shot() -> bool {
    crate::preupscale::mode() == crate::preupscale::Mode::Dump
}

fn release_primary(device: vk::Device, swapchain: vk::SwapchainKHR) {
    let mut guard = PRIMARY.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if matches!(&*guard, Some(p) if p.device == device && p.swapchain == swapchain) {
        *guard = None;
    }
}

/// Resolves one function pointer through the next layer/driver's `vkGetDeviceProcAddr`,
/// or `None` if it isn't there. That's not a failure worth panicking over: a device
/// that never enabled `VK_KHR_swapchain` (a compute-only device, or any device an app
/// simply never presents from) legitimately has no `vkCreateSwapchainKHR` to resolve,
/// and such a device will also never have an app call it -- so a missing pointer here
/// just means this device's hooks quietly do nothing, not that anything is wrong. This
/// was caught by `examples/smoke.rs` creating a device with no extensions enabled at
/// all: the first version of this function panicked on exactly that, which would have
/// crashed every plain compute app the layer got loaded into.
///
/// Transmuting the result to `F` is sound exactly as far as the caller names the right
/// `PFN_vk*` type for `name` -- the same contract the equivalent C cast upstream's own
/// `next_dpa` calls carry.
///
/// # Safety
/// `get_proc` must be a valid `vkGetDeviceProcAddr` for `device`, and `F` must be the
/// PFN type matching `name`.
unsafe fn resolve<F: Copy>(get_proc: vk::PFN_vkGetDeviceProcAddr, device: vk::Device, name: &CStr) -> Option<F> {
    let p = unsafe { get_proc(device, name.as_ptr()) }?;
    // SAFETY: forwarded from the caller's own safety contract.
    Some(unsafe { std::mem::transmute_copy::<_, F>(&p) })
}

pub struct NeuralForgeDeviceInfo {
    /// `None` for the record of a device the layer made itself (the second GPU's, `crate::gpu2_present`): its maker
    /// registered it.
    _loader_data: Option<crate::loader_data::Registration>,
    /// The layer's own queue on this device for the acquires of a swapchain the second GPU shows
    /// (`crate::gpu2_present`): the after-the-upscaler server's, which does not run while the game has no swapchain
    /// of its own here. `None` where the layer has no queue of its own.
    #[cfg(target_arch = "x86_64")]
    gpu2_signal: Option<crate::gpu2_present::Signal>,
    gpu2_copy: Option<crate::gpu2_copy::Queue>,
    /// One command buffer per image of the finished-frame sink's pool, which `gpu2_pool_finish` records into: the
    /// pool and its buffers are made once and reused by the presenter thread alone, and freed with the record (the
    /// buffers are submitted every frame, so they cannot be freed while a delivery is pending).
    #[cfg(target_arch = "x86_64")]
    sink_cmd: Mutex<Option<(vk::CommandPool, Vec<vk::CommandBuffer>)>>,
    /// Whether the last present on this device composited the model's answer: read by the second GPU's presenter, whose
    /// presents are the only ones on its device.
    composited: std::sync::atomic::AtomicBool,
    /// How many frames the sink has taken, for the first frame's log line: the totals come from the presenter's own
    /// rate-limited Status line, so there is no per-frame log.
    #[cfg(target_arch = "x86_64")]
    sink_frames: std::sync::atomic::AtomicU64,
    device: Arc<ash::Device>,
    /// `None` only in the hypothetical case `create_device_info`'s own doc comment
    /// notes (a device created against an instance from before this layer loaded,
    /// which never happens for an implicit layer) -- capture is simply skipped
    /// (present passes through unmodified) whenever it is, rather than panicking.
    instance: Option<Arc<ash::Instance>>,
    surface_caps: Option<vk::PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>,
    /// The next layer's `vkGetPhysicalDeviceSurfaceFormatsKHR`: whether a game swapchain's surface offered HDR
    /// (`crate::hdr_verdict`).
    surface_formats: Option<vk::PFN_vkGetPhysicalDeviceSurfaceFormatsKHR>,
    /// The next layer's `vkGetInstanceProcAddr` for the game's instance, stored when the record was made: the
    /// layer's own instance-level queries (the game's window's surface support) resolve through it, and no loader
    /// is loaded for them. `None` where the device got no setup.
    gipa: Option<vk::PFN_vkGetInstanceProcAddr>,
    physical_device: vk::PhysicalDevice,
    /// NVIDIA alone admits the NVX upscaler hold and second-GPU paths.
    /// Finished-frame admission also accepts the separately negotiated AMD owner.
    nvidia: bool,
    /// Successfully negotiated RDNA 4/RADV finished-frame backend.
    amd: bool,
    next_create_swapchain_khr: Option<vk::PFN_vkCreateSwapchainKHR>,
    next_destroy_swapchain_khr: Option<vk::PFN_vkDestroySwapchainKHR>,
    next_queue_present_khr: Option<vk::PFN_vkQueuePresentKHR>,
    next_get_swapchain_images_khr: Option<vk::PFN_vkGetSwapchainImagesKHR>,
    next_get_device_queue: Option<vk::PFN_vkGetDeviceQueue>,
    next_get_device_queue2: Option<vk::PFN_vkGetDeviceQueue2>,
    /// The application's queue the network shares ([`crate::shared_queue`]) and its lock: the hooks below hold it
    /// for the application's calls on that queue.
    shared_queue: Option<(vk::Queue, &'static crate::shared_queue::SharedQueue)>,
    /// The next layer's queue commands the layer forwards itself on the shared queue (under its lock).
    next_queue_wait_idle: Option<vk::PFN_vkQueueWaitIdle>,
    next_queue_bind_sparse: Option<vk::PFN_vkQueueBindSparse>,
    next_queue_labels:
        (Option<vk::PFN_vkQueueBeginDebugUtilsLabelEXT>, Option<vk::PFN_vkQueueEndDebugUtilsLabelEXT>, Option<vk::PFN_vkQueueInsertDebugUtilsLabelEXT>),
    next_create_image: Option<vk::PFN_vkCreateImage>,
    /// The next layer's `vkGetDeviceImageMemoryRequirements` and its sparse variant (core, else the KHR
    /// names), resolved with the pre-upscaler tracking: answered for the usage `create_image` adds.
    next_image_requirements: Option<vk::PFN_vkGetDeviceImageMemoryRequirements>,
    next_image_sparse_requirements: Option<vk::PFN_vkGetDeviceImageSparseMemoryRequirements>,
    /// The next layer's entry points the `NEURAL_FORGE_PROBE_NGX` probe and the
    /// `NEURAL_FORGE_PREUPSCALE` tracking forward through; `None` (never resolved) when both are off.
    probe_next: Option<ProbeNext>,
    /// The pre-upscaler path's view/launch tracking (`crate::preupscale`); `None` when its mode is
    /// off, which is the only check the always-hooked commands make.
    preupscale: Option<Arc<crate::preupscale::Tracking>>,
    /// The hold inside DLSS's own command buffer (`crate::preupscale::inline`): `None` without the
    /// pre-upscaler tracking, with `NEURAL_FORGE_INLINE=off`, or when the device got no side queue.
    inline: Option<Arc<crate::preupscale::inline::Inline>>,
    /// The next layer's `vkQueueSubmit2` (or `vkQueueSubmit2KHR`). The layer issues the
    /// application's `vkQueueSubmit2` through it itself, so that it sees the result before any
    /// tracked state advances (and a held one is re-issued through it in parts).
    next_queue_submit2: Option<vk::PFN_vkQueueSubmit2>,
    state: Arc<Mutex<State>>,
    /// The pre-upscaler path's state, apart from the present's ([`HoldState`]).
    hold: Arc<Mutex<HoldState>>,
    tracker: Mutex<TapTracker>,
    /// Whether the transfer usage the pre-upscaler path adds keeps an image's memory requirements, by create
    /// info (`added_usage`).
    added_usage: crate::added_usage::AddedUsage,
    /// Which queue family a `VkQueue` handle belongs to -- learned by observing the
    /// app's own `vkGetDeviceQueue`/`vkGetDeviceQueue2` calls (see those hooks below),
    /// since Vulkan has no query that answers this for a handle after the fact. Needed
    /// to build a command pool for whatever queue `queue_present_khr` hands us. Its own lock,
    /// not the device state's: every `vkQueueSubmit` reads it, and the present holds the state
    /// through its synchronous wait for the model's answer.
    queue_families: std::sync::RwLock<HashMap<vk::Queue, u32>>,
    /// Whether the render tap knows any source image (`TapTracker::tap_sources_by_destination` is not
    /// empty), kept beside the tracker's lock so the barrier hooks -- every barrier the game records,
    /// from every recording thread -- only take that lock when there is a source to track.
    tap_sources: std::sync::atomic::AtomicBool,
    /// The device's timeline semaphores, noted in a diagnostic mode of the pre-upscaler path only
    /// (`crate::preupscale::DIAGNOSTIC_COMMANDS`): its split hold checks their waits before it waits on the host.
    timeline_semaphores: Mutex<HashSet<vk::Semaphore>>,
}

/// See `NeuralForgeDeviceInfo::probe_next`. Each is `None` when the device lacks the
/// extension, and the matching hook then leaves the call to the framework.
struct ProbeNext {
    create_image_view: Option<vk::PFN_vkCreateImageView>,
    get_image_view_handle_nvx: Option<vk::PFN_vkGetImageViewHandleNVX>,
    get_image_view_address_nvx: Option<vk::PFN_vkGetImageViewAddressNVX>,
    create_cu_module_nvx: Option<vk::PFN_vkCreateCuModuleNVX>,
    create_cu_function_nvx: Option<vk::PFN_vkCreateCuFunctionNVX>,
    create_framebuffer: Option<vk::PFN_vkCreateFramebuffer>,
    /// The next layer's launch: the hold after DLSS's output kernel is recorded after it.
    cmd_cu_launch_kernel_nvx: Option<vk::PFN_vkCmdCuLaunchKernelNVX>,
}

impl ProbeNext {
    /// # Safety
    /// `get_proc` must be a valid `vkGetDeviceProcAddr` for `device`.
    unsafe fn resolve(get_proc: vk::PFN_vkGetDeviceProcAddr, device: vk::Device) -> Self {
        // SAFETY: each name matches the `PFN_vk*` type requested; forwarded contract.
        unsafe {
            Self {
                create_image_view: resolve(get_proc, device, c"vkCreateImageView"),
                get_image_view_handle_nvx: resolve(get_proc, device, c"vkGetImageViewHandleNVX"),
                get_image_view_address_nvx: resolve(get_proc, device, c"vkGetImageViewAddressNVX"),
                create_cu_module_nvx: resolve(get_proc, device, c"vkCreateCuModuleNVX"),
                create_cu_function_nvx: resolve(get_proc, device, c"vkCreateCuFunctionNVX"),
                create_framebuffer: resolve(get_proc, device, c"vkCreateFramebuffer"),
                cmd_cu_launch_kernel_nvx: resolve(get_proc, device, c"vkCmdCuLaunchKernelNVX"),
            }
        }
    }
}

/// The next layer's surface queries, resolved when the instance was created: the capabilities (which usage a
/// swapchain may get) and the formats (whether its surface offers HDR, `crate::hdr_verdict`).
#[derive(Clone, Copy, Default)]
pub struct SurfaceQueries {
    pub caps: Option<vk::PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>,
    pub formats: Option<vk::PFN_vkGetPhysicalDeviceSurfaceFormatsKHR>,
}

#[derive(Default)]
struct State {
    swapchains: HashMap<vk::SwapchainKHR, SwapchainState>,
    /// A one-frame window's acquire or clear did not finish. Like stranded readbacks, these resources wait for
    /// device teardown's idle/lost result; destroying their window is deferred with them.
    #[cfg(target_arch = "x86_64")]
    gpu2_window_frames: Vec<WindowFrame>,
    /// Swapchains whose first HDR metadata was logged (`set_hdr_metadata_ext`).
    hdr_metadata_seen: HashSet<vk::SwapchainKHR>,
    /// The last HDR verdict logged (`crate::hdr_verdict`): a recreated swapchain with the same one logs nothing.
    hdr_verdict_logged: String,
    /// Per swapchain: when the layer may engage (see `swapchain::Warmup`), and how long the
    /// layer spent in that swapchain's previous present.
    warmup: HashMap<vk::SwapchainKHR, (swapchain::Warmup, std::time::Duration)>,
    /// Per swapchain (or sink's pool) the second GPU's presenter delivers on: whether the game renders steadily, timed
    /// at the game's own presents (`gpu2_present::Shared::game_present`). The presents seen here are the frames the
    /// presenter delivered, and a viewer that pauses makes gaps in those that say nothing of the game.
    game_steady: HashMap<vk::SwapchainKHR, bool>,
    shm: ShmClient,
    /// The Phase 2 non-blocking capture pipeline (`docs/ASYNC_CAPTURE_DESIGN.md`) `capture::run`
    /// uses for its captures.
    capture_pipeline: Option<capture::CapturePipeline>,
    /// The Phase 3 zero-copy capture path (`docs/EXTERNAL_MEMORY_HOST_DESIGN.md`) --
    /// mutually exclusive with `capture_pipeline` above, never both active for the
    /// same device. One per protocol v3 wire slot (`docs/PROTOCOL_V3_DESIGN.md`), each
    /// importing that slot's own disjoint proxy region -- no write-write hazard
    /// between them (unlike two of the same slot, which `DirectCapture`'s own doc
    /// comment still explains). `capture::run` decides `DirectCapture` vs.
    /// `CapturePipeline` once per call, cheaply, from `external_memory_host` below
    /// plus a live alignment query -- so this stays populated (or not) correctly even
    /// if that decision's answer could somehow change mid-process, though in practice
    /// it never does.
    direct_capture: [Option<capture::DirectCapture>; 2],
    /// Whether `NeuralForgeInstanceHooks::create_device` (crate::lib) got
    /// `VK_EXT_external_memory_host` added to this device's own creation -- set once,
    /// at construction, from a side channel only that hook can populate (see its own
    /// doc comment for why `create_info` here would always say "no" regardless of
    /// what was actually enabled). `false` is the common case (no ordinary game
    /// requests this extension on its own); `capture::run` treats it as "keep using
    /// the staging-buffer path", not an error.
    external_memory_host: bool,
    /// Whether the device may create images with `EXTENDED_USAGE` (its effective Vulkan version is 1.1 or later,
    /// `crate::core_1_1`): the capture's sRGB model scratch needs it for the encode (`capture::ScratchSource`).
    extended_usage: bool,
    gpu_compose: Option<crate::composition::gpu::GpuCompose>,
    /// Reused across frames by `capture::run` for its own pre-edit frame snapshot,
    /// instead of a fresh `frame_bytes`-sized heap allocation every single present
    /// call -- see that function's own doc comment on why the snapshot exists at all.
    /// At 4K RGBA8 that's a ~31.6MiB allocation avoided every frame; measured on
    /// the test machine (2026-09-10) at ~78ms per fresh allocation+copy, a real, if not
    /// fully explained (a `perf stat` on the same machine at the same time showed the
    /// process 97% backend-bound with an IPC of 0.1 -- a severe memory-subsystem
    /// stall this allocation likely aggravates without being its root cause), cost.
    original_scratch: Vec<u8>,
    /// The pipelined redesign's own persistent state -- see `capture::run`'s own doc
    /// comment for why a round trip's original frame has to outlive the present call
    /// that sent it, across however many present calls it takes the model server to answer.
    /// One per protocol v3 wire slot: each slot's in-flight request has its own,
    /// completely independent original frame and dims.
    inflight: [capture::Inflight; 2],
    /// A single disabled-state evaluation reserves the model server's images and NGX
    /// feature before the game's working set fills available VRAM (see
    /// `capture::run`'s own doc comment on why) -- one flag for the whole process,
    /// not per-slot: it only ever uses wire slot 0.
    bootstrap_complete: bool,
    /// Reused across frames the same way `original_scratch` is, for the answer bytes
    /// `capture::run` reads back once a round trip resolves.
    answer_scratch: Vec<u8>,
    /// The after-the-upscaler path's `working_scale` proxy bytes -- reused across frames
    /// the same way `original_scratch` is, but at that scale's smaller size rather than
    /// the swapchain's own. Empty and unused at the default `1.0`.
    model_scratch: Vec<u8>,
    /// The original frame paired with whichever wire slot most recently produced the
    /// answer currently held in `last_answer` -- not per-slot, since only one answer
    /// is ever the "currently presented" one at a time (see `capture::Inflight`'s own
    /// doc comment for why this moved out of the per-slot array).
    raw_answer_base: Vec<u8>,
    /// Monotonic identity for `raw_answer_base`/`last_answer` together -- GPU
    /// composition uploads only when this changes.
    raw_answer_generation: u64,
    last_answer: Vec<u8>,
    /// `last_answer`'s own resolution -- see `capture::Inflight::proxy_dims`'s own
    /// doc comment. Meaningless while `last_answer` is empty; always set together
    /// with it otherwise.
    last_answer_dims: (u32, u32),
    /// The proxy `last_answer` answers went through the encode (`capture::run`).
    last_answer_encoded: bool,
    hotkey: crate::hotkey::Poller,
    /// Per-swapchain-image relay semaphores -- see `queue_present_khr`'s own comment on
    /// why the application's present wait semaphores are relayed through the layer's
    /// own queue before any capture/compose work is submitted.
    relay_semaphores: crate::present_sync::PresentSemaphores,
    /// Whether the device has `swapchainMaintenance1` enabled (by the application, or added by
    /// `NeuralForgeInstanceHooks::create_device`): the layer may chain present fences of its own.
    present_fences: bool,
    /// The fences that tell when a present's wait on the layer's present semaphores (`relay_semaphores`,
    /// the composition's) completed: retired ones are freed then (`crate::present_sync`).
    present_tickets: crate::present_sync::Tickets,
    /// Swapchains the layer has submitted capture or compose work for. Only these need
    /// the layer's own in-flight work drained when they are destroyed (see
    /// `destroy_swapchain_khr`); a pass-through or never-engaged swapchain is destroyed
    /// without the layer waiting on anything.
    engaged_swapchains: HashSet<vk::SwapchainKHR>,
    /// A running `capture_request = N` frame series (see `crate::series`).
    series: crate::series::Series,
    /// The sharpening of the finished frame (`crate::sharpen`), made the first time a filter is on.
    sharpen: Option<crate::sharpen::Sharpen>,
}

/// The pre-upscaler path's per-device state, under a lock of its own: the game's submit threads
/// (the split hold in `vkQueueSubmit`) and the hold inside DLSS's buffer (`record_inline_hold`, as the buffer is recorded) take it on
/// every DLSS submit, while the present holds [`State`] through the after-the-upscaler path's
/// synchronous wait for the model's answer (up to `capture::SYNC_BUDGET`). The present takes this
/// lock only briefly (its status, the hand-back, starting the model server), never across a wait
/// of its own, so no submit waits on a present (and no present on a hold: [`try_hold`]). Lock order: `State`, then `HoldState`; a holder of
/// `HoldState` only ever `try_lock`s `State` ([`post_slot_busy`]).
#[derive(Default)]
struct HoldState {
    /// The hold's own client of the channel (the mapping is the process's one, `shm::ShmClient`).
    shm: ShmClient,
    /// The pre-upscaler path's resources and statistics (`crate::preupscale`); empty when off.
    preupscale: crate::preupscale::Session,
    /// As [`State::external_memory_host`].
    external_memory_host: bool,
}

/// Whether the after-the-upscaler path is using wire slot 0 (a request out, or a zero-copy capture
/// still writing its proxy region): the hold's diagnostic modes write that region too. Never waits:
/// a `State` held by the present is a post path at work, so busy.
fn post_slot_busy(state: &Mutex<State>, device: &ash::Device) -> bool {
    let Ok(mut state) = state.try_lock() else { return true };
    let State { shm, direct_capture, .. } = &mut *state;
    (shm.has_pending_request(Slot::Primary) && shm.poll_async_request(Slot::Primary) == Some(false))
        || capture::direct_slot_busy(direct_capture, Slot::Primary, device)
}

impl State {
    /// Whether the layer may work on this present of `sc`: the game renders steadily. The presenter of the second GPU
    /// knows it from the game's own presents (`game_steady`); elsewhere the presents of `sc` are the game's.
    fn renders_steadily(&mut self, sc: vk::SwapchainKHR, now: std::time::Instant) -> bool {
        if let Some(&steady) = self.game_steady.get(&sc) {
            return steady;
        }
        let (warmup, last) = self.warmup.entry(sc).or_default();
        let ok = warmup.on_present(now, *last);
        *last = std::time::Duration::ZERO;
        ok
    }

    /// Whether destroying `swapchain` must first drain the layer's own GPU work, and
    /// forgets it either way.
    fn take_drain_needed(&mut self, swapchain: vk::SwapchainKHR) -> bool {
        self.engaged_swapchains.remove(&swapchain)
    }

    /// Waits for the layer's own in-flight captures and composes, by their fences only.
    /// Never `vkDeviceWaitIdle`: that needs every queue of the device externally
    /// synchronized, which a swapchain hook cannot guarantee (a vkd3d-proton title may be
    /// submitting on another queue from a worker thread while it recreates the
    /// swapchain), and it stalls the whole GPU on every recreate.
    fn drain_layer_work(&mut self, device: &ash::Device) -> bool {
        let captures = capture::wait_in_flight(self.capture_pipeline.as_ref(), &self.direct_capture, device);
        let composes = self.gpu_compose.as_ref().is_none_or(|gpu| gpu.wait_in_flight(device));
        let sharpened = self.sharpen.as_mut().is_none_or(|s| s.wait_idle(device));
        // A series readback that stalled may still be reading a swapchain image.
        let series = self.series.wait_stranded(device);
        captures && composes && sharpened && series
    }

    /// Frees the retired present semaphores (the relay's and the composition's) whose last wait is
    /// known complete, after looking at every pending present fence once (no wait). Returns how many
    /// were freed, and how many retired ones are left.
    fn reclaim_present_semaphores(&mut self, device: &ash::Device) -> (usize, usize) {
        let retired = self.relay_semaphores.retired()
            + self.gpu_compose.as_mut().map_or(0, |g| g.present_semaphores_mut().retired())
            + self.sharpen.as_ref().map_or(0, |s| s.semaphores.retired());
        if retired == 0 {
            // Nothing to free: the fences are looked at when there is.
            return (0, 0);
        }
        // SAFETY: the tickets' fences and the semaphores are this device's; every wait on a present
        // semaphore is noted by the present that made it (`queue_present_khr`).
        unsafe {
            self.present_tickets.poll(device);
            let mut freed = self.relay_semaphores.reclaim(device, &self.present_tickets);
            if let Some(gpu) = &mut self.gpu_compose {
                freed += gpu.present_semaphores_mut().reclaim(device, &self.present_tickets);
            }
            if let Some(sharpen) = &mut self.sharpen {
                freed += sharpen.semaphores.reclaim(device, &self.present_tickets);
            }
            (freed, retired - freed)
        }
    }

    /// Of the retired present semaphores, those kept until device teardown (waited on by a present the
    /// layer could not fence).
    fn present_semaphores_kept_until_teardown(&mut self) -> usize {
        self.relay_semaphores.kept_until_teardown()
            + self.gpu_compose.as_mut().map_or(0, |g| g.present_semaphores_mut().kept_until_teardown())
            + self.sharpen.as_ref().map_or(0, |s| s.semaphores.kept_until_teardown())
    }
}

/// Render-tap bookkeeping, deliberately kept out of the per-device `Mutex<State>`.
///
/// The command-recording hooks (`vkCmdPipelineBarrier*`, `vkCmdCopyImage`,
/// `vkCmdBlitImage`) fire from whichever thread the game records on, while the present
/// hook holds `State` across GPU fence waits; sharing one lock serialized the game's
/// recording against present. This has its own short-lived lock instead, and no hook
/// ever holds it across anything but map operations. Lock order, where both are taken:
/// `State` first, then this.
///
/// Layouts follow *submission* order, not recording order. A layout observed while a
/// command buffer is being recorded says nothing about the state of the image when
/// that buffer executes (buffers can be recorded on several threads, in any order, and
/// some are never submitted), so recorded transitions are parked per command buffer in
/// `pending` and only applied to `tapped_source_layouts` when `vkQueueSubmit*` actually
/// submits that buffer. Not tracked, as before: layout changes made implicitly by a
/// render pass's attachment descriptions.
#[derive(Default)]
struct TapTracker {
    /// Every image of every live swapchain, so a copy/blit destination can be
    /// recognised without touching `State`.
    swapchain_images: HashSet<vk::Image>,
    /// Passive transfer observations for swapchains which could not be admitted at
    /// creation.  This is diagnostic-only: it never changes a game command buffer.
    observed_swapchain_writes: HashSet<vk::Image>,
    /// Keyed by the *source* image (the game's own internal render target the render
    /// tap reads from), never by a swapchain image -- see `prune_orphaned_tap_source`'s
    /// doc comment for why every insertion here has to be paired with eventual removal,
    /// not left to grow for the process's whole lifetime. Holds only layouts already
    /// committed by a queue submission.
    tapped_source_layouts: HashMap<vk::Image, vk::ImageLayout>,
    tap_sources_by_destination: HashMap<vk::Image, vk::Image>,
    /// Layouts recorded into each command buffer for tap sources, in recording order,
    /// awaiting submission.
    pending: HashMap<vk::CommandBuffer, Vec<(vk::Image, vk::ImageLayout)>>,
    /// Extent and format of every image the game created that could be a tap source (2D,
    /// single-sample, `TRANSFER_SRC` usage), from `vkCreateImage`; dropped on `vkDestroyImage`.
    /// A copy or blit command says nothing about its source's own size or format, and the
    /// capture needs both to be the swapchain's.
    image_info: HashMap<vk::Image, ImageInfo>,
    /// The shape of the most recent write into each swapchain image with a tap source.
    tap_writes: HashMap<vk::Image, TapWrite>,
    /// The command buffers allocated from each pool: a pool reset or destroyed resets or frees
    /// them all without naming them, and their `pending` layouts go with them.
    pools: HashMap<vk::CommandPool, HashSet<vk::CommandBuffer>>,
}

/// What `vkCreateImage` said about a possible tap source.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ImageInfo {
    width: u32,
    height: u32,
    format: vk::Format,
}

/// The shape of a game's copy or blit into a swapchain image.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct TapWrite {
    /// `Some((w, h))` when it was one region copying the source's top-left `w` x `h` block
    /// 1:1 (no scaling, no flip, mip 0, layer 0) onto the destination's top-left; `None`
    /// for anything else (a scaled blit, an offset, several regions).
    unscaled_extent: Option<(u32, u32)>,
    /// `vkCmdCopyImage` (raw bytes) rather than `vkCmdBlitImage` (format conversion).
    copy: bool,
}

impl TapWrite {
    fn from_copy(regions: &[vk::ImageCopy]) -> Self {
        let unscaled_extent = match regions {
            [r] if first_level_and_layer(r.src_subresource)
                && first_level_and_layer(r.dst_subresource)
                && r.src_offset == vk::Offset3D::default()
                && r.dst_offset == vk::Offset3D::default()
                && r.extent.depth == 1 =>
            {
                Some((r.extent.width, r.extent.height))
            }
            _ => None,
        };
        Self { unscaled_extent, copy: true }
    }

    fn from_blit(regions: &[vk::ImageBlit]) -> Self {
        let unscaled_extent = match regions {
            [r] if first_level_and_layer(r.src_subresource)
                && first_level_and_layer(r.dst_subresource)
                && r.src_offsets[0] == vk::Offset3D::default()
                && r.dst_offsets[0] == vk::Offset3D::default()
                && r.src_offsets[1] == r.dst_offsets[1]
                && r.src_offsets[1].z == 1
                && r.src_offsets[1].x > 0
                && r.src_offsets[1].y > 0 =>
            {
                Some((r.src_offsets[1].x as u32, r.src_offsets[1].y as u32))
            }
            _ => None,
        };
        Self { unscaled_extent, copy: false }
    }
}

fn first_level_and_layer(layers: vk::ImageSubresourceLayers) -> bool {
    layers.aspect_mask == vk::ImageAspectFlags::COLOR && layers.mip_level == 0 && layers.base_array_layer == 0 && layers.layer_count == 1
}

/// Whether a source of `source` format, written into the swapchain the way `copy` says,
/// leaves the source's own bytes meaning what the swapchain's `swapchain` format says they
/// mean. The capture reads the source's raw bytes and labels them with the swapchain's
/// format. A copy moves raw bytes, so an sRGB/UNORM twin of the same channel order is the
/// same data; a blit converts, so only the identical format is.
fn tap_format_matches(source: vk::Format, swapchain: vk::Format, copy: bool) -> bool {
    use vk::Format as F;
    let family = |f: vk::Format| match f {
        F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => Some(0),
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB => Some(1),
        _ => None,
    };
    source == swapchain || (copy && family(source).is_some() && family(source) == family(swapchain))
}

impl TapTracker {
    /// Whether the render tap knows any source image (what the barrier hooks' fast path reads).
    fn has_sources(&self) -> bool {
        !self.tap_sources_by_destination.is_empty()
    }

    fn is_source(&self, image: vk::Image) -> bool {
        self.tap_sources_by_destination.values().any(|&src| src == image)
    }

    /// The tap source and its last *submitted* layout for a swapchain image, if any.
    fn tap_for(&self, destination: vk::Image) -> Option<(vk::Image, vk::ImageLayout)> {
        let source = *self.tap_sources_by_destination.get(&destination)?;
        self.tapped_source_layouts.get(&source).map(|layout| (source, *layout))
    }

    /// Whether `destination`'s tap source can stand in for a `width` x `height` swapchain of
    /// `format`: its size and format are known and match, and the game wrote it into the
    /// swapchain unscaled from the origin. The capture copies exactly the swapchain's extent
    /// out of the source and reads the bytes as the swapchain's format, so anything else is
    /// either an out-of-bounds copy (a smaller render target blitted up) or misread pixels.
    fn tap_matches(&self, destination: vk::Image, width: u32, height: u32, format: vk::Format) -> Result<(), &'static str> {
        let source = *self.tap_sources_by_destination.get(&destination).ok_or("no render source")?;
        let info = self.image_info.get(&source).ok_or("the render source's size and format are unknown")?;
        let write = self.tap_writes.get(&destination).ok_or("the write into the swapchain was not recorded")?;
        if write.unscaled_extent != Some((width, height)) {
            return Err("the game scales or offsets its render source into the swapchain");
        }
        if info.width < width || info.height < height {
            return Err("the render source is smaller than the swapchain");
        }
        if !tap_format_matches(info.format, format, write.copy) {
            return Err("the render source's format differs from the swapchain's");
        }
        Ok(())
    }

    fn record_image(&mut self, image: vk::Image, info: &vk::ImageCreateInfo) {
        if info.image_type == vk::ImageType::TYPE_2D && info.samples == vk::SampleCountFlags::TYPE_1 && info.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) {
            self.image_info.insert(image, ImageInfo { width: info.extent.width, height: info.extent.height, format: info.format });
        }
    }

    fn note_write_shape(&mut self, dst: vk::Image, write: TapWrite) {
        if self.swapchain_images.contains(&dst) {
            self.tap_writes.insert(dst, write);
        }
    }

    /// Returns `true` the first time a given swapchain image is seen as a destination.
    fn observe_write(&mut self, command_buffer: vk::CommandBuffer, src: vk::Image, src_layout: vk::ImageLayout, dst: vk::Image) -> Option<bool> {
        if !self.swapchain_images.contains(&dst) {
            return None;
        }
        let first = self.observed_swapchain_writes.insert(dst);
        // A destination normally keeps the same source for its whole life (the
        // game doesn't usually re-target its own blit/copy calls frame to frame),
        // but if it ever does, the old source needs the same orphan check
        // `destroy_swapchain_khr` already does -- otherwise a source that's no
        // longer referenced by anything would sit in `tapped_source_layouts`
        // forever, the same unbounded-growth/stale-handle hazard
        // `prune_orphaned_tap_source`'s own doc comment explains.
        if let Some(previous_source) = self.tap_sources_by_destination.insert(dst, src) {
            if previous_source != src {
                prune_orphaned_tap_source(self, previous_source);
            }
        }
        // The copy/blit itself states the source's layout at this point in the buffer.
        self.pending.entry(command_buffer).or_default().push((src, src_layout));
        Some(first)
    }

    fn record_barrier(&mut self, command_buffer: vk::CommandBuffer, image: vk::Image, new_layout: vk::ImageLayout) {
        if self.is_source(image) {
            self.pending.entry(command_buffer).or_default().push((image, new_layout));
        }
    }

    fn begin_recording(&mut self, command_buffer: vk::CommandBuffer) {
        self.pending.remove(&command_buffer);
    }

    fn free(&mut self, pool: vk::CommandPool, command_buffers: &[vk::CommandBuffer]) {
        let members = self.pools.get_mut(&pool);
        for cb in command_buffers {
            self.pending.remove(cb);
        }
        if let Some(members) = members {
            for cb in command_buffers {
                members.remove(cb);
            }
        }
    }

    fn allocated(&mut self, pool: vk::CommandPool, command_buffers: &[vk::CommandBuffer]) {
        self.pools.entry(pool).or_default().extend(command_buffers.iter().copied());
    }

    /// `vkResetCommandPool` (`destroyed`: `vkDestroyCommandPool`): every buffer of the pool is reset
    /// (or freed), so what was recorded into it is gone.
    fn reset_pool(&mut self, pool: vk::CommandPool, destroyed: bool) {
        let members = if destroyed { self.pools.remove(&pool) } else { self.pools.get(&pool).cloned() };
        for cb in members.into_iter().flatten() {
            self.pending.remove(&cb);
        }
    }

    fn execute_secondary(&mut self, primary: vk::CommandBuffer, secondaries: &[vk::CommandBuffer]) {
        if self.pending.is_empty() {
            return;
        }
        let inherited: Vec<_> = secondaries.iter().filter_map(|cb| self.pending.get(cb)).flatten().copied().collect();
        if !inherited.is_empty() {
            self.pending.entry(primary).or_default().extend(inherited);
        }
    }

    /// Applies each submitted command buffer's recorded layouts, in submission order.
    /// The recorded list is kept: a buffer can legally be submitted again unchanged.
    fn commit_submit(&mut self, command_buffers: impl Iterator<Item = vk::CommandBuffer>) {
        if self.pending.is_empty() {
            return;
        }
        for cb in command_buffers {
            let Some(recorded) = self.pending.get(&cb) else { continue };
            for &(image, layout) in recorded {
                if self.tap_sources_by_destination.values().any(|&src| src == image) {
                    self.tapped_source_layouts.insert(image, layout);
                }
            }
        }
    }
}

/// Removes `source`'s `tapped_source_layouts` entry once nothing in
/// `tap_sources_by_destination` still points at it.
///
/// Real bug, found 2026-09-16 after a live GTA session ran into a GPU-level hang
/// (`Xid 109 CTX_SWITCH_TIMEOUT`) during genuinely long real play, never reproduced by
/// any short test: `tapped_source_layouts` was insert-only -- `observe_swapchain_write`
/// added an entry for every distinct source image the render tap ever observed, for
/// the whole life of the process, and nothing ever removed one. `destroy_swapchain_khr`
/// already cleaned up `tap_sources_by_destination` (keyed by the *destination*
/// swapchain image, which really is bounded by swapchain lifetime), but never touched
/// `tapped_source_layouts` at all.
///
/// The real danger isn't just unbounded growth: Vulkan explicitly allows a destroyed
/// image's handle value to be reused for a later, completely unrelated image. Once the
/// game frees one of its own internal render targets and a new allocation happens to
/// reuse that same handle, `cmd_pipeline_barrier`/`cmd_pipeline_barrier2` (which check
/// every barrier's image against this map, for every image in the whole process, not
/// just ones this layer cares about) would silently start updating *our* stale entry
/// to track the new, unrelated resource's layout -- and if `tap_sources_by_destination`
/// still pointed some live swapchain's destination at that same stale handle, the
/// present hook could then issue capture/composition GPU commands against an image the
/// game is concurrently using for something else entirely, under completely wrong
/// layout assumptions. That kind of concurrent, layout-incoherent access is exactly the
/// class of thing that can wedge a GPU's scheduler -- a plausible, concrete mechanism
/// for a real hang, not merely a memory leak, and one that only needed enough real
/// playtime for a handle to actually get reused, which is why it never showed up in
/// `vkcube` or any short synthetic test.
fn prune_orphaned_tap_source(state: &mut TapTracker, source: vk::Image) {
    if !state.tap_sources_by_destination.values().any(|&src| src == source) {
        state.tapped_source_layouts.remove(&source);
    }
}

fn cb_of(info: &vk::CommandBufferSubmitInfo) -> vk::CommandBuffer {
    info.command_buffer
}

/// The image barriers of a `vkCmdPipelineBarrier2` call, or `None` when it has none
/// (a zero count, or a null pointer, which is how buffer- and memory-only barriers
/// arrive).
/// [`crate::preupscale::Hazard::MemoryBarrier`] when a `VkDependencyInfo` has a global memory
/// barrier with a write in its source access.
fn dependency_global(info: &vk::DependencyInfo) -> Option<crate::preupscale::Hazard> {
    if info.memory_barrier_count == 0 || info.p_memory_barriers.is_null() {
        return None;
    }
    // SAFETY: a non-null `pMemoryBarriers` holds `memoryBarrierCount` valid structures for the
    // duration of the application's call.
    let memory = unsafe { std::slice::from_raw_parts(info.p_memory_barriers, info.memory_barrier_count as usize) };
    memory.iter().any(|m| crate::probe_seq::is_write(m.src_access_mask.as_raw())).then_some(crate::preupscale::Hazard::MemoryBarrier)
}

fn barrier2_images<'a>(info: &'a vk::DependencyInfo<'_>) -> Option<&'a [vk::ImageMemoryBarrier2<'a>]> {
    if info.image_memory_barrier_count == 0 || info.p_image_memory_barriers.is_null() {
        return None;
    }
    // SAFETY: a non-null `pImageMemoryBarriers` is an array of `imageMemoryBarrierCount`
    // valid structures for the duration of the application's call.
    Some(unsafe { std::slice::from_raw_parts(info.p_image_memory_barriers, info.image_memory_barrier_count as usize) })
}

/// The views of an imageless framebuffer's render pass instance
/// (`VkRenderPassAttachmentBeginInfo` in `begin`'s pNext chain), if there is one.
///
/// # Safety
/// `begin`'s pNext chain must be valid, as it is for the application's own call.
unsafe fn imageless_attachments(begin: &vk::RenderPassBeginInfo) -> Option<Vec<vk::ImageView>> {
    let mut next = begin.p_next.cast::<vk::BaseInStructure>();
    while let Some(s) = unsafe { next.as_ref() } {
        if s.s_type == vk::StructureType::RENDER_PASS_ATTACHMENT_BEGIN_INFO {
            let info = unsafe { &*next.cast::<vk::RenderPassAttachmentBeginInfo>() };
            if info.attachment_count == 0 || info.p_attachments.is_null() {
                return Some(Vec::new());
            }
            return Some(unsafe { std::slice::from_raw_parts(info.p_attachments, info.attachment_count as usize) }.to_vec());
        }
        next = s.p_next;
    }
    None
}

/// The hold's state if no hold has it now (a poisoned lock is taken as it is).
fn try_hold(hold: &Mutex<HoldState>) -> Option<std::sync::MutexGuard<'_, HoldState>> {
    match hold.try_lock() {
        Ok(guard) => Some(guard),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

type CleanupState = (Arc<ash::Device>, Arc<Mutex<State>>, Arc<Mutex<HoldState>>);
static CLEANUP: std::sync::LazyLock<Mutex<HashMap<vk::Device, CleanupState>>> = std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

/// Called only from vkDestroyDevice, before downstream device destruction.
/// Vulkan requires the caller to externally synchronize this device AND all its
/// queues here. That host-side contract makes a teardown-only device wait valid;
/// this is deliberately not done in a swapchain resize or per-frame hook.
/// # Safety
/// The caller must meet vkDestroyDevice's external synchronization requirements.
pub(crate) unsafe fn destroy_private_resources(handle: vk::Device) {
    crate::gpu2_copy::forget(handle);
    // The second GPU's record and presenter, where it showed this device's frames: stopped and torn down first, its
    // device given back for the teardown below.
    // SAFETY: forwarded; inside vkDestroyDevice nothing of the game's presents any more.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        gpu2_release_host(handle)
    };
    let owned = CLEANUP.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&handle);
    // The order: first every thread that submits (the network's own: the after-the-upscaler model
    // server and the loader; then the hold inside DLSS's buffer's worker), joined, because
    // `vkDeviceWaitIdle` needs every queue of the device externally synchronized; then the device
    // waited idle; only then is the network closed (its buffers may be used by work still on the
    // game's queues until then) and the rest freed.
    if let Some((_, _, hold)) = &owned {
        hold.lock().unwrap_or_else(|e| e.into_inner()).preupscale.stop_native();
    }
    // The device made for the model on another GPU, its server joined just above: destroyed here, inside vkDestroyDevice,
    // where the loader's lock is held (its device callbacks need it).
    // SAFETY: forwarded; the server's worker was joined.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        // The before-DLSS offload's workers first: each frees the other device's side and gives the device back.
        crate::preupscale::offload_pre::stop_for(handle);
        crate::preupscale::offload_pre::note_import(handle, false);
        crate::composition::pace::note_semaphore_fd(handle, false);
        crate::preupscale::offload::destroy_for(handle)
    };
    // Then the hold inside DLSS's buffer: its slots and staging images (once the device is idle), and the
    // wrapping of the binding commands its tracking notes.
    // SAFETY: forwarded.
    unsafe {
        crate::preupscale::restore::unregister(handle);
        crate::preupscale::inline::destroy(handle);
    }
    if let Some((device, state, hold)) = owned {
        let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
        let mut hold = hold.lock().unwrap_or_else(|e| e.into_inner());
        let mut idle = true;
        if state.capture_pipeline.is_some()
            || state.direct_capture.iter().any(Option::is_some)
            || state.gpu_compose.is_some()
            || state.sharpen.is_some()
            || !state.relay_semaphores.is_empty()
            || !state.present_tickets.is_empty()
            || state.series.has_stranded()
            || {
                #[cfg(target_arch = "x86_64")]
                {
                    !state.gpu2_window_frames.is_empty()
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    false
                }
            }
            || hold.preupscale.has_res()
            || hold.preupscale.native.is_some()
        {
            match unsafe { device.device_wait_idle() } {
                Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST) => {
                    // Idle: nothing uses the network any more.
                    #[cfg(target_arch = "x86_64")]
                    for frame in state.gpu2_window_frames.drain(..) {
                        // SAFETY: the device is idle or lost, including the acquire/clear that timed out.
                        unsafe { frame.destroy(&device) };
                    }
                    hold.preupscale.close_native();
                    unsafe {
                        capture::destroy_pipeline(state.capture_pipeline.take(), &device);
                    }
                    for slot in &mut state.direct_capture {
                        unsafe {
                            capture::destroy_direct_capture(slot.take(), &device);
                        }
                    }
                    if let Some(compose) = state.gpu_compose.take() {
                        unsafe {
                            compose.destroy(&device);
                        }
                    }
                    // SAFETY: the device is idle (or lost) and the application's swapchains are gone, so no
                    // present still waits on its semaphores.
                    if let Some(sharpen) = state.sharpen.take() {
                        unsafe {
                            sharpen.destroy(&device);
                        }
                    }
                    // SAFETY: device is idle (or lost) and the application's swapchains are
                    // gone, so no present still waits on a relay semaphore.
                    unsafe {
                        state.relay_semaphores.destroy(&device);
                    }
                    // SAFETY: as above: no present or batch still uses a fence.
                    unsafe {
                        state.present_tickets.destroy(&device);
                    }
                    // SAFETY: the device is idle (or lost): no hold's submission is pending.
                    unsafe {
                        hold.preupscale.destroy(&device);
                    }
                }
                Err(error) => {
                    idle = false;
                    crate::resident_frame::retain_stalled(handle);
                    crate::log!("[layer] teardown wait failed: {:?}; cannot safely free pending resources (the network is left open)", error);
                    // Its buffers may still be in use: leaked rather than closed.
                    if let Some(loader) = hold.preupscale.native.take() {
                        std::mem::forget(loader);
                    }
                }
            }
        }
        // SAFETY: a series leaves no GPU work pending once a present returns (it waits on its own
        // fences) except a stalled readback's, which the idle wait above covered when `idle`; this
        // also finishes writing its files.
        unsafe {
            state.series.destroy(&device, idle);
        }
        state.swapchains.clear();
        let mut primary = PRIMARY.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if primary.as_ref().is_some_and(|p| p.device == handle) {
            *primary = None;
        }
        crate::log!("[layer] private device teardown complete {:?}", handle);
        crate::logging::flush();
    }
    crate::resident_frame::forget(handle);
}

/// `NEURAL_FORGE_LOG_LAUNCH_QUEUES=1`: every 5 s, how many submitted command buffers carried CUDA launches,
/// by device and queue family (which queues DLSS's and Frame Generation's work runs on). Diagnostic only.
fn launch_queues_logged() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| neural_forge_protocol::env::var("NEURAL_FORGE_LOG_LAUNCH_QUEUES").as_deref() == Some("1"));
    *ON
}

fn launch_queue_tally(device: u64, family: Option<u32>, n: u32) {
    type Tally = Option<(std::time::Instant, Vec<((u64, Option<u32>), u32)>)>;
    static TALLY: Mutex<Tally> = Mutex::new(None);
    let mut t = TALLY.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (since, counts) = t.get_or_insert_with(|| (std::time::Instant::now(), Vec::new()));
    match counts.iter_mut().find(|(k, _)| *k == (device, family)) {
        Some((_, c)) => *c += n,
        None => counts.push(((device, family), n)),
    }
    if since.elapsed() >= std::time::Duration::from_secs(5) {
        let line: Vec<String> = counts.iter().map(|((d, f), c)| format!("device {d:#x} family {f:?}: {c}")).collect();
        crate::log!("[queues] buffers with CUDA launches, last {:.1} s: {}", since.elapsed().as_secs_f32(), line.join(", "));
        *t = None;
    }
}

/// Counts what the hold inside DLSS's buffer did at each hold point and logs the counts every 5 s: a hold
/// that stops being recorded there otherwise says nothing.
pub(crate) fn inline_tally(what: &'static str) {
    inline_tally_n(what, 1);
}

/// [`inline_tally`] for `n` at once (the holds' buffers that ran, read back at their release).
fn inline_tally_n(what: &'static str, n: u32) {
    type Tally = Option<(std::time::Instant, Vec<(&'static str, u32)>)>;
    static TALLY: Mutex<Tally> = Mutex::new(None);
    let mut t = TALLY.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (since, counts) = t.get_or_insert_with(|| (std::time::Instant::now(), Vec::new()));
    match counts.iter_mut().find(|(w, _)| *w == what) {
        Some((_, c)) => *c += n,
        None => counts.push((what, n)),
    }
    if since.elapsed() >= std::time::Duration::from_secs(5) {
        let line: Vec<String> = counts.iter().map(|(w, n)| format!("{w} {n}")).collect();
        crate::log!("[preupscale] inside DLSS's buffer, last {:.1} s: {}", since.elapsed().as_secs_f32(), line.join(", "));
        *t = None;
    }
}

/// `NEURAL_FORGE_NATIVE_INLINE_CHAIN=1`: the hold inside DLSS's buffer keeps the network's counter
/// chaining instead of rebuilding it with barriers. Diagnostic only (it faulted the GPU in Black Myth: Wukong).
fn inline_chain_kept() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| neural_forge_protocol::env::var("NEURAL_FORGE_NATIVE_INLINE_CHAIN").as_deref() == Some("1"));
    *ON
}

/// Records the hold into DLSS's command buffer `ctx.cb` at its hold point (`crate::preupscale::inline`):
/// the same gates as the split hold, then the native hold recorded into the buffer
/// (`preupscale::run_native` with [`crate::preupscale::Sink::Buffer`]). Runs on the application's
/// recording thread, inside its `vkCmdCuLaunchKernelNVX`; nothing waits for the GPU. The device's hold
/// state is only try-locked, for at most `INLINE_LOCK_WAIT` (a present holds it briefly). What the holds
/// whose buffers ran left is applied first (`Session::harvest`).
#[allow(clippy::too_many_arguments)]
fn record_inline_hold(
    device: &Arc<ash::Device>,
    instance: &Arc<ash::Instance>,
    physical_device: vk::PhysicalDevice,
    hold_state: &Arc<Mutex<HoldState>>,
    inline: &crate::preupscale::inline::Inline,
    dlss: crate::preupscale::DlssFrame,
    ctx: &mut crate::preupscale::inline::Ctx,
) -> Result<crate::preupscale::inline::Meta, crate::preupscale::inline::Recorded> {
    use crate::preupscale::inline::Recorded;
    use crate::preupscale::Mode;
    const INLINE_LOCK_WAIT: std::time::Duration = std::time::Duration::from_millis(20);
    let mode = crate::preupscale::mode();
    if !crate::layer_enabled() || crate::device_lost(device.handle()) || !presenting_steadily() {
        inline_tally("skipped (off, device lost or not presenting steadily)");
        return Err(Recorded::Skipped);
    }
    // Model mode runs on the native backend; the diagnostic modes do not hold inside DLSS's buffer.
    if mode != Mode::Model {
        inline_tally("skipped (only model mode holds inside DLSS's buffer)");
        return Err(Recorded::Refused);
    }
    let started = std::time::Instant::now();
    let mut hold_guard = loop {
        match hold_state.try_lock() {
            Ok(guard) => break guard,
            Err(std::sync::TryLockError::Poisoned(e)) => break e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) if started.elapsed() < INLINE_LOCK_WAIT => std::thread::sleep(std::time::Duration::from_micros(100)),
            Err(std::sync::TryLockError::WouldBlock) => {
                inline_tally("skipped (the device's state stayed locked)");
                return Err(Recorded::Skipped);
            }
        }
    };
    let HoldState { shm, preupscale: session, .. } = &mut *hold_guard;
    #[cfg(target_arch = "x86_64")]
    for h in inline.take_harvest() {
        inline_tally_n("ran", h.runs);
        crate::preupscale::note_held_inside(h.runs);
        session.harvest(h);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = inline;
    session.saw_dlss_inline(inline, ctx.cb);
    if !shm.open() {
        inline_tally("skipped (no shared memory)");
        return Err(Recorded::Skipped);
    }
    // The model's switch for the recording side: nothing is recorded into DLSS's buffers while it is off.
    #[cfg(target_arch = "x86_64")]
    if let Some(view) = shm.view() {
        crate::preupscale::inline::watch_switch(device.handle(), view.header());
    }
    if !crate::preupscale::native_on(session.native.as_ref()) {
        inline_tally("skipped (the native backend is not available on this device)");
        crate::preupscale::note_not_held(crate::preupscale::NATIVE_UNAVAILABLE);
        return Err(Recorded::Refused);
    }
    if !shm.model_enabled() {
        inline_tally("skipped (the model is switched off)");
        crate::preupscale::note_not_held(crate::preupscale::MODEL_OFF);
        return Err(Recorded::Skipped);
    }
    if crate::preupscale::test_holds_off() {
        inline_tally("skipped (NEURAL_FORGE_TEST_REBUILD_AT keeps the holds off)");
        return Err(Recorded::Skipped);
    }
    // The after-the-upscaler path stays off the network while the holds run before the upscaler.
    crate::preupscale::keep_post_off();
    let Some(loader) = session.native.clone() else { return Err(Recorded::Refused) };
    let point = ctx.point;
    let stage = point.hold.stage;
    let extent = (point.desc.width, point.desc.height);
    // SAFETY: the device is live.
    if let Err(why) = unsafe { session.ensure_inline(device, instance, physical_device, inline.app_family(), extent.0, extent.1, stage, ctx.outstanding) } {
        inline_tally(why);
        return Err(Recorded::Skipped);
    }
    // The hold after DLSS's output is there and asks for the network: the post path keeps off its frames even when
    // this one misses (`preupscale::post_serves`).
    if stage == crate::preupscale::placement::Stage::Upscaled {
        crate::preupscale::note_after_dlss_tried();
    }
    // A cache dump: armed holds read the colour input as it is (the staging image can always be copied from).
    let arm = session.cache_dump_arm(shm, true, true);
    let seen = session.seen();
    let (brightness, measure) = session.view(shm);
    let target = crate::preupscale::Target {
        colour: point.colour,
        width: extent.0,
        height: extent.1,
        depth: None,
        // The depth the hold copies beside the colour input (the native backend's depth copy).
        depth_buffer: ctx.depth.map(|f| (ctx.staging.depth, f)),
        // The rectangle DLSS reads, at the staging images' corner: its size resets the history when it changes.
        region: Some((ctx.source.desc.width, ctx.source.desc.height)),
        // The copy beside the colour input (the native backend's history).
        mvec: point.mvec_input,
        mvec_scale: point.mvec_scale(),
        exposure: [None; crate::preupscale::MAX_EXPOSURE],
        exposure_input: point.exposure_input.filter(|_| session.game_exposure_trusted(point.identification)),
        paper_white: crate::preupscale::hdr::paper_white() / brightness,
        lift_exposure: measure,
        pre_rr: point.pre_rr,
        pre_exposed: session.pre_exposed_measured(point.identification),
        identification: point.identification,
    };
    let target = target.with_ngx_exposure();
    let res = session.res_inline(stage).as_mut().expect("ensured above");
    // SAFETY: `res` was built on this device for this extent and the graphics family DLSS's buffer runs on;
    // the buffer is being recorded on this thread.
    let mut hold = unsafe {
        crate::preupscale::run_native(
            device,
            instance,
            physical_device,
            res,
            &target,
            &loader,
            dlss,
            inline_chain_kept(),
            shm,
            arm,
            seen,
            point.hold,
            crate::preupscale::Sink::Buffer(ctx),
        )
    };
    session.note_native(shm, &hold);
    session.cache_dump_after(arm, &mut hold);
    inline_tally(match (hold.wrote_back, dlss.jitter.is_some()) {
        (true, true) => "held",
        (true, false) => "held without the jitter",
        (false, _) => hold.miss.unwrap_or("not held"),
    });
    session.check_exposure(point.identification, &hold);
    session.note(shm, &hold, started.elapsed(), extent);
    match hold.meta.take() {
        Some(meta) => Ok(meta),
        None => Err(Recorded::Skipped),
    }
}

/// Submits a wait-only batch on `queue` that waits on the application's present wait
/// semaphores (at `ALL_COMMANDS`, so every later submission on the queue is ordered
/// after them) and signals a layer-owned semaphore for the real present to wait on
/// instead. One relay semaphore per swapchain image, like the layer's own present
/// semaphores: the image cannot be presented again before it has been re-acquired,
/// which is after the previous present's wait on the relay has been satisfied.
///
/// # Safety
/// `queue` must be the queue the present was requested on, externally synchronized for
/// the duration of the call, and `app_waits` the present's own wait semaphores.
/// Starts the capture the channel asks for, if this present serves it: refused (and said) when the
/// swapchain cannot be read back. `held`: frames are held before the upscaler.
fn take_capture(shm: &ShmClient, series: &mut crate::series::Series, readable: bool, held: bool) {
    let Some(request) = crate::series::take_request(shm, dump_owns_one_shot()) else { return };
    if readable {
        series.start(request, &crate::dump::captures_dir(), shm.channel(), held);
    } else {
        crate::series::refuse(shm, request, neural_forge_protocol::capture::reason::UNREADABLE);
    }
}

/// On a present nothing of the layer's composes (`why`, for the outcome), reads the presented frame
/// back as both halves of the running capture's pair, after relaying the application's present waits
/// (`relay_semaphore` takes the relay's semaphore for the real present). A relay that cannot be made
/// ends the capture: its frames cannot be read in order.
///
/// # Safety
/// `queue` is the present's queue, externally synchronized for the call, of `queue_family`; `image` is
/// the presented swapchain image, `PRESENT_SRC_KHR`, with nothing of the layer's submitted for it yet.
#[allow(clippy::too_many_arguments)]
unsafe fn capture_untouched(
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue: vk::Queue,
    queue_family: u32,
    image: vk::Image,
    (width, height, bgr_order): (u32, u32, bool),
    readable: bool,
    series: &mut crate::series::Series,
    relay_semaphores: &mut crate::present_sync::PresentSemaphores,
    present_info: &vk::PresentInfoKHR,
    relay_semaphore: &mut Option<vk::Semaphore>,
    series_wait: &mut Option<vk::Semaphore>,
    why: u32,
    (swapchain, engaged_swapchains): (vk::SwapchainKHR, &mut HashSet<vk::SwapchainKHR>),
) {
    if !readable || !series.running() {
        return;
    }
    // SAFETY: `p_wait_semaphores` is valid for `wait_semaphore_count`.
    let app_waits: &[vk::Semaphore] = unsafe { preupscale_slice(present_info.p_wait_semaphores, present_info.wait_semaphore_count) };
    // Relayed already when the frame was sharpened (`sharpen_frame`).
    if !app_waits.is_empty() && relay_semaphore.is_none() {
        // SAFETY: per this function's contract.
        match unsafe { relay_app_waits(device, queue, relay_semaphores, image, app_waits) } {
            Some(relay) => *relay_semaphore = Some(relay),
            None => {
                series.abandon(neural_forge_protocol::capture::reason::READBACK_FAILED);
                return;
            }
        }
    }
    // Its readbacks read the swapchain's image: destroying the swapchain drains them (`State::drain_layer_work`).
    engaged_swapchains.insert(swapchain);
    // SAFETY: per this function's contract; the relay (if any) is the only submission so far.
    unsafe {
        series.before(device, instance, physical_device, queue, queue_family, image, width, height);
        if let crate::series::PresentWait::Instead(semaphore) | crate::series::PresentWait::Alongside(semaphore) =
            series.after(device, queue, image, width, height, bgr_order, None, why)
        {
            *series_wait = Some(semaphore);
        }
    }
}

/// The most present-to-present intervals one `[present]` window keeps (the latest, when it has more): 5 s at
/// over 800 presents a second. Fixed, so the present path allocates nothing.
const PRESENT_INTERVALS: usize = 4096;

/// One `[present]` window: its start, presents, composited presents, and the intervals between presents (ms).
struct PresentWindow {
    start: std::time::Instant,
    presents: u32,
    composed: u32,
    /// [`crate::preupscale::MODEL_FRAMES`] when the window started.
    model_frames: u64,
    intervals: [f32; PRESENT_INTERVALS],
    len: usize,
    next: usize,
}

impl PresentWindow {
    fn new(start: std::time::Instant) -> Self {
        let model_frames = crate::preupscale::MODEL_FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        Self { start, presents: 0, composed: 0, model_frames, intervals: [0.0; PRESENT_INTERVALS], len: 0, next: 0 }
    }

    fn push(&mut self, ms: f32) {
        self.intervals[self.next] = ms;
        self.next = (self.next + 1) % PRESENT_INTERVALS;
        self.len = (self.len + 1).min(PRESENT_INTERVALS);
    }
}

/// The 99th percentile of `intervals` (ms, nearest rank) and the 1% low: 1000 over the mean of the slowest 1% of
/// the intervals (at least one), in fps, the "1% low average" frame-time tools report. Reorders `intervals`.
fn frame_time_stats(intervals: &mut [f32]) -> Option<(f32, f32)> {
    let n = intervals.len();
    if n == 0 {
        return None;
    }
    let rank = ((n as f64 * 0.99).ceil() as usize).clamp(1, n) - 1;
    let p99 = *intervals.select_nth_unstable_by(rank, f32::total_cmp).1;
    let slow = n.div_ceil(100);
    intervals.select_nth_unstable_by(n - slow, f32::total_cmp);
    let mean = intervals[n - slow..].iter().sum::<f32>() / slow as f32;
    Some((p99, 1000.0 / mean))
}

/// Logs the real presented frame rate every 5 s, whether or not the effect is on --
/// `layer_frames` counts only the presents the layer engages on, so it stops on loading screens
/// and cannot say whether turning the effect off actually gave the frames back. The line ends with the
/// window's frame times ([`frame_time_stats`]): the present-to-present interval's 99th percentile and the 1% low.
/// The model's frames are counted where it runs: composited on the finished frame (`composited by the effect`),
/// and run before or after DLSS inside the game's frame (`with the model in the game's frame`, the holds that ran
/// the network or carried its result: [`crate::preupscale::MODEL_FRAMES`]), so neither reads 0 while the other runs.
fn note_present_rate(composited: bool) {
    const WINDOW: std::time::Duration = std::time::Duration::from_secs(5);
    // The window, and the last present (intervals run on across windows).
    static RATE: std::sync::Mutex<(Option<PresentWindow>, Option<std::time::Instant>)> = std::sync::Mutex::new((None, None));
    let Ok(mut rate) = RATE.lock() else { return };
    let now = std::time::Instant::now();
    let (window, last) = &mut *rate;
    let w = window.get_or_insert_with(|| PresentWindow::new(now));
    if let Some(l) = last.replace(now) {
        w.push(now.duration_since(l).as_secs_f32() * 1000.0);
    }
    w.presents += 1;
    w.composed += u32::from(composited);
    let elapsed = now.duration_since(w.start);
    if elapsed >= WINDOW {
        let secs = elapsed.as_secs_f64();
        let len = w.len;
        let times = frame_time_stats(&mut w.intervals[..len])
            .map_or_else(String::new, |(p99, low)| format!("; frame time p99 {p99:.1} ms, 1% low {low:.1} fps ({len} intervals)"));
        let model = crate::preupscale::MODEL_FRAMES.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(w.model_frames);
        crate::log!(
            "[present] {:.1} fps ({:.1}/s composited by the effect on the finished frame, {:.1}/s with the model in the game's frame) over {:.1}s{times}",
            f64::from(w.presents) / secs,
            f64::from(w.composed) / secs,
            model as f64 / secs,
            secs
        );
        crate::logging::flush();
        *w = PresentWindow::new(now);
    }
}

#[cfg(test)]
mod present_rate_tests {
    use super::{frame_time_stats, PresentWindow, PRESENT_INTERVALS};

    /// p99 by nearest rank; the 1% low from the mean of the slowest 1% (at least one interval).
    #[test]
    fn the_frame_time_percentile_and_the_1_percent_low() {
        assert_eq!(frame_time_stats(&mut []), None);
        // 1000 intervals: 980 at 10 ms, 10 at 20 ms, 10 at 40 ms, shuffled.
        let mut v: Vec<f32> = (0..1000)
            .map(|i| {
                if i % 100 == 7 {
                    40.0
                } else if i % 100 == 50 {
                    20.0
                } else {
                    10.0
                }
            })
            .collect();
        let (p99, low) = frame_time_stats(&mut v).unwrap();
        assert_eq!(p99, 20.0, "the 990th of 1000 sorted");
        assert_eq!(low, 25.0, "the slowest 10 average 40 ms");
        // Under 100 intervals: the slowest one.
        let mut few = [16.0, 17.0, 50.0, 16.5];
        assert_eq!(frame_time_stats(&mut few), Some((50.0, 20.0)));
        assert_eq!(frame_time_stats(&mut [8.0]), Some((8.0, 125.0)));
    }

    /// More intervals than the window keeps: the latest.
    #[test]
    fn the_window_keeps_the_latest_intervals() {
        let mut w = PresentWindow::new(std::time::Instant::now());
        for i in 0..PRESENT_INTERVALS + 10 {
            w.push(if i < 10 { 100.0 } else { 5.0 });
        }
        assert_eq!(w.len, PRESENT_INTERVALS);
        let len = w.len;
        assert_eq!(frame_time_stats(&mut w.intervals[..len]), Some((5.0, 200.0)), "the first 10 (100 ms) were overwritten");
    }
}

/// Whether the present hook last judged the game to be rendering steadily (`swapchain::Warmup`).
/// Holds (`crate::preupscale`) only happen while it is: loading screens are where engaging froze.
static PRESENTING_STEADILY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Publishes whether the game renders steadily (once per present, over all its swapchains), logging a
/// change.
fn note_engaged(engaged: bool) {
    static ENGAGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    PRESENTING_STEADILY.store(engaged, std::sync::atomic::Ordering::Relaxed);
    if ENGAGED.swap(engaged, std::sync::atomic::Ordering::Relaxed) != engaged {
        crate::log!(
            "[layer] {}",
            if engaged { "game is rendering steadily; engaging" } else { "game not rendering steadily (loading?); passing frames through untouched" }
        );
        crate::logging::flush();
        // The state log's session marker: the first engagement only (this flips at
        // every loading screen).
        static ATTACHED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if engaged && !ATTACHED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::event!(neural_forge_protocol::state_log::ATTACH, "the game is rendering steadily; the layer engaged");
        }
    }
}

fn presenting_steadily() -> bool {
    PRESENTING_STEADILY.load(std::sync::atomic::Ordering::Relaxed)
}

/// `len` elements at `ptr`, or an empty slice for a zero count or a null pointer.
///
/// # Safety
/// A non-null `ptr` must be valid for `len` elements for the returned lifetime.
unsafe fn preupscale_slice<'a, T>(ptr: *const T, len: u32) -> &'a [T] {
    if len == 0 || ptr.is_null() {
        &[]
    } else {
        // SAFETY: forwarded from this function's contract.
        unsafe { std::slice::from_raw_parts(ptr, len as usize) }
    }
}

/// Whether the effect is off by the settings (`neural_enabled`, `apply_model`; `None`: the mapping is not open yet), and
/// the log's line when it was switched since the last present (`capture::effect_switch_line`; `last`: a test's own
/// record of the last state in place of the process's).
fn effect_off_and_switch(settings: Option<(bool, bool)>, last: Option<&std::sync::atomic::AtomicU8>) -> (Option<bool>, Option<String>) {
    let Some((neural_enabled, apply_model)) = settings else { return (None, None) };
    let line = match last {
        Some(last) => crate::capture::effect_switch_change(last, neural_enabled, apply_model),
        None => crate::capture::effect_switch_line(neural_enabled, apply_model),
    };
    (Some(!apply_model || !neural_enabled), line)
}

/// Whether the post path has nothing to do on this present: the effect is off (the model not applied, or the
/// Enabled toggle off), the one-shot bootstrap request is done, and no capture or series is asked for or
/// running. Unknown settings (the mapping not open yet) are not idle: `capture::run` opens it.
fn post_path_idle(effect_off: Option<bool>, bootstrap_complete: bool, capture_requested: bool, series_running: bool) -> bool {
    effect_off == Some(true) && bootstrap_complete && !capture_requested && !series_running
}

#[cfg(test)]
mod primary_claim_tests {
    use super::*;
    use vk::Handle;

    /// The present's own way to the idle exit (#63, review): with the effect switched off in the middle of a session
    /// the present leaves before `capture::run`, and the switch is still said, off and on, once each.
    #[test]
    fn the_present_says_the_effect_was_switched_before_it_goes_idle() {
        let last = std::sync::atomic::AtomicU8::new(u8::MAX);
        let (off, line) = effect_off_and_switch(Some((true, true)), Some(&last));
        assert!(line.is_none() && !post_path_idle(off, true, false, false), "on: the present runs the post path, nothing to say");
        // Switched off (the toggle key): this present is idle, and says why first.
        let (off, line) = effect_off_and_switch(Some((false, true)), Some(&last));
        assert!(post_path_idle(off, true, false, false), "the idle exit is taken");
        assert!(line.is_some_and(|l| l.contains("switched off") && l.contains("toggle key")));
        let (off, line) = effect_off_and_switch(Some((false, true)), Some(&last));
        assert!(post_path_idle(off, true, false, false) && line.is_none(), "said once while it stays off");
        let (off, line) = effect_off_and_switch(Some((true, true)), Some(&last));
        assert!(!post_path_idle(off, true, false, false) && line.is_some_and(|l| l.contains("switched on")));
        assert_eq!(effect_off_and_switch(None, Some(&last)), (None, None), "no mapping yet: nothing known, nothing said");
    }

    /// A recreation with `oldSwapchain` takes the retired swapchain's claim, at the same size or a smaller
    /// one, and the retired swapchain no longer holds it; the claim stays where it is when the retired one
    /// did not hold it.
    #[test]
    fn the_primary_claim_follows_a_recreated_swapchain() {
        let (device, other_device) = (vk::Device::from_raw(0x10), vk::Device::from_raw(0x20));
        let (old, new, smaller, overlay) = (sc(1), sc(2), sc(3), sc(4));
        let mut primary = None;
        assert!(claim(&mut primary, device, old, 1920, 1080));
        assert!(!claim(&mut primary, device, new, 1920, 1080), "the same size while the old one holds it");
        succeed(&mut primary, device, old, new, 1920, 1080);
        assert!(claim(&mut primary, device, new, 1920, 1080), "the replacement holds the claim");
        assert!(!claim(&mut primary, device, old, 1920, 1080), "the retired one does not");
        // A smaller replacement (the window shrank) still takes it, at its own size.
        succeed(&mut primary, device, new, smaller, 1280, 720);
        assert!(claim(&mut primary, device, smaller, 1280, 720));
        assert!(!claim(&mut primary, device, overlay, 640, 480), "a smaller swapchain is still refused");
        // A retirement of a swapchain that does not hold the claim (or another device's) changes nothing.
        succeed(&mut primary, device, overlay, sc(5), 3840, 2160);
        succeed(&mut primary, other_device, smaller, sc(6), 3840, 2160);
        succeed(&mut primary, device, vk::SwapchainKHR::null(), sc(7), 3840, 2160);
        assert!(matches!(&primary, Some(p) if p.swapchain == smaller && p.device == device && p.area == 1280 * 720));
    }

    fn sc(raw: u64) -> vk::SwapchainKHR {
        vk::SwapchainKHR::from_raw(raw)
    }
}

#[cfg(test)]
mod shares_memory_tests {
    use super::*;

    /// An image whose memory is exported or imported keeps the usage the application gave it.
    #[test]
    fn external_memory_chains_are_recognised_anywhere_in_the_chain() {
        let plain = vk::ImageCreateInfo::default();
        assert!(!shares_memory(&plain));
        let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        let mut list = vk::ImageFormatListCreateInfo::default();
        let info = vk::ImageCreateInfo::default().push_next(&mut external).push_next(&mut list);
        assert!(shares_memory(&info), "found behind another structure");
        let mut nv = vk::ExternalMemoryImageCreateInfoNV::default();
        let info = vk::ImageCreateInfo::default().push_next(&mut nv);
        assert!(shares_memory(&info));
        let mut list = vk::ImageFormatListCreateInfo::default();
        let info = vk::ImageCreateInfo::default().push_next(&mut list);
        assert!(!shares_memory(&info));
    }
}

#[cfg(test)]
mod post_path_idle_tests {
    use super::post_path_idle;

    /// Off, bootstrapped and nothing asked for: the present submits nothing of the layer's. Anything
    /// else still runs the post path (and its relay).
    #[test]
    fn a_disabled_effect_skips_the_post_path_only_when_nothing_else_needs_it() {
        assert!(post_path_idle(Some(true), true, false, false));
        assert!(!post_path_idle(Some(false), true, false, false), "the effect is on");
        assert!(!post_path_idle(None, true, false, false), "the mapping is not open yet");
        assert!(!post_path_idle(Some(true), false, false, false), "the one-shot bootstrap request is still due");
        assert!(!post_path_idle(Some(true), true, true, false), "a capture or series is asked for");
        assert!(!post_path_idle(Some(true), true, false, true), "a series is running");
    }
}

/// Whether `reason` is reported for the first time in `seen` (and records it). For the "present
/// skipped" lines that are logged once per distinct reason: remembering only the last reason would
/// log (and flush, on the present thread) on every present whose reason alternates between two.
fn first_report<T: PartialEq>(seen: &Mutex<Vec<T>>, reason: T) -> bool {
    let mut seen = seen.lock().unwrap_or_else(|e| e.into_inner());
    if seen.contains(&reason) {
        return false;
    }
    seen.push(reason);
    true
}

/// The swapchain image a present may sharpen (`queue_present_khr`), once the layer engaged on it.
struct SharpenTarget {
    swapchain: vk::SwapchainKHR,
    queue_family: u32,
    frame: crate::sharpen::Frame,
}

/// Sharpens the presented frame when a filter is on (`crate::sharpen`; the settings, or `NEURAL_FORGE_SHARPEN`):
/// relays the application's present waits first unless that was done (`relay_semaphore` then takes the relay's
/// semaphore for the present), so the work is ordered after the game's rendering, then submits it on `queue`.
/// Returns the semaphore the present must wait on as well, `None` when nothing was submitted.
///
/// # Safety
/// `queue` is the present's queue, of `target.queue_family`, externally synchronized for the call; `target.frame`
/// is the presented swapchain image, in `PRESENT_SRC_KHR`, readable and writable by transfers.
#[allow(clippy::too_many_arguments)]
unsafe fn sharpen_frame(
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue: vk::Queue,
    target: &SharpenTarget,
    shm: &ShmClient,
    sharpen: &mut Option<crate::sharpen::Sharpen>,
    relay_semaphores: &mut crate::present_sync::PresentSemaphores,
    present_info: &vk::PresentInfoKHR,
    relay_semaphore: &mut Option<vk::Semaphore>,
    engaged_swapchains: &mut HashSet<vk::SwapchainKHR>,
) -> Option<vk::Semaphore> {
    let settings = crate::sharpen::env_override().apply(shm.sharpen_settings());
    if !settings.any() {
        return None;
    }
    if sharpen.is_none() {
        // SAFETY: the device's own handles.
        *sharpen = unsafe { crate::sharpen::Sharpen::new(device, instance, physical_device, target.queue_family) };
        if sharpen.is_none() {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate::log!(
                    "[sharpen] could not be set up for queue family {} (no compute, or out of memory): frames present unsharpened",
                    target.queue_family
                );
                crate::logging::flush();
            }
            return None;
        }
    }
    if let Some(was) = sharpen.as_ref().map(crate::sharpen::Sharpen::family).filter(|f| *f != target.queue_family) {
        // Presents moved to another queue family: the pass is rebuilt for it once its last work finished, as the
        // compose is (`capture::compose_for_family`).
        let new = if sharpen.as_mut().is_some_and(|old| old.wait_idle(device)) {
            // SAFETY: the device's own handles.
            unsafe { crate::sharpen::Sharpen::new(device, instance, physical_device, target.queue_family) }
        } else {
            None
        };
        let Some(mut new) = new else {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate::log!(
                    "[sharpen] a present on queue family {} (set up for {was}), and the pass could not be rebuilt for it yet: that frame presents unsharpened",
                    target.queue_family
                );
                crate::logging::flush();
            }
            return None;
        };
        let mut old = sharpen.take().expect("checked above");
        // Presents may still wait on the old pass's semaphores: they go with the new one.
        new.semaphores = std::mem::take(&mut old.semaphores);
        // SAFETY: every slot of the old pass finished (waited above), and its present semaphores moved.
        unsafe { old.destroy(device) };
        *sharpen = Some(new);
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::log!("[sharpen] presents moved to queue family {} (set up for {was}): rebuilt for it", target.queue_family);
            crate::logging::flush();
        }
    }
    let pass = sharpen.as_mut()?;
    // SAFETY: `p_wait_semaphores` is valid for `wait_semaphore_count`.
    let app_waits: &[vk::Semaphore] = unsafe { preupscale_slice(present_info.p_wait_semaphores, present_info.wait_semaphore_count) };
    if !app_waits.is_empty() && relay_semaphore.is_none() {
        // SAFETY: per this function's contract; the application's waits were not consumed yet.
        *relay_semaphore = Some(unsafe { relay_app_waits(device, queue, relay_semaphores, target.frame.image, app_waits) }?);
    }
    let regions = shm.hud_regions();
    // SAFETY: per this function's contract; the game's rendering is ordered before by the relay (or needs no wait).
    let semaphore = unsafe { pass.apply(device, queue, &target.frame, &settings, &regions) }?;
    // Its destruction drains the layer's work on it first.
    engaged_swapchains.insert(target.swapchain);
    Some(semaphore)
}

/// Notes the present's wait on the layer's semaphores for it (`queue_present_khr`): the relay's, the
/// composition's and the sharpening's ([`crate::present_sync::PresentSemaphores::note`]). A semaphore the sharpening's
/// submit waited on in the present's place is noted with the present's wait, which completes after it.
fn note_present_waits(
    state: &mut State,
    relay: Option<vk::Semaphore>,
    composed: Option<vk::Semaphore>,
    sharpened: Option<vk::Semaphore>,
    last: crate::present_sync::LastUse,
) {
    if let Some(relay) = relay {
        state.relay_semaphores.note(relay, last);
    }
    if let (Some(semaphore), Some(sharpen)) = (sharpened, state.sharpen.as_mut()) {
        sharpen.semaphores.note(semaphore, last);
    }
    if let (Some(semaphore), Some(gpu)) = (composed, state.gpu_compose.as_mut()) {
        gpu.present_semaphores_mut().note(semaphore, last);
    }
}

/// Notes the composition's semaphore a frame series' readback consumed (`series_consumed` in
/// `queue_present_khr`): with what is known of the readback's wait, or else with the present's
/// `last`, since the present waits on what the readback's wait is ordered before.
fn note_series_consumed(state: &mut State, consumed: Option<(vk::Semaphore, Option<crate::present_sync::LastUse>)>, present: crate::present_sync::LastUse) {
    if let Some((semaphore, last)) = consumed {
        note_present_waits(state, None, Some(semaphore), None, last.unwrap_or(present));
    }
}

unsafe fn relay_app_waits(
    device: &ash::Device,
    queue: vk::Queue,
    relay_semaphores: &mut crate::present_sync::PresentSemaphores,
    image: vk::Image,
    app_waits: &[vk::Semaphore],
) -> Option<vk::Semaphore> {
    let relay = relay_semaphores.get(image, || unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).ok() })?;
    let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; app_waits.len()];
    let submit = vk::SubmitInfo::default().wait_semaphores(app_waits).wait_dst_stage_mask(&stages).signal_semaphores(std::slice::from_ref(&relay));
    // SAFETY: the batch references only live handles; `stages` and `app_waits` outlive
    // the call.
    crate::note_vk(device.handle(), unsafe { crate::shared_queue::submit(device, queue, &[submit], vk::Fence::null()) }).ok()?;
    Some(relay)
}

impl NeuralForgeDeviceInfo {
    /// Whether the image `asked` describes is created with the added usage (`copyable`): the verdict reached
    /// for it before, else the requirements of the two create infos compared (`added_usage`), so that this
    /// query and `create_image` answer for the same image.
    ///
    /// # Safety
    /// `next` is the next layer's `vkGetDeviceImageMemoryRequirements` (or its KHR alias), which the
    /// application is calling with `info` (so it is enabled on this device).
    unsafe fn added_usage_kept(
        &self,
        next: vk::PFN_vkGetDeviceImageMemoryRequirements,
        info: &vk::DeviceImageMemoryRequirements,
        asked: &vk::ImageCreateInfo,
        copyable: &vk::ImageCreateInfo,
    ) -> bool {
        if let Some(kept) = self.added_usage.cached(asked) {
            return kept;
        }
        let query = |create: &vk::ImageCreateInfo| {
            let mut out = vk::MemoryRequirements2::default();
            let query = vk::DeviceImageMemoryRequirements { p_create_info: create, ..*info };
            // SAFETY: the contract; `out` has no chain.
            unsafe { next(self.device.handle(), &query, &mut out) };
            out.memory_requirements
        };
        self.added_usage.judge(asked, copyable, query(asked), query(copyable))
    }

    pub fn new(
        instance: Option<Arc<ash::Instance>>,
        surface: SurfaceQueries,
        physical_device: vk::PhysicalDevice,
        device: Arc<ash::Device>,
        next_get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
        create_info: &vk::DeviceCreateInfo,
        extended_usage: bool,
    ) -> Self {
        Self::make(instance, surface, physical_device, device, next_get_device_proc_addr, Some(create_info), extended_usage)
    }

    /// [`Self::new`], or with no `create_info` the record of a device the layer made itself: the second GPU's when it
    /// shows the frames (`crate::gpu2_present`), whose presenter calls this record's swapchain hooks as a game's
    /// loader would, so the finished-frame path runs on that device as on a game's.
    fn make(
        instance: Option<Arc<ash::Instance>>,
        surface: SurfaceQueries,
        physical_device: vk::PhysicalDevice,
        device: Arc<ash::Device>,
        next_get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
        create_info: Option<&vk::DeviceCreateInfo>,
        extended_usage: bool,
    ) -> Self {
        let handle = device.handle();
        // The empty pipeline layout DXVK's binds of nothing go on with (`noop_bind`), in every process the layer works in;
        // not for the device the layer makes for the model on another GPU (no game command reaches it).
        #[cfg(target_arch = "x86_64")]
        let own_device = crate::preupscale::offload::making() || create_info.is_none();
        #[cfg(not(target_arch = "x86_64"))]
        let own_device = false;
        if crate::layer_enabled() && crate::ownership::eligible() && !own_device {
            // SAFETY: the device is live and `device` is its next-layer dispatch.
            unsafe { crate::noop_bind::device_created(&device) };
        }
        // SAFETY: `next_get_device_proc_addr` is the next layer/driver's own
        // `vkGetDeviceProcAddr`, handed to us by the layer framework for exactly this
        // device; each name below matches the `PFN_vk*` type requested.
        let (create, destroy, present, get_images, get_queue, get_queue2) = unsafe {
            (
                resolve::<vk::PFN_vkCreateSwapchainKHR>(next_get_device_proc_addr, handle, c"vkCreateSwapchainKHR"),
                resolve::<vk::PFN_vkDestroySwapchainKHR>(next_get_device_proc_addr, handle, c"vkDestroySwapchainKHR"),
                resolve::<vk::PFN_vkQueuePresentKHR>(next_get_device_proc_addr, handle, c"vkQueuePresentKHR"),
                resolve::<vk::PFN_vkGetSwapchainImagesKHR>(next_get_device_proc_addr, handle, c"vkGetSwapchainImagesKHR"),
                resolve::<vk::PFN_vkGetDeviceQueue>(next_get_device_proc_addr, handle, c"vkGetDeviceQueue"),
                resolve::<vk::PFN_vkGetDeviceQueue2>(next_get_device_proc_addr, handle, c"vkGetDeviceQueue2"),
            )
        };
        // Set by `NeuralForgeInstanceHooks::create_device` (crate::lib) before this
        // device existed at all -- see that function's own doc comment for why this
        // is the only way to learn it here, since `create_info` below always reflects
        // the app's *original*, un-injected request regardless of what actually got
        // enabled. Stored on `State` below; `capture::run` reads it every call to
        // decide between `DirectCapture` and `CapturePipeline` (see
        // docs/EXTERNAL_MEMORY_HOST_DESIGN.md).
        // Recorded by this layer's `create_device` hook, whether it added the extension or the
        // application requested it itself (vkd3d-proton does). Never read from `create_info`:
        // on the framework's own path its extension list is already freed here.
        // SAFETY: as above.
        let create_image = unsafe { resolve::<vk::PFN_vkCreateImage>(next_get_device_proc_addr, handle, c"vkCreateImage") };
        // SAFETY: as above. Resolved only with the probe or a pre-upscaler mode on, so a run with
        // `NEURAL_FORGE_PREUPSCALE=off` makes exactly the queries 1.1.0 made.
        let preupscale_mode = crate::preupscale::active();
        let probe_next = (crate::probe_ngx::enabled() || preupscale_mode).then(|| unsafe { ProbeNext::resolve(next_get_device_proc_addr, handle) });
        // The pre-upscaler path only on a device where DLSS can reach Vulkan at all: one that has
        // `VK_NVX_image_view_handle` enabled (the next layer hands out `vkGetImageViewHandleNVX`
        // only then). Every other device keeps exactly the post-upscaler path, with nothing of
        // this module's tracking on it (`hooked_device_commands` leaves its commands unhooked too).
        let preupscale_on = crate::preupscale::wanted_on_device(preupscale_mode, probe_next.as_ref().is_some_and(|n| n.get_image_view_handle_nvx.is_some()));
        // SAFETY: as above; `vkQueueSubmit2` and its KHR alias share the PFN type.
        let next_queue_submit2 = unsafe {
            resolve::<vk::PFN_vkQueueSubmit2>(next_get_device_proc_addr, handle, c"vkQueueSubmit2")
                .or_else(|| resolve::<vk::PFN_vkQueueSubmit2>(next_get_device_proc_addr, handle, c"vkQueueSubmit2KHR"))
        };
        let preupscale = preupscale_on.then(|| crate::preupscale::Tracking::new_for(handle));
        if let (true, Some(next)) = (preupscale_mode, &probe_next) {
            if preupscale_on {
                crate::log!(
                    "[preupscale] device {:?}: vkGetImageViewHandleNVX {}, vkGetImageViewAddressNVX {}, vkQueueSubmit2 {}",
                    handle,
                    if next.get_image_view_handle_nvx.is_some() { "present" } else { "absent" },
                    if next.get_image_view_address_nvx.is_some() { "present" } else { "absent" },
                    if next_queue_submit2.is_some() { "present" } else { "absent" },
                );
            } else {
                crate::log!("[preupscale] device {handle:?}: no VK_NVX_image_view_handle, so no DLSS input to find; the model runs after the upscaler");
            }
        }
        if let Some(next) = probe_next.as_ref().filter(|_| crate::probe_ngx::enabled()) {
            crate::log!(
                "[probe-ngx] device {:?}: vkGetImageViewHandleNVX {}, vkGetImageViewAddressNVX {}, vkCreateCuFunctionNVX {}",
                handle,
                if next.get_image_view_handle_nvx.is_some() { "present" } else { "absent" },
                if next.get_image_view_address_nvx.is_some() { "present" } else { "absent" },
                if next.create_cu_function_nvx.is_some() { "present" } else { "absent" },
            );
        }
        let external_memory_host = crate::take_external_memory_host_enabled(handle);
        #[cfg(target_arch = "x86_64")]
        crate::preupscale::offload_pre::note_import(handle, external_memory_host);
        // Recorded the same way, by the same hook (`crate::swapchain_maintenance`).
        let present_fences = crate::swapchain_maintenance::take_enabled(handle);
        crate::log!(
            "[layer] hooked device {:?} (swapchain support: {}, external_memory_host: {}, present fences: {})",
            handle,
            create.is_some() && destroy.is_some() && present.is_some(),
            external_memory_host,
            present_fences
        );
        // Explicit flush: a one-time-per-device event, not the per-frame hot path
        // `logging::log`'s modulo-64 throttle exists for -- worth the syscall so this
        // milestone survives a process killed by a signal before its normal exit path
        // (confirmed missing this session: a `timeout`-killed `vkcube` lost every log
        // line after this one, including real per-frame activity, purely because
        // nothing forced a flush past this first, coincidentally-flushed call).
        crate::logging::flush();
        let state = Arc::new(Mutex::new(State { external_memory_host, extended_usage, present_fences, ..State::default() }));
        let hold = Arc::new(Mutex::new(HoldState { external_memory_host, ..HoldState::default() }));
        CLEANUP.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(handle, (device.clone(), state.clone(), hold.clone()));
        // SAFETY: create_info is the loader chain for this newly created device.
        let loader_data = create_info.map(|info| unsafe { crate::loader_data::register(handle, info) });
        let nvidia = match &instance {
            // SAFETY: `physical_device` is the handle this device was just created from.
            Some(instance) => {
                let props = unsafe { instance.get_physical_device_properties(physical_device) };
                let nvidia = props.vendor_id == 0x10DE;
                if !nvidia && props.vendor_id != 0x1002 {
                    let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy();
                    crate::log!("[layer] inert on non-NVIDIA device (vendor {:#x}): {name}", props.vendor_id);
                }
                nvidia
            }
            // Cannot ask, so do not gate: same fail-open stance as everywhere else.
            None => true,
        };
        // The network's loader and the hold's worker only start where the layer is on and the
        // process is the game (`create_device` adds their queues only then too).
        let native_setup = crate::take_native(handle);
        let amd = native_setup.as_ref().is_some_and(|setup| setup.amd);
        state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).shm = ShmClient::for_device(physical_device, native_setup.is_some());
        hold.lock().unwrap_or_else(std::sync::PoisonError::into_inner).shm = ShmClient::for_device(physical_device, native_setup.is_some());
        if amd || native_setup.as_ref().is_some_and(|setup| setup.shared.is_some()) {
            let families = instance.as_ref().map_or_else(Vec::new, |instance| {
                // The framework has already retired parts of create_info here.
                // Query physical families instead of retaining its queue array.
                let count = unsafe { instance.get_physical_device_queue_family_properties(physical_device) }.len();
                (0..count as u32).collect()
            });
            crate::resident_frame::enable(handle, families);
        }
        if let Some(setup) = native_setup.as_ref().filter(|setup| setup.shared.is_some()) {
            crate::resident_frame::enable_shared(handle, unsafe { device.get_device_queue(setup.family, setup.post_index) }, !setup.amd);
        }
        let active = crate::layer_enabled() && crate::ownership::eligible();
        // The holds recorded into DLSS's buffers that may still run: the network keeps the build they use.
        #[cfg(target_arch = "x86_64")]
        let holds = crate::preupscale::native::HoldCounts::default();
        // The game's graphics family, where DLSS's buffers run: the network's frame family.
        #[cfg(target_arch = "x86_64")]
        let mut frame_family = None;
        let mut shared_queue = None;
        let mut gipa = None;
        #[cfg(target_arch = "x86_64")]
        let mut gpu2_signal = None;
        #[cfg(target_arch = "x86_64")]
        if let Some(mut setup) = native_setup {
            gipa = Some(setup.gipa);
            // The layer's own second queue, for a swapchain the second GPU shows (never on that GPU's own record).
            if !setup.amd
                && setup.shared.is_none()
                && create_info.is_some()
                && crate::preupscale::offload::Choice::current() != crate::preupscale::offload::Choice::Off
            {
                // SAFETY: a queue this device's creation asked for; the loader's dispatch is set on it.
                let queue = unsafe { device.get_device_queue(setup.family, setup.post_index) };
                if queue != vk::Queue::null() && unsafe { crate::loader_data::initialize_queue(handle, queue) }.is_ok() {
                    gpu2_signal = Some(crate::gpu2_present::Signal { queue, lock: setup.share_post_queue() });
                }
            }
            // The application's queue the network shares: the same handle the application gets for it.
            if let (Some(shared), Some(get)) = (setup.shared, get_queue) {
                let mut queue = vk::Queue::null();
                // SAFETY: the next layer's `vkGetDeviceQueue` for this device, for a queue its creation asked for.
                unsafe { get(handle, shared.family, shared.index, &mut queue) };
                if queue != vk::Queue::null() {
                    shared_queue = Some((queue, shared));
                }
            }
            // Also without DLSS's tracking (no VK_NVX_image_view_handle): the after-the-upscaler path
            // uses the network too (`preupscale::native_post`). Nothing loads until a path asks.
            if (nvidia || amd) && active {
                frame_family = Some(setup.frame_family);
                // Holds inside DLSS's buffer (below) run the network with barriers: opened so from the start, not
                // chained and then built again (each build runs the network once on the layer's queue).
                let inline_holds = preupscale.is_some() && instance.is_some() && crate::preupscale::inline::enabled() && !inline_chain_kept();
                let loader = std::sync::Arc::new(crate::preupscale::native::Loader::start(handle, setup, holds.clone(), !inline_holds));
                loader.register(handle);
                hold.lock().unwrap_or_else(std::sync::PoisonError::into_inner).preupscale.native = Some(loader);
            }
        }
        // The hold inside DLSS's command buffer: recorded into the application's buffers on the game's
        // graphics family (the network's frame family), with the application's compute state put back after
        // it (`preupscale::restore`, whose newer commands are wrapped through `vkGetDeviceProcAddr`).
        #[cfg(target_arch = "x86_64")]
        let inline = match (&preupscale, frame_family, &instance) {
            (Some(_), Some(app_family), Some(instance)) if nvidia && active && crate::preupscale::inline::enabled() => {
                // SAFETY: names resolved from the device's own next-layer gdpa, typed as those commands.
                let fns = unsafe {
                    crate::preupscale::restore::Fns {
                        push_descriptor_set: resolve(next_get_device_proc_addr, handle, c"vkCmdPushDescriptorSetKHR")
                            .or_else(|| resolve(next_get_device_proc_addr, handle, c"vkCmdPushDescriptorSet")),
                        push_descriptor_set_with_template: resolve(next_get_device_proc_addr, handle, c"vkCmdPushDescriptorSetWithTemplateKHR")
                            .or_else(|| resolve(next_get_device_proc_addr, handle, c"vkCmdPushDescriptorSetWithTemplate")),
                        set_descriptor_buffer_offsets: resolve(next_get_device_proc_addr, handle, c"vkCmdSetDescriptorBufferOffsetsEXT"),
                        bind_descriptor_buffer_embedded_samplers: resolve(next_get_device_proc_addr, handle, c"vkCmdBindDescriptorBufferEmbeddedSamplersEXT"),
                        bind_descriptor_buffers: resolve(next_get_device_proc_addr, handle, c"vkCmdBindDescriptorBuffersEXT"),
                        bind_shaders: resolve(next_get_device_proc_addr, handle, c"vkCmdBindShadersEXT"),
                    }
                };
                let inline = crate::preupscale::inline::Inline::new(device.clone(), instance, physical_device, app_family, holds.clone(), fns);
                // SAFETY: the device is live.
                unsafe { crate::preupscale::restore::register(handle, inline.restore.clone()) };
                Some(inline)
            }
            _ => None,
        };
        #[cfg(not(target_arch = "x86_64"))]
        let inline = None;
        Self {
            _loader_data: loader_data,
            gpu2_copy: unsafe { crate::gpu2_copy::take(&device) },
            #[cfg(target_arch = "x86_64")]
            gpu2_signal,
            #[cfg(target_arch = "x86_64")]
            sink_cmd: Mutex::new(None),
            composited: std::sync::atomic::AtomicBool::new(false),
            #[cfg(target_arch = "x86_64")]
            sink_frames: std::sync::atomic::AtomicU64::new(0),
            device,
            instance,
            surface_caps: surface.caps,
            surface_formats: surface.formats,
            gipa,
            physical_device,
            nvidia,
            amd,
            next_create_swapchain_khr: create,
            next_destroy_swapchain_khr: destroy,
            next_queue_present_khr: present,
            next_get_swapchain_images_khr: get_images,
            next_get_device_queue: get_queue,
            next_get_device_queue2: get_queue2,
            shared_queue,
            // SAFETY: names resolved from the device's own next-layer gdpa, typed as those commands.
            next_queue_wait_idle: unsafe { resolve(next_get_device_proc_addr, handle, c"vkQueueWaitIdle") },
            next_queue_bind_sparse: unsafe { resolve(next_get_device_proc_addr, handle, c"vkQueueBindSparse") },
            next_queue_labels: unsafe {
                (
                    resolve(next_get_device_proc_addr, handle, c"vkQueueBeginDebugUtilsLabelEXT"),
                    resolve(next_get_device_proc_addr, handle, c"vkQueueEndDebugUtilsLabelEXT"),
                    resolve(next_get_device_proc_addr, handle, c"vkQueueInsertDebugUtilsLabelEXT"),
                )
            },
            next_create_image: create_image,
            // SAFETY: names resolved from the device's own next-layer gdpa, typed as those commands.
            next_image_requirements: preupscale_mode
                .then(|| unsafe {
                    resolve(next_get_device_proc_addr, handle, c"vkGetDeviceImageMemoryRequirements")
                        .or_else(|| resolve(next_get_device_proc_addr, handle, c"vkGetDeviceImageMemoryRequirementsKHR"))
                })
                .flatten(),
            next_image_sparse_requirements: preupscale_mode
                .then(|| unsafe {
                    resolve(next_get_device_proc_addr, handle, c"vkGetDeviceImageSparseMemoryRequirements")
                        .or_else(|| resolve(next_get_device_proc_addr, handle, c"vkGetDeviceImageSparseMemoryRequirementsKHR"))
                })
                .flatten(),
            probe_next,
            preupscale,
            inline,
            next_queue_submit2,
            state,
            hold,
            tracker: Mutex::new(TapTracker::default()),
            added_usage: Default::default(),
            queue_families: Default::default(),
            tap_sources: Default::default(),
            timeline_semaphores: Default::default(),
        }
    }

    /// Whether this device got the pre-upscaler path's tracking (a mode is on and the device has
    /// `VK_NVX_image_view_handle`).
    pub(crate) fn preupscale_tracked(&self) -> bool {
        self.preupscale.is_some()
    }

    /// The images backing `swapchain`, in the order the loader hands out indices for
    /// `VkPresentInfoKHR::pImageIndices` -- cached once at creation (see
    /// `create_swapchain_khr`) since the list never changes for a swapchain's lifetime.
    fn fetch_swapchain_images(&self, swapchain: vk::SwapchainKHR) -> Vec<vk::Image> {
        let Some(get_images) = self.next_get_swapchain_images_khr else { return Vec::new() };
        let handle = self.device.handle();
        let mut count = 0u32;
        // SAFETY: `get_images` was resolved from the next layer/driver's own proc-addr
        // table; the two-call enumeration pattern (count, then fill) is exactly what
        // the Vulkan spec requires for this function.
        if unsafe { get_images(handle, swapchain, &mut count, std::ptr::null_mut()) } != vk::Result::SUCCESS {
            return Vec::new();
        }
        let mut images = vec![vk::Image::null(); count as usize];
        // SAFETY: `images` has exactly `count` elements, matching what the first call
        // just reported.
        if unsafe { get_images(handle, swapchain, &mut count, images.as_mut_ptr()) } != vk::Result::SUCCESS {
            return Vec::new();
        }
        images
    }

    /// Records the application's transfer into each known swapchain image. A
    /// transfer command itself proves that the source image has the relevant read
    /// usage, making it a candidate for a later render-tap design. This hook is
    /// intentionally observational and always forwards the application command; the
    /// layout it learns is only *committed* when the command buffer is submitted
    /// (see [`TapTracker`]).
    #[allow(clippy::too_many_arguments)]
    fn observe_swapchain_write(
        &self,
        kind: &str,
        command_buffer: vk::CommandBuffer,
        src: vk::Image,
        src_layout: vk::ImageLayout,
        dst: vk::Image,
        dst_layout: vk::ImageLayout,
        region_count: usize,
        shape: TapWrite,
    ) {
        let first = {
            let mut tracker = self.tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let first = tracker.observe_write(command_buffer, src, src_layout, dst);
            tracker.note_write_shape(dst, shape);
            self.note_tap_sources(&tracker);
            first
        };
        if first == Some(true) {
            crate::log!(
                "[layer] observed game {} into swapchain: src={:?} {:?} dst={:?} {:?} regions={}",
                kind,
                src,
                src_layout,
                dst,
                dst_layout,
                region_count
            );
            crate::logging::flush();
        }
    }

    /// The application's command buffers of a submission the next layer accepted, in submission
    /// order: their recorded layouts and barriers become the tracked state (the render tap's source
    /// layouts, the pre-upscaler path's inputs). Never called for a submission that failed.
    fn commit_submitted(&self, command_buffers: impl IntoIterator<Item = vk::CommandBuffer>) {
        let Some(tracking) = &self.preupscale else {
            self.tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner).commit_submit(command_buffers.into_iter());
            return;
        };
        let command_buffers: Vec<vk::CommandBuffer> = command_buffers.into_iter().collect();
        tracking.commit_submitted(command_buffers.iter().copied());
        self.tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner).commit_submit(command_buffers.into_iter());
    }

    /// Publishes whether the render tap has any source, after a change under the tracker's lock.
    fn note_tap_sources(&self, tracker: &TapTracker) {
        self.tap_sources.store(tracker.has_sources(), std::sync::atomic::Ordering::Release);
    }

    /// The family of `queue`, if the application took it through `vkGetDeviceQueue*`.
    fn queue_family(&self, queue: vk::Queue) -> Option<u32> {
        family_of(&self.queue_families, queue)
    }

    /// `NEURAL_FORGE_LOG_LAUNCH_QUEUES=1`: tallies the submission's buffers with CUDA launches by queue family.
    fn log_launch_queues(&self, queue: vk::Queue, cbs: impl IntoIterator<Item = vk::CommandBuffer>) {
        if !launch_queues_logged() {
            return;
        }
        if let Some(tracking) = &self.preupscale {
            let n = cbs.into_iter().filter(|cb| tracking.has_launches(*cb)).count() as u32;
            if n > 0 {
                launch_queue_tally(vk::Handle::as_raw(self.device.handle()), self.queue_family(queue), n);
            }
        }
    }

    /// What has to run in front of a submission of `cbs` on `queue` (`Inline::prologue`): the native passes'
    /// initialisations the holds in them need, the first time, submitted here on the same queue first. The
    /// queue is the family the holds' buffers are of (their pools'), and the application's, externally
    /// synchronized for its `vkQueueSubmit*`.
    fn inline_prologue(&self, queue: vk::Queue, cbs: impl IntoIterator<Item = vk::CommandBuffer>) {
        let Some(inline) = &self.inline else { return };
        let inits = inline.prologue(queue, cbs);
        if inits.is_empty() {
            return;
        }
        let cmds: Vec<vk::CommandBuffer> = inits.iter().map(|(_, c)| *c).collect();
        let info = vk::SubmitInfo::default().command_buffers(&cmds);
        // SAFETY: the layer's own recorded buffers of the queue's family, submitted once each; the queue is
        // externally synchronized by the application's call.
        let result = crate::note_vk(self.device.handle(), unsafe { (self.device.fp_v1_0().queue_submit)(queue, 1, &info, vk::Fence::null()) }.result());
        if let Err(result) = result {
            crate::log!("[preupscale] the initialisation for the hold inside DLSS's buffer could not be submitted ({result:?})");
            inline.prologue_failed(&inits);
        }
    }

    /// Before a submission of `cbs`: the layouts the holds in them guessed for their inputs, checked against
    /// what the buffers submitted before (and those in front of each in this submission) leave
    /// (`crate::preupscale::inline::Inline::check`).
    fn inline_check(&self, cbs: impl IntoIterator<Item = vk::CommandBuffer>) {
        let (Some(inline), Some(tracking)) = (&self.inline, &self.preupscale) else { return };
        let cbs: Vec<vk::CommandBuffer> = cbs.into_iter().collect();
        inline.check(&cbs, |earlier, image| tracking.lock().layout_when_run(earlier, image));
        // The network on a second GPU: the wait for the answer the holds in these buffers take, with nothing locked.
        #[cfg(target_arch = "x86_64")]
        crate::preupscale::offload_pre::at_submit(&inline.offload_plans(&cbs));
    }

    /// A submission the next layer accepted on `queue`: each hold recorded into its buffers runs once more
    /// (`crate::preupscale::inline::Inline::submitted`).
    fn inline_submitted(&self, queue: vk::Queue, cbs: impl IntoIterator<Item = vk::CommandBuffer>) {
        if let Some(inline) = &self.inline {
            inline.submitted(queue, cbs);
        }
    }

    /// [`record_inline_hold`] with this device's state.
    fn record_hold(
        &self,
        inline: &crate::preupscale::inline::Inline,
        dlss: crate::preupscale::DlssFrame,
        ctx: &mut crate::preupscale::inline::Ctx,
    ) -> Result<crate::preupscale::inline::Meta, crate::preupscale::inline::Recorded> {
        let Some(instance) = self.instance.as_ref() else { return Err(crate::preupscale::inline::Recorded::Refused) };
        record_inline_hold(&self.device, instance, self.physical_device, &self.hold, inline, dlss, ctx)
    }

    /// The pre-upscaler hold at a `vkQueueSubmit`/`vkQueueSubmit2` (`crate::preupscale`'s module
    /// doc comment has the dependency chain). `cbs` are each batch's command buffers; `parse` turns
    /// the application's batches into owned ones; `submit` issues batches on `queue` through the
    /// next layer. `None` means "not held": the caller forwards the application's call untouched,
    /// and nothing of the layer's was submitted. `Some(result)` means the call was submitted here
    /// (split around the launch buffer, with the layer's work in between) and `result` is what the
    /// application gets back; with it come the application's command buffers of the parts the next
    /// layer accepted (`preupscale::submit_around`), for the caller to commit.
    fn preupscale_submit<B: crate::preupscale::SplitBatch>(
        &self,
        tracking: &crate::preupscale::Tracking,
        queue: vk::Queue,
        cbs: &[Vec<vk::CommandBuffer>],
        parse: impl FnOnce() -> Result<Vec<B>, &'static str>,
        fence: vk::Fence,
        submit: &dyn Fn(&[B], vk::Fence) -> vk::Result,
    ) -> Option<(vk::Result, Vec<vk::CommandBuffer>)> {
        use crate::preupscale::{Mode, Which};
        let scan = tracking.scan(cbs)?;
        let launch_cb = cbs.get(scan.batch).and_then(|b| b.get(scan.index)).copied();
        // DLSS's buffer carries the hold inside it (`crate::preupscale::inline`): nothing to split.
        if self.inline.as_ref().is_some_and(|i| launch_cb.is_some_and(|cb| i.owns_before(cb))) {
            return None;
        }
        // A hold after DLSS's output recorded into it already counted this DLSS frame (`record_inline_hold`).
        let counted = self.inline.as_ref().is_some_and(|i| launch_cb.is_some_and(|cb| i.owns_at(cb, None)));
        let mode = crate::preupscale::mode();
        if !crate::layer_enabled() || !self.nvidia || crate::device_lost(self.device.handle()) {
            return None;
        }
        let instance = self.instance.as_ref()?;
        let inputs = scan.inputs?;
        let mut hold_guard = self.hold.lock().unwrap_or_else(|e| e.into_inner());
        let HoldState { shm, preupscale: session, external_memory_host } = &mut *hold_guard;
        // DLSS is running on this device with its inputs identified (held or not): the status says so while no frame is
        // held (`preupscale::status_of`); the hand-back to the post path counts from the last held frame instead
        // (`preupscale::hand_back_at`), so frames refused from here on (DLAA) hand back. Counted once a frame: a second count for a
        // frame whose hold after DLSS was recorded made every cache dump of those holds end at its second hold
        // ("a DLSS frame between two armed holds went unheld", issue #49).
        if !counted {
            session.saw_dlss();
        }
        // No pass runs before the upscaler (`preupscale::placement`: they run after DLSS or at present): the
        // frame goes to DLSS untouched.
        let at = tracking.split_hold((inputs.colour.1.width, inputs.colour.1.height))?;
        if !presenting_steadily() {
            return None;
        }
        if !scan.colour_in_general() {
            // Just (re)identified: no layout known yet, so this one goes untouched (the next is
            // held). Otherwise the last committed barrier left it outside GENERAL.
            if !scan.identified_now {
                session.say_once("the colour input was last transitioned out of GENERAL; not holding (frames go to DLSS untouched)");
            }
            return None;
        }
        // Synchronization the application recorded for DLSS's inputs inside the launch buffer, or a
        // render pass suspended across the split point: the layer does not run ahead of either.
        if let Some(hazard) = scan.hazard.or(scan.dump_hazard.filter(|_| mode == Mode::Dump && !crate::preupscale::dump_ignores_hazard())) {
            let inside = self.inline.is_some() && mode.holds_inline();
            session.say_once(if inside { hazard.why_inside() } else { hazard.why() });
            drop(hold_guard);
            // Such a buffer is the hold inside DLSS's buffer's to take: when none was even decided on in it, why
            // (#51: Stellar Blade's refusal here was all its log said).
            if inside {
                if let Some(&cb) = cbs.get(scan.batch).and_then(|b| b.get(scan.index)) {
                    tracking.say_inside_untried(cb);
                }
            }
            return None;
        }
        let colour = inputs.colour.1;
        // The input kernel's parameters may name an R11G11B10 colour input; every mode here reads
        // and writes 8-byte RGBA16F texels.
        if colour.format != vk::Format::R16G16B16A16_SFLOAT {
            session.say_once("the colour input DLSS reads is not R16G16B16A16_SFLOAT (only RGBA16F is handled); not holding, frames go to DLSS untouched");
            return None;
        }
        // Dump and identity copy the colour input with transfers; model and roundtrip read and write
        // it from the HDR encode/decode shaders (STORAGE).
        let usage_ok = match mode {
            Mode::Off | Mode::Dump => colour.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC),
            Mode::Identity => colour.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST),
            Mode::Model | Mode::Roundtrip => colour.usage.contains(vk::ImageUsageFlags::STORAGE),
        };
        if !usage_ok {
            session.say_once("the colour input lacks the usage this mode needs (TRANSFER_SRC/TRANSFER_DST, or STORAGE); not holding");
            return None;
        }
        let Some(queue_family) = self.queue_family(queue) else {
            session.say_once("the DLSS submit's queue was never seen through vkGetDeviceQueue*; not holding");
            return None;
        };
        // The last ownership transfer of the colour input the application submitted, if it ever
        // made one, must have left it with the family of the queue the hold runs on.
        if scan.colour_owner.is_some_and(|owner| owner != queue_family) {
            session.say_once(
                "the colour input was last transferred to another queue family than the DLSS submit's queue; not holding, frames go to DLSS untouched",
            );
            return None;
        }
        if !shm.open() {
            return None;
        }
        // The native backend runs the network itself (no slot 0 to share). Without it on this device,
        // model mode has nothing to run.
        let native = mode == Mode::Model && crate::preupscale::native_on(session.native.as_ref());
        if mode == Mode::Model && !native {
            session.say_once(crate::preupscale::NATIVE_UNAVAILABLE);
            return None;
        }
        // Follows the toggle (F11, the GUI): off, the submit goes to DLSS untouched.
        let dump = crate::preupscale::gate(mode, session, shm, scan.depth_layout.is_some() && scan.mvec_layout.is_some())?;
        // The diagnostic modes capture into slot 0: it must be free (no request of the post path's
        // still out, no zero-copy capture still writing its proxy region).
        if !native && post_slot_busy(&self.state, &self.device) {
            return None;
        }
        // Failures from here on repeat every frame in a game where they happen at all: in model
        // mode they count toward the breaker (`HoldResult::local_failure`).
        let extent = (colour.width, colour.height);
        let batches = match parse() {
            Ok(batches) => batches,
            Err(why) => {
                session.say_once(why);
                if mode == Mode::Model {
                    session.note(shm, &crate::preupscale::HoldResult::local(why), std::time::Duration::ZERO, extent);
                }
                return None;
            }
        };
        // SAFETY: the SHM mapping is never unmapped once open.
        if !unsafe {
            session.ensure(
                &self.device,
                instance,
                self.physical_device,
                queue_family,
                colour.width,
                colour.height,
                shm,
                *external_memory_host,
                crate::preupscale::placement::Stage::Before,
            )
        } {
            if mode == Mode::Model {
                session.note(shm, &crate::preupscale::HoldResult::local("the hold's resources could not be built"), std::time::Duration::ZERO, extent);
            }
            return None;
        }
        let plan = crate::preupscale::plan(batches, scan.batch, scan.index);
        // The diagnostic modes wait on the host for their capture inside this submit, after everything
        // submitted in front of it: never behind an event the host may set only once the call returned, nor a
        // timeline value not reached yet.
        if !native {
            let head: Vec<vk::CommandBuffer> = plan.head.iter().flat_map(B::command_buffers).collect();
            if tracking.waits_on_event(&head) {
                session
                    .say_once("a buffer submitted in front of DLSS's waits on an event, which the host may set only after the submit; not holding this frame");
                return None;
            }
            let waits = plan.head.iter().flat_map(|b| b.waits().iter()).chain(&plan.capture_waits).map(B::wait_value);
            let timeline = self.timeline_semaphores.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            // SAFETY: the set holds this device's live timeline semaphores (`create_semaphore`).
            if !unsafe { crate::preupscale::waits_reached(&self.device, waits, |s| timeline.contains(&s)) } {
                drop(timeline);
                session.say_once("the DLSS submit waits on a timeline value not reached yet; not holding those frames");
                return None;
            }
        }
        let aux = |(image, desc): (vk::Image, crate::preupscale::ImageDesc), layout| crate::preupscale::Aux {
            image,
            format: desc.format,
            layout,
            readable: desc.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) && (desc.width, desc.height) == (colour.width, colour.height),
        };
        // A cache dump's armed hold also copies the colour input as it is (TRANSFER_SRC).
        let arm = if native { session.cache_dump_arm(shm, false, colour.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC)) } else { None };
        let (brightness, measure) = session.view(shm);
        let target = crate::preupscale::Target {
            colour: inputs.colour.0,
            width: colour.width,
            height: colour.height,
            // Model mode copies the depth on every hold (`native::DepthCopy`), but not when a barrier on
            // it comes before the launch (the launch buffer may write it first: GTA V Enhanced with DLSS
            // Frame Generation on); that hold has no depth. A dump refuses such a hold instead.
            depth: (mode != Mode::Model || scan.depth_hazard.is_none() || crate::preupscale::dump_ignores_hazard())
                .then(|| aux(inputs.depth, scan.depth_layout))
                // Only from a layout the copy can take for both aspects at once (`depth_copy_layout`:
                // the separate depth layouts only without stencil), as the hold inside DLSS's buffer.
                .map(|a| crate::preupscale::Aux { readable: a.readable && a.layout.is_some_and(|l| crate::preupscale::depth_copy_layout(a.format, l)), ..a }),
            depth_buffer: None,
            region: None,
            // The dump's buffer and file are RG16F (4 bytes a texel): RG32F motion vectors are not read.
            mvec: Some(aux(inputs.mvec, scan.mvec_layout))
                .map(|a| crate::preupscale::Aux { readable: a.readable && a.format == vk::Format::R16G16_SFLOAT, ..a }),
            // Read only at the colour input's extent (`aux`): in its pixels.
            mvec_scale: [1.0, 1.0],
            // The exposure image NGX's record names: read in its committed layout, or as GENERAL (assumed, flagged in
            // exposure.json) when no barrier on a storage image was seen.
            exposure: std::array::from_fn(|k| {
                inputs.exposure_input.filter(|_| k == 0).map(|(image, desc)| {
                    let assumed = scan.exposure_input_layout.is_none() && desc.usage.contains(vk::ImageUsageFlags::STORAGE);
                    let layout = if assumed { Some(vk::ImageLayout::GENERAL) } else { scan.exposure_input_layout };
                    let readable = desc.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) && (desc.width, desc.height) == (1, 1);
                    (crate::preupscale::Aux { image, format: desc.format, layout, readable }, assumed)
                })
            }),
            // DLSS's exposure input: its committed layout, or GENERAL for a storage image no barrier
            // was seen on (the layout vkd3d-proton keeps those in; E1b found it there).
            exposure_input: inputs.exposure_input.filter(|_| session.game_exposure_trusted(scan.identification)).map(|(image, desc)| {
                let layout = scan.exposure_input_layout.or(desc.usage.contains(vk::ImageUsageFlags::STORAGE).then_some(vk::ImageLayout::GENERAL));
                let readable = desc.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) && (desc.width, desc.height) == (1, 1);
                crate::preupscale::Aux { image, format: desc.format, layout, readable }
            }),
            // Only the modes that encode read (and so log) the paper white; the brightness divides it.
            paper_white: if mode.hdr() { crate::preupscale::hdr::paper_white() / brightness } else { crate::preupscale::hdr::DEFAULT_PAPER_WHITE },
            lift_exposure: measure,
            pre_rr: inputs.pre_rr,
            pre_exposed: session.pre_exposed_measured(scan.identification),
            identification: scan.identification,
        };
        let target = target.with_ngx_exposure();
        let loader = session.native.as_ref().filter(|_| native);
        let dlss = scan.frame;
        let seen = session.seen();
        let res = session.res.as_mut()?;
        res.on_queue(queue);
        let mut held: Option<(crate::preupscale::HoldResult, std::time::Duration)> = None;
        let mut accepted: Vec<vk::CommandBuffer> = Vec::new();
        let result = crate::preupscale::submit_around(
            plan,
            fence,
            submit,
            |moved| {
                let started = std::time::Instant::now();
                let mut layer_submit = |which: Which, cmd: vk::CommandBuffer, own_fence: vk::Fence| {
                    let waits = if which == Which::Capture { moved.to_vec() } else { Vec::new() };
                    submit(std::slice::from_ref(&B::own(waits, cmd)), own_fence).result()
                };
                // SAFETY: `res` was built on this device for this extent; the colour input is live and
                // in GENERAL; `layer_submit` submits on the application's queue, which it holds for the
                // duration of its call.
                let hold = match loader {
                    // SAFETY: as below; the loader belongs to this device and `res` to the queue's family.
                    Some(loader) => unsafe {
                        crate::preupscale::run_native(
                            &self.device,
                            instance,
                            self.physical_device,
                            res,
                            &target,
                            loader,
                            dlss,
                            true,
                            shm,
                            arm,
                            seen,
                            at,
                            crate::preupscale::Sink::Queue(&mut layer_submit),
                        )
                    },
                    None => unsafe {
                        crate::preupscale::run_hold(&self.device, instance, self.physical_device, res, &target, mode, dump, scan.evaluation, &mut layer_submit)
                    },
                };
                let consumed = hold.waits_consumed;
                held = Some((hold, started.elapsed()));
                consumed
            },
            &mut |part| accepted.extend(part),
        );
        if let Some((mut hold, cpu)) = held {
            if hold.native {
                session.note_native(shm, &hold);
                session.cache_dump_after(arm, &mut hold);
            }
            session.check_exposure(scan.identification, &hold);
            session.note_exposure_source(scan.identification, &inputs, &hold);
            if hold.wrote_back {
                crate::preupscale::note_held_split();
                session.note_first_split(extent, hold.native);
            }
            session.note(shm, &hold, cpu, extent);
            if let Some(frame) = hold.dump.take() {
                // A waiting one-shot is this dump's (`dump_owns_one_shot`): its outcome names the dump.
                let capture = shm.take_capture_request().map(|request| (request, shm.channel()));
                crate::preupscale::write_dump_async(frame, capture);
                session.dumped();
            }
        }
        Some((result, accepted))
    }
}

/// vkCmdClearColorImage is supported by graphics/compute families, never a transfer-only family.
#[cfg(target_arch = "x86_64")]
fn window_clear_family(families: &[vk::QueueFamilyProperties], family: u32) -> bool {
    families.get(family as usize).is_some_and(|p| p.queue_flags.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
}

/// The one-frame window's resources. At most one fence can be pending: the acquire is waited before submitting
/// the clear. Failed waits retain the original result and all handles, just as the series' stranded readbacks do.
#[cfg(target_arch = "x86_64")]
#[derive(Default)]
struct WindowFrame {
    swapchain: vk::SwapchainKHR,
    acquire: vk::Fence,
    submit: vk::Fence,
    pool: vk::CommandPool,
    pending: Option<vk::Fence>,
    swapchains: Option<ash::khr::swapchain::Device>,
}

#[cfg(target_arch = "x86_64")]
impl WindowFrame {
    /// # Safety
    /// The pending fence belongs to this live device and is not reset concurrently.
    unsafe fn wait(&mut self, device: &ash::Device) -> Result<(), vk::Result> {
        if let Some(fence) = self.pending {
            // SAFETY: forwarded. Do not erase ERROR_DEVICE_LOST or treat a bounded wait as completion.
            unsafe { device.wait_for_fences(&[fence], true, crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64) }?;
            self.pending = None;
        }
        Ok(())
    }

    /// # Safety
    /// All handles belong to device; submitted work is represented by pending.
    unsafe fn finish(self, device: &ash::Device, stranded: &mut Vec<Self>) {
        if self.pending.is_some() {
            crate::log!("[present2] the window's one-frame work did not finish; its fences, pool and window stay until device teardown");
            stranded.push(self);
        } else {
            // SAFETY: no operation can still use these resources.
            unsafe { self.destroy(device) };
        }
    }

    /// # Safety
    /// No operation uses these resources, or device teardown waited idle/reported device loss.
    unsafe fn destroy(self, device: &ash::Device) {
        unsafe {
            // Free the recording before its fences or (retired) swapchain images.
            if self.pool != vk::CommandPool::null() {
                device.destroy_command_pool(self.pool, None);
            }
            if self.submit != vk::Fence::null() {
                device.destroy_fence(self.submit, None);
            }
            if self.acquire != vk::Fence::null() {
                device.destroy_fence(self.acquire, None);
            }
            if let Some(fns) = self.swapchains {
                fns.destroy_swapchain(self.swapchain, None);
            }
        }
    }
}

/// Destroy a layer-owned game window, retaining it with a stalled acquire/clear until device teardown.
/// # Safety
/// The window belongs to device and no caller can start new work on it.
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn gpu2_destroy_window(device: &ash::Device, instance: &ash::Instance, window: vk::SwapchainKHR) {
    if window == vk::SwapchainKHR::null() {
        return;
    }
    let state = CLEANUP.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&device.handle()).map(|(_, state, _)| state.clone());
    if let Some(state) = state {
        let mut state = state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(frame) = state.gpu2_window_frames.iter_mut().find(|f| f.swapchain == window) {
            frame.swapchains = Some(ash::khr::swapchain::Device::new(instance, device));
            return;
        }
    }
    // SAFETY: no stalled operation names this window, and the caller excludes new work.
    unsafe { ash::khr::swapchain::Device::new(instance, device).destroy_swapchain(window, None) };
}

#[cfg(test)]
mod gpu2_window_tests {
    use super::*;
    use ash::vk::Handle;
    use std::cell::{Cell, RefCell};

    thread_local! {
        static WAIT: Cell<vk::Result> = const { Cell::new(vk::Result::SUCCESS) };
        static IDLE: Cell<vk::Result> = const { Cell::new(vk::Result::SUCCESS) };
        static CALLS: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
    }
    unsafe extern "system" fn wait(_: vk::Device, _: u32, _: *const vk::Fence, _: vk::Bool32, _: u64) -> vk::Result {
        CALLS.with_borrow_mut(|calls| calls.push("wait"));
        WAIT.get()
    }
    unsafe extern "system" fn idle(_: vk::Device) -> vk::Result {
        CALLS.with_borrow_mut(|calls| calls.push("idle"));
        IDLE.get()
    }
    unsafe extern "system" fn fence(_: vk::Device, f: vk::Fence, _: *const vk::AllocationCallbacks<'_>) {
        CALLS.with_borrow_mut(|calls| calls.push(if f.as_raw() == 1 { "acquire" } else { "submit" }));
    }
    unsafe extern "system" fn pool(_: vk::Device, _: vk::CommandPool, _: *const vk::AllocationCallbacks<'_>) {
        CALLS.with_borrow_mut(|calls| calls.push("pool"));
    }
    unsafe extern "system" fn swapchain(_: vk::Device, _: vk::SwapchainKHR, _: *const vk::AllocationCallbacks<'_>) {
        CALLS.with_borrow_mut(|calls| calls.push("window"));
    }
    unsafe extern "system" fn gdpa(_: vk::Device, name: *const std::ffi::c_char) -> vk::PFN_vkVoidFunction {
        if unsafe { CStr::from_ptr(name) } == c"vkDestroySwapchainKHR" {
            Some(unsafe { std::mem::transmute::<vk::PFN_vkDestroySwapchainKHR, unsafe extern "system" fn()>(swapchain) })
        } else {
            None
        }
    }
    fn dispatch() -> (ash::Device, ash::Instance) {
        // Dispatch-only fault injection: no GPU command records stand-in handles. Teardown's restore registry
        // reads the dispatch key, so the stand-in device must point to an actual key word.
        static DEVICE_KEY: usize = 0xface001;
        unsafe {
            let device = ash::Device::load_with(
                |name| match name.to_bytes() {
                    b"vkWaitForFences" => wait as *const () as _,
                    b"vkDeviceWaitIdle" => idle as *const () as _,
                    b"vkDestroyFence" => fence as *const () as _,
                    b"vkDestroyCommandPool" => pool as *const () as _,
                    _ => std::ptr::null(),
                },
                vk::Device::from_raw(std::ptr::from_ref(&DEVICE_KEY) as u64),
            );
            let instance = ash::Instance::load_with(
                |name| if name == c"vkGetDeviceProcAddr" { gdpa as *const () as _ } else { std::ptr::null() },
                vk::Instance::from_raw(0xface002),
            );
            (device, instance)
        }
    }
    fn frame(submitted: bool) -> WindowFrame {
        WindowFrame {
            swapchain: vk::SwapchainKHR::from_raw(4),
            acquire: vk::Fence::from_raw(1),
            submit: if submitted { vk::Fence::from_raw(2) } else { vk::Fence::null() },
            pool: if submitted { vk::CommandPool::from_raw(3) } else { vk::CommandPool::null() },
            pending: Some(vk::Fence::from_raw(if submitted { 2 } else { 1 })),
            ..WindowFrame::default()
        }
    }

    #[test]
    fn review_dcd2d1e_failed_window_waits_retain_fences_pool_and_window_until_idle_or_lost() {
        let (device, instance) = dispatch();
        for submitted in [false, true] {
            for result in [vk::Result::TIMEOUT, vk::Result::ERROR_OUT_OF_HOST_MEMORY, vk::Result::ERROR_DEVICE_LOST] {
                for idle_result in [vk::Result::SUCCESS, vk::Result::ERROR_DEVICE_LOST, vk::Result::ERROR_OUT_OF_HOST_MEMORY] {
                    CALLS.with_borrow_mut(Vec::clear);
                    WAIT.set(result);
                    IDLE.set(idle_result);
                    let mut frame = frame(submitted);
                    assert_eq!(unsafe { frame.wait(&device) }, Err(result), "preserve the wait's exact error");
                    let state = Arc::new(Mutex::new(State::default()));
                    unsafe { frame.finish(&device, &mut state.lock().unwrap().gpu2_window_frames) };
                    assert_eq!(CALLS.with_borrow(Clone::clone), ["wait"], "neither fence nor pending recording can be destroyed");
                    assert_eq!(state.lock().unwrap().gpu2_window_frames.len(), 1);
                    CLEANUP.lock().unwrap().insert(device.handle(), (Arc::new(device.clone()), state.clone(), Arc::default()));
                    unsafe { gpu2_destroy_window(&device, &instance, vk::SwapchainKHR::from_raw(4)) };
                    assert_eq!(CALLS.with_borrow(Clone::clone), ["wait"], "a retired window stays with its pending acquire/clear");
                    unsafe { destroy_private_resources(device.handle()) };
                    let expected = if idle_result == vk::Result::ERROR_OUT_OF_HOST_MEMORY {
                        vec!["wait", "idle"]
                    } else if submitted {
                        vec!["wait", "idle", "pool", "submit", "acquire", "window"]
                    } else {
                        vec!["wait", "idle", "acquire", "window"]
                    };
                    assert_eq!(CALLS.with_borrow(Clone::clone), expected, "free only after idle/lost, recordings before their images");
                }
            }
        }
    }

    #[test]
    fn review_dcd2d1e_completed_and_unsubmitted_window_resources_are_freed_immediately() {
        let (device, _) = dispatch();
        for submitted in [false, true] {
            for pending in [false, true] {
                CALLS.with_borrow_mut(Vec::clear);
                WAIT.set(vk::Result::SUCCESS);
                let mut frame = frame(submitted);
                if !pending {
                    frame.pending = None;
                }
                unsafe { frame.wait(&device) }.unwrap();
                let mut stranded = Vec::new();
                unsafe { frame.finish(&device, &mut stranded) };
                assert!(stranded.is_empty());
                let mut expected = Vec::new();
                if pending {
                    expected.push("wait");
                }
                if submitted {
                    expected.extend(["pool", "submit"]);
                }
                expected.push("acquire");
                assert_eq!(CALLS.with_borrow(Clone::clone), expected);
            }
        }
    }

    #[test]
    fn review_dcd2d1e_window_clear_rejects_transfer_only_families() {
        let families: Vec<_> = [
            vk::QueueFlags::TRANSFER,
            vk::QueueFlags::GRAPHICS,
            vk::QueueFlags::COMPUTE,
            vk::QueueFlags::GRAPHICS | vk::QueueFlags::TRANSFER,
            vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER,
            vk::QueueFlags::empty(),
        ]
        .into_iter()
        .map(|flags| vk::QueueFamilyProperties::default().queue_flags(flags).queue_count(1))
        .collect();
        assert!(!window_clear_family(&families, 0), "TRANSFER alone cannot run vkCmdClearColorImage");
        for family in 1..5 {
            assert!(window_clear_family(&families, family));
        }
        assert!(!window_clear_family(&families, 5));
        assert!(!window_clear_family(&families, 6));
    }
}

/// The second GPU's side per game device while it shows that device's frames (`crate::gpu2_present::Hosts`): its
/// device, taken from `preupscale::offload` and given back at the end.
#[cfg(target_arch = "x86_64")]
static GPU2_HOSTS: crate::gpu2_present::Hosts<Gpu2Device> = crate::gpu2_present::Hosts::new();

#[cfg(target_arch = "x86_64")]
struct Gpu2Device(crate::preupscale::offload::Offload);

// SAFETY: handles and function pointers, used by whoever took the host out of the registry.
#[cfg(target_arch = "x86_64")]
unsafe impl Send for Gpu2Device {}

/// Why the second GPU stopped showing frames this session (`gpu2_present::Shared::fail`): not tried again.
#[cfg(target_arch = "x86_64")]
static GPU2_GIVEN_UP: Mutex<Option<String>> = Mutex::new(None);

/// Whether `device` is a second GPU's device showing a game's frames: its record runs the finished-frame path with
/// the network on that device itself, never the round trip to "another" GPU.
#[cfg(target_arch = "x86_64")]
pub(crate) fn gpu2_hosts(device: vk::Device) -> bool {
    GPU2_HOSTS.hosts(device)
}

/// Tears a host taken out of the registry down: its swapchains there are released, its record torn down, its device
/// given back to `preupscale::offload` (for the round trip, or the teardown). Never called with the registry locked:
/// the record's teardown asks the registry itself.
///
/// # Safety
/// Nothing of the game presents concurrently (its `vkCreateSwapchainKHR` or `vkDestroyDevice`), and no other thread
/// creates a swapchain for the game's device meanwhile: one thread creates swapchains for a game device at a time
/// (the mode supports one window), so nothing is about to be shown on the side torn down here.
#[cfg(target_arch = "x86_64")]
unsafe fn gpu2_teardown(game: vk::Device, second: Arc<crate::gpu2_present::Second>, device: Gpu2Device) {
    if let Some(why) = second.failed() {
        GPU2_GIVEN_UP.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get_or_insert(why);
    }
    for v in crate::gpu2_present::all() {
        v.release_second_of(&second);
    }
    // The sink's end: END if the socket takes it, then the pools destroyed once our own submits on them are done
    // (the presenters are joined above). The consumer is never waited for.
    second.shutdown();
    // SAFETY: the presenters were joined: nothing uses the second device but this teardown.
    unsafe { destroy_private_resources(second.device.handle()) };
    crate::log!("[present2] {} no longer shows the game's frames: its device is given back", second.name);
    crate::logging::flush();
    crate::preupscale::offload::give_back(game, device.0, false);
}

/// Ends the second GPU's showing of `game`'s frames, whatever it shows (the game's device is being destroyed).
///
/// # Safety
/// As [`gpu2_teardown`].
#[cfg(target_arch = "x86_64")]
unsafe fn gpu2_release_host(game: vk::Device) {
    if let Some((second, device)) = GPU2_HOSTS.take(game) {
        // SAFETY: forwarded.
        unsafe { gpu2_teardown(game, second, device) };
    }
}

/// The second device's presents, through the layer's own record of it.
#[cfg(target_arch = "x86_64")]
struct HostShower {
    info: NeuralForgeDeviceInfo,
    hdr: Option<ash::ext::hdr_metadata::Device>,
}

#[cfg(target_arch = "x86_64")]
impl crate::gpu2_present::Shower for HostShower {
    unsafe fn create_swapchain(&self, info: &vk::SwapchainCreateInfoKHR) -> ash::prelude::VkResult<vk::SwapchainKHR> {
        match self.info.create_swapchain_khr(info, None) {
            LayerResult::Handled(r) => r,
            LayerResult::Unhandled => Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT),
        }
    }

    unsafe fn create_pool(&self, _pool: &Arc<Mutex<crate::gpu2_sink::Pool>>, handle: vk::SwapchainKHR, info: &vk::SwapchainCreateInfoKHR) {
        // The images are the pool's, admitted like a swapchain's so the finished-frame path works on them; the
        // driver has no swapchain of its own behind `handle`.
        self.info.gpu2_register_pool(handle, &_pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner).images(), info);
    }

    unsafe fn present(&self, queue: vk::Queue, info: &vk::PresentInfoKHR, steady: bool) -> vk::Result {
        // SAFETY: the presenter's valid info for one swapchain.
        self.info.note_game_steady(unsafe { *info.p_swapchains }, steady);
        self.info.composited.store(false, std::sync::atomic::Ordering::Relaxed);
        let result = match self.info.queue_present_khr(queue, info) {
            LayerResult::Handled(Ok(())) => vk::Result::SUCCESS,
            LayerResult::Handled(Err(e)) => e,
            LayerResult::Unhandled => vk::Result::ERROR_EXTENSION_NOT_PRESENT,
        };
        // Delivered, and the present just made composited the model's answer onto it.
        if matches!(result, vk::Result::SUCCESS | vk::Result::SUBOPTIMAL_KHR) && self.info.composited.load(std::sync::atomic::Ordering::Relaxed) {
            crate::gpu2_present::note_edited();
        }
        result
    }

    #[cfg(test)]
    fn engages(&self, swapchain: vk::SwapchainKHR) -> bool {
        self.info.state.lock().unwrap().renders_steadily(swapchain, std::time::Instant::now())
    }

    unsafe fn destroy_swapchain(&self, swapchain: vk::SwapchainKHR) {
        if crate::gpu2_present::is_pool(swapchain) {
            self.info.gpu2_unregister_pool(swapchain);
            return;
        }
        let _ = self.info.destroy_swapchain_khr(swapchain, None);
    }

    unsafe fn set_hdr_metadata(&self, swapchain: vk::SwapchainKHR, metadata: &vk::HdrMetadataEXT) {
        // The record notes it for the HDR verdict; the call itself is forwarded here, and only for a real
        // swapchain (the sink's pool handle is the layer's own).
        let _ = self.info.set_hdr_metadata_ext(&[swapchain], std::slice::from_ref(metadata));
        if crate::gpu2_present::is_pool(swapchain) {
            return;
        }
        if let Some(hdr) = &self.hdr {
            // SAFETY: the real swapchain, the presenter's alone.
            unsafe { hdr.set_hdr_metadata(&[swapchain], std::slice::from_ref(metadata)) };
        }
    }

    unsafe fn free_delivery_commands(&self, device: &ash::Device) {
        self.info.gpu2_free_delivery_commands(device);
    }
}

#[cfg(target_arch = "x86_64")]
impl NeuralForgeDeviceInfo {
    /// Admits the finished-frame sink's pool images under `handle` (the layer's own swapchain handle for the pool):
    /// what `create_swapchain_khr` does for a real swapchain, less the driver (there is no swapchain behind it) and
    /// the surface (there is no window).
    fn gpu2_register_pool(&self, handle: vk::SwapchainKHR, images: &[vk::Image], info: &vk::SwapchainCreateInfoKHR) {
        let state = swapchain::SwapchainState {
            format: info.image_format,
            color_space: info.image_color_space,
            width: info.image_extent.width,
            height: info.image_extent.height,
            hdr_kind: swapchain::detect_hdr_kind(info.image_format, info.image_color_space),
            pass_through: false,
            image_usage: crate::gpu2_sink::USAGE,
            images: images.to_vec(),
            hdr: crate::hdr_verdict::Facts::new(info.image_format, info.image_color_space, crate::hdr_verdict::Surface::Unknown),
            hdr_text: String::new(),
        };
        let mut layer_state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // A handle stands for one pool at a time: when it is re-admitted for the session's new live generation, the
        // previous generation's images leave the tracker with the state they were admitted under.
        let mut tracker = self.tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(old) = layer_state.swapchains.get(&handle) {
            tracker.swapchain_images.retain(|i| !old.images.contains(i));
        }
        tracker.swapchain_images.extend(state.images.iter().copied());
        layer_state.swapchains.insert(handle, state);
        crate::log!(
            "[present2] the sink's pool is admitted as swapchain {handle:?}: {} images of {}x{}",
            layer_state.swapchains.get(&handle).map_or(0, |s| s.images.len()),
            info.image_extent.width,
            info.image_extent.height
        );
        crate::logging::flush();
    }

    /// Whether the game renders steadily, as its own presents say, for the frames delivered on `swapchain` from now on.
    fn note_game_steady(&self, swapchain: vk::SwapchainKHR, steady: bool) {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).game_steady.insert(swapchain, steady);
    }

    /// Forgets the sink's pool admitted under `handle` (its images leave the tracker with it).
    fn gpu2_unregister_pool(&self, handle: vk::SwapchainKHR) {
        crate::gpu2_present::unregister_pool(handle);
        let mut layer_state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        layer_state.warmup.remove(&handle);
        layer_state.game_steady.remove(&handle);
        if let Some(state) = layer_state.swapchains.remove(&handle) {
            self.tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner).swapchain_images.retain(|i| !state.images.contains(i));
        }
    }

    /// The waits a present of `present_info` waits on: the application's own where the layer submitted no relay (its
    /// batch already waited on them and its semaphore stands in for them), then the relay's, `capture::run`'s, the
    /// series' and the sharpening's. One list for the driver's present and for the sink's `Pool::finish`.
    fn combined_waits(
        &self,
        present_info: &vk::PresentInfoKHR,
        relay_semaphore: Option<vk::Semaphore>,
        wait_semaphore: Option<vk::Semaphore>,
        series_wait: Option<vk::Semaphore>,
        sharpened: Option<vk::Semaphore>,
    ) -> Vec<vk::Semaphore> {
        let mut combined: Vec<vk::Semaphore> = Vec::with_capacity(present_info.wait_semaphore_count as usize + 3);
        match relay_semaphore {
            Some(relay) => combined.push(relay),
            None if present_info.wait_semaphore_count > 0 && !present_info.p_wait_semaphores.is_null() => {
                // SAFETY: `p_wait_semaphores` is a valid slice of `wait_semaphore_count` elements per
                // `present_info`'s own contract, valid for this call's duration.
                combined.extend_from_slice(unsafe { std::slice::from_raw_parts(present_info.p_wait_semaphores, present_info.wait_semaphore_count as usize) });
            }
            None => {}
        }
        combined.extend(wait_semaphore);
        combined.extend(series_wait);
        combined.extend(sharpened);
        combined
    }

    /// The finished frame's delivery to the finished-frame sink's pool, where `vkQueuePresentKHR` would go: the pool
    /// records the image's release, ends this command buffer and submits it with `waits` (consumed once) and its
    /// ready signal, so the frame is ready for the consumer only after everything above wrote it. `number` is the
    /// game's present number of the frame.
    #[allow(clippy::too_many_arguments)]
    fn gpu2_pool_finish(&self, queue: vk::Queue, swapchain: vk::SwapchainKHR, index: u32, waits: &[vk::Semaphore], number: u64) -> vk::Result {
        let Some(pool) = crate::gpu2_present::pool(swapchain) else {
            return vk::Result::ERROR_UNKNOWN;
        };
        // One command buffer per pool image, on the family the queue was seen with: made once and reused. A buffer is
        // begun again for the next frame of its own image, which `Pool::acquire` only hands out after that image's own
        // submit finished (its fence signalled); reusing one buffer for every image would rest on a later fence of the
        // same queue happening to cover the earlier one.
        let family = self.queue_family(queue).unwrap_or(0);
        let mut kept = self.sink_cmd.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut cmds: Vec<vk::CommandBuffer> = kept.as_mut().map(|(_, c)| std::mem::take(c)).unwrap_or_default();
        if cmds.is_empty() {
            let made = (|| -> ash::prelude::VkResult<(vk::CommandPool, Vec<vk::CommandBuffer>)> {
                // SAFETY: the device is live and `family` is one of its queue families.
                // Resettable, so a buffer recorded from it can be recorded again by the next delivery of its image.
                let cp = unsafe {
                    self.device.create_command_pool(
                        &vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                        None,
                    )
                }?;
                let alloc = vk::CommandBufferAllocateInfo::default()
                    .command_pool(cp)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(crate::gpu2_sink::IMAGES as u32);
                // SAFETY: `cp` was just made and `alloc` names that many of its buffers.
                let cmds = unsafe { crate::loader_data::allocate_commands(&self.device, &alloc) }?;
                Ok((cp, cmds))
            })();
            let (cp, made_cmds) = match made {
                Ok(pair) => pair,
                Err(e) => return e,
            };
            cmds = made_cmds;
            *kept = Some((cp, Vec::new()));
        }
        let cmd = cmds[index as usize];
        if let Some((_, kept_cmds)) = kept.as_mut() {
            *kept_cmds = cmds;
        }
        // SAFETY: `cmd` is from `cp` of this device, recorded by the presenter thread alone.
        if let Err(e) =
            unsafe { self.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }
        {
            return e;
        }
        let values: Vec<(vk::Semaphore, u64)> = waits.iter().map(|&w| (w, 0)).collect();
        let finished =
            pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner).finish(index as usize, vk::ImageLayout::PRESENT_SRC_KHR, cmd, &values, number);
        drop(kept);
        let info = match finished {
            Ok(info) => info,
            Err(why) => {
                crate::log!("[present2] the sink did not take the frame: {why}");
                return vk::Result::ERROR_UNKNOWN;
            }
        };
        let taken = self.sink_frames.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if taken == 0 {
            crate::log!(
                "[present2] the sink took frame {} of game present {number} (ready value {}); the totals follow the presenter's Status line",
                info.index,
                info.ready_value
            );
        }
        vk::Result::SUCCESS
    }

    /// Gives back the sink's delivery command pool and its one buffer per image, once nothing is recorded into them.
    ///
    /// # Safety
    /// `device` is this record's device and no delivery is pending on it.
    unsafe fn gpu2_free_delivery_commands(&self, device: &ash::Device) {
        let mut kept = self.sink_cmd.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((pool, cmds)) = kept.take() {
            // SAFETY: `pool` is this device's and its buffers were submitted and finished.
            unsafe { device.destroy_command_pool(pool, None) };
            drop(cmds);
        }
    }

    /// Whether the second GPU is to show this swapchain itself, and with what: `Err(None)` when it is not asked for,
    /// `Err(Some(why))` when it is asked for and cannot be.
    fn gpu2_wanted(&self, info: &vk::SwapchainCreateInfoKHR) -> Result<Option<&'static neural_forge_protocol::ShmHeader>, Option<String>> {
        use crate::preupscale::offload;
        if !crate::layer_enabled()
            || !self.nvidia
            || self._loader_data.is_none()
            || !crate::ownership::eligible()
            || offload::Choice::current() == offload::Choice::Off
            || !swapchain::is_plausible_game_size(info.image_extent.width, info.image_extent.height)
        {
            return Err(None);
        }
        let header = {
            let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            state.shm.open();
            state.shm.header()
        };
        let Some(header) = header else { return Err(None) };
        if header.second_gpu_present.load(std::sync::atomic::Ordering::Relaxed) == 0 {
            if !header.second_gpu_present_line().is_empty() {
                header.set_second_gpu_present_line("");
            }
            return Err(None);
        }
        let say = |why: String| {
            let line = crate::gpu2_present::not_showing_line(&why);
            if header.second_gpu_present_line() != line {
                crate::log!("[present2] second GPU does not show the frames: {why}; the frames come back to the game's GPU as before");
                crate::logging::flush();
                header.set_second_gpu_present_line(&line);
            }
            Err(Some(why))
        };
        if let Some(why) = GPU2_GIVEN_UP.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone() {
            return say(format!("given up earlier ({why})"));
        }
        if offload::given_up() || matches!(offload::state(), offload::State::Stalled(_)) {
            return say("the second GPU was given up for this session".into());
        }
        // The finished-frame sink: the frames go to its consumer instead of a window, so no surface support is queried
        // on the second GPU, and a swapchain v1 cannot carry is refused here -- before anything is activated, with the
        // game's own window untouched. The finished-frame trial below is about the game's GPU, which the sink does not
        // touch, so it does not keep the sink from showing.
        let sink = crate::gpu2_sink::sink_path().is_some();
        if sink {
            if let Some(why) = crate::gpu2_sink::v1_refusal(info.image_format, info.image_color_space) {
                return say(why);
            }
        }
        // The finished frame's trial runs on the game's GPU, or kept the model there (`offload_trial`): the other GPU's
        // device is the offload's, and the game's GPU is the faster here.
        #[cfg(target_arch = "x86_64")]
        if !sink && crate::preupscale::offload_trial::finished_local() {
            // Never over the real refusal (the desktop's GPU and its fix): that one stays the Status line.
            if !crate::gpu2_present::trial_refusal_may_show(&header.second_gpu_present_line()) {
                return Err(Some(crate::gpu2_present::TRIAL_REFUSAL.into()));
            }
            return say(crate::gpu2_present::TRIAL_REFUSAL.into());
        }
        // Pass 1 on the finished frame puts every pass there (`placement::finished_frame_only`).
        if !crate::preupscale::placement::finished_frame_only(&header.placements()) {
            return say("Placement is not Finished frame for every pass".into());
        }
        if self.gpu2_signal.is_none() {
            return say("the layer has no queue of its own on the game's device".into());
        }
        if self.instance.is_none() {
            return say("the game's instance is unknown".into());
        }
        Ok(Some(header))
    }

    /// The shower of this record: the finished-frame path on its device, driven as a game's loader would drive it.
    // Only the rig's sink test calls it until slice 4 reads the environment and hands the sink to a real second GPU.
    #[allow(dead_code)]
    pub(crate) fn into_shower(self) -> Box<dyn crate::gpu2_present::Shower> {
        Box::new(HostShower { info: self, hdr: None })
    }

    /// The second GPU's side for this device: the one there is, or made now from the device `preupscale::offload` made.
    fn gpu2_host(&self, header: Option<&'static neural_forge_protocol::ShmHeader>) -> Result<Arc<crate::gpu2_present::Second>, String> {
        let game = self.device.handle();
        // Made with the registry unlocked (`Hosts::get_or_make`): the teardown of a half-made record asks the registry
        // itself (`destroy_private_resources`).
        GPU2_HOSTS.get_or_make(game, || self.gpu2_make_host(header))
    }

    /// Makes the second GPU's side for this device from the device `preupscale::offload` made.
    fn gpu2_make_host(&self, header: Option<&'static neural_forge_protocol::ShmHeader>) -> Result<(Arc<crate::gpu2_present::Second>, Gpu2Device), String> {
        use crate::preupscale::offload;
        let game = self.device.handle();
        let instance = self.instance.clone().ok_or("the game's instance is unknown")?;
        let off = match offload::take(game) {
            Some(Ok(off)) => off,
            Some(Err(why)) => return Err(why),
            None => return Err("no device on the second GPU is free for it (none was made, or the round trip uses it)".into()),
        };
        let refuse = |off: offload::Offload, why: &str| {
            offload::give_back(game, off, false);
            Err(why.to_string())
        };
        if off.standin {
            return refuse(off, "the stand-in copy runs on the second GPU, not the network");
        }
        let Some((family, index)) = off.present else {
            return refuse(off, "the second GPU's device has no queue for a swapchain (no VK_KHR_swapchain or no graphics queue)");
        };
        // SAFETY: the next layer's gipa for the game's instance.
        let Some(surface) = (unsafe { crate::gpu2_present::SurfaceFns::load(off.setup.gipa, off.setup.instance) }) else {
            return refuse(off, "the instance has no VK_KHR_surface queries");
        };
        let handle = off.device.handle();
        // The second device's record takes these as a game's device's does.
        crate::note_native(handle, off.setup);
        if off.import {
            crate::note_external_memory_host(handle);
        }
        let info = Self::make(
            Some(instance.clone()),
            SurfaceQueries { caps: self.surface_caps, formats: self.surface_formats },
            off.physical,
            Arc::new(off.device.clone()),
            off.gdpa,
            None,
            true,
        );
        // Its present queue, taken through the record's hook, which learns the queue's family as from a game.
        let queue = match info.get_device_queue(family, index) {
            LayerResult::Handled(q) => q,
            // SAFETY: a queue the device was made with.
            LayerResult::Unhandled => unsafe { off.device.get_device_queue(family, index) },
        };
        // SAFETY: the queue just taken from below the loader.
        if queue == vk::Queue::null() || unsafe { crate::loader_data::initialize_queue(handle, queue) }.is_err() {
            drop(info);
            // SAFETY: nothing of the record was used.
            unsafe { destroy_private_resources(handle) };
            return refuse(off, "the second GPU's present queue could not be taken");
        }
        let hdr = off.hdr_metadata.then(|| ash::ext::hdr_metadata::Device::new(&instance, &off.device));
        let sink = crate::gpu2_sink::sink_path().is_some();
        let upload = info.gpu2_copy;
        let mut second = crate::gpu2_present::Second::new(
            off.device.clone(),
            (*instance).clone(),
            off.physical,
            queue,
            family,
            surface,
            Box::new(HostShower { info, hdr }),
            off.name.clone(),
            off.import,
            off.present_id,
            sink,
            header,
        );
        second.upload = upload;
        let second = Arc::new(second);
        crate::log!("[present2] {} is set up to show the game's frames itself (queue family {family}); the network runs there on the finished frame", off.name);
        crate::logging::flush();
        Ok((second, Gpu2Device(off)))
    }

    /// The layer's own queue on the game's device, given by a test.
    #[cfg(test)]
    pub(crate) fn set_gpu2_signal(&mut self, signal: crate::gpu2_present::Signal) {
        self.gpu2_signal = Some(signal);
    }

    /// Destroys a window swapchain [`Self::gpu2_window`] made (null: none).
    ///
    /// # Safety
    /// `window` is this device's and nothing uses it any more.
    unsafe fn gpu2_destroy_window(&self, window: vk::SwapchainKHR) {
        if let Some(instance) = &self.instance {
            // SAFETY: forwarded; stalled work on this window is retained by the device record.
            unsafe { gpu2_destroy_window(&self.device, instance, window) };
        }
    }

    /// The game's own window: a real swapchain of the game's device on the game's surface, with one black frame shown
    /// in it at the first present. The sink takes every present to its consumer, so the window would never get a
    /// buffer of its own -- and a Wayland window without one has no keyboard and no mouse. One frame, then nothing more.
    ///
    /// # Safety
    /// `info` is the game's valid create info for this device. `old_window` is the window swapchain the predecessor
    /// made on the same surface (null for the first): the new swapchain names it as its `oldSwapchain`, and the
    /// caller destroys it once the new one is made.
    pub(crate) unsafe fn gpu2_window(&self, info: &vk::SwapchainCreateInfoKHR, old_window: vk::SwapchainKHR) -> Result<vk::SwapchainKHR, String> {
        let Some(next) = self.next_create_swapchain_khr else {
            return Err("the game's device has no swapchain creation below the layer".into());
        };
        let device = self.device.handle();
        let ci = vk::SwapchainCreateInfoKHR::default()
            .surface(info.surface)
            .min_image_count(info.min_image_count.max(2))
            .image_format(info.image_format)
            .image_color_space(info.image_color_space)
            .image_extent(info.image_extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(info.pre_transform)
            .composite_alpha(info.composite_alpha)
            .present_mode(vk::PresentModeKHR::FIFO)
            .clipped(info.clipped != vk::FALSE)
            .old_swapchain(old_window);
        // SAFETY: the game's live device and the game's own create info's fields.
        let mut made = vk::SwapchainKHR::null();
        // SAFETY: the game's live device, the game's create info's fields, and `made` this call's.
        let r = unsafe { next(device, &ci, std::ptr::null(), &mut made) };
        if r != vk::Result::SUCCESS {
            return Err(format!("the window's swapchain could not be made ({r:?})"));
        }
        Ok(made)
    }

    /// Show the window's single frame on the application's present queue, inside its externally synchronized
    /// vkQueuePresentKHR call. No extra graphics queue runs beside DLSS; the compute-only acquire queue is never
    /// asked to present. The clear and present use the same family, so no queue-family ownership transfer is needed.
    ///
    /// # Safety
    /// `sc` is a live window swapchain on this device; `queue` is externally synchronized and belongs to `family`.
    pub(crate) unsafe fn gpu2_show_window(
        &self,
        sc: vk::SwapchainKHR,
        surface_handle: vk::SurfaceKHR,
        queue: vk::Queue,
        family: u32,
    ) -> Result<bool, crate::gpu2_present::WindowError> {
        use crate::gpu2_present::WindowError::Unsupported;
        let instance = self.instance.as_ref().ok_or(Unsupported("the game's instance is unknown"))?;
        let gipa = self.gipa.ok_or(Unsupported("the game's instance's entry is unknown"))?;
        // SAFETY: stored next-layer entry of this live instance.
        let surface = unsafe { crate::gpu2_present::SurfaceFns::load(gipa, instance.handle()) }.ok_or(Unsupported("the instance has no surface queries"))?;
        let mut supported = vk::FALSE;
        unsafe { (surface.support)(self.physical_device, family, surface_handle, &mut supported) }.result()?;
        if supported == vk::FALSE {
            return Err(Unsupported("the game's present queue does not present to its surface"));
        }
        let families = unsafe { instance.get_physical_device_queue_family_properties(self.physical_device) };
        if !window_clear_family(&families, family) {
            return Err(Unsupported("the game's present queue cannot clear the window image (graphics or compute is required)"));
        }
        let fns = ash::khr::swapchain::Device::new(instance, &self.device);
        // SAFETY: the swapchain just made, on the game's device; every object below is this call's.
        let mut frame = WindowFrame { swapchain: sc, ..WindowFrame::default() };
        let shown = (|| -> Result<bool, vk::Result> {
            // SAFETY: the game's live device.
            frame.acquire = unsafe { self.device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
            // Before the acquire: older validation layers (1.3.275) know no image to acquire until they are asked for.
            let images = fns.get_swapchain_images(sc)?;
            let (index, suboptimal) = fns.acquire_next_image(sc, crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64, vk::Semaphore::null(), frame.acquire)?;
            frame.pending = Some(frame.acquire);
            // SAFETY: this call owns the acquire fence; a failed wait leaves it pending.
            unsafe { frame.wait(&self.device) }?;
            // SAFETY: `family` presents to this surface, so it is a family of this device.
            frame.pool = unsafe {
                self.device
                    .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::TRANSIENT), None)
            }?;
            let cmds = crate::loader_data::allocate_commands(
                &self.device,
                &vk::CommandBufferAllocateInfo::default().command_pool(frame.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )?;
            let cmd = cmds[0];
            // SAFETY: `cmd` is from `pool` of this device's family.
            let image = images[index as usize];
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(0)
                .level_count(1)
                .base_array_layer(0)
                .layer_count(1);
            let barrier = |old: vk::ImageLayout, new: vk::ImageLayout, read: vk::AccessFlags, write: vk::AccessFlags| {
                vk::ImageMemoryBarrier::default()
                    .old_layout(old)
                    .new_layout(new)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(range)
                    .src_access_mask(read)
                    .dst_access_mask(write)
            };
            unsafe {
                self.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier(vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE)],
                );
                let black = vk::ClearColorValue { float32: [0.0f32; 4] };
                self.device.cmd_clear_color_image(cmd, image, vk::ImageLayout::GENERAL, &black, &[range]);
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    // The clear is a transfer write (vkCmdClearColorImage), not an attachment write: the source
                    // access is what the transfer stage supports.
                    &[barrier(vk::ImageLayout::GENERAL, vk::ImageLayout::PRESENT_SRC_KHR, vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::empty())],
                );
                self.device.end_command_buffer(cmd)?;
                // SAFETY: the game's live device.
                frame.submit = self.device.create_fence(&vk::FenceCreateInfo::default(), None)?;
                self.device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], frame.submit)?;
                frame.pending = Some(frame.submit);
                // The present is ordered after the clear: the clear's fence is waited for first.
                frame.wait(&self.device)?;
                let presented = fns.queue_present(queue, &vk::PresentInfoKHR::default().swapchains(&[sc]).image_indices(&[index]))?;
                Ok(suboptimal || presented)
            }
        })();
        // SAFETY: finish frees only unsubmitted/completed resources. A failed wait transfers the entire frame to
        // teardown, including the window if it is destroyed before completion. No device/queue idle wait here.
        unsafe { frame.finish(&self.device, &mut self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).gpu2_window_frames) };
        shown.map_err(Into::into)
    }

    /// The game's `vkCreateSwapchainKHR` when the second GPU may show the swapchain: `Some` with the layer's own
    /// swapchain; `None` for the game's own as always (not asked for, or not possible: said in the log and Status),
    /// with `info.oldSwapchain` then cleared if it was the layer's.
    fn gpu2_create_swapchain(&self, info: &mut vk::SwapchainCreateInfoKHR) -> Option<vk::SwapchainKHR> {
        let old = crate::gpu2_present::lookup(info.old_swapchain);
        let wanted = self.gpu2_wanted(info).and_then(|header| {
            // Before the second GPU's device is taken: the round trip keeps it when the mode cannot start here.
            match crate::gpu2_present::early_refusal(info.old_swapchain != vk::SwapchainKHR::null(), old.is_some()) {
                Some(why) => {
                    let line = crate::gpu2_present::not_showing_line(why);
                    if let Some(h) = header.filter(|h| h.second_gpu_present_line() != line) {
                        crate::log!("[present2] {line}; the frames come back to the game's GPU as before");
                        crate::logging::flush();
                        h.set_second_gpu_present_line(&line);
                    }
                    Err(Some(why.to_string()))
                }
                None => Ok(header),
            }
        });
        let made = match wanted {
            Ok(header) => self.gpu2_host(header).and_then(|second| {
                let game = crate::gpu2_present::GameDevice {
                    device: &self.device,
                    instance: self.instance.as_deref().expect("checked by gpu2_wanted"),
                    physical: self.physical_device,
                    signal: self.gpu2_signal.clone().expect("checked by gpu2_wanted"),
                    copy: self.gpu2_copy,
                    import: self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).external_memory_host,
                };
                // A swapchain of the layer's still on this surface that the game did not name as the old one.
                for other in crate::gpu2_present::on_surface(info.surface) {
                    if old.as_ref().is_none_or(|o| !Arc::ptr_eq(o, &other)) {
                        other.release_second();
                    }
                }
                // SAFETY: the game's create info for this device; the second device's queue is idle (one swapchain).
                unsafe { crate::gpu2_present::Virtual::create(&game, &second, info, old.as_ref()) }.inspect_err(|why| {
                    let line = crate::gpu2_present::not_showing_line(why);
                    // The log has the whole reason (the Status line keeps what fits).
                    crate::log!("[present2] second GPU does not show the frames: {why}; the game gets a swapchain of its own GPU");
                    crate::logging::flush();
                    if let Some(h) = header {
                        h.set_second_gpu_present_line(&line);
                    }
                })
            }),
            Err(None) => Err(String::new()),
            Err(Some(why)) => Err(why),
        };
        match made {
            Ok(swapchain) => {
                // The sink takes every present to its consumer, so the game's window would never get a buffer of its
                // own: it gets one frame of a swapchain of the game's device here, and nothing more.
                #[cfg(target_arch = "x86_64")]
                if crate::gpu2_sink::sink_path().is_some() {
                    if let (Some(query), Some(v)) = (self.surface_caps, crate::gpu2_present::lookup(swapchain)) {
                        // SAFETY: the next layer's query; the game makes its swapchain on a live surface.
                        unsafe { v.check_window(query, self.physical_device) };
                    }
                    // The game recreated its swapchain: its window's old swapchain is still alive on the surface,
                    // so the new one names it as `oldSwapchain` and it is destroyed once the new one is made.
                    let old_window = old.as_ref().map_or(vk::SwapchainKHR::null(), |o| o.take_window());
                    // The window of a swapchain the game did not name as the old one goes first: a surface has one.
                    for other in crate::gpu2_present::on_surface(info.surface) {
                        // SAFETY: the window swapchain is this device's and its one present is long done.
                        unsafe { self.gpu2_destroy_window(other.take_window()) };
                    }
                    // SAFETY: the game's create info for this device.
                    match unsafe { self.gpu2_window(info, old_window) } {
                        Ok(sc) => {
                            if let Some(v) = crate::gpu2_present::lookup(swapchain) {
                                // SAFETY: `sc` is a real swapchain of the game's device for this surface.
                                unsafe { v.set_window(sc) };
                            }
                        }
                        Err(why) => {
                            crate::log!("[present2] the game's window keeps no frame of its own: {why}");
                            crate::logging::flush();
                        }
                    }
                    // SAFETY: the predecessor's window swapchain on the game's device, which the new one named as its
                    // old one (or the new one failed, and nothing shows this one's surface any more).
                    unsafe { self.gpu2_destroy_window(old_window) };
                }
                Some(swapchain)
            }
            Err(_) => {
                // The game's own swapchain, on a surface nothing of the layer's holds any more.
                let held = crate::gpu2_present::on_surface(info.surface);
                for v in &held {
                    v.release_second();
                    // SAFETY: as above; the game's own swapchain cannot be made while the sink's window holds the surface.
                    unsafe { self.gpu2_destroy_window(v.take_window()) };
                }
                if old.is_some() {
                    info.old_swapchain = vk::SwapchainKHR::null();
                }
                // The second GPU's device goes back whenever it shows nothing any more (also when the very first
                // swapchain was refused): the round trip, or a later game start, can then take it.
                if let Some((second, device)) = GPU2_HOSTS.take_if_idle(self.device.handle()) {
                    // SAFETY: inside the game's vkCreateSwapchainKHR; its presents are not concurrent with it.
                    unsafe { gpu2_teardown(self.device.handle(), second, device) };
                }
                None
            }
        }
    }

    /// The game's present where every swapchain of it is the layer's: handed to the second GPU. `None`: none is.
    fn gpu2_present(&self, queue: vk::Queue, present_info: &vk::PresentInfoKHR) -> Option<ash::prelude::VkResult<()>> {
        if !crate::gpu2_present::any() || present_info.swapchain_count == 0 || present_info.p_swapchains.is_null() || present_info.p_image_indices.is_null() {
            return None;
        }
        let n = present_info.swapchain_count as usize;
        // SAFETY: the present info's parallel arrays, valid for the call.
        let (swapchains, indices) =
            unsafe { (std::slice::from_raw_parts(present_info.p_swapchains, n), std::slice::from_raw_parts(present_info.p_image_indices, n)) };
        let virtuals: Vec<_> = swapchains.iter().map(|&s| crate::gpu2_present::lookup(s)).collect();
        if virtuals.iter().all(Option::is_none) {
            return None;
        }
        crate::ownership::note_present();
        // SAFETY: as above.
        let waits: &[vk::Semaphore] = if present_info.wait_semaphore_count == 0 || present_info.p_wait_semaphores.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(present_info.p_wait_semaphores, present_info.wait_semaphore_count as usize) }
        };
        // The present's fences (`VK_EXT_swapchain_maintenance1`), one per swapchain.
        let mut fences: &[vk::Fence] = &[];
        let mut node = present_info.p_next.cast::<vk::BaseInStructure>();
        while !node.is_null() {
            // SAFETY: the application's chain: every struct starts with its type and the next pointer.
            unsafe {
                if (*node).s_type == vk::StructureType::SWAPCHAIN_PRESENT_FENCE_INFO_EXT {
                    let f = &*node.cast::<vk::SwapchainPresentFenceInfoEXT>();
                    if f.swapchain_count as usize == n && !f.p_fences.is_null() {
                        fences = std::slice::from_raw_parts(f.p_fences, n);
                    }
                }
                node = (*node).p_next;
            }
        }
        if virtuals.iter().any(Option::is_none) {
            // Never seen: a present of the layer's swapchain together with one of the game's own. The layer's are
            // skipped, the present goes on untouched for the rest (the driver refuses the handles it does not know).
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate::log!("[present2] a present names the second GPU's swapchain together with another: not supported, its frames are not shown");
            }
            for (v, &i) in virtuals.iter().zip(indices) {
                if let Some(v) = v {
                    v.release(&[i]);
                }
            }
            return Some(Err(vk::Result::ERROR_OUT_OF_DATE_KHR));
        }
        let family = self.queue_family(queue);
        let mut worst = vk::Result::SUCCESS;
        for (k, (v, &index)) in virtuals.iter().zip(indices).enumerate() {
            let v = v.as_ref().expect("all are the layer's");
            if let Some(query) = self.surface_caps {
                // SAFETY: the next layer's query for the device the surface is used with.
                unsafe { v.check_window(query, self.physical_device) };
            }
            if let Some(family) = family {
                v.show_window(|window| {
                    // SAFETY: inside the application's externally synchronized present, on its own queue.
                    unsafe { self.gpu2_show_window(window, v.surface, queue, family) }
                });
            }
            // SAFETY: the game's present queue, synchronized by the game for this call; its waits go with the first copy.
            let r = unsafe { v.present(queue, family, index, if k == 0 { waits } else { &[] }, fences.get(k).copied().unwrap_or_default()) };
            if !present_info.p_results.is_null() {
                // SAFETY: the application's results array, one per swapchain.
                unsafe { *present_info.p_results.add(k) = r };
            }
            if r != vk::Result::SUCCESS && (worst == vk::Result::SUCCESS || worst == vk::Result::SUBOPTIMAL_KHR) {
                worst = r;
            }
        }
        Some(worst.result())
    }
}

impl DeviceInfo for NeuralForgeDeviceInfo {
    type HooksType = Self;
    type HooksRefType<'a> = &'a Self;

    fn hooked_commands() -> &'static [VulkanCommand] {
        &[
            VulkanCommand::CreateSwapchainKhr,
            VulkanCommand::DestroySwapchainKhr,
            VulkanCommand::QueuePresentKhr,
            VulkanCommand::GetDeviceQueue,
            VulkanCommand::GetDeviceQueue2,
            VulkanCommand::CmdCopyImage,
            VulkanCommand::CmdBlitImage,
            VulkanCommand::CmdPipelineBarrier,
            VulkanCommand::CmdPipelineBarrier2,
            VulkanCommand::CreateImage,
            VulkanCommand::DestroyImage,
            VulkanCommand::BeginCommandBuffer,
            VulkanCommand::FreeCommandBuffers,
            VulkanCommand::AllocateCommandBuffers,
            VulkanCommand::ResetCommandBuffer,
            VulkanCommand::ResetCommandPool,
            VulkanCommand::DestroyCommandPool,
            VulkanCommand::CmdExecuteCommands,
            VulkanCommand::QueueSubmit,
            VulkanCommand::QueueSubmit2,
            // Forwarded untouched but on the queue the network shares, where they are locked (`crate::shared_queue`).
            VulkanCommand::QueueWaitIdle,
            VulkanCommand::DeviceWaitIdle,
            VulkanCommand::QueueBindSparse,
            VulkanCommand::QueueBeginDebugUtilsLabelExt,
            VulkanCommand::QueueEndDebugUtilsLabelExt,
            VulkanCommand::QueueInsertDebugUtilsLabelExt,
            // Forwarded untouched; the first metadata per swapchain is logged with what its colour space says (#51).
            VulkanCommand::SetHdrMetadataExt,
        ]
    }

    fn hooks(&self) -> Self::HooksRefType<'_> {
        self
    }
}

impl DeviceHooks for NeuralForgeDeviceInfo {
    fn create_swapchain_khr(
        &self,
        create_info: &vk::SwapchainCreateInfoKHR,
        allocator: Option<&vk::AllocationCallbacks>,
    ) -> LayerResult<ash::prelude::VkResult<vk::SwapchainKHR>> {
        // No `VK_KHR_swapchain` on this device -- see `resolve()`'s doc comment. An app
        // that enabled the extension would never let this be `None`; let the framework's
        // own next-in-chain dispatch handle it exactly as if we weren't here.
        let Some(next_create) = self.next_create_swapchain_khr else {
            return LayerResult::Unhandled;
        };
        // The second GPU shows this swapchain itself (`crate::gpu2_present`): the game gets one the layer owns. Else
        // its own, as always (its `oldSwapchain` cleared when that was the layer's).
        #[cfg(target_arch = "x86_64")]
        let mut own_info = *create_info;
        #[cfg(target_arch = "x86_64")]
        let create_info = {
            if let Some(swapchain) = self.gpu2_create_swapchain(&mut own_info) {
                return LayerResult::Handled(Ok(swapchain));
            }
            &own_info
        };
        if crate::layer_enabled()
            && !crate::ownership::eligible()
            && swapchain::is_plausible_game_size(create_info.image_extent.width, create_info.image_extent.height)
        {
            crate::ownership::note_excluded_swapchain(create_info.image_extent.width, create_info.image_extent.height);
        }
        let eligible = crate::layer_enabled()
            && (self.nvidia || self.amd)
            && crate::ownership::eligible()
            && swapchain::is_supported_format(create_info.image_format, create_info.image_color_space)
            && create_info.image_extent.width <= neural_forge_protocol::MAX_W
            && create_info.image_extent.height <= neural_forge_protocol::MAX_H
            && swapchain::is_plausible_game_size(create_info.image_extent.width, create_info.image_extent.height);
        let adjusted = if eligible {
            self.instance
                .as_deref()
                .and_then(|instance| self.surface_caps.and_then(|query| crate::surface_usage::prepare(instance, query, self.physical_device, create_info)))
        } else {
            None
        };
        let pass_through = adjusted.is_none();
        if pass_through && eligible {
            // Distinguishes *why* `prepare` returned `None`: `!candidate` means the
            // swapchain has an extension in `pNext`, non-empty `flags`, more than one
            // array layer, or an exotic present mode (most commonly `pNext` carrying
            // `VkSurfaceFullScreenExclusiveInfoEXT` under exclusive fullscreen) --
            // `prepare` never even queried surface capabilities in that case. `false`
            // means `candidate` passed but the surface itself doesn't support adding
            // TRANSFER_SRC/TRANSFER_DST, or the format/extent/sample-count combination
            // doesn't survive `vkGetPhysicalDeviceImageFormatProperties` with the
            // enlarged usage -- a real surface limitation, not a display-mode artifact.
            // When `candidate` itself rejected it, narrow down which check: `pNext`'s
            // leading `sType` (every `pNext` struct starts with `{sType, pNext}` per
            // the Vulkan spec, so reading it through `VkBaseInStructure` is valid for
            // any real extension struct), `flags`, and `image_array_layers` are each
            // reported directly instead of collapsing them into one boolean, since a
            // display-mode fix (e.g. leaving exclusive fullscreen, which is what adds
            // `VkSurfaceFullScreenExclusiveInfoEXT` to `pNext`) only helps if `pNext`
            // is actually the one that's non-null here.
            let p_next_type = (!create_info.p_next.is_null()).then(|| {
                // SAFETY: a non-null `pNext` on a `VkSwapchainCreateInfoKHR` the
                // application already passed to a real `vkCreateSwapchainKHR` call
                // must point at a valid extension struct, which per spec always
                // begins with `VkStructureType sType`.
                unsafe { (*create_info.p_next.cast::<vk::BaseInStructure>()).s_type }
            });
            crate::log!(
                "[layer] capture admission declined for {}x{} fmt={:?} usage={:?} present_mode={:?} extended_semantics={} p_next_type={:?} flags={:?} array_layers={}",
                create_info.image_extent.width,
                create_info.image_extent.height,
                create_info.image_format,
                create_info.image_usage,
                create_info.present_mode,
                !crate::surface_usage::candidate(create_info),
                p_next_type,
                create_info.flags,
                create_info.image_array_layers
            );
        }
        let mut swapchain = vk::SwapchainKHR::null();
        let alloc_ptr = allocator.map_or(std::ptr::null(), std::ptr::from_ref);
        // SAFETY: only image_usage changes in a private copy with verified support.
        let mut result = unsafe { next_create(self.device.handle(), adjusted.as_ref().unwrap_or(create_info), alloc_ptr, &mut swapchain) };
        // The usage the swapchain actually ends up with -- the enlarged one only if the
        // adjusted creation was the one that succeeded.
        let mut image_usage = adjusted.as_ref().unwrap_or(create_info).image_usage;
        let mut pass_through = pass_through;
        if result != vk::Result::SUCCESS && adjusted.is_some() {
            // The enlarged usage was rejected even though the surface and the format
            // both claimed to support it. Admission is a best-effort enhancement and
            // must never be the reason a game loses its swapchain, so the application's
            // own unmodified creation is tried once more -- with `oldSwapchain` cleared,
            // because the failed attempt above already retired it and passing a retired
            // handle again is invalid. This frame (and this swapchain) simply go
            // un-enhanced, which is the same outcome as declining admission outright.
            let mut fallback = *create_info;
            fallback.old_swapchain = vk::SwapchainKHR::null();
            crate::log!(
                "[layer] adjusted swapchain creation failed ({result:?}); retrying with the application's own usage -- \
                 this swapchain will be pass-through"
            );
            crate::logging::flush();
            swapchain = vk::SwapchainKHR::null();
            // SAFETY: `fallback` is the application's own create info with a cleared
            // `oldSwapchain`; the chain it carries is untouched and still valid.
            result = unsafe { next_create(self.device.handle(), &fallback, alloc_ptr, &mut swapchain) };
            pass_through = true;
            image_usage = fallback.image_usage;
        }
        if result != vk::Result::SUCCESS {
            return LayerResult::Handled(Err(result));
        }
        // The retired swapchain's primary claim (if it holds it) goes to its replacement. Also after the
        // fallback creation above, which cleared `oldSwapchain`: the first attempt already retired it.
        succeed_primary(self.device.handle(), create_info.old_swapchain, swapchain, create_info.image_extent.width, create_info.image_extent.height);
        let hdr_kind = swapchain::detect_hdr_kind(create_info.image_format, create_info.image_color_space);
        // Cache even a pass-through swapchain's images. This lets the passive command
        // diagnostics identify a legal render-to-swapchain transfer without touching
        // the application's creation or recording path.
        let images = self.fetch_swapchain_images(swapchain);
        // The HDR verdict's facts, for a game's own swapchain: what its surface offered is asked once, here.
        let game_swapchain = (self.nvidia || self.amd)
            && crate::ownership::eligible()
            && swapchain::is_plausible_game_size(create_info.image_extent.width, create_info.image_extent.height);
        let surface = if game_swapchain {
            crate::hdr_verdict::surface_offers(self.surface_formats, self.physical_device, create_info.surface)
        } else {
            crate::hdr_verdict::Surface::Unknown
        };
        let hdr = crate::hdr_verdict::Facts::new(create_info.image_format, create_info.image_color_space, surface);
        let state = SwapchainState {
            format: create_info.image_format,
            color_space: create_info.image_color_space,
            width: create_info.image_extent.width,
            height: create_info.image_extent.height,
            hdr_kind,
            pass_through,
            image_usage,
            images,
            hdr_text: if game_swapchain { hdr.verdict() } else { String::new() },
            hdr,
        };
        crate::log!(
            "[layer] swapchain {:?} {}x{} fmt={:?} colour_space={:?} hdr={}{} pass_through={} images={}",
            swapchain,
            state.width,
            state.height,
            state.format,
            state.color_space,
            state.hdr_kind,
            if state.hdr_kind == neural_forge_protocol::enums::hdr_kind::PQ10 {
                if !crate::hdr_present::enabled() {
                    " (HDR10: untouched, NEURAL_FORGE_HDR_PRESENT=off)"
                } else if state.pass_through {
                    " (HDR10: untouched, not admitted)"
                } else {
                    " (HDR10: the network runs on an SDR-mapped copy)"
                }
            } else if swapchain::is_sdr_10bit(state.format, state.color_space) {
                if state.pass_through {
                    " (10-bit SDR: untouched, not admitted)"
                } else {
                    " (10-bit SDR: the network runs on its 8-bit picture)"
                }
            } else {
                ""
            },
            state.pass_through,
            state.images.len()
        );
        let mut layer_state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        self.tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner).swapchain_images.extend(state.images.iter().copied());
        if !state.hdr_text.is_empty() && state.hdr_text != layer_state.hdr_verdict_logged {
            crate::log!("[layer] HDR: {}", state.hdr_text);
            layer_state.hdr_verdict_logged.clone_from(&state.hdr_text);
        }
        layer_state.swapchains.insert(swapchain, state);
        // Explicit flush, same reasoning as `new()`'s -- a one-time-per-swapchain
        // milestone, not the per-frame hot path.
        crate::logging::flush();
        LayerResult::Handled(Ok(swapchain))
    }

    fn get_device_queue(&self, queue_family_index: u32, queue_index: u32) -> LayerResult<vk::Queue> {
        let Some(next) = self.next_get_device_queue else { return LayerResult::Unhandled };
        let mut queue = vk::Queue::null();
        // SAFETY: `next` was resolved from the next layer/driver's own proc-addr
        // table; `queue_family_index`/`queue_index` are the caller's own, forwarded
        // unchanged.
        unsafe { next(self.device.handle(), queue_family_index, queue_index, &mut queue) };
        if self.queue_families.write().unwrap_or_else(|e| e.into_inner()).insert(queue, queue_family_index).is_none() {
            crate::log!(
                "[queues] device {:#x}: the application took queue {queue_index} of family {queue_family_index} ({queue:?})",
                vk::Handle::as_raw(self.device.handle())
            );
        }
        LayerResult::Handled(queue)
    }

    fn get_device_queue2(&self, queue_info: &vk::DeviceQueueInfo2) -> LayerResult<vk::Queue> {
        let Some(next) = self.next_get_device_queue2 else { return LayerResult::Unhandled };
        let mut queue = vk::Queue::null();
        // SAFETY: `next` was resolved from the next layer/driver's own proc-addr
        // table; `queue_info` is valid for the duration of this call (handed to us by
        // the loader for exactly this call).
        unsafe { next(self.device.handle(), queue_info, &mut queue) };
        if self.queue_families.write().unwrap_or_else(|e| e.into_inner()).insert(queue, queue_info.queue_family_index).is_none() {
            crate::log!(
                "[queues] device {:#x}: the application took queue {} of family {} ({queue:?}, vkGetDeviceQueue2)",
                vk::Handle::as_raw(self.device.handle()),
                queue_info.queue_index,
                queue_info.queue_family_index
            );
        }
        LayerResult::Handled(queue)
    }

    fn cmd_copy_image(
        &self,
        command_buffer: vk::CommandBuffer,
        src: vk::Image,
        src_layout: vk::ImageLayout,
        dst: vk::Image,
        dst_layout: vk::ImageLayout,
        regions: &[vk::ImageCopy],
    ) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_transfer(command_buffer, "copy", Some((src, src_layout)), Some((dst, dst_layout)));
        if let Some(t) = self.preupscale.as_ref() {
            t.copy(command_buffer, src, dst);
        }
        self.observe_swapchain_write("copy", command_buffer, src, src_layout, dst, dst_layout, regions.len(), TapWrite::from_copy(regions));
        LayerResult::Unhandled
    }

    fn cmd_blit_image(
        &self,
        command_buffer: vk::CommandBuffer,
        src: vk::Image,
        src_layout: vk::ImageLayout,
        dst: vk::Image,
        dst_layout: vk::ImageLayout,
        regions: &[vk::ImageBlit],
        _filter: vk::Filter,
    ) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_transfer(command_buffer, "blit", Some((src, src_layout)), Some((dst, dst_layout)));
        self.observe_swapchain_write("blit", command_buffer, src, src_layout, dst, dst_layout, regions.len(), TapWrite::from_blit(regions));
        LayerResult::Unhandled
    }

    fn cmd_pipeline_barrier(
        &self,
        command_buffer: vk::CommandBuffer,
        src_stage: vk::PipelineStageFlags,
        dst_stage: vk::PipelineStageFlags,
        _dependency: vk::DependencyFlags,
        memory: &[vk::MemoryBarrier],
        buffers: &[vk::BufferMemoryBarrier],
        images: &[vk::ImageMemoryBarrier],
    ) -> LayerResult<()> {
        if crate::probe_ngx::enabled() {
            // Sync1 stage and access bits are the low bits of their sync2 counterparts.
            let (src_stage, dst_stage) = (u64::from(src_stage.as_raw()), u64::from(dst_stage.as_raw()));
            crate::probe_ngx::on_cmd_barriers(
                command_buffer,
                images.iter().map(|b| crate::probe_seq::ImageBarrier {
                    image: b.image,
                    old: b.old_layout,
                    new: b.new_layout,
                    src_stage,
                    src_access: u64::from(b.src_access_mask.as_raw()),
                    dst_stage,
                    dst_access: u64::from(b.dst_access_mask.as_raw()),
                    aspect: b.subresource_range.aspect_mask.as_raw(),
                }),
                memory.iter().map(|m| (src_stage, u64::from(m.src_access_mask.as_raw()), dst_stage, u64::from(m.dst_access_mask.as_raw()))),
                u32::try_from(buffers.len()).unwrap_or(u32::MAX),
            );
        }
        if let Some(t) = self.preupscale.as_ref().filter(|t| t.watching()) {
            let global =
                memory.iter().any(|m| crate::probe_seq::is_write(u64::from(m.src_access_mask.as_raw()))).then_some(crate::preupscale::Hazard::MemoryBarrier);
            t.barriers(command_buffer, images.iter().map(|b| crate::preupscale::ImageSync::from_barrier(b, src_stage, dst_stage)), global);
        }
        // No logging here: this fires for every barrier the game records, from every
        // recording thread; and no lock while the render tap has no source to track.
        if !barriers_tracked(&self.tap_sources, images.len()) {
            return LayerResult::Unhandled;
        }
        let mut tracker = self.tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for barrier in images {
            tracker.record_barrier(command_buffer, barrier.image, barrier.new_layout);
        }
        LayerResult::Unhandled
    }

    fn cmd_pipeline_barrier2(&self, command_buffer: vk::CommandBuffer, info: &vk::DependencyInfo) -> LayerResult<()> {
        // A buffer-only or memory-only barrier legally passes a zero count with a null
        // pointer, and `slice::from_raw_parts` must never see a null pointer even for an
        // empty slice (with debug assertions that is an immediate abort).
        if crate::probe_ngx::enabled() {
            let memory: &[vk::MemoryBarrier2] = if info.memory_barrier_count == 0 || info.p_memory_barriers.is_null() {
                &[]
            } else {
                // SAFETY: a non-null `pMemoryBarriers` holds `memoryBarrierCount` valid
                // structures for the duration of the application's call.
                unsafe { std::slice::from_raw_parts(info.p_memory_barriers, info.memory_barrier_count as usize) }
            };
            crate::probe_ngx::on_cmd_barriers(
                command_buffer,
                barrier2_images(info).unwrap_or(&[]).iter().map(|b| crate::probe_seq::ImageBarrier {
                    image: b.image,
                    old: b.old_layout,
                    new: b.new_layout,
                    src_stage: b.src_stage_mask.as_raw(),
                    src_access: b.src_access_mask.as_raw(),
                    dst_stage: b.dst_stage_mask.as_raw(),
                    dst_access: b.dst_access_mask.as_raw(),
                    aspect: b.subresource_range.aspect_mask.as_raw(),
                }),
                memory.iter().map(|m| (m.src_stage_mask.as_raw(), m.src_access_mask.as_raw(), m.dst_stage_mask.as_raw(), m.dst_access_mask.as_raw())),
                if info.p_buffer_memory_barriers.is_null() { 0 } else { info.buffer_memory_barrier_count },
            );
        }
        if let Some(t) = self.preupscale.as_ref().filter(|t| t.watching()) {
            t.barriers(command_buffer, barrier2_images(info).unwrap_or(&[]).iter().map(crate::preupscale::ImageSync::from_barrier2), dependency_global(info));
        }
        let Some(images) = barrier2_images(info) else { return LayerResult::Unhandled };
        if !barriers_tracked(&self.tap_sources, images.len()) {
            return LayerResult::Unhandled;
        }
        let mut tracker = self.tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for barrier in images {
            tracker.record_barrier(command_buffer, barrier.image, barrier.new_layout);
        }
        LayerResult::Unhandled
    }

    fn begin_command_buffer(&self, command_buffer: vk::CommandBuffer, begin_info: &vk::CommandBufferBeginInfo) -> LayerResult<ash::prelude::VkResult<()>> {
        crate::probe_ngx::on_begin_command_buffer(command_buffer, begin_info.flags);
        if let Some(t) = &self.preupscale {
            t.begin(command_buffer);
        }
        if let Some(i) = &self.inline {
            i.begin(command_buffer, begin_info.flags);
        }
        self.tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner).begin_recording(command_buffer);
        LayerResult::Unhandled
    }

    fn free_command_buffers(&self, command_pool: vk::CommandPool, command_buffers: &[vk::CommandBuffer]) -> LayerResult<()> {
        crate::probe_ngx::on_free_command_buffers(command_pool, command_buffers);
        if let Some(t) = &self.preupscale {
            t.free(command_buffers);
        }
        if let Some(i) = &self.inline {
            i.free(command_buffers);
        }
        self.tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner).free(command_pool, command_buffers);
        LayerResult::Unhandled
    }

    /// Created here (through the next layer) only to learn the pool's queue family, for the hold inside
    /// DLSS's buffer ([`crate::preupscale::inline::Inline::record_outcome`]); without it, untouched.
    fn create_command_pool(
        &self,
        create_info: &vk::CommandPoolCreateInfo,
        allocator: Option<&vk::AllocationCallbacks>,
    ) -> LayerResult<ash::prelude::VkResult<vk::CommandPool>> {
        let Some(i) = &self.inline else { return LayerResult::Unhandled };
        // SAFETY: the application's own create info and allocator, forwarded unchanged to the next layer.
        let result = unsafe { self.device.create_command_pool(create_info, allocator) };
        if let Ok(pool) = result {
            i.pool_created(pool, create_info.queue_family_index);
        }
        LayerResult::Handled(result)
    }

    /// Allocated here (through the next layer) only to learn the buffers' pool and level: a pool reset
    /// or destroyed resets or frees its buffers without naming them, for the render tap's recorded
    /// layouts, the hold inside DLSS's buffer ([`crate::preupscale::inline::Inline::reset_pool`]) and
    /// the pre-upscaler tracking ([`crate::preupscale::Tracking::reset_pool`]).
    fn allocate_command_buffers(&self, allocate_info: &vk::CommandBufferAllocateInfo) -> LayerResult<ash::prelude::VkResult<Vec<vk::CommandBuffer>>> {
        // SAFETY: the application's own allocate info, forwarded unchanged to the next layer.
        let result = unsafe { self.device.allocate_command_buffers(allocate_info) };
        if let Ok(cbs) = &result {
            if let Some(i) = &self.inline {
                i.allocated(allocate_info.command_pool, allocate_info.level, cbs);
            }
            if let Some(t) = &self.preupscale {
                t.allocated(allocate_info.command_pool, cbs);
            }
            self.tracker.lock().unwrap_or_else(|e| e.into_inner()).allocated(allocate_info.command_pool, cbs);
            crate::probe_ngx::on_allocate_command_buffers(allocate_info.command_pool, cbs);
        }
        LayerResult::Handled(result)
    }

    fn reset_command_buffer(&self, command_buffer: vk::CommandBuffer, _flags: vk::CommandBufferResetFlags) -> LayerResult<ash::prelude::VkResult<()>> {
        if let Some(i) = &self.inline {
            i.reset(command_buffer);
        }
        if let Some(t) = &self.preupscale {
            t.reset(command_buffer);
        }
        LayerResult::Unhandled
    }

    fn reset_command_pool(&self, command_pool: vk::CommandPool, _flags: vk::CommandPoolResetFlags) -> LayerResult<ash::prelude::VkResult<()>> {
        if let Some(i) = &self.inline {
            i.reset_pool(command_pool, false);
        }
        if let Some(t) = &self.preupscale {
            t.reset_pool(command_pool, false);
        }
        self.tracker.lock().unwrap_or_else(|e| e.into_inner()).reset_pool(command_pool, false);
        crate::probe_ngx::on_reset_command_pool(command_pool, false);
        LayerResult::Unhandled
    }

    fn destroy_command_pool(&self, command_pool: vk::CommandPool, _allocator: Option<&vk::AllocationCallbacks>) -> LayerResult<()> {
        if let Some(i) = &self.inline {
            i.reset_pool(command_pool, true);
        }
        if let Some(t) = &self.preupscale {
            t.reset_pool(command_pool, true);
        }
        self.tracker.lock().unwrap_or_else(|e| e.into_inner()).reset_pool(command_pool, true);
        crate::probe_ngx::on_reset_command_pool(command_pool, true);
        LayerResult::Unhandled
    }

    fn cmd_execute_commands(&self, command_buffer: vk::CommandBuffer, secondaries: &[vk::CommandBuffer]) -> LayerResult<()> {
        crate::probe_ngx::on_execute_commands(command_buffer, secondaries);
        if let Some(t) = &self.preupscale {
            t.execute(command_buffer, secondaries);
        }
        if let Some(i) = &self.inline {
            i.executed(command_buffer);
        }
        self.tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner).execute_secondary(command_buffer, secondaries);
        LayerResult::Unhandled
    }

    // The application's compute state, for the hold recorded into its buffer to put back
    // (`crate::preupscale::restore`): each notes the call and leaves it to the framework.

    fn cmd_bind_pipeline(&self, command_buffer: vk::CommandBuffer, bind_point: vk::PipelineBindPoint, pipeline: vk::Pipeline) -> LayerResult<()> {
        if let Some(i) = self.inline.as_ref().filter(|i| bind_point == vk::PipelineBindPoint::COMPUTE && i.restore.active()) {
            i.restore.with(command_buffer, |s| s.bind_compute(crate::preupscale::restore::Compute::Pipeline(pipeline)));
        }
        LayerResult::Unhandled
    }

    fn cmd_bind_descriptor_sets(
        &self,
        command_buffer: vk::CommandBuffer,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        first_set: u32,
        sets: &[vk::DescriptorSet],
        dynamic_offsets: &[u32],
    ) -> LayerResult<()> {
        if let Some(i) = self.inline.as_ref().filter(|i| bind_point == vk::PipelineBindPoint::COMPUTE && i.restore.active()) {
            let binding = crate::preupscale::restore::Binding::Sets { layout, first: first_set, sets: sets.to_vec(), dynamic: dynamic_offsets.to_vec() };
            i.restore.with(command_buffer, |s| s.bind(binding));
        }
        // Elsewhere they invalidate the offsets kept there (`restore::State::bind_other_sets`).
        else if let Some(i) = self.inline.as_ref() {
            i.restore.note_other(command_buffer, |s| s.bind_other_sets(bind_point));
        }
        LayerResult::Unhandled
    }

    fn cmd_push_constants(
        &self,
        command_buffer: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        stages: vk::ShaderStageFlags,
        offset: u32,
        values: &[u8],
    ) -> LayerResult<()> {
        if let Some(i) = self.inline.as_ref() {
            i.restore.note_push(command_buffer, stages, |s| s.push(layout, stages, offset, values));
        }
        LayerResult::Unhandled
    }

    fn cmd_push_descriptor_set_khr(
        &self,
        command_buffer: vk::CommandBuffer,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set: u32,
        writes: &[vk::WriteDescriptorSet],
    ) -> LayerResult<()> {
        if let Some(i) = self.inline.as_ref().filter(|i| bind_point == vk::PipelineBindPoint::COMPUTE && i.restore.active()) {
            // SAFETY: the application's writes, valid for this call.
            unsafe { i.restore.note_push_descriptor_set(command_buffer, layout, set, writes) };
        }
        LayerResult::Unhandled
    }

    fn cmd_push_descriptor_set_with_template_khr(
        &self,
        command_buffer: vk::CommandBuffer,
        template: vk::DescriptorUpdateTemplate,
        layout: vk::PipelineLayout,
        set: u32,
        data: *const std::ffi::c_void,
    ) -> LayerResult<()> {
        if let Some(i) = self.inline.as_ref().filter(|i| i.restore.active()) {
            // SAFETY: the application's data, valid for this call and of the template's size.
            unsafe { i.restore.push_template(command_buffer, template, layout, set, data) };
        }
        LayerResult::Unhandled
    }

    fn cmd_set_descriptor_buffer_offsets_ext(
        &self,
        command_buffer: vk::CommandBuffer,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        first_set: u32,
        buffer_indices: &[u32],
        offsets: &[vk::DeviceSize],
    ) -> LayerResult<()> {
        if let Some(i) = self.inline.as_ref().filter(|i| bind_point == vk::PipelineBindPoint::COMPUTE && i.restore.active()) {
            let binding =
                crate::preupscale::restore::Binding::Offsets { layout, first: first_set, indices: buffer_indices.to_vec(), offsets: offsets.to_vec() };
            i.restore.with(command_buffer, |s| s.bind(binding));
        }
        // Elsewhere too: the replay's buffer binding invalidates them (`restore::State::set_other_offsets`).
        else if let Some(i) = self.inline.as_ref() {
            i.restore.note_other(command_buffer, |s| s.set_other_offsets(bind_point, layout, first_set, buffer_indices, offsets));
        }
        LayerResult::Unhandled
    }

    fn cmd_bind_descriptor_buffers_ext(&self, command_buffer: vk::CommandBuffer, infos: &[vk::DescriptorBufferBindingInfoEXT]) -> LayerResult<()> {
        if let Some(i) = self.inline.as_ref() {
            i.restore.buffers_bound();
        }
        if let Some(i) = self.inline.as_ref().filter(|i| i.restore.active()) {
            // SAFETY: the application's binding infos, valid for this call.
            i.restore.with(command_buffer, |s| unsafe { s.bind_buffers(infos) });
        }
        LayerResult::Unhandled
    }

    fn cmd_bind_descriptor_buffer_embedded_samplers_ext(
        &self,
        command_buffer: vk::CommandBuffer,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set: u32,
    ) -> LayerResult<()> {
        if let Some(i) = self.inline.as_ref().filter(|i| bind_point == vk::PipelineBindPoint::COMPUTE && i.restore.active()) {
            i.restore.with(command_buffer, |s| s.bind(crate::preupscale::restore::Binding::Embedded { layout, set }));
        }
        LayerResult::Unhandled
    }

    /// Created here (through the next layer) to learn a push-descriptor template's data size.
    fn create_descriptor_update_template(
        &self,
        create_info: &vk::DescriptorUpdateTemplateCreateInfo,
        allocator: Option<&vk::AllocationCallbacks>,
    ) -> LayerResult<ash::prelude::VkResult<vk::DescriptorUpdateTemplate>> {
        let Some(i) = &self.inline else { return LayerResult::Unhandled };
        // SAFETY: the application's own create info and allocator, forwarded unchanged to the next layer.
        let result = unsafe { self.device.create_descriptor_update_template(create_info, allocator) };
        if let Ok(template) = result {
            i.restore.template_created(template, create_info);
        }
        LayerResult::Handled(result)
    }

    fn destroy_descriptor_update_template(&self, template: vk::DescriptorUpdateTemplate, _allocator: Option<&vk::AllocationCallbacks>) -> LayerResult<()> {
        if let Some(i) = &self.inline {
            i.restore.template_destroyed(template);
        }
        LayerResult::Unhandled
    }

    fn cmd_begin_conditional_rendering_ext(&self, command_buffer: vk::CommandBuffer, _info: &vk::ConditionalRenderingBeginInfoEXT) -> LayerResult<()> {
        if let Some(i) = self.inline.as_ref().filter(|i| i.restore.active()) {
            i.restore.with(command_buffer, |s| s.conditional(true));
        }
        LayerResult::Unhandled
    }

    fn cmd_end_conditional_rendering_ext(&self, command_buffer: vk::CommandBuffer) -> LayerResult<()> {
        if let Some(i) = self.inline.as_ref().filter(|i| i.restore.active()) {
            i.restore.with(command_buffer, |s| s.conditional(false));
        }
        LayerResult::Unhandled
    }

    fn queue_wait_idle(&self, queue: vk::Queue) -> LayerResult<ash::prelude::VkResult<()>> {
        let (Some(next), Some(_shared)) = (self.next_queue_wait_idle, crate::shared_queue::guard_if(self.shared_queue, queue)) else {
            return LayerResult::Unhandled;
        };
        // SAFETY: the application's own call, forwarded unchanged, under the shared queue's lock.
        LayerResult::Handled(unsafe { next(queue) }.result())
    }

    /// `vkDeviceWaitIdle` needs every queue of the device externally synchronized: the shared one under its lock.
    fn device_wait_idle(&self) -> LayerResult<ash::prelude::VkResult<()>> {
        let Some((_, shared)) = self.shared_queue else { return LayerResult::Unhandled };
        let _shared = shared.guard();
        // SAFETY: the application's own call, forwarded unchanged to the next layer, under the shared queue's lock.
        LayerResult::Handled(unsafe { (self.device.fp_v1_0().device_wait_idle)(self.device.handle()) }.result())
    }

    fn queue_bind_sparse(&self, queue: vk::Queue, binds: &[vk::BindSparseInfo], fence: vk::Fence) -> LayerResult<ash::prelude::VkResult<()>> {
        let (Some(next), Some(_shared)) = (self.next_queue_bind_sparse, crate::shared_queue::guard_if(self.shared_queue, queue)) else {
            return LayerResult::Unhandled;
        };
        // SAFETY: as above; `binds` is the application's array.
        LayerResult::Handled(unsafe { next(queue, binds.len() as u32, binds.as_ptr(), fence) }.result())
    }

    fn queue_begin_debug_utils_label_ext(&self, queue: vk::Queue, label: &vk::DebugUtilsLabelEXT) -> LayerResult<()> {
        let (Some(next), Some(_shared)) = (self.next_queue_labels.0, crate::shared_queue::guard_if(self.shared_queue, queue)) else {
            return LayerResult::Unhandled;
        };
        // SAFETY: as above.
        unsafe { next(queue, label) };
        LayerResult::Handled(())
    }

    fn queue_end_debug_utils_label_ext(&self, queue: vk::Queue) -> LayerResult<()> {
        let (Some(next), Some(_shared)) = (self.next_queue_labels.1, crate::shared_queue::guard_if(self.shared_queue, queue)) else {
            return LayerResult::Unhandled;
        };
        // SAFETY: as above.
        unsafe { next(queue) };
        LayerResult::Handled(())
    }

    fn queue_insert_debug_utils_label_ext(&self, queue: vk::Queue, label: &vk::DebugUtilsLabelEXT) -> LayerResult<()> {
        let (Some(next), Some(_shared)) = (self.next_queue_labels.2, crate::shared_queue::guard_if(self.shared_queue, queue)) else {
            return LayerResult::Unhandled;
        };
        // SAFETY: as above.
        unsafe { next(queue, label) };
        LayerResult::Handled(())
    }

    fn queue_submit(&self, queue: vk::Queue, submits: &[vk::SubmitInfo], fence: vk::Fence) -> LayerResult<ash::prelude::VkResult<()>> {
        if crate::probe_ngx::enabled() {
            crate::probe_ngx::on_submit(
                queue,
                submits.iter().flat_map(|submit| {
                    if submit.command_buffer_count == 0 || submit.p_command_buffers.is_null() {
                        return [].iter().copied();
                    }
                    // SAFETY: as below.
                    unsafe { std::slice::from_raw_parts(submit.p_command_buffers, submit.command_buffer_count as usize) }.iter().copied()
                }),
            );
        }
        // SAFETY: `p_command_buffers` is valid for `command_buffer_count` elements for the
        // duration of the application's own `vkQueueSubmit` call.
        let buffers = || submits.iter().flat_map(|s| unsafe { preupscale_slice(s.p_command_buffers, s.command_buffer_count) }.iter().copied());
        self.log_launch_queues(queue, buffers());
        self.inline_prologue(queue, buffers());
        self.inline_check(buffers());
        let device = &self.device;
        if let Some(tracking) = self.preupscale.as_ref().filter(|t| t.armed()) {
            // SAFETY: as above.
            let cbs: Vec<Vec<vk::CommandBuffer>> =
                submits.iter().map(|s| unsafe { preupscale_slice(s.p_command_buffers, s.command_buffer_count) }.to_vec()).collect();
            let submit = |batches: &[crate::preupscale::Batch1], fence: vk::Fence| {
                let built = crate::preupscale::build1(batches);
                // SAFETY: `built` owns every array its infos point at and outlives the call; the
                // queue is the application's, externally synchronized for its `vkQueueSubmit`.
                // On the queue the network shares, only the call itself holds its lock: never another lock of the
                // layer's (the hold's state is taken around this), so the lock order is always the same.
                let _shared = crate::shared_queue::guard_if(self.shared_queue, queue);
                unsafe { (device.fp_v1_0().queue_submit)(queue, built.infos.len() as u32, built.infos.as_ptr(), fence) }
            };
            // SAFETY: `submits` is the application's own, valid for this call.
            let held = self.preupscale_submit(tracking, queue, &cbs, || unsafe { crate::preupscale::parse1(submits) }, fence, &submit);
            if let Some((result, accepted)) = held {
                self.inline_submitted(queue, accepted.iter().copied());
                self.commit_submitted(accepted);
                return LayerResult::Handled(result.result());
            }
        }
        // Forwarded by the layer itself, not the framework, so that the result is known: a
        // submission the next layer refused executed nothing, and must not advance tracked state.
        // SAFETY: the application's own arguments, passed on unchanged to the next layer.
        let result = {
            // The queue the network shares: the call alone under its lock.
            let _shared = crate::shared_queue::guard_if(self.shared_queue, queue);
            unsafe { (device.fp_v1_0().queue_submit)(queue, submits.len() as u32, submits.as_ptr(), fence) }
        };
        if result == vk::Result::SUCCESS {
            self.inline_submitted(queue, buffers());
            self.commit_submitted(buffers());
        }
        LayerResult::Handled(result.result())
    }

    fn queue_submit2(&self, queue: vk::Queue, submits: &[vk::SubmitInfo2], fence: vk::Fence) -> LayerResult<ash::prelude::VkResult<()>> {
        if crate::probe_ngx::enabled() {
            crate::probe_ngx::on_submit(
                queue,
                submits.iter().flat_map(|submit| {
                    if submit.command_buffer_info_count == 0 || submit.p_command_buffer_infos.is_null() {
                        return [].iter().map(cb_of);
                    }
                    // SAFETY: as below.
                    unsafe { std::slice::from_raw_parts(submit.p_command_buffer_infos, submit.command_buffer_info_count as usize) }.iter().map(cb_of)
                }),
            );
        }
        // SAFETY: `p_command_buffer_infos` is valid for `command_buffer_info_count` elements for
        // the duration of the application's own `vkQueueSubmit2` call.
        let buffers = || submits.iter().flat_map(|s| unsafe { preupscale_slice(s.p_command_buffer_infos, s.command_buffer_info_count) }.iter().map(cb_of));
        self.log_launch_queues(queue, buffers());
        self.inline_prologue(queue, buffers());
        self.inline_check(buffers());
        let Some(next) = self.next_queue_submit2 else {
            // Neither `vkQueueSubmit2` nor its KHR alias resolves below this layer, so no valid
            // application calls it. The framework forwards it and the result stays unseen, so
            // nothing is committed: the tracking only ever advances for a submission seen accepted.
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate::log!("[layer] vkQueueSubmit2 called on a device that does not resolve it below the layer; its submissions are not tracked");
                crate::logging::flush();
            }
            return LayerResult::Unhandled;
        };
        if let Some(tracking) = self.preupscale.as_ref().filter(|t| t.armed()) {
            let cbs: Vec<Vec<vk::CommandBuffer>> = submits
                .iter()
                // SAFETY: as above.
                .map(|s| unsafe { preupscale_slice(s.p_command_buffer_infos, s.command_buffer_info_count) }.iter().map(cb_of).collect())
                .collect();
            let submit = |batches: &[crate::preupscale::Batch2], fence: vk::Fence| {
                let infos = crate::preupscale::build2(batches);
                // SAFETY: `infos` points into `batches`, both alive for the call; `next` is the next
                // layer's `vkQueueSubmit2`; the queue is externally synchronized by the caller.
                let _shared = crate::shared_queue::guard_if(self.shared_queue, queue);
                unsafe { next(queue, infos.len() as u32, infos.as_ptr(), fence) }
            };
            // SAFETY: `submits` is the application's own, valid for this call.
            let held = self.preupscale_submit(tracking, queue, &cbs, || unsafe { crate::preupscale::parse2(submits) }, fence, &submit);
            if let Some((result, accepted)) = held {
                self.inline_submitted(queue, accepted.iter().copied());
                self.commit_submitted(accepted);
                return LayerResult::Handled(result.result());
            }
        }
        // As in `queue_submit`: forwarded here so that a refused submission advances nothing.
        // SAFETY: the application's own arguments, passed on unchanged to the next layer.
        let result = {
            // The queue the network shares: the call alone under its lock.
            let _shared = crate::shared_queue::guard_if(self.shared_queue, queue);
            unsafe { next(queue, submits.len() as u32, submits.as_ptr(), fence) }
        };
        if result == vk::Result::SUCCESS {
            self.inline_submitted(queue, buffers());
            self.commit_submitted(buffers());
        }
        LayerResult::Handled(result.result())
    }

    fn get_swapchain_images_khr(&self, swapchain: vk::SwapchainKHR) -> LayerResult<ash::prelude::VkResult<Vec<vk::Image>>> {
        #[cfg(target_arch = "x86_64")]
        if let Some(v) = crate::gpu2_present::lookup(swapchain) {
            return LayerResult::Handled(Ok(v.images()));
        }
        let _ = swapchain;
        LayerResult::Unhandled
    }

    fn acquire_next_image_khr(
        &self,
        swapchain: vk::SwapchainKHR,
        timeout: u64,
        semaphore: vk::Semaphore,
        fence: vk::Fence,
    ) -> LayerResult<ash::prelude::VkResult<u32>> {
        #[cfg(target_arch = "x86_64")]
        if let Some(v) = crate::gpu2_present::lookup(swapchain) {
            return LayerResult::Handled(v.acquire(timeout, semaphore, fence));
        }
        let _ = (swapchain, timeout, semaphore, fence);
        LayerResult::Unhandled
    }

    fn acquire_next_image2_khr(&self, info: &vk::AcquireNextImageInfoKHR) -> LayerResult<ash::prelude::VkResult<u32>> {
        #[cfg(target_arch = "x86_64")]
        if let Some(v) = crate::gpu2_present::lookup(info.swapchain) {
            return LayerResult::Handled(v.acquire(info.timeout, info.semaphore, info.fence));
        }
        let _ = info;
        LayerResult::Unhandled
    }

    fn get_swapchain_status_khr(&self, swapchain: vk::SwapchainKHR) -> LayerResult<ash::prelude::VkResult<()>> {
        #[cfg(target_arch = "x86_64")]
        if let Some(v) = crate::gpu2_present::lookup(swapchain) {
            return LayerResult::Handled(v.shared.status().result());
        }
        let _ = swapchain;
        LayerResult::Unhandled
    }

    /// A present of the layer's swapchain is handed over at once and never waited for.
    fn wait_for_present_khr(&self, swapchain: vk::SwapchainKHR, _present_id: u64, _timeout: u64) -> LayerResult<ash::prelude::VkResult<()>> {
        #[cfg(target_arch = "x86_64")]
        if crate::gpu2_present::lookup(swapchain).is_some() {
            return LayerResult::Handled(Ok(()));
        }
        let _ = swapchain;
        LayerResult::Unhandled
    }

    fn release_swapchain_images_ext(&self, info: &vk::ReleaseSwapchainImagesInfoEXT) -> LayerResult<ash::prelude::VkResult<()>> {
        #[cfg(target_arch = "x86_64")]
        if let Some(v) = crate::gpu2_present::lookup(info.swapchain) {
            if info.image_index_count > 0 && !info.p_image_indices.is_null() {
                // SAFETY: the application's array of that many indices.
                v.release(unsafe { std::slice::from_raw_parts(info.p_image_indices, info.image_index_count as usize) });
            }
            return LayerResult::Handled(Ok(()));
        }
        let _ = info;
        LayerResult::Unhandled
    }

    // `VK_NV_low_latency2` on the layer's swapchain: the driver does not know the handle, and nothing of the game's
    // frame pacing reaches the second GPU's swapchain. Sleeps return at once, markers are dropped, no timings.
    fn set_latency_sleep_mode_nv(&self, swapchain: vk::SwapchainKHR, _info: &vk::LatencySleepModeInfoNV) -> LayerResult<ash::prelude::VkResult<()>> {
        #[cfg(target_arch = "x86_64")]
        if crate::gpu2_present::lookup(swapchain).is_some() {
            return LayerResult::Handled(Ok(()));
        }
        let _ = swapchain;
        LayerResult::Unhandled
    }

    fn latency_sleep_nv(&self, swapchain: vk::SwapchainKHR, info: &vk::LatencySleepInfoNV) -> LayerResult<ash::prelude::VkResult<()>> {
        #[cfg(target_arch = "x86_64")]
        if crate::gpu2_present::lookup(swapchain).is_some() {
            // The game waits on this timeline semaphore for the time to wake: now.
            let signal = vk::SemaphoreSignalInfo::default().semaphore(info.signal_semaphore).value(info.value);
            // SAFETY: the game's own timeline semaphore on its device.
            return LayerResult::Handled(unsafe { self.device.signal_semaphore(&signal) });
        }
        let _ = (swapchain, info);
        LayerResult::Unhandled
    }

    fn set_latency_marker_nv(&self, swapchain: vk::SwapchainKHR, _info: &vk::SetLatencyMarkerInfoNV) -> LayerResult<()> {
        #[cfg(target_arch = "x86_64")]
        if crate::gpu2_present::lookup(swapchain).is_some() {
            return LayerResult::Handled(());
        }
        let _ = swapchain;
        LayerResult::Unhandled
    }

    fn get_latency_timings_nv(&self, swapchain: vk::SwapchainKHR, info: &mut std::mem::MaybeUninit<vk::GetLatencyMarkerInfoNV>) -> LayerResult<()> {
        #[cfg(target_arch = "x86_64")]
        if crate::gpu2_present::lookup(swapchain).is_some() {
            // SAFETY: the application's in/out struct: its count is the only thing written.
            unsafe { (*info.as_mut_ptr()).timing_count = 0 };
            return LayerResult::Handled(());
        }
        let _ = (swapchain, info);
        LayerResult::Unhandled
    }

    fn set_hdr_metadata_ext(&self, swapchains: &[vk::SwapchainKHR], metadata: &[vk::HdrMetadataEXT]) -> LayerResult<()> {
        // The layer's own swapchains (`crate::gpu2_present`): the metadata goes to the real one on the second GPU.
        #[cfg(target_arch = "x86_64")]
        if crate::gpu2_present::any() && swapchains.iter().any(|s| crate::gpu2_present::lookup(*s).is_some()) {
            for (s, m) in swapchains.iter().zip(metadata) {
                if let Some(v) = crate::gpu2_present::lookup(*s) {
                    v.set_hdr_metadata(m);
                }
            }
            if swapchains.iter().all(|s| crate::gpu2_present::lookup(*s).is_some()) {
                return LayerResult::Handled(());
            }
            crate::log!("[present2] HDR metadata names the second GPU's swapchain together with another: the other's is not forwarded");
            return LayerResult::Handled(());
        }
        let lines: Vec<String> = {
            let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let state = &mut *state;
            let mut lines = Vec::new();
            for (s, m) in swapchains.iter().zip(metadata) {
                if !state.hdr_metadata_seen.insert(*s) {
                    continue;
                }
                let Some(sc) = state.swapchains.get_mut(s) else {
                    lines.push(format!("[layer] HDR metadata for swapchain {s:?}, which the layer did not see created"));
                    continue;
                };
                lines.push(format!("[layer] swapchain {s:?}: {}", swapchain::hdr_metadata_line(sc.format, sc.color_space, m)));
                // The verdict changes with the first metadata (a game whose HDR setting is on sends it).
                if !sc.hdr_text.is_empty() {
                    sc.hdr.metadata = Some(crate::hdr_verdict::metadata(m));
                    sc.hdr_text = sc.hdr.verdict();
                    if sc.hdr_text != state.hdr_verdict_logged {
                        lines.push(format!("[layer] HDR: {}", sc.hdr_text));
                        state.hdr_verdict_logged.clone_from(&sc.hdr_text);
                    }
                }
            }
            lines
        };
        for line in &lines {
            crate::log!("{line}");
        }
        if !lines.is_empty() {
            crate::logging::flush();
        }
        LayerResult::Unhandled
    }

    fn destroy_swapchain_khr(&self, swapchain: vk::SwapchainKHR, allocator: Option<&vk::AllocationCallbacks>) -> LayerResult<()> {
        let Some(next_destroy) = self.next_destroy_swapchain_khr else {
            return LayerResult::Unhandled;
        };
        // One of the layer's own (`crate::gpu2_present`): nothing of it is the driver's.
        // SAFETY: the game's destroy of its swapchain.
        #[cfg(target_arch = "x86_64")]
        if unsafe { crate::gpu2_present::destroy(swapchain) } {
            return LayerResult::Handled(());
        }
        release_primary(self.device.handle(), swapchain);
        {
            let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            // Drain before anything per-swapchain is freed: a capture or compose the layer
            // submitted for one of this swapchain's images may still be in flight, and must
            // not be left referencing an image the driver is about to destroy. Only the
            // layer's own fences, and only for a swapchain the layer actually worked on.
            let holds_drained = || self.hold.lock().unwrap_or_else(|e| e.into_inner()).preupscale.drain(&self.device);
            if state.take_drain_needed(swapchain) && !(state.drain_layer_work(&self.device) & holds_drained()) {
                crate::log!("[layer] could not confirm the layer's own work on swapchain {swapchain:?} finished before its destruction");
                crate::logging::flush();
            }
            state.warmup.remove(&swapchain);
            state.game_steady.remove(&swapchain);
            state.hdr_metadata_seen.remove(&swapchain);
            if let Some(old) = state.swapchains.remove(&swapchain) {
                {
                    let mut tracker = self.tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    for image in &old.images {
                        tracker.swapchain_images.remove(image);
                        tracker.observed_swapchain_writes.remove(image);
                        tracker.tap_writes.remove(image);
                        if let Some(source) = tracker.tap_sources_by_destination.remove(image) {
                            prune_orphaned_tap_source(&mut tracker, source);
                        }
                    }
                    self.note_tap_sources(&tracker);
                }
                if let Some(gpu) = &mut state.gpu_compose {
                    gpu.retire_present_images(&old.images);
                }
                state.relay_semaphores.retire(&old.images);
                if let Some(sharpen) = &mut state.sharpen {
                    sharpen.semaphores.retire(&old.images);
                }
                let (freed, left) = state.reclaim_present_semaphores(&self.device);
                if freed + left > 0 {
                    let kept = state.present_semaphores_kept_until_teardown();
                    crate::log!(
                        "[present] swapchain {swapchain:?} destroyed: {freed} retired present semaphores freed, {} waiting for their present's fence, {kept} kept until the device is destroyed",
                        left - kept
                    );
                    crate::logging::flush();
                }
            }
        }
        let alloc_ptr = allocator.map_or(std::ptr::null(), std::ptr::from_ref);
        // SAFETY: same contract as `create_swapchain_khr` above.
        unsafe { next_destroy(self.device.handle(), swapchain, alloc_ptr) };
        LayerResult::Handled(())
    }

    /// The source-side half of the tap-source lifetime fix -- see
    /// `prune_orphaned_tap_source`'s doc comment for the destination-side half and the
    /// real bug behind both. Pruning only when a *destination* mapping goes away leaves
    /// the most dangerous case open: the game destroys one of its own render targets
    /// (a tap source) while the swapchain that referenced it lives on, the driver hands
    /// that same handle value to a later, unrelated image, and both maps here still
    /// name it as a live source in a known layout. Dropping it the moment the game
    /// destroys it closes that window at the only point it can actually be closed.
    /// Purely observational -- the app's own destroy is always forwarded unchanged.
    /// Records a possible tap source's extent and format (see `TapTracker::image_info`).
    /// The application's call goes through unchanged.
    /// An image `create_image` adds `TRANSFER_SRC` to is queried with it too (placed resources are
    /// sized by these numbers before the image exists).
    fn get_device_image_memory_requirements(
        &self,
        info: &vk::DeviceImageMemoryRequirements,
        requirements: &mut std::mem::MaybeUninit<vk::MemoryRequirements2>,
    ) -> LayerResult<()> {
        let Some(next) = self.next_image_requirements.filter(|_| self.preupscale.is_some()) else { return LayerResult::Unhandled };
        // SAFETY: the application's query: a valid create info.
        let asked = unsafe { &*info.p_create_info };
        let Some(create) = copyable_create_info(asked) else { return LayerResult::Unhandled };
        // SAFETY: `next` is the application's own (enabled) query.
        if !unsafe { self.added_usage_kept(next, info, asked, &create) } {
            return LayerResult::Unhandled;
        }
        let query = vk::DeviceImageMemoryRequirements { p_create_info: &create, ..*info };
        // SAFETY: the next layer's command with the application's query, but for that usage bit.
        unsafe { next(self.device.handle(), &query, requirements.as_mut_ptr()) };
        LayerResult::Handled(())
    }

    fn get_device_image_sparse_memory_requirements(
        &self,
        info: &vk::DeviceImageMemoryRequirements,
        count: &mut std::mem::MaybeUninit<u32>,
        requirements: Option<&mut [std::mem::MaybeUninit<vk::SparseImageMemoryRequirements2>]>,
    ) -> LayerResult<()> {
        let Some(next) = self.next_image_sparse_requirements.filter(|_| self.preupscale.is_some()) else { return LayerResult::Unhandled };
        // SAFETY: as above.
        let asked = unsafe { &*info.p_create_info };
        let Some(create) = copyable_create_info(asked) else { return LayerResult::Unhandled };
        // The image's own (non-sparse) requirements decide, as for `create_image`; without that query here, the
        // verdict reached for it before (none yet: as asked, which `create_image` then judges for itself). Both
        // queries are Vulkan 1.3 / VK_KHR_maintenance4 commands: a device that resolves this sparse one below the layer
        // resolves the plain one too, so the arm without it is a guard, not a path a game takes.
        let kept = match self.next_image_requirements {
            // SAFETY: the core command (or the KHR one) beside the sparse one the application is calling.
            Some(requirements) => unsafe { self.added_usage_kept(requirements, info, asked, &create) },
            None => self.added_usage.cached(asked).unwrap_or(false),
        };
        if !kept {
            return LayerResult::Unhandled;
        }
        let query = vk::DeviceImageMemoryRequirements { p_create_info: &create, ..*info };
        let out = requirements.map_or(std::ptr::null_mut(), |r| r.as_mut_ptr().cast());
        // SAFETY: as above; `count` and `out` are the application's, as the two-call idiom has them.
        unsafe { next(self.device.handle(), &query, count.as_mut_ptr(), out) };
        LayerResult::Handled(())
    }

    /// Hooked only in a diagnostic mode of the pre-upscaler path (`crate::preupscale::DIAGNOSTIC_COMMANDS`): notes
    /// the timeline semaphores.
    fn create_semaphore(
        &self,
        create_info: &vk::SemaphoreCreateInfo,
        allocator: Option<&vk::AllocationCallbacks>,
    ) -> LayerResult<ash::prelude::VkResult<vk::Semaphore>> {
        let mut semaphore = vk::Semaphore::null();
        // SAFETY: the next layer's `vkCreateSemaphore` with the application's arguments.
        let result = unsafe {
            (self.device.fp_v1_0().create_semaphore)(self.device.handle(), create_info, allocator.map_or(std::ptr::null(), std::ptr::from_ref), &mut semaphore)
        };
        if result != vk::Result::SUCCESS {
            return LayerResult::Handled(Err(result));
        }
        let mut next = create_info.p_next.cast::<vk::BaseInStructure>();
        // SAFETY: the application's valid chain; a node of this type is that structure.
        while let Some(node) = unsafe { next.as_ref() } {
            if node.s_type == vk::StructureType::SEMAPHORE_TYPE_CREATE_INFO
                && unsafe { &*next.cast::<vk::SemaphoreTypeCreateInfo>() }.semaphore_type == vk::SemaphoreType::TIMELINE
            {
                self.timeline_semaphores.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(semaphore);
            }
            next = node.p_next;
        }
        LayerResult::Handled(Ok(semaphore))
    }

    fn destroy_semaphore(&self, semaphore: vk::Semaphore, _allocator: Option<&vk::AllocationCallbacks>) -> LayerResult<()> {
        self.timeline_semaphores.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&semaphore);
        LayerResult::Unhandled
    }

    fn create_image(&self, create_info: &vk::ImageCreateInfo, allocator: Option<&vk::AllocationCallbacks>) -> LayerResult<ash::prelude::VkResult<vk::Image>> {
        let Some(next) = self.next_create_image else { return LayerResult::Unhandled };
        let mut image = vk::Image::null();
        let alloc_ptr = allocator.map_or(std::ptr::null(), std::ptr::from_ref);
        // The native backend copies DLSS's motion vectors for its history; a game that made them
        // without `TRANSFER_SRC` (Black Myth: Wukong) gets it added to its two-channel float images.
        // Never to an image whose memory is shared with another API or process (an external-memory
        // chain: its usage is part of what the other side agreed to), and an image the driver refuses
        // with the bit is created exactly as the application asked.
        // The usage is added only where it keeps the image's memory requirements (`added_usage`: an engine that
        // places its images in its own heaps sizes and aliases them by those).
        let copyable = self.preupscale.as_ref().and_then(|_| copyable_create_info(create_info));
        let info = match copyable {
            Some(copyable) => {
                let create = |info: &vk::ImageCreateInfo| {
                    let mut image = vk::Image::null();
                    // SAFETY: `next` is the next layer/driver's own `vkCreateImage`; `info` (with its whole pNext
                    // chain) and the allocator are the application's, passed unchanged but for that usage.
                    let result = unsafe { next(self.device.handle(), info, alloc_ptr, &mut image) };
                    if result == vk::Result::SUCCESS {
                        Ok(image)
                    } else {
                        Err(result)
                    }
                };
                // SAFETY: an image made just above, never seen by the application, destroyed with its allocator.
                let destroy = |image: vk::Image| unsafe { (self.device.fp_v1_0().destroy_image)(self.device.handle(), image, alloc_ptr) };
                // SAFETY: an image made just above.
                let requirements = |image: vk::Image| unsafe { self.device.get_image_memory_requirements(image) };
                match self.added_usage.create(create_info, &copyable, &create, &destroy, &requirements) {
                    (Ok(made), added) => {
                        image = made;
                        if added {
                            copyable
                        } else {
                            *create_info
                        }
                    }
                    (Err(e), _) => return LayerResult::Handled(Err(e)),
                }
            }
            None => {
                // SAFETY: `next` is the next layer/driver's own `vkCreateImage` with the application's arguments.
                let result = unsafe { next(self.device.handle(), create_info, alloc_ptr, &mut image) };
                if result != vk::Result::SUCCESS {
                    return LayerResult::Handled(Err(result));
                }
                *create_info
            }
        };
        let create_info = &info;
        self.tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner).record_image(image, create_info);
        crate::probe_ngx::on_create_image(image, create_info);
        if let Some(t) = &self.preupscale {
            t.lock().record_image(image, create_info);
        }
        LayerResult::Handled(Ok(image))
    }

    fn destroy_image(&self, image: vk::Image, _allocator: Option<&vk::AllocationCallbacks>) -> LayerResult<()> {
        crate::probe_ngx::on_destroy_image(image);
        if let Some(t) = &self.preupscale {
            t.lock().forget_image(image);
        }
        let mut tracker = self.tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        tracker.image_info.remove(&image);
        // A source can be registered (recorded) before any submission has committed a
        // layout for it, so check both.
        let had_layout = tracker.tapped_source_layouts.remove(&image).is_some();
        if had_layout || tracker.is_source(image) {
            tracker.tap_sources_by_destination.retain(|_, src| *src != image);
        }
        self.note_tap_sources(&tracker);
        LayerResult::Unhandled
    }

    // ---- `NEURAL_FORGE_PROBE_NGX` probe hooks (crate::probe_ngx). The framework only routes
    // these here when the probe is on, or (the view and NVX ones) on a device with the pre-upscaler
    // path's tracking (see `NeuralForgeLayer::hooked_device_commands`); each
    // forwards the application's call unchanged and returns the next layer's own result.

    fn create_image_view(
        &self,
        create_info: &vk::ImageViewCreateInfo,
        allocator: Option<&vk::AllocationCallbacks>,
    ) -> LayerResult<ash::prelude::VkResult<vk::ImageView>> {
        let Some(next) = self.probe_next.as_ref().and_then(|n| n.create_image_view) else { return LayerResult::Unhandled };
        let mut view = vk::ImageView::null();
        let alloc_ptr = allocator.map_or(std::ptr::null(), std::ptr::from_ref);
        // SAFETY: `next` is the next layer's own `vkCreateImageView`; the create info (with its
        // pNext chain) and allocator are the application's, passed unchanged.
        let result = unsafe { next(self.device.handle(), create_info, alloc_ptr, &mut view) };
        if result != vk::Result::SUCCESS {
            return LayerResult::Handled(Err(result));
        }
        if crate::probe_ngx::enabled() {
            crate::probe_ngx::on_create_image_view(view, create_info);
        }
        if let Some(t) = &self.preupscale {
            t.lock().record_view(view, create_info.image);
        }
        LayerResult::Handled(Ok(view))
    }

    fn destroy_image_view(&self, view: vk::ImageView, _allocator: Option<&vk::AllocationCallbacks>) -> LayerResult<()> {
        if crate::probe_ngx::enabled() {
            crate::probe_ngx::on_destroy_image_view(view);
        }
        if let Some(t) = &self.preupscale {
            t.lock().forget_view(view);
        }
        LayerResult::Unhandled
    }

    fn get_image_view_handle_nvx(&self, info: &vk::ImageViewHandleInfoNVX) -> LayerResult<u32> {
        let Some(next) = self.probe_next.as_ref().and_then(|n| n.get_image_view_handle_nvx) else { return LayerResult::Unhandled };
        // SAFETY: the next layer's own `vkGetImageViewHandleNVX`, with the application's info.
        let handle = unsafe { next(self.device.handle(), info) };
        if crate::probe_ngx::enabled() {
            crate::probe_ngx::on_view_handle("vkGetImageViewHandleNVX", info.image_view, format!("handle {handle:#x}"));
        }
        if let Some(t) = &self.preupscale {
            t.lock().register(info.image_view, Some(u64::from(handle)));
        }
        LayerResult::Handled(handle)
    }

    fn get_image_view_address_nvx(
        &self,
        view: vk::ImageView,
        properties: &mut std::mem::MaybeUninit<vk::ImageViewAddressPropertiesNVX>,
    ) -> LayerResult<ash::prelude::VkResult<()>> {
        let Some(next) = self.probe_next.as_ref().and_then(|n| n.get_image_view_address_nvx) else { return LayerResult::Unhandled };
        // SAFETY: the next layer's own `vkGetImageViewAddressNVX`, writing into the
        // application's own output struct (its sType/pNext untouched).
        let result = unsafe { next(self.device.handle(), view, properties.as_mut_ptr()) };
        if crate::probe_ngx::enabled() {
            // The description is built only for the probe: this runs for every view DLSS asks about.
            let described = if result == vk::Result::SUCCESS {
                // SAFETY: a successful call filled the struct.
                let props = unsafe { properties.assume_init_ref() };
                format!("address {:#x} size {}", props.device_address, props.size)
            } else {
                format!("{result:?}")
            };
            crate::probe_ngx::on_view_handle("vkGetImageViewAddressNVX", view, described);
        }
        if let Some(t) = self.preupscale.as_ref().filter(|_| result == vk::Result::SUCCESS) {
            // SAFETY: a successful call filled the struct.
            let address = unsafe { properties.assume_init_ref() }.device_address;
            t.lock().register(view, Some(address));
        }
        LayerResult::Handled(result.result())
    }

    fn create_cu_module_nvx(
        &self,
        create_info: &vk::CuModuleCreateInfoNVX,
        allocator: Option<&vk::AllocationCallbacks>,
    ) -> LayerResult<ash::prelude::VkResult<vk::CuModuleNVX>> {
        let Some(next) = self.probe_next.as_ref().and_then(|n| n.create_cu_module_nvx) else { return LayerResult::Unhandled };
        let mut module = vk::CuModuleNVX::null();
        let alloc_ptr = allocator.map_or(std::ptr::null(), std::ptr::from_ref);
        // SAFETY: the next layer's own `vkCreateCuModuleNVX`, with the application's arguments.
        let result = unsafe { next(self.device.handle(), create_info, alloc_ptr, &mut module) };
        if crate::probe_ngx::enabled() {
            crate::probe_ngx::on_create_cu_module(create_info.data_size, result);
        }
        LayerResult::Handled(if result == vk::Result::SUCCESS { Ok(module) } else { Err(result) })
    }

    fn create_cu_function_nvx(
        &self,
        create_info: &vk::CuFunctionCreateInfoNVX,
        allocator: Option<&vk::AllocationCallbacks>,
    ) -> LayerResult<ash::prelude::VkResult<vk::CuFunctionNVX>> {
        let Some(next) = self.probe_next.as_ref().and_then(|n| n.create_cu_function_nvx) else { return LayerResult::Unhandled };
        let mut function = vk::CuFunctionNVX::null();
        let alloc_ptr = allocator.map_or(std::ptr::null(), std::ptr::from_ref);
        // SAFETY: the next layer's own `vkCreateCuFunctionNVX`, with the application's arguments.
        let result = unsafe { next(self.device.handle(), create_info, alloc_ptr, &mut function) };
        if crate::probe_ngx::enabled() {
            crate::probe_ngx::on_create_cu_function(function, create_info, result);
        }
        if let Some(t) = self.preupscale.as_ref().filter(|_| result == vk::Result::SUCCESS && !create_info.p_name.is_null()) {
            // The kernels' names are for the probes' lines only: NGX's records say which launches are DLSS's.
            // SAFETY: `pName` is a NUL-terminated string per `VkCuFunctionCreateInfoNVX`'s own
            // contract, valid for the duration of the application's call.
            let name = unsafe { std::ffi::CStr::from_ptr(create_info.p_name) }.to_string_lossy();
            t.record_function(function, &name);
        }
        LayerResult::Handled(if result == vk::Result::SUCCESS { Ok(function) } else { Err(result) })
    }

    fn destroy_cu_function_nvx(&self, function: vk::CuFunctionNVX, _allocator: Option<&vk::AllocationCallbacks>) -> LayerResult<()> {
        if crate::probe_ngx::enabled() {
            crate::probe_ngx::on_destroy_cu_function(function);
        }
        if let Some(t) = &self.preupscale {
            t.forget_function(function);
        }
        LayerResult::Unhandled
    }

    fn cmd_cu_launch_kernel_nvx(&self, command_buffer: vk::CommandBuffer, launch_info: &vk::CuLaunchInfoNVX) -> LayerResult<()> {
        // The probe records counts and dimensions only. The pre-upscaler tracker reads `pExtras`
        // (CUDA's buffer form, `preupscale::launch_params`) to tell whose launch this is; `pParams` is
        // never read.
        if crate::probe_ngx::enabled() {
            crate::probe_ngx::on_launch(command_buffer, launch_info);
        }
        if let Some(t) = &self.preupscale {
            // The parameter buffer is read (never written) to tell DLSS Super Resolution's launches,
            // which name the colour input, from DLSS Frame Generation's (docs/PRE_UPSCALER_DESIGN.md,
            // "DLSS Frame Generation").
            // SAFETY: `p_extras` is the application's own launch-parameter list, valid for this call.
            let params = unsafe { crate::preupscale::launch_params(launch_info.p_extras, launch_info.extra_count) };
            let (before, after) = t.launch_with_after(command_buffer, launch_info.function, params);
            // `NEURAL_FORGE_PROBE_IMAGE` (diagnostics): the images this launch names, before it or after it.
            if crate::preupscale::probe_image::enabled() {
                if let (Some((name, images)), Some(instance), Some(next)) =
                    (t.last_launch(), self.instance.as_ref(), self.probe_next.as_ref().and_then(|n| n.cmd_cu_launch_kernel_nvx))
                {
                    let (pre, post) = (crate::preupscale::probe_image::due(&name, false), crate::preupscale::probe_image::due(&name, true));
                    if pre || post {
                        // SAFETY: the application's buffer is recording here (a launch is); NGX's images are storage
                        // images in GENERAL. The launch is forwarded here, between the copies.
                        unsafe {
                            if pre {
                                crate::preupscale::probe_image::record(&self.device, instance, self.physical_device, command_buffer, &name, false, &images);
                            }
                            next(command_buffer, launch_info);
                            if post {
                                crate::preupscale::probe_image::record(&self.device, instance, self.physical_device, command_buffer, &name, true, &images);
                            }
                        }
                        return LayerResult::Handled(());
                    }
                }
            }
            let inline = self.inline.as_ref().filter(|_| crate::preupscale::mode().holds_inline());
            if let (Some(point), Some(inline)) = (before, inline) {
                // DLSS's buffer renders its own input before this launch: the hold is recorded here, inside
                // it (`crate::preupscale::inline`), when the mode holds at all; the launch follows it.
                let identification = point.identification;
                let dlss = t.dlss_frame_of(command_buffer);
                if inline.record_outcome(command_buffer, point, |ctx| self.record_hold(inline, dlss, ctx)) == crate::preupscale::inline::Recorded::Held {
                    t.inline_recorded(identification);
                }
            }
            // The hold right after DLSS's output kernel (`preupscale::placement`, the passes placed after
            // DLSS): the launch goes to the next layer first, then the hold is recorded behind it.
            if let Some(point) = after {
                match (inline, self.probe_next.as_ref().and_then(|n| n.cmd_cu_launch_kernel_nvx)) {
                    (Some(inline), Some(next)) => {
                        // SAFETY: the next layer's own `vkCmdCuLaunchKernelNVX`, with the application's arguments.
                        unsafe { next(command_buffer, launch_info) };
                        // Switched off (F11): nothing is recorded, and that is no miss.
                        if inline.model_switched_off() {
                            return LayerResult::Handled(());
                        }
                        let identification = point.identification;
                        // DLSS's output is not jittered (`dlss_frame_after`); the game's reset is its input launch's.
                        let dlss = t.dlss_frame_after(command_buffer);
                        match inline.record_outcome(command_buffer, point, |ctx| self.record_hold(inline, dlss, ctx)) {
                            crate::preupscale::inline::Recorded::Held => {
                                t.inline_recorded(identification);
                                t.after_recorded();
                                crate::preupscale::note_after_dlss();
                            }
                            // A buffer that already holds one, busy slots: no sign the output cannot be held.
                            crate::preupscale::inline::Recorded::Skipped => {}
                            crate::preupscale::inline::Recorded::Refused => t.after_missed(),
                        }
                        return LayerResult::Handled(());
                    }
                    _ => t.after_missed(),
                }
            }
        }
        LayerResult::Unhandled
    }

    // The probe's command-sequence hooks (`crate::probe_seq`): each notes the command for
    // the command buffer's recorded sequence and leaves the call to the framework.

    fn end_command_buffer(&self, command_buffer: vk::CommandBuffer) -> LayerResult<ash::prelude::VkResult<()>> {
        crate::probe_ngx::on_end_command_buffer(command_buffer);
        LayerResult::Unhandled
    }

    fn create_framebuffer(
        &self,
        create_info: &vk::FramebufferCreateInfo,
        allocator: Option<&vk::AllocationCallbacks>,
    ) -> LayerResult<ash::prelude::VkResult<vk::Framebuffer>> {
        let Some(next) = self.probe_next.as_ref().and_then(|n| n.create_framebuffer) else { return LayerResult::Unhandled };
        let mut framebuffer = vk::Framebuffer::null();
        let alloc_ptr = allocator.map_or(std::ptr::null(), std::ptr::from_ref);
        // SAFETY: the next layer's own `vkCreateFramebuffer`, with the application's arguments.
        let result = unsafe { next(self.device.handle(), create_info, alloc_ptr, &mut framebuffer) };
        if result != vk::Result::SUCCESS {
            return LayerResult::Handled(Err(result));
        }
        let imageless = create_info.flags.contains(vk::FramebufferCreateFlags::IMAGELESS);
        let views = if imageless || create_info.attachment_count == 0 || create_info.p_attachments.is_null() {
            Vec::new()
        } else {
            // SAFETY: a non-imageless framebuffer's `pAttachments` holds `attachmentCount` views.
            unsafe { std::slice::from_raw_parts(create_info.p_attachments, create_info.attachment_count as usize) }.to_vec()
        };
        crate::probe_ngx::on_create_framebuffer(framebuffer, views);
        LayerResult::Handled(Ok(framebuffer))
    }

    fn destroy_framebuffer(&self, framebuffer: vk::Framebuffer, _allocator: Option<&vk::AllocationCallbacks>) -> LayerResult<()> {
        crate::probe_ngx::on_destroy_framebuffer(framebuffer);
        LayerResult::Unhandled
    }

    fn cmd_draw(&self, command_buffer: vk::CommandBuffer, _: u32, _: u32, _: u32, _: u32) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_draw(command_buffer);
        LayerResult::Unhandled
    }

    fn cmd_draw_indexed(&self, command_buffer: vk::CommandBuffer, _: u32, _: u32, _: u32, _: i32, _: u32) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_draw(command_buffer);
        LayerResult::Unhandled
    }

    fn cmd_draw_indirect(&self, command_buffer: vk::CommandBuffer, _: vk::Buffer, _: vk::DeviceSize, _: u32, _: u32) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_draw(command_buffer);
        LayerResult::Unhandled
    }

    fn cmd_draw_indexed_indirect(&self, command_buffer: vk::CommandBuffer, _: vk::Buffer, _: vk::DeviceSize, _: u32, _: u32) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_draw(command_buffer);
        LayerResult::Unhandled
    }

    fn cmd_draw_indirect_count(
        &self,
        command_buffer: vk::CommandBuffer,
        _: vk::Buffer,
        _: vk::DeviceSize,
        _: vk::Buffer,
        _: vk::DeviceSize,
        _: u32,
        _: u32,
    ) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_draw(command_buffer);
        LayerResult::Unhandled
    }

    fn cmd_draw_indexed_indirect_count(
        &self,
        command_buffer: vk::CommandBuffer,
        _: vk::Buffer,
        _: vk::DeviceSize,
        _: vk::Buffer,
        _: vk::DeviceSize,
        _: u32,
        _: u32,
    ) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_draw(command_buffer);
        LayerResult::Unhandled
    }

    fn cmd_draw_multi_ext(&self, command_buffer: vk::CommandBuffer, _: &[vk::MultiDrawInfoEXT], _: u32, _: u32, _: u32) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_draw(command_buffer);
        LayerResult::Unhandled
    }

    fn cmd_draw_multi_indexed_ext(
        &self,
        command_buffer: vk::CommandBuffer,
        _: &[vk::MultiDrawIndexedInfoEXT],
        _: u32,
        _: u32,
        _: u32,
        _: Option<&i32>,
    ) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_draw(command_buffer);
        LayerResult::Unhandled
    }

    fn cmd_draw_mesh_tasks_ext(&self, command_buffer: vk::CommandBuffer, _: u32, _: u32, _: u32) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_draw(command_buffer);
        LayerResult::Unhandled
    }

    fn cmd_draw_mesh_tasks_indirect_ext(&self, command_buffer: vk::CommandBuffer, _: vk::Buffer, _: vk::DeviceSize, _: u32, _: u32) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_draw(command_buffer);
        LayerResult::Unhandled
    }

    fn cmd_draw_mesh_tasks_indirect_count_ext(
        &self,
        command_buffer: vk::CommandBuffer,
        _: vk::Buffer,
        _: vk::DeviceSize,
        _: vk::Buffer,
        _: vk::DeviceSize,
        _: u32,
        _: u32,
    ) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_draw(command_buffer);
        LayerResult::Unhandled
    }

    fn cmd_dispatch(&self, command_buffer: vk::CommandBuffer, _: u32, _: u32, _: u32) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_dispatch(command_buffer);
        LayerResult::Unhandled
    }

    fn cmd_dispatch_indirect(&self, command_buffer: vk::CommandBuffer, _: vk::Buffer, _: vk::DeviceSize) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_dispatch(command_buffer);
        LayerResult::Unhandled
    }

    fn cmd_dispatch_base(&self, command_buffer: vk::CommandBuffer, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_dispatch(command_buffer);
        LayerResult::Unhandled
    }

    fn cmd_execute_generated_commands_nv(&self, command_buffer: vk::CommandBuffer, _: bool, _: &vk::GeneratedCommandsInfoNV) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_generated(command_buffer);
        LayerResult::Unhandled
    }

    fn cmd_copy_image2(&self, command_buffer: vk::CommandBuffer, info: &vk::CopyImageInfo2) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_transfer(
            command_buffer,
            "copy2",
            Some((info.src_image, info.src_image_layout)),
            Some((info.dst_image, info.dst_image_layout)),
        );
        if let Some(t) = self.preupscale.as_ref() {
            t.copy(command_buffer, info.src_image, info.dst_image);
        }
        LayerResult::Unhandled
    }

    fn cmd_blit_image2(&self, command_buffer: vk::CommandBuffer, info: &vk::BlitImageInfo2) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_transfer(
            command_buffer,
            "blit2",
            Some((info.src_image, info.src_image_layout)),
            Some((info.dst_image, info.dst_image_layout)),
        );
        LayerResult::Unhandled
    }

    fn cmd_copy_buffer_to_image(
        &self,
        command_buffer: vk::CommandBuffer,
        _: vk::Buffer,
        dst: vk::Image,
        dst_layout: vk::ImageLayout,
        _: &[vk::BufferImageCopy],
    ) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_transfer(command_buffer, "copy-buffer-to-image", None, Some((dst, dst_layout)));
        LayerResult::Unhandled
    }

    fn cmd_copy_buffer_to_image2(&self, command_buffer: vk::CommandBuffer, info: &vk::CopyBufferToImageInfo2) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_transfer(command_buffer, "copy-buffer-to-image2", None, Some((info.dst_image, info.dst_image_layout)));
        LayerResult::Unhandled
    }

    fn cmd_clear_color_image(
        &self,
        command_buffer: vk::CommandBuffer,
        image: vk::Image,
        layout: vk::ImageLayout,
        _: &vk::ClearColorValue,
        _: &[vk::ImageSubresourceRange],
    ) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_transfer(command_buffer, "clear-color", None, Some((image, layout)));
        LayerResult::Unhandled
    }

    fn cmd_clear_depth_stencil_image(
        &self,
        command_buffer: vk::CommandBuffer,
        image: vk::Image,
        layout: vk::ImageLayout,
        _: &vk::ClearDepthStencilValue,
        _: &[vk::ImageSubresourceRange],
    ) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_transfer(command_buffer, "clear-depth", None, Some((image, layout)));
        LayerResult::Unhandled
    }

    fn cmd_clear_attachments(&self, command_buffer: vk::CommandBuffer, _: &[vk::ClearAttachment], _: &[vk::ClearRect]) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_clear_attachments(command_buffer);
        LayerResult::Unhandled
    }

    fn cmd_resolve_image(
        &self,
        command_buffer: vk::CommandBuffer,
        src: vk::Image,
        src_layout: vk::ImageLayout,
        dst: vk::Image,
        dst_layout: vk::ImageLayout,
        _: &[vk::ImageResolve],
    ) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_transfer(command_buffer, "resolve", Some((src, src_layout)), Some((dst, dst_layout)));
        LayerResult::Unhandled
    }

    fn cmd_resolve_image2(&self, command_buffer: vk::CommandBuffer, info: &vk::ResolveImageInfo2) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_transfer(
            command_buffer,
            "resolve2",
            Some((info.src_image, info.src_image_layout)),
            Some((info.dst_image, info.dst_image_layout)),
        );
        LayerResult::Unhandled
    }

    fn cmd_begin_render_pass(&self, command_buffer: vk::CommandBuffer, begin: &vk::RenderPassBeginInfo, _: vk::SubpassContents) -> LayerResult<()> {
        if crate::probe_ngx::enabled() {
            // SAFETY: the application's begin info and its pNext chain, valid for this call.
            let imageless = unsafe { imageless_attachments(begin) };
            crate::probe_ngx::on_cmd_begin_render_pass(command_buffer, begin.framebuffer, imageless);
        }
        LayerResult::Unhandled
    }

    fn cmd_begin_render_pass2(&self, command_buffer: vk::CommandBuffer, begin: &vk::RenderPassBeginInfo, _: &vk::SubpassBeginInfo) -> LayerResult<()> {
        if crate::probe_ngx::enabled() {
            // SAFETY: as above.
            let imageless = unsafe { imageless_attachments(begin) };
            crate::probe_ngx::on_cmd_begin_render_pass(command_buffer, begin.framebuffer, imageless);
        }
        LayerResult::Unhandled
    }

    fn cmd_end_render_pass(&self, command_buffer: vk::CommandBuffer) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_end_render(command_buffer);
        LayerResult::Unhandled
    }

    fn cmd_end_render_pass2(&self, command_buffer: vk::CommandBuffer, _: &vk::SubpassEndInfo) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_end_render(command_buffer);
        LayerResult::Unhandled
    }

    fn cmd_wait_events(
        &self,
        command_buffer: vk::CommandBuffer,
        _: &[vk::Event],
        src_stage: vk::PipelineStageFlags,
        dst_stage: vk::PipelineStageFlags,
        _: &[vk::MemoryBarrier],
        _: &[vk::BufferMemoryBarrier],
        images: &[vk::ImageMemoryBarrier],
    ) -> LayerResult<()> {
        if let Some(t) = self.preupscale.as_ref().filter(|t| t.watching()) {
            t.barriers(
                command_buffer,
                images.iter().map(|b| crate::preupscale::ImageSync::from_barrier(b, src_stage, dst_stage)),
                Some(crate::preupscale::Hazard::EventWait),
            );
        }
        LayerResult::Unhandled
    }

    fn cmd_wait_events2(&self, command_buffer: vk::CommandBuffer, _: &[vk::Event], infos: &[vk::DependencyInfo]) -> LayerResult<()> {
        if let Some(t) = self.preupscale.as_ref().filter(|t| t.watching()) {
            let images = infos.iter().flat_map(|info| barrier2_images(info).unwrap_or(&[])).map(crate::preupscale::ImageSync::from_barrier2);
            t.barriers(command_buffer, images, Some(crate::preupscale::Hazard::EventWait));
        }
        LayerResult::Unhandled
    }

    fn cmd_begin_rendering(&self, command_buffer: vk::CommandBuffer, info: &vk::RenderingInfo) -> LayerResult<()> {
        if let Some(t) = &self.preupscale {
            t.begin_rendering(command_buffer, info.flags);
            let mut views: Vec<(vk::ImageView, vk::ImageLayout)> = Vec::new();
            if info.color_attachment_count > 0 && !info.p_color_attachments.is_null() {
                // SAFETY: `pColorAttachments` holds `colorAttachmentCount` valid structures for the
                // duration of the application's call.
                for att in unsafe { std::slice::from_raw_parts(info.p_color_attachments, info.color_attachment_count as usize) } {
                    if att.image_view != vk::ImageView::null() {
                        views.push((att.image_view, att.image_layout));
                    }
                }
            }
            // SAFETY: optional pointers to valid structures for the duration of the call.
            for att in unsafe { [info.p_depth_attachment.as_ref(), info.p_stencil_attachment.as_ref()] }.into_iter().flatten() {
                if att.image_view != vk::ImageView::null() {
                    views.push((att.image_view, att.image_layout));
                }
            }
            t.attachments(command_buffer, &views);
        }
        if crate::probe_ngx::enabled() {
            let mut views: Vec<crate::probe_ngx::RenderView> = Vec::new();
            let mut push = |att: &vk::RenderingAttachmentInfo, depth: bool| {
                if att.image_view != vk::ImageView::null() {
                    views.push((att.image_view, Some(att.image_layout), Some(att.load_op), depth));
                }
                if att.resolve_image_view != vk::ImageView::null() {
                    views.push((att.resolve_image_view, Some(att.resolve_image_layout), None, depth));
                }
            };
            if info.color_attachment_count > 0 && !info.p_color_attachments.is_null() {
                // SAFETY: `pColorAttachments` holds `colorAttachmentCount` valid structures
                // for the duration of the application's call.
                for att in unsafe { std::slice::from_raw_parts(info.p_color_attachments, info.color_attachment_count as usize) } {
                    push(att, false);
                }
            }
            // SAFETY: optional pointers to valid structures for the duration of the call.
            for att in unsafe { [info.p_depth_attachment.as_ref(), info.p_stencil_attachment.as_ref()] }.into_iter().flatten() {
                push(att, true);
            }
            crate::probe_ngx::on_cmd_begin_rendering(command_buffer, &views);
        }
        LayerResult::Unhandled
    }

    fn cmd_end_rendering(&self, command_buffer: vk::CommandBuffer) -> LayerResult<()> {
        crate::probe_ngx::on_cmd_end_render(command_buffer);
        LayerResult::Unhandled
    }

    fn queue_present_khr(&self, queue: vk::Queue, present_info: &vk::PresentInfoKHR) -> LayerResult<ash::prelude::VkResult<()>> {
        crate::probe_ngx::on_present(queue);
        let Some(next_present) = self.next_queue_present_khr else {
            return LayerResult::Unhandled;
        };
        #[cfg(target_arch = "x86_64")]
        if let Some(result) = self.gpu2_present(queue, present_info) {
            return LayerResult::Handled(result);
        }
        // Only the individual queue calls take the shared lock. The post server must be able to
        // submit while capture::run waits for its answer on this thread.
        let _present_queue = crate::shared_queue::PresentScope::enter(self.shared_queue);
        // Set by `capture::run` only when `composition::gpu::GpuCompose::present_temporal_delta_async`
        // wrote this frame's composited result asynchronously -- see that function's
        // own doc comment. When `Some`, the real present call below *must* wait on it,
        // or the presentation engine could display the image before the GPU work that
        // writes it has actually finished (a real, visible corruption bug, not a style
        // preference).
        let mut wait_semaphore: Option<vk::Semaphore> = None;
        // Set when the application's own present wait semaphores were consumed by a
        // layer-submitted relay batch (see below); the real present must then wait on
        // this instead of them.
        let mut relay_semaphore: Option<vk::Semaphore> = None;
        // Set when a frame series' readback consumed `wait_semaphore` (see `crate::series`).
        let mut series_composed = false;
        // Set when a series readback was not seen complete: the present waits on this, signalled after
        // it (`crate::series::PresentWait::Instead`).
        let mut series_wait: Option<vk::Semaphore> = None;
        // The composition's semaphore when a series readback consumed it in the present's place, and
        // what is known about that wait: complete (`Some`), or (`None`) complete before the present's
        // own waits are, the present waiting on `series_wait`. Noted like the present's own
        // (`note_present_waits`), so the semaphore is not freed under that wait.
        let mut series_consumed: Option<(vk::Semaphore, Option<crate::present_sync::LastUse>)> = None;
        // Which of the present's swapchains the layer worked on (the one its semaphores are for).
        let mut layer_slot: Option<usize> = None;
        // The frame the sharpening may work on (`sharpen_frame`), and its semaphore once it did.
        let mut sharpen_target: Option<SharpenTarget> = None;
        let mut sharpened: Option<vk::Semaphore> = None;
        // The size of the swapchain the finished-frame path works on in this present, while it does (the effect on,
        // the path not idle), for the finished frame's trial (`offload_trial::finished_present`).
        let mut trial_frame: Option<(u32, u32)> = None;
        if crate::layer_enabled() {
            // The channel's lease follows presenting (`ownership`): an atomic store.
            crate::ownership::note_present();
        }
        if crate::layer_enabled()
            && (self.nvidia || self.amd)
            && !crate::device_lost(self.device.handle())
            && present_info.swapchain_count > 0
            && !present_info.p_swapchains.is_null()
            && !present_info.p_image_indices.is_null()
        {
            // SAFETY: `p_swapchains`/`p_image_indices`/`swapchain_count` are a valid,
            // parallel pair of slices for the duration of this call -- part of the
            // `VkPresentInfoKHR` the loader just handed us.
            let (swapchains, image_indices) = unsafe {
                (
                    std::slice::from_raw_parts(present_info.p_swapchains, present_info.swapchain_count as usize),
                    std::slice::from_raw_parts(present_info.p_image_indices, present_info.swapchain_count as usize),
                )
            };
            let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            // Retired present semaphores whose present's fence signalled since: freed (no wait).
            let (freed, left) = state.reclaim_present_semaphores(&self.device);
            if freed > 0 {
                crate::log!("[present] {freed} retired present semaphores freed (their present's fence signalled), {left} still retired");
                crate::logging::flush();
            }
            // Never waits for a hold running on another thread (the hold inside DLSS's buffer keeps the
            // hold's state across its GPU wait): the status is published again at the next present.
            if let Some(t) = &self.preupscale {
                let extent = t.extent();
                if let Some(hold) = try_hold(&self.hold) {
                    hold.preupscale.publish_status(&state.shm, extent);
                }
            }
            // Whether any of this present's swapchains renders steadily (`None`: none is the layer's).
            let mut any_engaged: Option<bool> = None;
            for (slot, (&sc, &image_index)) in swapchains.iter().zip(image_indices).enumerate() {
                if !state.swapchains.contains_key(&sc) {
                    continue;
                }
                // Stay completely out of the way (no relay, no capture, no compose) until the
                // game has been rendering steadily; loading screens are where engaging froze it.
                let layer_start = std::time::Instant::now();
                let engaged = state.renders_steadily(sc, layer_start);
                any_engaged = Some(engaged_so_far(any_engaged, engaged));
                if !engaged {
                    // This swapchain is not rendering steadily; another one of the same present may be.
                    continue;
                }
                // Before the format and capture checks: with the model before the upscaler (or an HDR
                // swapchain) nothing is captured here, and the game is attached all the same. The
                // present's client opens the channel itself (the hold's is its own).
                state.shm.open();
                state.shm.beat();
                // Before the HDR/10-bit and pass-through skips, so the toggle hotkey works on every
                // swapchain the layer presents through.
                {
                    let State { shm, hotkey, .. } = &mut *state;
                    shm.poll_toggle_hotkey(hotkey);
                }
                let Some(sw) = state.swapchains.get(&sc) else { continue };
                // What the status shows as the game's output (HDR or SDR), whatever is done with it below.
                state.shm.publish_hdr_detected(sw.hdr_kind);
                state.shm.publish_hdr_verdict(&sw.hdr_text);
                let Some(&image) = sw.images.get(image_index as usize) else { continue };
                let supported = swapchain::is_supported_format(sw.format, sw.color_space);
                // An HDR10 swapchain's frames take the HDR path (docs/NATIVE_BACKEND.md, "HDR on the finished
                // frame (3.10.0)"): only from the swapchain's own image, which an admitted swapchain can read
                // and write raw. A pass-through one's render source is never composed onto.
                let pq10 = supported && sw.hdr_kind == neural_forge_protocol::enums::hdr_kind::PQ10;
                state.shm.publish_hdr_active(if pq10 && !sw.pass_through { sw.hdr_kind } else { neural_forge_protocol::enums::hdr_kind::NONE });
                // A raw 10-bit frame (HDR10 or 10-bit SDR): only from an admitted swapchain's own image.
                let ten_bit = supported && neural_forge_protocol::enums::proxy_format::is_ten_bit(swapchain::proxy_format_for(sw.format, sw.color_space));
                if !supported || (ten_bit && sw.pass_through) {
                    // Not merely `pass_through`: a pass-through swapchain can still be composed
                    // onto from a tracked render source, which is exactly what must not happen
                    // to a float swapchain (see `swapchain::is_supported_format`), nor to a 10-bit one's
                    // render source (HDR10 or 10-bit SDR: raw words only from the swapchain's own image).
                    // A capture of the game's frames cannot be served either: said, not left waiting.
                    if state.shm.capture_requested() && would_be_primary(self.device.handle(), sc, sw.width, sw.height) {
                        crate::series::refuse_waiting(&state.shm, dump_owns_one_shot(), neural_forge_protocol::capture::reason::UNSUPPORTED_FORMAT);
                    }
                    static SAID_FORMAT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !SAID_FORMAT.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        if ten_bit {
                            crate::log!(
                                "[layer] present skipped: the 10-bit swapchain ({:?} in {:?}) was not admitted for capture; its frames present untouched",
                                sw.format,
                                sw.color_space
                            );
                        } else {
                            crate::log!(
                                "[layer] present skipped: swapchain format {:?} in {:?} is neither 8-bit SDR, 10-bit SDR nor HDR10; it presents untouched",
                                sw.format,
                                sw.color_space
                            );
                        }
                        crate::logging::flush();
                    }
                    continue;
                }
                if ten_bit && state.shm.capture_requested() && would_be_primary(self.device.handle(), sc, sw.width, sw.height) {
                    // Captures write 8-bit PNGs of the swapchain image: a 10-bit frame cannot be read as one.
                    crate::series::refuse_waiting(&state.shm, dump_owns_one_shot(), neural_forge_protocol::capture::reason::UNSUPPORTED_FORMAT);
                }
                if pq10 {
                    static SAID_HDR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !SAID_HDR.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        crate::log!(
                            "[layer] HDR10 swapchain ({:?}): the network runs on an SDR-mapped copy (reference white {} nits) and its change is composed onto the HDR frame",
                            sw.format,
                            crate::hdr_present::reference_nits()
                        );
                        crate::logging::flush();
                    }
                }
                // Where the frame is read from. An admitted swapchain was created with
                // TRANSFER_SRC (see `surface_usage::prepare`), so its own image -- known extent,
                // format and PRESENT_SRC_KHR layout, ordered after the game's rendering by the
                // relay below -- is the capture source, whatever the game blitted into it. Only a
                // pass-through swapchain, which cannot be read, falls back to the game's own render
                // source (docs/RENDER_TAP_DESIGN.md), and then only one whose size and format are
                // known to be the swapchain's.
                let (tap, tap_check) = if sw.pass_through {
                    let tracker = self.tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    (tracker.tap_for(image), tracker.tap_matches(image, sw.width, sw.height, sw.format))
                } else {
                    (None, Ok(()))
                };
                if !sw.pass_through && !sw.image_usage.contains(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST) {
                    // Cannot happen (admission is exactly the enlarged usage), but reading an image
                    // without TRANSFER_SRC would be undefined behaviour on the GPU.
                    continue;
                }
                if !sw.image_usage.contains(vk::ImageUsageFlags::TRANSFER_SRC)
                    && state.shm.capture_requested()
                    && would_be_primary(self.device.handle(), sc, sw.width, sw.height)
                {
                    // A swapchain the layer could not admit cannot be read back: a capture of it is
                    // refused (said), never left waiting for a frame that cannot come.
                    crate::series::refuse_waiting(&state.shm, dump_owns_one_shot(), neural_forge_protocol::capture::reason::UNREADABLE);
                }
                if sw.pass_through && !sw.image_usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
                    // The compose/write-back path lands its result with
                    // `vkCmdCopyBufferToImage`, which is only legal on an image created
                    // with TRANSFER_DST usage. An un-enlarged pass-through swapchain
                    // often lacks it; writing anyway is undefined behaviour on the GPU.
                    static SAID_USAGE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !SAID_USAGE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        crate::log!(
                            "[layer] present skipped: swapchain is pass_through and was not created with TRANSFER_DST usage ({:?}) \
                                     -- the layer cannot legally write into it",
                            sw.image_usage
                        );
                        crate::logging::flush();
                    }
                    continue;
                }
                if sw.pass_through && !matches!(tap, Some((_, vk::ImageLayout::GENERAL))) {
                    // Why this frame produced no enhancement at all, said out loud.
                    //
                    // A pass-through swapchain can still be composed onto *if* the
                    // game's own render source (the image it blits into the swapchain)
                    // is tracked and currently in GENERAL. That is a layout
                    // coincidence: the tracked layout oscillates
                    // GENERAL -> TRANSFER_SRC_OPTIMAL -> GENERAL as the game records
                    // its own barriers, so whether present lands on a GENERAL means
                    // the difference between "the app enhances the frame" and "the app
                    // silently does nothing". Both have really happened on the same
                    // build minutes apart, which is exactly why this needs to be
                    // diagnosable from a log rather than guessed at.
                    //
                    // Logged once per distinct reason so it identifies the state
                    // without joining the per-barrier spam.
                    static REPORTED: Mutex<Vec<Option<vk::ImageLayout>>> = Mutex::new(Vec::new());
                    if first_report(&REPORTED, tap.map(|(_, layout)| layout)) {
                        match tap {
                            None => crate::log!(
                                "[layer] present skipped: swapchain is pass_through and this image has no tracked render source \
                                 -- nothing to compose from, so this frame is untouched"
                            ),
                            Some((_, layout)) => crate::log!(
                                "[layer] present skipped: swapchain is pass_through and its render source is in {layout:?}, not GENERAL \
                                 -- capture only triggers on GENERAL, so this frame is untouched"
                            ),
                        }
                        crate::logging::flush();
                    }
                    continue;
                }
                if let Err(reason) = tap_check {
                    // The render source is tracked and in GENERAL, but the capture would copy the
                    // swapchain's extent out of it and read its bytes as the swapchain's format:
                    // unless both are known to match, that is an out-of-bounds copy or misread
                    // pixels. Logged once per distinct reason.
                    static REPORTED_TAP: Mutex<Vec<&str>> = Mutex::new(Vec::new());
                    if first_report(&REPORTED_TAP, reason) {
                        crate::log!("[layer] present skipped: swapchain is pass_through and {reason} -- this frame is untouched");
                        crate::logging::flush();
                    }
                    continue;
                }
                if !claim_primary(self.device.handle(), sc, sw.width, sw.height) {
                    // Another swapchain (or another device) already holds the session's
                    // primary claim -- normal when a game keeps a second swapchain
                    // alive, but indistinguishable from a bug without saying so.
                    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        crate::log!("[layer] present skipped: this swapchain ({}x{}) is not the session's primary claim", sw.width, sw.height);
                        crate::logging::flush();
                    }
                    break;
                }
                let Some(queue_family) = self.queue_family(queue) else {
                    state.shm.set_layer_reason("Finished frame unavailable: presenting queue family is unknown");
                    // We've never seen this queue via a hooked `vkGetDeviceQueue`/
                    // `vkGetDeviceQueue2` call (e.g. an app using `VK_KHR_synchronization2`
                    // queue submission paths this layer doesn't intercept) -- no family
                    // to build a command pool on, so fail open rather than guess one.
                    //
                    // Silent until 2026-09-17, and silence here is indistinguishable
                    // from the app being broken: every present returns untouched while
                    // the layer looks perfectly healthy in every other respect.
                    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        crate::log!(
                            "[layer] present skipped: the presenting queue was never seen through vkGetDeviceQueue/vkGetDeviceQueue2, \
                             so its family is unknown and no command pool can be built -- every frame will pass through untouched \
                             ({} queues known)",
                            self.queue_families.read().map_or(0, |q| q.len())
                        );
                        crate::logging::flush();
                    }
                    break;
                };
                layer_slot = Some(slot);
                let width = sw.width;
                let height = sw.height;
                let proxy_format = swapchain::proxy_format_for(sw.format, sw.color_space);
                let bgr_order = swapchain::is_bgr_order(sw.format);
                let srgb = swapchain::is_srgb(sw.format);
                // Whether the frame can be read back for a capture (`crate::series`, 8-bit PNGs): never a 10-bit
                // one, HDR10 or SDR (refused above).
                let readable = sw.image_usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) && !ten_bit;
                // The sharpening reads and writes the swapchain's image itself: an admitted swapchain's (a pass-through
                // one's frames come from its render source, which is not sharpened).
                if !sw.pass_through && sw.image_usage.contains(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST) {
                    sharpen_target = Some(SharpenTarget {
                        swapchain: sc,
                        queue_family,
                        frame: crate::sharpen::Frame { image, layout: vk::ImageLayout::PRESENT_SRC_KHR, width, height, bgr: bgr_order, ten_bit, bt2020: pq10 },
                    });
                }
                let (capture_image, capture_layout) = match tap {
                    Some(source) if sw.pass_through => source,
                    _ => (image, vk::ImageLayout::PRESENT_SRC_KHR),
                };
                let State {
                    shm,
                    capture_pipeline,
                    direct_capture,
                    external_memory_host,
                    extended_usage,
                    gpu_compose,
                    original_scratch,
                    model_scratch,
                    inflight,
                    bootstrap_complete,
                    answer_scratch,
                    raw_answer_base,
                    raw_answer_generation,
                    last_answer,
                    last_answer_dims,
                    last_answer_encoded,
                    relay_semaphores,
                    engaged_swapchains,
                    series,
                    sharpen,
                    ..
                } = &mut *state;
                // The hold's state, for the hand-back, its captures and the model server: let go
                // before the post path's synchronous wait below. Busy, a hold runs on another thread
                // right now (DLSS runs, the model is applied before the upscaler): this present goes
                // as it is, and the hand-back and any capture are looked at again at the next one, which
                // finds it free (holds come once a DLSS frame; the hand-back is only due without them).
                let Some(mut hold_guard) = try_hold(&self.hold) else { break };
                let preupscale = &mut hold_guard.preupscale;
                // Another device's hold counts too (DLSS on a device without the swapchain); never
                // set with `NEURAL_FORGE_PREUPSCALE=off`, where no device holds.
                let held_elsewhere = crate::preupscale::active() && crate::preupscale::post_off_by_any_device(std::time::Instant::now());
                if self.preupscale.is_some() || held_elsewhere {
                    // Model mode: once this device (or another of the process) has held, the
                    // post-upscaler compose stays off until the hand-back (`preupscale::hand_back_at`: 30 s after
                    // the last held frame while DLSS Super Resolution still launches, 5 minutes while the game paused
                    // DLSS: a pause menu, a loading screen): the model is not applied a second time, and
                    // the model server's feature is not rebuilt at the output size and back at every
                    // loading screen. Logged on change.
                    static SUPPRESSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    let suppressed = preupscale.suppresses_post() || held_elsewhere;
                    if SUPPRESSED.swap(suppressed, std::sync::atomic::Ordering::Relaxed) != suppressed {
                        crate::log!(
                            "[preupscale] {}",
                            if suppressed {
                                "the model runs in the game's frame (before the upscaler or after DLSS), the game's DLSS has not started yet, or DLSS upscales without NGX's records (not on the Neural Forge Proton); the post-upscaler compose is off"
                            } else {
                                "the post-upscaler compose runs: no DLSS frame held for 30 s while DLSS still upscaled (DLAA, its input not held), 5 minutes without any DLSS Super Resolution or Ray Reconstruction evaluate (DLSS off, another upscaler, Frame Generation only), or no DLSS at all; or every pass is placed at present"
                            }
                        );
                        crate::logging::flush();
                    }
                    if suppressed {
                        // Captures are still served while frames are held (otherwise a `shmctl
                        // capture` request would stay pending): the presented frame, which already
                        // carries the model's edit made before DLSS, is read back as both halves of
                        // each pair, and the outcome says so.
                        if let Some(instance) = &self.instance {
                            if let Some(frames) = readable.then(|| preupscale.capture_at_due()).flatten() {
                                series.start(neural_forge_protocol::capture::Request { id: 0, frames }, &crate::dump::captures_dir(), shm.channel(), true);
                            }
                            take_capture(shm, series, readable, true);
                            // The readbacks below wait on the GPU: not with the hold's state.
                            drop(hold_guard);
                            // Sharpened before the capture's readback, so a capture shows what is presented.
                            if let Some(target) = sharpen_target.take() {
                                // SAFETY: as for `capture_untouched` below; nothing of the layer's was submitted yet.
                                sharpened = unsafe {
                                    sharpen_frame(
                                        &self.device,
                                        instance,
                                        self.physical_device,
                                        queue,
                                        &target,
                                        shm,
                                        sharpen,
                                        relay_semaphores,
                                        present_info,
                                        &mut relay_semaphore,
                                        engaged_swapchains,
                                    )
                                };
                            }
                            // SAFETY: `queue` is this present's, externally synchronized for its
                            // duration; nothing of the layer's was submitted for it yet.
                            unsafe {
                                capture_untouched(
                                    &self.device,
                                    instance,
                                    self.physical_device,
                                    queue,
                                    queue_family,
                                    image,
                                    (width, height, bgr_order),
                                    readable,
                                    series,
                                    relay_semaphores,
                                    present_info,
                                    &mut relay_semaphore,
                                    &mut series_wait,
                                    neural_forge_protocol::capture::reason::BEFORE_UPSCALER,
                                    (sc, engaged_swapchains),
                                );
                            }
                        }
                        break;
                    }
                    // The post path is about to write slot 0's proxy region (from the CPU, or on
                    // the GPU, possibly on another queue): a hold's write-back that still reads it
                    // must be finished first. Normally long done; bounded either way.
                    preupscale.recover_unfenced(&self.device);
                    if preupscale.post_held_off() {
                        // Left-behind hold work may still read slot 0: this frame goes on untouched.
                        break;
                    }
                    if preupscale.res.as_ref().is_some_and(crate::preupscale::Resources::pending) {
                        let mut gpu = None;
                        let drained = preupscale.res.as_mut().is_some_and(|r| r.wait_idle(&self.device, &mut gpu));
                        // (The hold after DLSS's output never leaves work pending: its worker waits for it.)
                        preupscale.note_writeback_gpu(gpu);
                        if !drained {
                            break;
                        }
                    }
                }
                // Paused by the VRAM guard: nothing would compose either, until the guard steps up again.
                let network_paused = self.preupscale.is_some() && preupscale.network_paused();
                if shm.model_known_unavailable() || network_paused {
                    // Nothing composes this session; a capture still shows what is presented.
                    drop(hold_guard);
                    if let Some(instance) = &self.instance {
                        take_capture(shm, series, readable, false);
                        // SAFETY: as for the held path above.
                        unsafe {
                            capture_untouched(
                                &self.device,
                                instance,
                                self.physical_device,
                                queue,
                                queue_family,
                                image,
                                (width, height, bgr_order),
                                readable,
                                series,
                                relay_semaphores,
                                present_info,
                                &mut relay_semaphore,
                                &mut series_wait,
                                neural_forge_protocol::capture::reason::MODEL_UNAVAILABLE,
                                (sc, engaged_swapchains),
                            );
                        }
                    }
                    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    static SAID_PAUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if network_paused {
                        if !SAID_PAUSED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            crate::log!("[layer] the post-upscaler compose captures nothing while the VRAM guard has the network paused");
                            crate::logging::flush();
                        }
                    } else if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        crate::log!("[layer] present skipped: the model server reported the model permanently unavailable for this session");
                        crate::logging::flush();
                    }
                    // The model server has permanently disabled itself for this session
                    // (see `ngx::ensure_feature`'s one-shot design) -- nothing will
                    // ever evaluate a captured frame, so paying for the capture
                    // itself (a full image<->buffer round trip plus a whole-frame
                    // `memcpy`, every single present call) is pure waste. Skip
                    // straight to a real no-op present, matching what "fail-open"
                    // should actually cost: nothing.
                    break;
                }
                // The effect switched off costs nothing: once the one-shot bootstrap is done and no
                // capture or series is asked for, `capture::run` would do nothing, so the relay below
                // (a submit of the layer's own) is skipped too and the frame presents with the
                // application's own waits.
                // `NEURAL_FORGE_CAPTURE_AT` starts its series before the idle check, so the model-off
                // runs of a flicker or added-detail comparison (`cargo xtask bench-iq`) capture too.
                if let Some(frames) = readable.then(|| preupscale.capture_at_due()).flatten() {
                    series.start(neural_forge_protocol::capture::Request { id: 0, frames }, &crate::dump::captures_dir(), shm.channel(), false);
                }
                // Said here, before the idle exit: once the effect is off `capture::run` is not reached, and neither
                // would its line be.
                let (effect_off, switched) = effect_off_and_switch(shm.composition_settings().map(|s| (s.neural_enabled, s.apply_model)), None);
                if let Some(line) = switched {
                    crate::log!("{line}");
                    crate::logging::flush();
                }
                if post_path_idle(effect_off, *bootstrap_complete, shm.capture_requested(), series.running()) {
                    break;
                }
                trial_frame = Some((width, height));
                // The application's present waits (its "rendering finished" semaphores)
                // are what make the swapchain image safe to read. Every capture/compose
                // submission below goes onto `queue` *before* the real present is
                // called, so without this the layer could read or overwrite the image
                // while the game -- which may render on a different queue than it
                // presents on -- is still drawing into it.
                //
                // A wait in a `vkQueueSubmit` batch orders every later submission on
                // that queue (Vulkan spec, "Semaphore Waiting": the second
                // synchronization scope includes all commands later in submission
                // order), for the stages in the wait's destination mask. So one
                // wait-only relay batch, ahead of all the layer's own work, covers every
                // submit `capture::run` might make. It consumes the application's
                // binary semaphores, so it re-signals a layer-owned one that the real
                // present waits on in their place.
                // SAFETY: `p_wait_semaphores` is valid for `wait_semaphore_count`
                // elements for the duration of this call.
                let app_waits: &[vk::Semaphore] = if present_info.wait_semaphore_count == 0 || present_info.p_wait_semaphores.is_null() {
                    &[]
                } else {
                    unsafe { std::slice::from_raw_parts(present_info.p_wait_semaphores, present_info.wait_semaphore_count as usize) }
                };
                if !app_waits.is_empty() {
                    // SAFETY: same queue-synchronization contract as `capture::run`
                    // below; `app_waits` are the application's own present waits.
                    match unsafe { relay_app_waits(&self.device, queue, relay_semaphores, image, app_waits) } {
                        Some(relay) => relay_semaphore = Some(relay),
                        None => {
                            shm.set_layer_reason("Finished frame unavailable: could not synchronize the application's present waits");
                            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                                crate::log!(
                                    "[layer] present skipped: could not relay the application's present wait semaphores, \
                                             so no layer work can safely read the swapchain image"
                                );
                                crate::logging::flush();
                            }
                            break;
                        }
                    }
                }
                if let Some(instance) = &self.instance {
                    engaged_swapchains.insert(sc);
                    // A capture request (`crate::series`): the one-shot pair or a series, read back
                    // around `capture::run`. Before `capture::run` has opened the mapping this finds
                    // nothing, and the capture starts one present later.
                    take_capture(shm, series, readable, false);
                    // The native backend answers this path's requests itself (`preupscale::native_post`).
                    preupscale.ensure_post_server(&self.device, instance, self.physical_device, *external_memory_host, shm);
                    drop(hold_guard);
                    let observing = readable && series.running();
                    if observing {
                        // SAFETY: as for `capture::run` below; `readable` checked TRANSFER_SRC, and
                        // the relay above (if any) is the only layer submission so far.
                        unsafe { series.before(&self.device, instance, self.physical_device, queue, queue_family, image, width, height) };
                    }
                    // SAFETY: `queue` is the same queue this present call was made on,
                    // externally synchronized for its duration by the same Vulkan rule
                    // that lets the caller call `vkQueuePresentKHR` on it at all right
                    // after this returns -- exactly this function's own safety
                    // contract. `image` is one of `sc`'s own images, currently
                    // `PRESENT_SRC_KHR` per `vkQueuePresentKHR`'s precondition on every
                    // image it's about to present.
                    unsafe {
                        wait_semaphore = capture::run(
                            &self.device,
                            instance,
                            self.physical_device,
                            queue,
                            queue_family,
                            capture_image,
                            capture_layout,
                            image,
                            width,
                            height,
                            proxy_format,
                            bgr_order,
                            capture::ScratchSource { srgb, extended_usage: *extended_usage },
                            capture_pipeline,
                            direct_capture,
                            external_memory_host,
                            gpu_compose,
                            shm,
                            original_scratch,
                            model_scratch,
                            inflight,
                            bootstrap_complete,
                            answer_scratch,
                            raw_answer_base,
                            raw_answer_generation,
                            last_answer,
                            last_answer_dims,
                            last_answer_encoded,
                        );
                    }
                    if observing {
                        // SAFETY: same present, same queue, right after `before`. When the readback
                        // waited on the composition's semaphore, the present must not wait on it too.
                        match unsafe { series.after(&self.device, queue, image, width, height, bgr_order, wait_semaphore, capture::untouched_reason()) } {
                            crate::series::PresentWait::Unchanged => {}
                            crate::series::PresentWait::Consumed => {
                                series_consumed = wait_semaphore.take().map(|s| (s, Some(crate::present_sync::LastUse::Done)));
                                series_composed |= series_consumed.is_some();
                            }
                            crate::series::PresentWait::ConsumedUnordered => {
                                series_consumed = wait_semaphore.take().map(|s| (s, Some(crate::present_sync::LastUse::Unknown)));
                                series_composed |= series_consumed.is_some();
                            }
                            crate::series::PresentWait::Alongside(semaphore) => {
                                series_composed |= wait_semaphore.is_some();
                                series_wait = Some(semaphore);
                            }
                            crate::series::PresentWait::Instead(semaphore) => {
                                // The present waits on `semaphore`, signalled once the readback that
                                // waited on the composition's semaphore has run.
                                series_consumed = wait_semaphore.take().map(|s| (s, None));
                                series_composed |= series_consumed.is_some();
                                series_wait = Some(semaphore);
                            }
                        }
                    }
                    if capture::take_setup_failure() {
                        // Capture resources could not be built for this swapchain. It holds the
                        // primary claim but cannot drive the channel, which would keep every peer
                        // of equal or smaller area from taking over; give the claim up. It is
                        // taken again (and the build retried) on the next present.
                        release_primary(self.device.handle(), sc);
                    }
                }
                if let Some(entry) = state.warmup.get_mut(&sc) {
                    entry.1 = layer_start.elapsed();
                }
                break;
            }
            // Every other path: the sharpening after all of the layer's work for the frame (the model's composition
            // and a capture's readback on the finished-frame path, which then shows the frame unsharpened).
            if let (Some(target), Some(instance)) = (sharpen_target.take(), &self.instance) {
                let State { shm, sharpen, relay_semaphores, engaged_swapchains, .. } = &mut *state;
                // SAFETY: `queue` is this present's, externally synchronized for its duration; the target is its
                // image, back in `PRESENT_SRC_KHR` after anything of the layer's (each submit on this queue).
                sharpened = unsafe {
                    sharpen_frame(
                        &self.device,
                        instance,
                        self.physical_device,
                        queue,
                        &target,
                        shm,
                        sharpen,
                        relay_semaphores,
                        present_info,
                        &mut relay_semaphore,
                        engaged_swapchains,
                    )
                };
            }
            if let Some(engaged) = any_engaged {
                note_engaged(engaged);
            }
        }

        // While the network loads the model server answers with the frames themselves, composed like any answer, and while
        // the channel rests the one-present-late path shows frames it never sent. The finished frame's trial timed
        // both GPUs on such frames and chose by them, and counted they say that the model runs where it does not.
        let composited = (wait_semaphore.is_some() || series_composed) && capture::showed_model();
        note_present_rate(composited);
        self.composited.store(composited, std::sync::atomic::Ordering::Relaxed);
        // The finished frame's measured choice between the second GPU and the game's (`offload_trial`, #63).
        #[cfg(target_arch = "x86_64")]
        // A present of another window or device (a launcher, a second swapchain) pauses nothing: only the primary
        // swapchain's presents count, and its idle ones (the effect off, the path not engaged) pause the trial.
        if crate::preupscale::offload::Choice::current() != crate::preupscale::offload::Choice::Off
            && (trial_frame.is_some() || {
                // SAFETY: `p_swapchains` holds `swapchain_count` handles for the duration of this call.
                let swapchains = if present_info.p_swapchains.is_null() {
                    &[][..]
                } else {
                    unsafe { std::slice::from_raw_parts(present_info.p_swapchains, present_info.swapchain_count as usize) }
                };
                swapchains.iter().any(|&s| is_primary(self.device.handle(), s))
            })
        {
            crate::preupscale::offload_trial::finished_present(
                trial_frame,
                std::time::Instant::now(),
                crate::preupscale::offload::active(),
                composited,
                crate::preupscale::native::post_miss(self.device.handle()),
            );
        }

        // SAFETY: `present_info` is valid for the duration of this call; `next_present`
        // was resolved from the next layer/driver's own proc-addr table.
        // The finished-frame sink: this present names one of the layer's pool handles, so the delivery is
        // `Pool::finish` with the final combined wait list below and the game's present number, and the driver's
        // present is never called.
        // SAFETY: `p_swapchains` names `swapchain_count` swapchains for the duration of this call.
        let sink =
            present_info.swapchain_count == 1 && !present_info.p_swapchains.is_null() && crate::gpu2_present::is_pool(unsafe { *present_info.p_swapchains });
        let result = if sink {
            // The final wait list of the frame, consumed once by the pool's submit; the image is left where the
            // processing left it (`PRESENT_SRC_KHR`, as a present would want it).
            let combined = self.combined_waits(present_info, relay_semaphore, wait_semaphore, series_wait, sharpened);
            // SAFETY: `p_image_indices` names the swapchain for this call, and `info`'s chain is the presenter's.
            let (index, number) = unsafe {
                let index = if present_info.p_image_indices.is_null() { 0 } else { *present_info.p_image_indices };
                (index, crate::gpu2_present::sink_frame(present_info))
            };
            self.gpu2_pool_finish(queue, unsafe { *present_info.p_swapchains }, index, &combined, number)
        } else if relay_semaphore.is_some() || wait_semaphore.is_some() || series_wait.is_some() || sharpened.is_some() {
            // Never drop a dependency the application had: either its own wait
            // semaphores go through unchanged (the layer did no relay), or the relay
            // batch already waited on them and its semaphore stands in for them.
            // `capture::run`'s own compute work is an *additional* dependency.
            let combined = self.combined_waits(present_info, relay_semaphore, wait_semaphore, series_wait, sharpened);
            // Copies every other field (`p_next`, `swapchain_count`, `p_swapchains`,
            // `p_image_indices`, `p_results`) unchanged from the app's own
            // `present_info` -- only the wait-semaphore list is actually different.
            let modified_info = vk::PresentInfoKHR { wait_semaphore_count: combined.len() as u32, p_wait_semaphores: combined.as_ptr(), ..*present_info };
            // What tells when the waits on the layer's semaphores complete (`crate::present_sync`), so the
            // semaphores of a destroyed swapchain can be freed. Nothing is submitted for it.
            use crate::present_sync::{LastUse, Tracking};
            let (tracking, fence) = {
                let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let tracking = match layer_slot.filter(|&slot| slot < present_info.swapchain_count as usize) {
                    // SAFETY: the application's chain, valid for this call; only read.
                    Some(slot) => crate::present_sync::tracking(state.present_fences, unsafe { crate::present_sync::app_present_fence(present_info, slot) }),
                    None => Tracking::Untracked,
                };
                // SAFETY: the device's own fences.
                let fence = (tracking == Tracking::PresentFence).then(|| unsafe { state.present_tickets.take(&self.device) }).flatten();
                let tracking = if tracking == Tracking::PresentFence && fence.is_none() { Tracking::Untracked } else { tracking };
                if tracking != Tracking::PresentFence {
                    // Known before the present: noted now, so the present costs no second lock.
                    let last = if tracking == Tracking::AppFenced { LastUse::AppFenced } else { LastUse::Unknown };
                    note_present_waits(&mut state, relay_semaphore, wait_semaphore, sharpened, last);
                    note_series_consumed(&mut state, series_consumed, last);
                }
                (tracking, fence)
            };
            match (fence, layer_slot) {
                (Some(fence), Some(slot)) => {
                    // The application chained no present fences (`tracking`): the layer's go in front of
                    // its chain, a fence for the swapchain it worked on and none for the others.
                    let fences = crate::present_sync::PresentFences::new(present_info.swapchain_count, slot, fence, present_info.p_next);
                    let fenced = vk::PresentInfoKHR { p_next: std::ptr::from_ref(&fences.info).cast(), ..modified_info };
                    // SAFETY: as below; `fences` outlives the call, and the device has
                    // `swapchainMaintenance1` enabled (`State::present_fences`).
                    let result = unsafe {
                        let _shared = crate::shared_queue::guard_if(self.shared_queue, queue);
                        next_present(queue, &fenced)
                    };
                    let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    let ticket = if crate::present_sync::present_fence_signals(result, crate::present_sync::gamescope_wsi()) {
                        state.present_tickets.submitted(fence)
                    } else {
                        state.present_tickets.stranded(fence)
                    };
                    note_present_waits(&mut state, relay_semaphore, wait_semaphore, sharpened, LastUse::Ticket(ticket));
                    note_series_consumed(&mut state, series_consumed, LastUse::Ticket(ticket));
                    debug_assert_eq!(tracking, Tracking::PresentFence);
                    result
                }
                (fence, _) => {
                    if let Some(fence) = fence {
                        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).present_tickets.unused(fence);
                    }
                    // SAFETY: `modified_info` is valid for the duration of this call --
                    // `combined` (which it borrows from) outlives it; `next_present` was
                    // resolved from the next layer/driver's own proc-addr table.
                    unsafe {
                        let _shared = crate::shared_queue::guard_if(self.shared_queue, queue);
                        next_present(queue, &modified_info)
                    }
                }
            }
        } else {
            // Nothing of the layer's to wait on: a semaphore the series consumed has a known last use
            // (`series_wait` would be set otherwise).
            if series_consumed.is_some() {
                note_series_consumed(
                    &mut self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner),
                    series_consumed,
                    crate::present_sync::LastUse::Unknown,
                );
            }
            // SAFETY: `present_info` is valid for the duration of this call;
            // `next_present` was resolved from the next layer/driver's own
            // proc-addr table.
            unsafe {
                let _shared = crate::shared_queue::guard_if(self.shared_queue, queue);
                next_present(queue, present_info)
            }
        };
        LayerResult::Handled(result.result())
    }
}

#[cfg(test)]
mod tap_source_lifetime_tests {
    use super::*;
    use ash::vk::Handle;

    fn image(raw: u64) -> vk::Image {
        vk::Image::from_raw(raw)
    }

    /// Each "present skipped" reason is reported once, also when two of them alternate from present to
    /// present (remembering only the last one logged and flushed on every present).
    #[test]
    fn a_skip_reason_is_reported_once_even_when_reasons_alternate() {
        let seen: Mutex<Vec<Option<vk::ImageLayout>>> = Mutex::new(Vec::new());
        let reports: Vec<bool> = [None, Some(vk::ImageLayout::TRANSFER_SRC_OPTIMAL), None, Some(vk::ImageLayout::TRANSFER_SRC_OPTIMAL), None]
            .into_iter()
            .map(|reason| first_report(&seen, reason))
            .collect();
        assert_eq!(reports, [true, true, false, false, false]);
        assert!(first_report(&seen, Some(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)), "a new reason is still reported");
    }

    /// A pool reset or destroyed takes its buffers' recorded tap-source layouts with it; another
    /// pool's are kept.
    #[test]
    fn a_pool_reset_or_destroy_drops_its_buffers_recorded_layouts() {
        let mut state = TapTracker::default();
        let (pool_a, pool_b) = (vk::CommandPool::from_raw(1), vk::CommandPool::from_raw(2));
        let (a1, a2, b1) = (vk::CommandBuffer::from_raw(11), vk::CommandBuffer::from_raw(12), vk::CommandBuffer::from_raw(21));
        state.allocated(pool_a, &[a1, a2]);
        state.allocated(pool_b, &[b1]);
        for cb in [a1, a2, b1] {
            state.pending.insert(cb, vec![(image(5), vk::ImageLayout::GENERAL)]);
        }
        state.reset_pool(pool_a, false);
        assert!(!state.pending.contains_key(&a1) && !state.pending.contains_key(&a2));
        assert!(state.pending.contains_key(&b1), "another pool's buffer keeps its layouts");
        assert!(state.pools.contains_key(&pool_a), "a reset pool keeps its buffers");
        state.free(pool_b, &[b1]);
        assert!(state.pools[&pool_b].is_empty() && state.pending.is_empty());
        state.pending.insert(a1, vec![(image(5), vk::ImageLayout::GENERAL)]);
        state.reset_pool(pool_a, true);
        assert!(state.pending.is_empty() && !state.pools.contains_key(&pool_a));
    }

    /// The exact scenario `prune_orphaned_tap_source`'s own doc comment describes:
    /// once nothing in `tap_sources_by_destination` points at a source any more, its
    /// `tapped_source_layouts` entry must actually go, not sit there for the rest of
    /// the process's life -- real 2026-09-16 bug, this guards against reintroducing it.
    #[test]
    fn prune_orphaned_tap_source_removes_a_truly_unreferenced_source() {
        let mut state = TapTracker::default();
        let source = image(1);
        state.tapped_source_layouts.insert(source, vk::ImageLayout::GENERAL);
        // No entry in `tap_sources_by_destination` points at `source` at all.
        prune_orphaned_tap_source(&mut state, source);
        assert!(!state.tapped_source_layouts.contains_key(&source));
    }

    #[test]
    fn prune_orphaned_tap_source_keeps_a_source_still_referenced_elsewhere() {
        let mut state = TapTracker::default();
        let source = image(1);
        state.tapped_source_layouts.insert(source, vk::ImageLayout::GENERAL);
        // A second, still-live destination also reads from this same source image --
        // pruning must not remove it out from under that live reference.
        state.tap_sources_by_destination.insert(image(2), source);
        prune_orphaned_tap_source(&mut state, source);
        assert!(state.tapped_source_layouts.contains_key(&source));
    }

    /// Simulates `destroy_swapchain_khr`'s own cleanup loop directly against `State`
    /// (its real trait method needs a live Vulkan device this test has no reason to
    /// stand up) -- proves a destroyed swapchain's own destination images no longer
    /// leave their source orphaned in `tapped_source_layouts` once nothing else
    /// references it, the actual leak this session found via a real GPU hang.
    #[test]
    fn destroying_the_only_swapchain_referencing_a_source_prunes_it() {
        let mut state = TapTracker::default();
        let source = image(10);
        let destination = image(20);
        state.tapped_source_layouts.insert(source, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        state.tap_sources_by_destination.insert(destination, source);

        // What `destroy_swapchain_khr` does for each of the destroyed swapchain's own
        // images.
        if let Some(removed_source) = state.tap_sources_by_destination.remove(&destination) {
            prune_orphaned_tap_source(&mut state, removed_source);
        }

        assert!(!state.tap_sources_by_destination.contains_key(&destination));
        assert!(!state.tapped_source_layouts.contains_key(&source));
    }

    /// Two live swapchains sharing one source image (a real, normal case -- e.g. the
    /// same off-screen render target blitted into two different swapchains): only
    /// destroying *both* destinations should prune the shared source.
    #[test]
    fn a_source_shared_by_two_destinations_survives_until_both_are_gone() {
        let mut state = TapTracker::default();
        let source = image(10);
        state.tapped_source_layouts.insert(source, vk::ImageLayout::GENERAL);
        state.tap_sources_by_destination.insert(image(20), source);
        state.tap_sources_by_destination.insert(image(21), source);

        state.tap_sources_by_destination.remove(&image(20));
        prune_orphaned_tap_source(&mut state, source);
        assert!(state.tapped_source_layouts.contains_key(&source), "still referenced by image(21)");

        state.tap_sources_by_destination.remove(&image(21));
        prune_orphaned_tap_source(&mut state, source);
        assert!(!state.tapped_source_layouts.contains_key(&source));
    }

    /// `observe_swapchain_write`'s own re-target case: a destination that starts
    /// pointing at one source and later points at a different one must orphan-check
    /// the *old* source, the same way losing the destination entirely does.
    #[test]
    fn retargeting_a_destination_to_a_new_source_prunes_the_old_one_if_unreferenced() {
        let mut state = TapTracker::default();
        let destination = image(20);
        let old_source = image(1);
        let new_source = image(2);
        state.tapped_source_layouts.insert(old_source, vk::ImageLayout::GENERAL);
        state.tap_sources_by_destination.insert(destination, old_source);

        // What `observe_swapchain_write` does when a destination's source changes.
        state.tapped_source_layouts.insert(new_source, vk::ImageLayout::GENERAL);
        if let Some(previous_source) = state.tap_sources_by_destination.insert(destination, new_source) {
            if previous_source != new_source {
                prune_orphaned_tap_source(&mut state, previous_source);
            }
        }

        assert!(!state.tapped_source_layouts.contains_key(&old_source));
        assert!(state.tapped_source_layouts.contains_key(&new_source));
    }

    /// `destroy_image`'s own logic against `State`: the game destroying a *source*
    /// image (its own render target) while the swapchain that reads from it is still
    /// alive must drop both the layout entry and every destination mapping naming it
    /// -- the handle-reuse hazard `prune_orphaned_tap_source`'s doc comment describes,
    /// which destination-side pruning alone can never catch.
    #[test]
    fn destroying_a_source_image_drops_its_layout_and_every_mapping_to_it() {
        let mut state = TapTracker::default();
        let source = image(10);
        let unrelated_source = image(11);
        state.tapped_source_layouts.insert(source, vk::ImageLayout::GENERAL);
        state.tapped_source_layouts.insert(unrelated_source, vk::ImageLayout::GENERAL);
        state.tap_sources_by_destination.insert(image(20), source);
        state.tap_sources_by_destination.insert(image(21), source);
        state.tap_sources_by_destination.insert(image(22), unrelated_source);

        // What `destroy_image` does when the game frees `source`.
        if state.tapped_source_layouts.remove(&source).is_some() {
            state.tap_sources_by_destination.retain(|_, src| *src != source);
        }

        assert!(!state.tapped_source_layouts.contains_key(&source));
        assert!(!state.tap_sources_by_destination.contains_key(&image(20)));
        assert!(!state.tap_sources_by_destination.contains_key(&image(21)));
        // The unrelated source and its own destination are untouched.
        assert!(state.tapped_source_layouts.contains_key(&unrelated_source));
        assert_eq!(state.tap_sources_by_destination.get(&image(22)), Some(&unrelated_source));
    }
}

#[cfg(test)]
mod lock_structure_tests {
    use super::*;

    /// A present in its synchronous wait holds `State`; a submit (the hold, its queue table, the
    /// post path's slot check) must neither wait on it nor deadlock: the hold's state and the queue
    /// table are their own locks, and the slot check only `try_lock`s `State`.
    #[test]
    fn a_submit_never_waits_on_a_present_in_its_answer_wait() {
        let Some((_entry, instance, _physical, device, queue, family)) = crate::composition::gpu::test_device() else {
            eprintln!("no Vulkan device; skipping");
            return;
        };
        let state = Arc::new(Mutex::new(State::default()));
        let hold = Arc::new(Mutex::new(HoldState::default()));
        let families = std::sync::RwLock::new(HashMap::from([(queue, family)]));
        let (entered, waiting) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel::<()>();
        let present = {
            let (state, hold) = (state.clone(), hold.clone());
            std::thread::spawn(move || {
                // The present: State for its whole duration, the hold's state only briefly.
                let _state = state.lock().unwrap();
                drop(hold.lock().unwrap());
                entered.send(()).unwrap();
                // The answer wait, until the submit side is done: it ends on its own (and the test fails)
                // only when the submit side is stuck behind it.
                released.recv_timeout(std::time::Duration::from_secs(30)).is_ok()
            })
        };
        waiting.recv().unwrap();
        let held = hold.lock().unwrap();
        assert_eq!(family_of(&families, queue), Some(family));
        assert!(post_slot_busy(&state, &device), "a State held by the present is a post path at work");
        drop(held);
        release.send(()).unwrap();
        assert!(present.join().unwrap(), "the submit side waited on the present");
        assert!(!post_slot_busy(&state, &device), "free once the present is done");
        unsafe {
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    /// The barrier hooks take the tracker's lock only with image barriers and a known tap source.
    #[test]
    fn barriers_skip_the_tracker_until_a_tap_source_exists() {
        use ash::vk::Handle;
        let flag = std::sync::atomic::AtomicBool::new(false);
        let mut tracker = TapTracker::default();
        flag.store(tracker.has_sources(), std::sync::atomic::Ordering::Release);
        assert!(!barriers_tracked(&flag, 3), "no source: no lock");
        tracker.tap_sources_by_destination.insert(vk::Image::from_raw(1), vk::Image::from_raw(2));
        flag.store(tracker.has_sources(), std::sync::atomic::Ordering::Release);
        assert!(barriers_tracked(&flag, 3));
        assert!(!barriers_tracked(&flag, 0), "no image barrier: nothing to record");
    }

    /// One swapchain that does not render steadily (first in the present) does not stop a later one
    /// that does from being processed, and the present counts as engaged.
    #[test]
    fn a_present_is_engaged_when_any_swapchain_is() {
        let combine = |states: &[bool]| states.iter().fold(None, |acc, &e| Some(engaged_so_far(acc, e)));
        assert_eq!(combine(&[false, true]), Some(true));
        assert_eq!(combine(&[true, false]), Some(true));
        assert_eq!(combine(&[false, false]), Some(false));
        assert_eq!(combine(&[]), None);
        let source = include_str!("device.rs");
        let present = &source[source.find("fn queue_present_khr(").unwrap()..];
        let gate = &present[present.find("if !engaged {").unwrap()..];
        assert!(gate[..gate.find('}').unwrap()].contains("continue;"), "a swapchain not rendering steadily moves on to the next");
    }
}

#[cfg(test)]
mod steady_tests {
    use super::*;
    use ash::vk::Handle;

    /// On a swapchain the second GPU's presenter delivers on, the game's own presents decide, however the delivered
    /// frames are spaced; on any other, its presents do.
    #[test]
    fn the_games_presents_decide_where_the_second_gpu_delivers() {
        let mut state = State::default();
        let (pool, own) = (vk::SwapchainKHR::from_raw(1 << 63 | 1), vk::SwapchainKHR::from_raw(2));
        let t0 = std::time::Instant::now();
        let at = |ms: u64| t0 + std::time::Duration::from_millis(ms);
        state.game_steady.insert(pool, true);
        assert!(state.renders_steadily(pool, at(0)) && state.renders_steadily(pool, at(900)), "a steady game, a viewer that pauses");
        state.game_steady.insert(pool, false);
        assert!(!(0..400).any(|i| state.renders_steadily(pool, at(1000 + i * 16))), "the game loads, whatever is delivered");
        assert!((0..400).any(|i| state.renders_steadily(own, at(i * 16))), "the game's own swapchain warms up by its presents");
    }
}

#[cfg(test)]
mod submit_order_tests {
    use super::*;

    /// The usage an image is created with and the usage its memory-requirements query is answered for
    /// are one rule: an RG16F or (the edit cache on) depth image gets `TRANSFER_SRC`, a colour candidate
    /// (RGBA16F or B10G11R11, sampled or storage, rendered or written into, one level and layer: DLSS's colour
    /// input, which the hold inside DLSS's buffer copies in and back) `TRANSFER_SRC | TRANSFER_DST`, a texture
    /// (only sampled) or one that shares its memory or already has it does not, and nothing else changes.
    #[test]
    fn images_are_created_and_queried_with_the_same_added_usage() {
        let base = vk::ImageCreateInfo {
            image_type: vk::ImageType::TYPE_2D,
            format: vk::Format::R16G16_SFLOAT,
            extent: vk::Extent3D { width: 64, height: 32, depth: 1 },
            samples: vk::SampleCountFlags::TYPE_1,
            tiling: vk::ImageTiling::OPTIMAL,
            usage: vk::ImageUsageFlags::STORAGE,
            mip_levels: 1,
            array_layers: 1,
            ..Default::default()
        };
        let added = copyable_create_info(&base).expect("RG16F gets TRANSFER_SRC");
        assert_eq!(added.usage, vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC);
        assert_eq!((added.format, added.extent, added.tiling), (base.format, base.extent, base.tiling), "nothing else changes");
        let depth = vk::ImageCreateInfo { format: vk::Format::D32_SFLOAT_S8_UINT, usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, ..base };
        assert_eq!(copyable_create_info(&depth).is_some(), crate::preupscale::edit_cache_on());
        let external = vk::ExternalMemoryImageCreateInfo::default();
        let shared = vk::ImageCreateInfo { p_next: std::ptr::from_ref(&external).cast(), ..base };
        assert!(copyable_create_info(&shared).is_none(), "shared memory: as asked");
        let has = vk::ImageCreateInfo { usage: vk::ImageUsageFlags::TRANSFER_SRC, ..base };
        assert!(copyable_create_info(&has).is_none());
        // Indiana Jones and the Great Circle's colour input (#51): SAMPLED | STORAGE | COLOR_ATTACHMENT.
        let indy = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        let transfer = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        for format in [vk::Format::R16G16B16A16_SFLOAT, vk::Format::B10G11R11_UFLOAT_PACK32] {
            let colour = vk::ImageCreateInfo { format, usage: indy, ..base };
            assert_eq!(copyable_create_info(&colour).map(|i| i.usage), Some(indy | transfer), "{format:?}");
            let sampled = vk::ImageCreateInfo { format, usage: vk::ImageUsageFlags::SAMPLED, ..base };
            assert!(copyable_create_info(&sampled).is_none(), "a texture: only sampled");
            let rendered = vk::ImageCreateInfo { format, usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT, ..base };
            let rendered_usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT | transfer;
            assert_eq!(copyable_create_info(&rendered).map(|i| i.usage), Some(rendered_usage));
            let half = vk::ImageCreateInfo { format, usage: indy | vk::ImageUsageFlags::TRANSFER_SRC, ..base };
            assert_eq!(copyable_create_info(&half).map(|i| i.usage), Some(indy | transfer), "the missing one only");
            assert!(copyable_create_info(&vk::ImageCreateInfo { usage: indy | transfer, ..colour }).is_none(), "has both");
        }
        let colour = vk::ImageCreateInfo { format: vk::Format::R16G16B16A16_SFLOAT, usage: indy, ..base };
        // Not a colour candidate: only an attachment (never read by a shader), multisampled, 3D, linear, shared.
        assert!(copyable_create_info(&vk::ImageCreateInfo { usage: vk::ImageUsageFlags::COLOR_ATTACHMENT, ..colour }).is_none());
        assert!(copyable_create_info(&vk::ImageCreateInfo { samples: vk::SampleCountFlags::TYPE_4, ..colour }).is_none());
        assert!(copyable_create_info(&vk::ImageCreateInfo { image_type: vk::ImageType::TYPE_3D, ..colour }).is_none());
        assert!(copyable_create_info(&vk::ImageCreateInfo { tiling: vk::ImageTiling::LINEAR, ..colour }).is_none());
        assert!(copyable_create_info(&vk::ImageCreateInfo { p_next: std::ptr::from_ref(&external).cast(), ..colour }).is_none());
        assert!(copyable_create_info(&vk::ImageCreateInfo { format: vk::Format::R8G8B8A8_UNORM, ..colour }).is_none());
    }
    use ash::vk::Handle;

    fn image(raw: u64) -> vk::Image {
        vk::Image::from_raw(raw)
    }
    fn cb(raw: u64) -> vk::CommandBuffer {
        vk::CommandBuffer::from_raw(raw)
    }

    fn tracker_with_swapchain() -> TapTracker {
        let mut t = TapTracker::default();
        t.swapchain_images.insert(image(100));
        t
    }

    /// The bug being fixed: a layout recorded into a command buffer must not be
    /// visible to the present hook until that buffer is actually submitted.
    #[test]
    fn recorded_layout_is_invisible_until_submit() {
        let mut t = tracker_with_swapchain();
        assert_eq!(t.observe_write(cb(1), image(1), vk::ImageLayout::TRANSFER_SRC_OPTIMAL, image(100)), Some(true));
        assert_eq!(t.tap_for(image(100)), None);
        t.commit_submit([cb(1)].into_iter());
        assert_eq!(t.tap_for(image(100)), Some((image(1), vk::ImageLayout::TRANSFER_SRC_OPTIMAL)));
    }

    /// Two buffers recorded in one order and submitted in the other: the committed
    /// layout is the last *submitted* one.
    #[test]
    fn submission_order_wins_over_recording_order() {
        let mut t = tracker_with_swapchain();
        t.observe_write(cb(1), image(1), vk::ImageLayout::TRANSFER_SRC_OPTIMAL, image(100));
        t.record_barrier(cb(2), image(1), vk::ImageLayout::GENERAL); // recorded second...
        t.commit_submit([cb(2), cb(1)].into_iter()); // ...submitted first
        assert_eq!(t.tap_for(image(100)).map(|x| x.1), Some(vk::ImageLayout::TRANSFER_SRC_OPTIMAL));
    }

    #[test]
    fn a_barrier_after_the_blit_in_the_same_buffer_is_the_final_layout() {
        let mut t = tracker_with_swapchain();
        t.observe_write(cb(1), image(1), vk::ImageLayout::TRANSFER_SRC_OPTIMAL, image(100));
        t.record_barrier(cb(1), image(1), vk::ImageLayout::GENERAL);
        t.commit_submit([cb(1)].into_iter());
        assert_eq!(t.tap_for(image(100)).map(|x| x.1), Some(vk::ImageLayout::GENERAL));
    }

    #[test]
    fn unsubmitted_and_re_recorded_buffers_never_commit() {
        let mut t = tracker_with_swapchain();
        t.observe_write(cb(1), image(1), vk::ImageLayout::GENERAL, image(100));
        t.begin_recording(cb(1)); // buffer re-recorded: old contents are gone
        t.commit_submit([cb(1)].into_iter());
        assert_eq!(t.tap_for(image(100)), None);
    }

    /// A buffer-only `vkCmdPipelineBarrier2` passes no image barriers and a null pointer.
    /// Building a slice from that null pointer aborted debug builds (and was silent UB in
    /// release ones).
    #[test]
    fn a_buffer_only_barrier2_has_no_image_barriers_and_does_not_touch_the_null_pointer() {
        let buffer_barrier = vk::BufferMemoryBarrier2::default();
        let info = vk::DependencyInfo {
            buffer_memory_barrier_count: 1,
            p_buffer_memory_barriers: &buffer_barrier,
            image_memory_barrier_count: 0,
            p_image_memory_barriers: std::ptr::null(),
            ..Default::default()
        };
        assert!(barrier2_images(&info).is_none());
        let image_barrier = vk::ImageMemoryBarrier2 { image: image(5), new_layout: vk::ImageLayout::GENERAL, ..Default::default() };
        let with_image = vk::DependencyInfo { image_memory_barrier_count: 1, p_image_memory_barriers: &image_barrier, ..info };
        assert_eq!(barrier2_images(&with_image).map(|b| b[0].image), Some(image(5)));
    }

    #[test]
    fn barriers_on_unrelated_images_are_ignored() {
        let mut t = tracker_with_swapchain();
        t.record_barrier(cb(1), image(7), vk::ImageLayout::GENERAL);
        assert!(t.pending.is_empty());
    }

    #[test]
    fn writes_into_non_swapchain_images_are_ignored() {
        let mut t = tracker_with_swapchain();
        assert_eq!(t.observe_write(cb(1), image(1), vk::ImageLayout::GENERAL, image(555)), None);
        assert!(t.pending.is_empty() && t.tap_sources_by_destination.is_empty());
    }

    #[test]
    fn secondary_buffers_contribute_when_executed() {
        let mut t = tracker_with_swapchain();
        t.observe_write(cb(1), image(1), vk::ImageLayout::GENERAL, image(100));
        t.execute_secondary(cb(9), &[cb(1)]);
        t.commit_submit([cb(9)].into_iter());
        assert_eq!(t.tap_for(image(100)).map(|x| x.1), Some(vk::ImageLayout::GENERAL));
        t.free(vk::CommandPool::null(), &[cb(1), cb(9)]);
        assert!(t.pending.is_empty());
    }

    #[test]
    fn a_source_destroyed_before_submit_is_not_committed() {
        let mut t = tracker_with_swapchain();
        t.observe_write(cb(1), image(1), vk::ImageLayout::GENERAL, image(100));
        t.tap_sources_by_destination.clear(); // what destroy_image does to a source
        t.commit_submit([cb(1)].into_iter());
        assert!(t.tapped_source_layouts.is_empty());
    }

    fn color_image(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        width: u32,
        height: u32,
        format: vk::Format,
    ) -> (vk::Image, vk::DeviceMemory, vk::ImageCreateInfo<'static>) {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { device.create_image(&info, None) }.unwrap();
        let reqs = unsafe { device.get_image_memory_requirements(image) };
        let type_index = (0..mem_props.memory_type_count)
            .find(|&i| {
                reqs.memory_type_bits & (1 << i) != 0 && mem_props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .unwrap();
        let memory =
            unsafe { device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(type_index), None) }.unwrap();
        unsafe { device.bind_image_memory(image, memory, 0) }.unwrap();
        (image, memory, info)
    }

    fn layout_barrier(image: vk::Image, old: vk::ImageLayout, new: vk::ImageLayout) -> vk::ImageMemoryBarrier<'static> {
        vk::ImageMemoryBarrier::default()
            .old_layout(old)
            .new_layout(new)
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::TRANSFER_READ)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
    }

    /// The render tap on a real (lavapipe) device, recorded through the same tracker calls the
    /// hooks make: a game that blits a smaller render target up into the swapchain, or one in a
    /// different format, must not be tapped (the capture would copy the swapchain's extent out
    /// of a smaller image, or read its bytes as the wrong format); an unscaled copy of a
    /// same-format target is, and the capture reads it in GENERAL without transitioning it.
    #[test]
    fn render_tap_is_used_only_when_its_source_matches_the_swapchain() {
        let Some((_entry, instance, physical, device, queue, family)) = crate::composition::gpu::test_device() else {
            eprintln!("render tap test: no Vulkan loader/ICD in this environment, skipping");
            return;
        };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical) };
        let (w, h) = (16u32, 16u32);
        let swapchain_format = vk::Format::B8G8R8A8_UNORM;
        let (swap, swap_mem, _) = color_image(&device, &mem_props, w, h, swapchain_format);
        let (small, small_mem, small_info) = color_image(&device, &mem_props, w / 2, h / 2, swapchain_format);
        let (rgba, rgba_mem, rgba_info) = color_image(&device, &mem_props, w, h, vk::Format::R8G8B8A8_UNORM);
        let (good, good_mem, good_info) = color_image(&device, &mem_props, w, h, swapchain_format);
        let fill = [40.0 / 255.0, 80.0 / 255.0, 120.0 / 255.0, 1.0];

        let mut t = TapTracker::default();
        t.swapchain_images.insert(swap);
        for (image, info) in [(small, &small_info), (rgba, &rgba_info), (good, &good_info)] {
            t.record_image(image, info);
        }

        let pool = unsafe { device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None) }.unwrap();
        let cmd = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )
        }
        .unwrap()[0];
        let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let whole = |x: u32, y: u32| [vk::Offset3D::default(), vk::Offset3D { x: x as i32, y: y as i32, z: 1 }];
        // Records `write` (the game's command) into a fresh command buffer, submits it, and tells
        // the tracker exactly what the hooks would: the write, its shape, the source's return to
        // GENERAL, and the submission.
        let game_frame = |t: &mut TapTracker, source: vk::Image, write: &dyn Fn(vk::CommandBuffer) -> TapWrite| {
            unsafe {
                device.reset_command_pool(pool, vk::CommandPoolResetFlags::empty()).unwrap();
                device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                t.begin_recording(cmd);
                let range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[
                        layout_barrier(source, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
                        layout_barrier(swap, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
                    ],
                );
                device.cmd_clear_color_image(cmd, source, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: fill }, &[range]);
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[layout_barrier(source, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)],
                );
                let shape = write(cmd);
                t.observe_write(cmd, source, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, swap);
                t.note_write_shape(swap, shape);
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[
                        layout_barrier(source, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL),
                        layout_barrier(swap, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR),
                    ],
                );
                t.record_barrier(cmd, source, vk::ImageLayout::GENERAL);
                device.end_command_buffer(cmd).unwrap();
                device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd))], vk::Fence::null()).unwrap();
                t.commit_submit([cmd].into_iter());
                device.queue_wait_idle(queue).unwrap();
            }
            assert_eq!(t.tap_for(swap), Some((source, vk::ImageLayout::GENERAL)), "the tap source is tracked, in GENERAL");
        };

        // A render target at half size, blitted (scaled) up into the swapchain.
        game_frame(&mut t, small, &|cmd| {
            let blit = [vk::ImageBlit { src_subresource: layers, src_offsets: whole(w / 2, h / 2), dst_subresource: layers, dst_offsets: whole(w, h) }];
            unsafe {
                device.cmd_blit_image(cmd, small, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, swap, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &blit, vk::Filter::LINEAR)
            };
            TapWrite::from_blit(&blit)
        });
        assert!(t.tap_matches(swap, w, h, swapchain_format).is_err(), "a scaled-up source must not be tapped");

        // A full-size render target in another channel order, blitted 1:1 (the blit converts).
        game_frame(&mut t, rgba, &|cmd| {
            let blit = [vk::ImageBlit { src_subresource: layers, src_offsets: whole(w, h), dst_subresource: layers, dst_offsets: whole(w, h) }];
            unsafe {
                device.cmd_blit_image(cmd, rgba, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, swap, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &blit, vk::Filter::NEAREST)
            };
            TapWrite::from_blit(&blit)
        });
        assert_eq!(t.tap_matches(swap, w, h, swapchain_format), Err("the render source's format differs from the swapchain's"));

        // A same-format, full-size target copied 1:1: tapped, and captured as it is.
        game_frame(&mut t, good, &|cmd| {
            let copy = [vk::ImageCopy {
                src_subresource: layers,
                src_offset: vk::Offset3D::default(),
                dst_subresource: layers,
                dst_offset: vk::Offset3D::default(),
                extent: vk::Extent3D { width: w, height: h, depth: 1 },
            }];
            unsafe { device.cmd_copy_image(cmd, good, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, swap, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copy) };
            TapWrite::from_copy(&copy)
        });
        assert_eq!(t.tap_matches(swap, w, h, swapchain_format), Ok(()));
        let bytes = crate::capture::test_capture_once(&device, &instance, physical, queue, family, good, vk::ImageLayout::GENERAL, w, h).expect("capture");
        // B8G8R8A8 memory order.
        let expected: Vec<u8> = [fill[2], fill[1], fill[0], fill[3]].iter().map(|c| (c * 255.0f32).round() as u8).collect();
        assert!(bytes.as_chunks::<4>().0.iter().all(|px| px == expected.as_slice()), "the capture reads the source's own pixels");
        // And the same source written into the swapchain at an offset is refused again.
        t.note_write_shape(swap, TapWrite { unscaled_extent: None, copy: true });
        assert!(t.tap_matches(swap, w, h, swapchain_format).is_err());

        unsafe {
            device.device_wait_idle().unwrap();
            device.destroy_command_pool(pool, None);
            for (image, memory) in [(swap, swap_mem), (small, small_mem), (rgba, rgba_mem), (good, good_mem)] {
                device.destroy_image(image, None);
                device.free_memory(memory, None);
            }
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    #[test]
    fn tap_write_shapes() {
        let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let at = |x: i32, y: i32| vk::Offset3D { x, y, z: 0 };
        let end = |x: i32, y: i32| vk::Offset3D { x, y, z: 1 };
        let blit = |src: [vk::Offset3D; 2], dst: [vk::Offset3D; 2]| {
            TapWrite::from_blit(&[vk::ImageBlit { src_subresource: layers, src_offsets: src, dst_subresource: layers, dst_offsets: dst }])
        };
        assert_eq!(blit([at(0, 0), end(64, 32)], [at(0, 0), end(64, 32)]).unscaled_extent, Some((64, 32)));
        assert_eq!(blit([at(0, 0), end(32, 16)], [at(0, 0), end(64, 32)]).unscaled_extent, None, "scaled");
        assert_eq!(blit([at(0, 32), end(64, 0)], [at(0, 0), end(64, 32)]).unscaled_extent, None, "flipped");
        assert_eq!(blit([at(8, 0), end(72, 32)], [at(8, 0), end(72, 32)]).unscaled_extent, None, "offset");
        let copy = |offset: vk::Offset3D, mip: u32| {
            TapWrite::from_copy(&[vk::ImageCopy {
                src_subresource: vk::ImageSubresourceLayers { mip_level: mip, ..layers },
                src_offset: offset,
                dst_subresource: layers,
                dst_offset: offset,
                extent: vk::Extent3D { width: 64, height: 32, depth: 1 },
            }])
        };
        assert_eq!(copy(at(0, 0), 0), TapWrite { unscaled_extent: Some((64, 32)), copy: true });
        assert_eq!(copy(at(4, 0), 0).unscaled_extent, None, "offset");
        assert_eq!(copy(at(0, 0), 1).unscaled_extent, None, "another mip level");
        assert!(tap_format_matches(vk::Format::B8G8R8A8_SRGB, vk::Format::B8G8R8A8_UNORM, true), "a copy moves raw bytes");
        assert!(!tap_format_matches(vk::Format::B8G8R8A8_SRGB, vk::Format::B8G8R8A8_UNORM, false), "a blit converts sRGB");
        assert!(!tap_format_matches(vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM, true), "channel order differs");
    }

    /// `vkDeviceWaitIdle` requires every queue of the device to be externally synchronized,
    /// which only `vkDestroyDevice` guarantees. It must not be reachable from any per-frame or
    /// swapchain hook: the one call in this file is the device-teardown drain.
    #[test]
    fn device_wait_idle_is_only_used_at_device_teardown() {
        // Every source file of the layer: the two teardown drains are the only calls.
        let allowed = [("device.rs", "unsafe fn destroy_private_resources"), ("preupscale/inline.rs", "pub(crate) unsafe fn destroy(")];
        let mut found = 0;
        for (name, code) in production_sources() {
            for (at, _) in code.match_indices(".device_wait_idle()") {
                assert!(inside_fn(&code, at, &name, &allowed), "{name}: device_wait_idle outside the device teardown");
                found += 1;
            }
        }
        assert_eq!(found, 2, "the two teardown drains");
        // The network's threads submit to the layer's queues: stopped before either drain.
        let source = include_str!("device.rs");
        let teardown = &source[source.find("unsafe fn destroy_private_resources").unwrap()..];
        let stop = teardown.find("stop_native()").expect("the network is stopped at teardown");
        assert!(stop < teardown.find("inline::destroy(").unwrap() && stop < teardown.find(".device_wait_idle()").unwrap());
        // And the network is closed only once the device went idle.
        let close = teardown.find("close_native()").expect("the network is closed at teardown");
        assert!(close > teardown.find(".device_wait_idle()").unwrap());
    }

    /// Every source file of the layer without its tests, as (path under `src`, code): each top-level
    /// `#[cfg(test)] mod name { .. }` is blanked out (offsets kept), and a file that is itself a test module
    /// (`#[cfg(test)] mod name;`) is left out.
    fn production_sources() -> Vec<(String, String)> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = vec![root.clone()];
        let mut sources = Vec::new();
        let mut test_files = std::collections::HashSet::new();
        while let Some(path) = files.pop() {
            if path.is_dir() {
                files.extend(std::fs::read_dir(&path).unwrap().map(|e| e.unwrap().path()));
                continue;
            }
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let mut code = std::fs::read_to_string(&path).unwrap();
            let name = path.strip_prefix(&root).unwrap().to_string_lossy().into_owned();
            // `foo.rs` and `foo/mod.rs` keep their child modules in `foo/`; `lib.rs` in `src`.
            let dir = match name.strip_suffix(".rs") {
                Some("lib") => String::new(),
                Some(stem) => format!("{}/", stem.trim_suffix("/mod")),
                None => unreachable!(),
            };
            while let Some(start) = code.find("#[cfg(test)]\nmod ") {
                let line_end = start + code[start..].find('\n').unwrap() + 1;
                let header_end = line_end + code[line_end..].find('\n').unwrap();
                let header = &code[line_end..header_end];
                let end = if let Some(module) = header.strip_prefix("mod ").and_then(|h| h.strip_suffix(';')) {
                    test_files.insert(format!("{dir}{module}.rs"));
                    test_files.insert(format!("{dir}{module}/mod.rs"));
                    header_end
                } else {
                    assert!(header.ends_with('{'), "{name}: a test module's header: {header}");
                    // A top-level module ends at the first closing brace in column 0.
                    header_end + code[header_end..].find("\n}\n").unwrap_or_else(|| panic!("{name}: the end of `{header}`")) + 2
                };
                let blank: String = code[start..end].chars().map(|c| if c == '\n' { '\n' } else { ' ' }).collect();
                code.replace_range(start..end, &blank);
            }
            sources.push((name, code));
        }
        sources.retain(|(name, _)| !test_files.contains(name));
        assert!(sources.len() > 20 && sources.iter().any(|(n, _)| n == "device.rs"), "the layer's sources");
        sources
    }

    /// Whether `at` in `code` (the file `name`) lies inside a function that `allowed` names for that file
    /// (by the start of its signature; the function ends at the first closing brace indented as its signature).
    fn inside_fn(code: &str, at: usize, name: &str, allowed: &[(&str, &str)]) -> bool {
        allowed.iter().filter(|(file, _)| *file == name).any(|(_, f)| {
            code.match_indices(f).any(|(t, _)| {
                let line = code[..t].rfind('\n').map_or(0, |n| n + 1);
                let indent = &code[line..t][..code[line..t].len() - code[line..t].trim_start().len()];
                let end = code[t..].find(&format!("\n{indent}}}\n")).expect("the end of the function");
                at > t && at < t + end
            })
        })
    }

    /// The test's own module stripper finds what it is meant to: the code after a top-level test module
    /// (device.rs keeps several between its production functions), and none of the test module itself.
    #[test]
    fn production_sources_keep_the_code_between_test_modules() {
        let sources = production_sources();
        let device = &sources.iter().find(|(n, _)| n == "device.rs").unwrap().1;
        assert!(device.contains("fn allocate_command_buffers(&self"), "the hook (after the first test module)");
        assert!(!device.contains("fn production_sources_keep_the_code_between_test_modules"));
        assert!(!sources.iter().any(|(n, _)| n == "sharpen/tests.rs"), "an out-of-line test module");
    }

    /// Command buffers are dispatchable objects: one the layer allocates for itself below the loader's
    /// trampoline must get the loader's dispatch data (`loader_data::allocate_commands`) or a layer below
    /// this one, which looks its state up by that word, fails on it (LoaderLayerInterface.md, "Creating New
    /// Dispatchable Objects"). The only other call is the application's own `vkAllocateCommandBuffers`
    /// hook, whose buffers the loader's trampoline initialises.
    #[test]
    fn command_buffers_are_allocated_through_the_loader_data() {
        let allowed = [("loader_data.rs", "pub unsafe fn allocate_commands("), ("device.rs", "fn allocate_command_buffers(&self")];
        let mut found = 0;
        for (name, code) in production_sources() {
            for (at, _) in code.match_indices("allocate_command_buffers") {
                let before = &code[..at];
                // Other names that end in it (`on_allocate_command_buffers`) and the hook's own signature.
                if before.ends_with(|c: char| c.is_alphanumeric() || c == '_') || before.ends_with("fn ") {
                    continue;
                }
                assert!(
                    inside_fn(&code, at, &name, &allowed),
                    "{name}:{}: a command buffer allocated without the loader's dispatch data (use loader_data::allocate_commands)",
                    before.lines().count()
                );
                found += 1;
            }
        }
        assert_eq!(found, 2, "the helper's and the hook's calls");
    }

    /// Real (lavapipe) queue: the relay batch must consume the application's wait
    /// semaphore and hand back a semaphore that a later wait can consume, including
    /// when the same image is relayed again.
    #[test]
    fn relay_passes_the_application_wait_through_on_a_real_queue() {
        let Some((_entry, instance, _physical, device, queue, _family)) = crate::composition::gpu::test_device() else {
            eprintln!("relay test: no Vulkan loader/ICD in this environment, skipping");
            return;
        };
        let mut relays = crate::present_sync::PresentSemaphores::default();
        unsafe {
            let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            for round in 0..3 {
                let app = device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).unwrap();
                // The "game's" own submit signalling its present semaphore.
                device.queue_submit(queue, &[vk::SubmitInfo::default().signal_semaphores(std::slice::from_ref(&app))], vk::Fence::null()).unwrap();
                let relay = relay_app_waits(&device, queue, &mut relays, image(42), &[app]).expect("relay submit");
                let stage = vk::PipelineStageFlags::ALL_COMMANDS;
                let present_like = vk::SubmitInfo::default().wait_semaphores(std::slice::from_ref(&relay)).wait_dst_stage_mask(std::slice::from_ref(&stage));
                device.queue_submit(queue, &[present_like], fence).unwrap();
                device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
                device.reset_fences(&[fence]).unwrap();
                device.destroy_semaphore(app, None);
                assert!(!relays.is_empty(), "round {round}");
            }
            device.queue_wait_idle(queue).unwrap();
            relays.destroy(&device);
            device.destroy_fence(fence, None);

            // Destroying a swapchain: a pass-through (never engaged) one drains nothing, and
            // an engaged one drains only the layer's own fences, which on an idle queue
            // returns at once.
            let mut state = State::default();
            let pass_through = vk::SwapchainKHR::from_raw(7);
            let engaged = vk::SwapchainKHR::from_raw(8);
            state.engaged_swapchains.insert(engaged);
            assert!(!state.take_drain_needed(pass_through), "a pass-through swapchain must not drain anything");
            state.gpu_compose = crate::composition::gpu::GpuCompose::new(&device, _family);
            assert!(state.gpu_compose.is_some());
            assert!(state.take_drain_needed(engaged));
            let started = std::time::Instant::now();
            assert!(state.drain_layer_work(&device));
            assert!(started.elapsed() < std::time::Duration::from_secs(1));
            assert!(!state.take_drain_needed(engaged), "drained once, forgotten");
            if let Some(gpu) = state.gpu_compose.take() {
                gpu.destroy(&device);
            }
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }
}

#[cfg(test)]
mod shared_present_tests;
