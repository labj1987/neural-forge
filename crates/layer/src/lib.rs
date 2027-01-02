//! `VK_LAYER_neuralforge_neural` — the Linux-side Vulkan implicit layer.
//!
//! Hooks the swapchain lifecycle (`vkCreateSwapchainKHR`/`vkDestroySwapchainKHR`/
//! `vkQueuePresentKHR`), holds DLSS's input to run the model before the upscaler (the native
//! backend, `preupscale`), and after the upscaler exchanges frames with its in-process model server
//! over the shared-memory transport defined in `neural_forge_protocol`.
//!
//! Built on the [`vulkan_layer`](https://github.com/google/vk-layer-for-rust) framework (Google's,
//! now kept in `third_party/vk-layer-for-rust`), which supplies the actual `vkGetInstanceProcAddr`/`vkGetDeviceProcAddr`
//! dispatch machinery, the `VkLayerInstanceCreateInfo`/`VkLayerDeviceCreateInfo`
//! chain-walk, and the loader-negotiation entry points — this crate only implements
//! [`vulkan_layer::DeviceHooks`] for the handful of functions it actually cares about;
//! everything else falls through to the next layer/driver automatically.
//!
//! Cross-process ownership and executable filtering guard the channel; the swapchain size
//! filter additionally excludes small overlays. See docs/HARDWARE_VALIDATION.md for
//! presentation-validation failures still under review.

// The layer lives inside the game: nothing in it ends the process. A test that did ended the whole test run with it, and
// cargo counted that as a pass.
#![deny(clippy::exit)]

mod added_usage;
mod breadcrumbs;
mod capture;
mod composition;
mod device;
mod dump;
mod entry_points;
mod gpu2_copy;
#[cfg(target_arch = "x86_64")]
mod gpu2_present;
mod gpu2_sink;
mod gpu_timer;
mod hdr_present;
mod hdr_verdict;
mod hotkey;
mod loader_data;
mod logging;
mod ngx_ring;
mod noop_bind;
mod ownership;
mod present_sync;
mod preupscale;
mod probe_ngx;
mod probe_seq;
mod proton_notice;
mod resident_frame;
mod series;
mod shared_queue;
mod sharpen;
mod shm;
mod surface_usage;
mod swapchain;
mod swapchain_maintenance;
mod vram;

// The native backend (crates/native), linked into the 64-bit layer (`preupscale::native`).
#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
pub(crate) use neural_forge_native as native;

use std::collections::{HashMap, HashSet};
use std::ffi::CStr;
use std::ops::Deref;
use std::sync::{Arc, Mutex};

use ash::vk;
use std::sync::LazyLock;
use vulkan_layer::{
    auto_globalhooksinfo_impl, declare_introspection_queries, Global, GlobalHooks, InstanceHooks, InstanceInfo, Layer, LayerManifest, LayerResult,
    LayerVulkanCommand, VkLayerDeviceLink, VkLayerInstanceLink,
};

use device::NeuralForgeDeviceInfo;

/// What the layer keeps about one `VkInstance`: an `ash::Instance` to query
/// physical-device properties through when it builds capture resources, and the next
/// layer's surface-capabilities query.
#[derive(Clone)]
struct InstanceContext {
    instance: Arc<ash::Instance>,
    surface_caps: Option<vk::PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>,
    /// The next layer's surface-formats query: whether a swapchain's surface offered an HDR colour space
    /// (`hdr_verdict`).
    surface_formats: Option<vk::PFN_vkGetPhysicalDeviceSurfaceFormatsKHR>,
    /// Which `vkGetPhysicalDeviceMemoryProperties2` the application's instance may call (the VRAM log).
    properties2: vram::Properties2,
    /// The application's `VkApplicationInfo::api_version` (0 without one): the network needs 1.3
    /// (`neural_forge_native::device_extend`).
    api_version: u32,
    /// The surface extensions the instance was created with, the layer's additions included
    /// (`swapchain_maintenance`).
    surface_maintenance: swapchain_maintenance::InstanceSupport,
}

/// The owning instance of each physical device a device is being created on, so
/// `create_device_info` (which the `vulkan_layer` framework calls with only the physical
/// device, no way to reach the instance's own hooks) resolves it through the right
/// instance. Recorded by the owning instance's `create_device` hook, which the framework
/// calls first, and dropped with the instance (see `NeuralForgeInstanceHooks`'s `Drop`):
/// a launcher that creates a probe instance after the real one, or destroys one, never
/// has a device resolved through someone else's (or a dead) instance.
static PHYSICAL_DEVICE_INSTANCES: LazyLock<Mutex<HashMap<vk::PhysicalDevice, InstanceContext>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

pub const LAYER_NAME: &str = "VK_LAYER_neuralforge_neural";

/// Whether the pass should do anything at all. Off by default (`NEURAL_FORGE_ENABLE` unset)
/// so the layer is a true no-op for every game that hasn't opted in via its launch
/// options — checked once and cached, same as upstream, since it can't change for the
/// life of the process.
pub(crate) fn layer_enabled() -> bool {
    static ENABLED: LazyLock<bool> = LazyLock::new(|| env_flag("NEURAL_FORGE_ENABLE") && !env_flag("NEURAL_FORGE_DISABLE") && !duplicate_copy());
    *ENABLED
}

/// The path of the shared object this code is running from.
fn layer_object_path() -> Option<String> {
    // SAFETY: `dladdr` only reads the address it is given; `info` is zero-initialised and
    // filled in on success, and `dli_fname` (when non-null) is a NUL-terminated string owned by
    // the loader for the life of the mapping.
    unsafe {
        let mut info: libc::Dl_info = std::mem::zeroed();
        if libc::dladdr(layer_object_path as *const std::ffi::c_void, &mut info) == 0 || info.dli_fname.is_null() {
            return None;
        }
        Some(CStr::from_ptr(info.dli_fname).to_string_lossy().into_owned())
    }
}

/// Set when this copy of the layer has decided to be the live one. Exported unmangled so
/// another copy loaded into the same process can look it up with `dlsym` (see
/// [`duplicate_copy`]).
#[no_mangle]
pub static NEURAL_FORGE_LAYER_LIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// True when a *different* copy of this layer is already live in the process.
///
/// A development manifest pointing at the build tree and an installed one pointing at the
/// install prefix are both honoured by the loader: two copies, two present hooks, two full
/// round trips and one shared-memory file with two writers racing on one sequence number. Only
/// the first copy to decide stays live; the rest go inert with one warning line. Each copy
/// finds the others as mappings of a same-named object at another path in `/proc/self/maps`
/// and asks each, through its exported [`NEURAL_FORGE_LAYER_LIVE`], whether it already went
/// live. (This used to be a process environment variable, but `setenv` inside a running,
/// multi-threaded game can race a concurrent `getenv` on another thread.) The copies decide in
/// hook-chain order, one after the other, so the first one reached wins.
fn duplicate_copy() -> bool {
    let Some(own) = layer_object_path() else { return false };
    let own = std::fs::canonicalize(&own).map_or(own, |p| p.to_string_lossy().into_owned());
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    if let Some(live) = other_copies(&maps, &own).into_iter().find(|path| copy_is_live(path)) {
        crate::log!("[layer] another copy is already loaded from {live}; this copy ({own}) stays inert. Remove one of the implicit-layer manifests.");
        crate::event!(neural_forge_protocol::state_log::DUPLICATE, "another copy is already loaded from {live}; this copy ({own}) stays inert");
        return true;
    }
    NEURAL_FORGE_LAYER_LIVE.store(true, std::sync::atomic::Ordering::Relaxed);
    false
}

/// The paths of every mapped object in `maps` (the text of `/proc/self/maps`) with the same
/// file name as `own` but another path.
fn other_copies(maps: &str, own: &str) -> Vec<String> {
    let name = std::path::Path::new(own).file_name();
    let mut found: Vec<String> = Vec::new();
    for line in maps.lines() {
        // address perms offset dev inode path -- the path is everything after the fifth field.
        let mut rest = line;
        for _ in 0..5 {
            rest = rest.trim_start();
            rest = rest.find(char::is_whitespace).map_or("", |at| &rest[at..]);
        }
        let path = rest.trim();
        if path.starts_with('/') && path != own && std::path::Path::new(path).file_name() == name && !found.iter().any(|p| p == path) {
            found.push(path.to_string());
        }
    }
    found
}

/// Whether the copy of this layer mapped from `path` has gone live. Only looks at an object
/// that is already loaded (`RTLD_NOLOAD`): never loads anything.
fn copy_is_live(path: &str) -> bool {
    let Ok(c_path) = std::ffi::CString::new(path) else { return false };
    // SAFETY: `RTLD_NOLOAD` only returns a handle to an object that is already loaded (adding
    // a reference, released below) and never runs anyone's initializers.
    let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_LAZY | libc::RTLD_NOLOAD) };
    if handle.is_null() {
        return false;
    }
    // SAFETY: the symbol, when present, is that copy's own `NEURAL_FORGE_LAYER_LIVE`, an
    // `AtomicBool` that lives as long as the object, which the handle keeps loaded.
    let live = unsafe {
        let symbol = libc::dlsym(handle, c"NEURAL_FORGE_LAYER_LIVE".as_ptr());
        !symbol.is_null() && (*symbol.cast::<std::sync::atomic::AtomicBool>()).load(std::sync::atomic::Ordering::Relaxed)
    };
    // SAFETY: releases the reference `dlopen` added above.
    unsafe { libc::dlclose(handle) };
    live
}

/// The devices a layer-issued Vulkan call reported `VK_ERROR_DEVICE_LOST` on ([`note_vk`]). After that
/// every call on that device fails the same way, so the layer takes the fail-open path there directly:
/// present untouched, submit nothing, log nothing more. Another device of the process (a second
/// GPU, or a device the game created after the loss) is not affected.
static LOST_DEVICES: Mutex<Vec<vk::Device>> = Mutex::new(Vec::new());
/// Whether any device in [`LOST_DEVICES`] is still alive: what the per-present and per-submit checks
/// read first, a relaxed load. Cleared when the last lost device is destroyed.
static ANY_DEVICE_LOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether `device` reported `VK_ERROR_DEVICE_LOST`.
pub(crate) fn device_lost(device: vk::Device) -> bool {
    ANY_DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed) && LOST_DEVICES.lock().unwrap_or_else(|e| e.into_inner()).contains(&device)
}

/// Devices the layer made itself (`preupscale::offload`): a loss there is not the game's ([`note_vk`]).
static SECONDARY_DEVICES: Mutex<Vec<vk::Device>> = Mutex::new(Vec::new());

/// Notes `device` as one the layer made itself (`on`), or no longer (destroyed).
pub(crate) fn note_secondary_device(device: vk::Device, on: bool) {
    let mut all = SECONDARY_DEVICES.lock().unwrap_or_else(|e| e.into_inner());
    all.retain(|&d| d != device);
    if on {
        all.push(device);
    }
}

/// Whether a device of this process is lost now (the channel's session record, `device_lost_at`). A
/// game that recovered by destroying the lost device and creating another is no longer reported.
pub(crate) fn any_device_lost() -> bool {
    ANY_DEVICE_LOST.load(std::sync::atomic::Ordering::SeqCst)
}

/// A destroyed device's handle may be reused by the next one: it starts unlatched. With the last
/// lost device gone, the process has none lost any more.
pub(crate) fn forget_lost_device(device: vk::Device) {
    if any_device_lost() {
        let mut lost = LOST_DEVICES.lock().unwrap_or_else(|e| e.into_inner());
        lost.retain(|&d| d != device);
        // Under the lock: `note_vk` adds a device under it before raising the flag, so a loss
        // reported meanwhile always ends with the flag up.
        if lost.is_empty() {
            ANY_DEVICE_LOST.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Passes a Vulkan result of a call on `device` through unchanged, latching the layer inert on that
/// device on `DEVICE_LOST`.
pub(crate) fn note_vk<T>(device: vk::Device, result: ash::prelude::VkResult<T>) -> ash::prelude::VkResult<T> {
    if matches!(result, Err(vk::Result::ERROR_DEVICE_LOST)) && SECONDARY_DEVICES.lock().unwrap_or_else(|e| e.into_inner()).contains(&device) {
        // A device the layer made for the model on another GPU (`preupscale::offload`): the game's devices are not
        // lost, and the session is not marked so; the offload falls back on its own.
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::log!("[offload] VK_ERROR_DEVICE_LOST on the other GPU's device {:#x}", vk::Handle::as_raw(device));
            crate::logging::flush();
        }
        return result;
    }
    if matches!(result, Err(vk::Result::ERROR_DEVICE_LOST)) {
        let first_of_device = {
            let mut lost = LOST_DEVICES.lock().unwrap_or_else(|e| e.into_inner());
            let first = !lost.contains(&device);
            if first {
                lost.push(device);
            }
            first
        };
        // Paired with the channel publication and latch recheck in shm::note_channel_open.
        let first_of_process = !ANY_DEVICE_LOST.swap(true, std::sync::atomic::Ordering::SeqCst);
        if first_of_device {
            crate::log!("[layer] VK_ERROR_DEVICE_LOST on device {:#x}; the layer is inert on it from here on", vk::Handle::as_raw(device));
            crate::logging::flush();
        }
        if first_of_process {
            // Once per loss while no other device is lost: the channel's `device_lost_at` and the state
            // log say it without a log.
            crate::shm::note_device_lost();
            crate::event!(neural_forge_protocol::state_log::DEVICE_LOST, "VK_ERROR_DEVICE_LOST; the layer is inert from here on");
        }
    }
    result
}

/// Generous-but-finite budget for a fence wait that guards this project's own GPU
/// work (compose dispatches, and the rare rebuild-drain waits in `capture.rs`). Every
/// such wait used to pass `u64::MAX`: a lost device already returns
/// `VK_ERROR_DEVICE_LOST` from the wait rather than hanging, so the case this bounds
/// is a driver that stalls *without* losing the device -- the call never returns, the
/// game's present thread parks, and nothing is logged, because there is no result for
/// `note_vk` to see. Five seconds is long enough that a genuinely busy dispatch (4K,
/// mode 2, several passes) never trips it, but short enough that a real stall becomes
/// a bounded, diagnosable stutter instead of an unexplained freeze.
///
/// Pattern and budget from PR #22 against DLSS5VKLayer (bmitch87), commit `4aa730c0`
/// ("Bound the fence waits, including the two in the game's present path") -- see
/// `ATTRIBUTION.md`.
pub(crate) const FENCE_WAIT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// Wraps a bounded (`FENCE_WAIT_TIMEOUT`) `wait_for_fences` result: marks `site` in
/// `breadcrumbs` (every call, not just failures -- these calls are rare enough per
/// frame that the trail is cheap and worth having regardless of outcome), passes the
/// result through [`note_vk`] as usual, and additionally logs once per process, by
/// name, plus a full breadcrumb dump, the first time one of these waits actually times
/// out -- so a real occurrence is diagnosable ("this site stalled, and here is what led
/// up to it") instead of indistinguishable from any other Vulkan error.
pub(crate) fn note_fence_wait(device: vk::Device, result: ash::prelude::VkResult<()>, site: &'static str) -> ash::prelude::VkResult<()> {
    crate::breadcrumbs::mark(site);
    if matches!(result, Err(vk::Result::TIMEOUT)) {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::log!(
                "[layer] fence wait timed out after {FENCE_WAIT_TIMEOUT:?} at {site} -- \
                 driver stall without device loss; failing open and continuing rather than hanging"
            );
            crate::breadcrumbs::dump("fence wait timeout");
            crate::event!(
                neural_forge_protocol::state_log::FENCE_TIMEOUT,
                "fence wait timed out after {FENCE_WAIT_TIMEOUT:?} at {site}; stages, newest first: {}",
                crate::breadcrumbs::trail()
            );
        }
    }
    note_vk(device, result)
}

/// Admission refusals by physical device. Each logical device snapshots its own
/// result into its SHM client; probing another card cannot change its status.
static NATIVE_UNAVAILABLE: std::sync::LazyLock<Mutex<std::collections::HashMap<vk::PhysicalDevice, String>>> =
    std::sync::LazyLock::new(|| Mutex::new(Default::default()));

/// `device cannot run the network: <first missing>` from `device_extend`'s message ("the device lacks
/// X", or an exception's text).
fn cannot_run_line(why: &str) -> String {
    let first = why.trim_prefix("the device lacks ");
    format!("{}{first}", neural_forge_protocol::state_log::CANNOT_RUN_PREFIX)
}

fn note_native_unavailable(physical: vk::PhysicalDevice, why: &str) {
    let line = cannot_run_line(why);
    let mut said = NATIVE_UNAVAILABLE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // A launcher can create several devices on the same GPU: one line per different reason.
    if said.get(&physical).map(String::as_str) != Some(line.as_str()) {
        crate::event!(neural_forge_protocol::state_log::NATIVE_UNAVAILABLE, "{line}");
        said.insert(physical, line);
    }
}

/// The refusal for this physical device only; successful logical admission overrides it.
pub(crate) fn native_unavailable(physical: vk::PhysicalDevice) -> Option<String> {
    NATIVE_UNAVAILABLE.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&physical).cloned()
}

fn env_flag(name: &str) -> bool {
    neural_forge_protocol::env::flag(name)
}

/// Works around a crash inside Mesa's `device_select` implicit layer, confirmed
/// reproducible even with `vulkan-layer`'s own pristine `hello-world` example under
/// implicit activation on this machine's Mesa build (see the "CRITICAL,
/// confirmed" section of docs/history/development-before-neuralforge.md for the full bisection) -- so this is a bug in the interaction
/// between the pinned `vulkan-layer` commit and this Mesa build, not anything specific
/// to this crate. `vulkan_layer::Global::create_instance`'s default fallback path
/// (taken whenever `GlobalHooks::create_instance` is `Unhandled`) eagerly resolves all
/// three Vulkan 1.0 global entry points -- `vkCreateInstance`,
/// `vkEnumerateInstanceExtensionProperties`, `vkEnumerateInstanceLayerProperties` --
/// through the chained, `VK_NULL_HANDLE`-instance `vkGetInstanceProcAddr`
/// (`ash::EntryFnV1_0::load`), even though only `vkCreateInstance` is ever actually
/// called afterward. Resolving `vkEnumerateInstanceExtensionProperties` that way
/// segfaults inside `libVkLayer_MESA_device_select.so` 100% of the time (confirmed via
/// `gdb`: `vkCreateInstance` resolves fine through the exact same chained pointer,
/// `vkEnumerateInstanceExtensionProperties` right after it does not). Hooking
/// `create_instance` ourselves and resolving only the one entry point this layer
/// actually needs avoids ever making the query that crashes.
#[derive(Default)]
struct NeuralForgeGlobalHooks;

#[auto_globalhooksinfo_impl]
impl GlobalHooks for NeuralForgeGlobalHooks {
    fn create_instance(
        &self,
        create_info: &vk::InstanceCreateInfo,
        layer_instance_link: &VkLayerInstanceLink,
        allocator: Option<&vk::AllocationCallbacks>,
        p_instance: *mut vk::Instance,
    ) -> LayerResult<ash::prelude::VkResult<()>> {
        // SAFETY: `layer_instance_link.pfnNextGetInstanceProcAddr` is the loader- or
        // next-layer-supplied chained `vkGetInstanceProcAddr`, valid for the duration of
        // this call; `VK_NULL_HANDLE` + a global-command name is the spec-mandated way
        // to query it before an instance exists.
        let create_instance = unsafe { (layer_instance_link.pfnNextGetInstanceProcAddr)(vk::Instance::null(), c"vkCreateInstance".as_ptr()) };
        let create_instance: vk::PFN_vkCreateInstance = match create_instance {
            // SAFETY: a non-null `vkGetInstanceProcAddr(NULL, "vkCreateInstance")` result
            // is guaranteed by the Vulkan spec to have this exact signature.
            Some(fp) => unsafe { std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkCreateInstance>(fp) },
            None => return LayerResult::Handled(Err(vk::Result::ERROR_INITIALIZATION_FAILED)),
        };
        let allocator = allocator.map_or(std::ptr::null(), |allocator| allocator as *const _);
        // The network needs an instance created for Vulkan 1.3 (`neural_forge_native::device_supported`); a game asking
        // for less (Red Dead Redemption 2 asks for 1.1, #49) gets one where the loader offers 1.3, with the rest of its
        // application info as it is. Drivers keep the behaviour an older application relies on whatever the version
        // asked for; DXVK and vkd3d-proton ask for 1.3 themselves. Refused, the instance is created as asked.
        // SAFETY: the application's create info, valid for the call; its application info is null or valid.
        let asked = unsafe { create_info.p_application_info.as_ref() }.copied();
        // No version query first: below a layer `vkEnumerateInstanceVersion` need not resolve; a loader or driver
        // without 1.3 refuses the creation, and the instance is then created as asked.
        // Only where the network may run: the layer engaged in this process and its native path on.
        let raised_info =
            (layer_enabled() && ownership::eligible() && preupscale::active() && raise_wanted() && asked.map_or(0, |a| a.api_version) < vk::API_VERSION_1_3)
                .then(|| vk::ApplicationInfo { api_version: vk::API_VERSION_1_3, ..asked.unwrap_or_default() });
        let raised = raised_info.as_ref().map(|app| vk::InstanceCreateInfo { p_application_info: app, ..*create_info });
        if let Some(raised) = &raised {
            // SAFETY: the framework's request, whose chain is the loader's.
            let link = unsafe { InstanceLink::find(create_info) };
            let result = self.create_instance_as(raised, create_instance, allocator, p_instance);
            if result == vk::Result::SUCCESS {
                // SAFETY: written by the successful call.
                let created = unsafe { *p_instance };
                let mut raised = RAISED_INSTANCES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if !raised.contains(&created) {
                    raised.push(created);
                }
                log!(
                    "[native] the application's instance asks for Vulkan {}.{}: created for Vulkan 1.3, which the network needs (NEURAL_FORGE_RAISE_VULKAN=off keeps the application's)",
                    vk::api_version_major(asked.map_or(0, |a| a.api_version).max(vk::API_VERSION_1_0)),
                    vk::api_version_minor(asked.map_or(0, |a| a.api_version).max(vk::API_VERSION_1_0))
                );
                return LayerResult::Handled(Ok(()));
            }
            log!("[native] creating the instance for Vulkan 1.3 was refused ({result:?}); creating it as the application asks");
            if let Some(link) = &link {
                link.restore();
            }
        }
        let result = self.create_instance_as(create_info, create_instance, allocator, p_instance);
        if result == vk::Result::SUCCESS {
            // A handle reused after a raised instance was destroyed is not raised.
            // SAFETY: written by the successful call.
            let created = unsafe { *p_instance };
            RAISED_INSTANCES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain(|i| *i != created);
        }
        LayerResult::Handled(result.result())
    }
}

impl NeuralForgeGlobalHooks {
    /// [`GlobalHooks::create_instance`] with `create_info` (the application's, or it raised to Vulkan 1.3): the layer's
    /// instance extensions where it can, else as asked.
    fn create_instance_as(
        &self,
        create_info: &vk::InstanceCreateInfo,
        create_instance: vk::PFN_vkCreateInstance,
        allocator: *const vk::AllocationCallbacks,
        p_instance: *mut vk::Instance,
    ) -> vk::Result {
        // SAFETY: the application's list of `enabled_extension_count` names.
        let requested = unsafe { swapchain_maintenance::extension_names(create_info.pp_enabled_extension_names, create_info.enabled_extension_count) };
        // What `swapchainMaintenance1` on the device depends on, for the layer's present fences
        // (`swapchain_maintenance`'s doc comment says why adding them unasked is safe).
        let additions = if layer_enabled() && ownership::eligible() { swapchain_maintenance::instance_additions(&requested) } else { Vec::new() };
        if !additions.is_empty() {
            // SAFETY: the framework's request, whose chain is the loader's.
            let link = unsafe { InstanceLink::find(create_info) };
            let mut names: Vec<*const std::ffi::c_char> = requested.iter().map(|n| n.as_ptr()).collect();
            names.extend(additions.iter().map(|n| n.as_ptr()));
            let extended = vk::InstanceCreateInfo { enabled_extension_count: names.len() as u32, pp_enabled_extension_names: names.as_ptr(), ..*create_info };
            // SAFETY: as below, with `extended` (which borrows `names`, alive for the call).
            let result = unsafe { create_instance(&extended, allocator, p_instance) };
            if result == vk::Result::SUCCESS {
                let enabled: Vec<&CStr> = requested.iter().copied().chain(additions.iter().copied()).collect();
                // SAFETY: written by the successful call.
                swapchain_maintenance::note_instance(unsafe { *p_instance }, swapchain_maintenance::InstanceSupport::of(&enabled));
                let added: Vec<_> = additions.iter().map(|n| n.to_string_lossy()).collect();
                log!("[present] instance extensions added for the layer's present fences: {}", added.join(", "));
                return vk::Result::SUCCESS;
            }
            log!("[present] creating the instance with {additions:?} was refused ({result:?}); creating it as requested");
            // The layer below advanced the link in place: the next attempt starts from the framework's.
            if let Some(link) = &link {
                link.restore();
            }
        }
        // SAFETY: `create_info`/`p_instance` are the same, still-valid pointers the
        // framework was called with; `allocator` is either null or that same valid
        // pointer.
        let result = unsafe { create_instance(create_info, allocator, p_instance) };
        if result == vk::Result::SUCCESS {
            // SAFETY: written by the successful call.
            swapchain_maintenance::note_instance(unsafe { *p_instance }, swapchain_maintenance::InstanceSupport::of(&requested));
        }
        result
    }
}

/// Instances the layer created for Vulkan 1.3 where the application asked for less ([`GlobalHooks::create_instance`]):
/// their recorded API version is 1.3 (`create_instance_info` sees the application's create info).
static RAISED_INSTANCES: Mutex<Vec<vk::Instance>> = Mutex::new(Vec::new());

/// `NEURAL_FORGE_RAISE_VULKAN=off`: instances as the application asks. Read once.
fn raise_wanted() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| neural_forge_protocol::env::var("NEURAL_FORGE_RAISE_VULKAN").as_deref() != Some("off"));
    *ON
}

/// The loader's `VkLayerInstanceCreateInfo` (`vk_layer.h`) with `function == VK_LAYER_LINK_INFO`: the
/// link node of a `VkInstanceCreateInfo`'s chain.
#[repr(C)]
struct LoaderInstanceCreateInfo {
    s_type: vk::StructureType,
    p_next: *const std::ffi::c_void,
    function: i32,
    layer_info: *mut VkLayerInstanceLink,
}

/// `VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO`.
const LOADER_INSTANCE_CREATE_INFO: vk::StructureType = vk::StructureType::from_raw(47);

/// As [`DeviceLink`], for a `vkCreateInstance` request tried twice.
struct InstanceLink {
    node: *mut LoaderInstanceCreateInfo,
    info: *mut VkLayerInstanceLink,
}

impl InstanceLink {
    /// # Safety
    /// `create_info`'s chain is valid and its link node writable (the loader's own).
    unsafe fn find(create_info: &vk::InstanceCreateInfo) -> Option<Self> {
        let mut next = create_info.p_next.cast::<LoaderInstanceCreateInfo>();
        while !next.is_null() {
            // SAFETY: every node of a valid chain starts with `sType` and `pNext`; the fields past
            // them are read only on the loader's own node.
            let node = unsafe { &*next };
            if node.s_type == LOADER_INSTANCE_CREATE_INFO && node.function == LAYER_LINK_INFO {
                return Some(Self { node: next.cast_mut(), info: node.layer_info });
            }
            next = node.p_next.cast();
        }
        None
    }

    fn restore(&self) {
        // SAFETY: the node `find` found, alive for the `vkCreateInstance` call this is made in.
        unsafe { (*self.node).layer_info = self.info };
    }
}

/// The extension the layer adds to a game's own device creation for the zero-copy capture path (`docs/ASYNC_CAPTURE_DESIGN.md`): importing the SHM
/// proxy region directly as device memory needs it on whichever device the layer's own
/// capture commands submit against -- the game's, not a private one, since the image
/// being copied is the game's own swapchain/render-tap source.
pub(crate) const EXTERNAL_MEMORY_HOST_EXTENSION: &CStr = c"VK_EXT_external_memory_host";

/// Devices [`NeuralForgeInstanceHooks::create_device`] actually added
/// [`EXTERNAL_MEMORY_HOST_EXTENSION`] to. `create_device_info` (the framework's own,
/// called right after with the *original*, un-injected `VkDeviceCreateInfo` regardless
/// of what a hooked `create_device` actually passed to the real driver -- there is no
/// other way to learn this) checks and removes its own device's entry here exactly
/// once. Same pattern as `device::CLEANUP`/`PHYSICAL_DEVICE_INSTANCES`: a small, short-lived,
/// mutex-guarded side table, not a source of truth kept around indefinitely.
static EXTERNAL_MEMORY_HOST_DEVICES: Mutex<Option<HashSet<vk::Device>>> = Mutex::new(None);

/// Whether a `VkDeviceCreateInfo` itself requests the extension `name`. A request with zero
/// extensions may legitimately leave `pp_enabled_extension_names` null (`vkcube` does), which
/// `slice::from_raw_parts` must never see.
pub(crate) fn requests_extension(create_info: &vk::DeviceCreateInfo, name: &CStr) -> bool {
    if create_info.enabled_extension_count == 0 || create_info.pp_enabled_extension_names.is_null() {
        return false;
    }
    // SAFETY: a non-null `pp_enabled_extension_names` is an array of `enabled_extension_count`
    // valid, NUL-terminated C strings per `VkDeviceCreateInfo`'s own contract.
    let requested = unsafe { std::slice::from_raw_parts(create_info.pp_enabled_extension_names, create_info.enabled_extension_count as usize) };
    requested.iter().any(|&requested| unsafe { CStr::from_ptr(requested) } == name)
}

/// Checks and clears whether `device` is one [`NeuralForgeInstanceHooks::create_device`]
/// created with [`EXTERNAL_MEMORY_HOST_EXTENSION`] enabled (added by the hook, or already
/// requested by the application).
/// Whether [`EXTERNAL_MEMORY_HOST_EXTENSION`] may be added to a device: its dependency,
/// VK_KHR_external_memory, is core from Vulkan 1.1 (the effective version is the lower of the
/// application's instance `api_version`, where 0 means 1.0, and the device's), or the application enables
/// it itself.
fn external_memory_host_allowed(instance_api_version: u32, device_api_version: u32, app_enables_external_memory: bool) -> bool {
    app_enables_external_memory || core_1_1(instance_api_version, device_api_version)
}

/// Whether a device has Vulkan 1.1 core: its effective version, the lower of the application's instance
/// `api_version` (0 means 1.0) and the device's, is at least 1.1.
pub(crate) fn core_1_1(instance_api_version: u32, device_api_version: u32) -> bool {
    let instance = if instance_api_version == 0 { vk::API_VERSION_1_0 } else { instance_api_version };
    let effective = instance.min(device_api_version);
    (vk::api_version_major(effective), vk::api_version_minor(effective)) >= (1, 1)
}

pub(crate) fn take_external_memory_host_enabled(device: vk::Device) -> bool {
    EXTERNAL_MEMORY_HOST_DEVICES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_mut().is_some_and(|set| set.remove(&device))
}

/// Devices created with the native backend's additions (`preupscale::native`): its extensions and
/// features, and one more queue in the game's graphics family for the network's loading. Taken once by
/// `NeuralForgeDeviceInfo::new`.
#[cfg(target_arch = "x86_64")]
static NATIVE_DEVICES: Mutex<Option<HashMap<vk::Device, preupscale::native::Setup>>> = Mutex::new(None);

/// Notes the native backend's setup for a device the layer made itself (the second GPU's, when it shows the frames:
/// `gpu2_present`), for its record to take as a game's device's does.
#[cfg(target_arch = "x86_64")]
pub(crate) fn note_native(device: vk::Device, setup: preupscale::native::Setup) {
    NATIVE_DEVICES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get_or_insert_with(HashMap::new).insert(device, setup);
}

/// Notes that `VK_EXT_external_memory_host` is enabled on a device the layer made itself ([`note_native`]).
#[cfg(target_arch = "x86_64")]
pub(crate) fn note_external_memory_host(device: vk::Device) {
    EXTERNAL_MEMORY_HOST_DEVICES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get_or_insert_with(HashSet::new).insert(device);
}

/// Checks and clears the native backend's setup for `device`.
#[cfg(target_arch = "x86_64")]
pub(crate) fn take_native(device: vk::Device) -> Option<preupscale::native::Setup> {
    NATIVE_DEVICES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_mut().and_then(|map| map.remove(&device))
}

/// The application's queue requests `infos` with `n` more queues for the layer, in a compute family without
/// graphics (NVIDIA's family 2): queues of the game's own graphics family share its GPU context, and the
/// layer's work there faulted the channel (Xid 69 in Crimson Desert with work on a queue of the layer's
/// beside DLSS's buffer, 2026-10-05; Xid 69 and Xid 32 in GTA V with the network's uploads, 2026-10-07). Every such family is
/// considered, in order, and the first with room for `n` more is taken: the application's request for it is
/// extended when it is a plain one (no flags), or a request for `n` queues is added.
struct ExtraQueues<'a> {
    /// The first family the application requests with graphics and compute: where DLSS runs.
    app_family: u32,
    family: u32,
    /// The first of the new queues' indices: the network's loading queue.
    index: u32,
    /// The after-the-upscaler frames' queue (the second new one; the same one when shared).
    post_index: u32,
    /// Both are a queue of the application's, shared ([`shared_queue`]): no family had room for two more.
    shared: Option<&'static shared_queue::SharedQueue>,
    /// The application's requests (borrowed with its create info) and the new ones.
    infos: Vec<vk::DeviceQueueCreateInfo<'a>>,
    /// Backs the extended `pQueuePriorities`.
    _priorities: Vec<f32>,
}

#[cfg(test)]
fn extra_queues<'a>(families: &[vk::QueueFamilyProperties], infos: &[vk::DeviceQueueCreateInfo<'a>], n: u32) -> Option<ExtraQueues<'a>> {
    extra_queues_in(families, infos, n, false)
}

fn extra_queues_in<'a>(families: &[vk::QueueFamilyProperties], infos: &[vk::DeviceQueueCreateInfo<'a>], n: u32, graphics: bool) -> Option<ExtraQueues<'a>> {
    let app_family = infos
        .iter()
        .find(|q| families.get(q.queue_family_index as usize).is_some_and(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)))?
        .queue_family_index;
    extra_queues_matching(families, infos, n, app_family, |flags| {
        flags.contains(vk::QueueFlags::COMPUTE) && (graphics || !flags.contains(vk::QueueFlags::GRAPHICS))
    })
}

fn extra_queues_matching<'a>(
    families: &[vk::QueueFamilyProperties],
    infos: &[vk::DeviceQueueCreateInfo<'a>],
    n: u32,
    app_family: u32,
    accepts: impl Fn(vk::QueueFlags) -> bool,
) -> Option<ExtraQueues<'a>> {
    for (family, props) in families.iter().enumerate() {
        if !accepts(props.queue_flags) {
            continue;
        }
        let family = family as u32;
        let mut extended = infos.to_vec();
        let (priorities, index) = match infos.iter().position(|q| q.queue_family_index == family) {
            Some(at) => {
                let q = infos[at];
                if !q.flags.is_empty()
                    || q.queue_count + n > props.queue_count
                    || q.p_queue_priorities.is_null()
                    || infos.iter().filter(|q| q.queue_family_index == family).count() != 1
                {
                    continue;
                }
                // SAFETY: `pQueuePriorities` holds `queueCount` floats.
                let mut priorities = unsafe { std::slice::from_raw_parts(q.p_queue_priorities, q.queue_count as usize) }.to_vec();
                priorities.extend(std::iter::repeat_n(1.0, n as usize));
                extended[at].queue_count = q.queue_count + n;
                extended[at].p_queue_priorities = priorities.as_ptr();
                (priorities, q.queue_count)
            }
            None => {
                if props.queue_count < n {
                    continue;
                }
                let priorities = vec![1.0; n as usize];
                // The priorities move into the result with the request (their heap buffer stays put), so the
                // pointer is set directly rather than borrowed.
                extended.push(vk::DeviceQueueCreateInfo {
                    queue_family_index: family,
                    queue_count: n,
                    p_queue_priorities: priorities.as_ptr(),
                    ..Default::default()
                });
                (priorities, 0)
            }
        };
        return Some(ExtraQueues { app_family, family, index, post_index: index + 1, shared: None, infos: extended, _priorities: priorities });
    }
    None
}

/// Never borrow an application's transfer queue or add a graphics-context queue (see ExtraQueues).
fn transfer_queues<'a>(families: &[vk::QueueFamilyProperties], infos: &[vk::DeviceQueueCreateInfo<'a>]) -> Option<ExtraQueues<'a>> {
    extra_queues_matching(families, infos, 1, infos.first()?.queue_family_index, |flags| {
        flags.contains(vk::QueueFlags::TRANSFER) && !flags.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
    })
}

/// Where [`extra_queues`] found no room: one of the application's own compute-only queues, shared
/// ([`shared_queue::choose`]), with the application's requests unchanged. `None` with
/// `NEURAL_FORGE_SHARE_QUEUE=off` or no such queue.
fn shared_queues<'a>(families: &[vk::QueueFamilyProperties], infos: &[vk::DeviceQueueCreateInfo<'a>]) -> Option<ExtraQueues<'a>> {
    if !shared_queue::allowed() {
        return None;
    }
    let app_family = infos
        .iter()
        .find(|q| families.get(q.queue_family_index as usize).is_some_and(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)))?
        .queue_family_index;
    let (family, index) = shared_queue::choose(families, infos)?;
    Some(ExtraQueues {
        app_family,
        family,
        index,
        post_index: index,
        shared: Some(shared_queue::SharedQueue::new(family, index)),
        infos: infos.to_vec(),
        _priorities: Vec::new(),
    })
}

/// NVX and AMD may expose only a combined family. CUDA retains its dedicated-family
/// policy; these backends can use spare combined queues, or the existing
/// externally synchronized shared queue when the application requested them all.
fn network_queues<'a>(families: &[vk::QueueFamilyProperties], infos: &[vk::DeviceQueueCreateInfo<'a>], allow_combined: bool) -> Option<ExtraQueues<'a>> {
    let spare = |graphics| {
        extra_queues_in(families, infos, 2, graphics).or_else(|| {
            let mut queues = extra_queues_in(families, infos, 1, graphics)?;
            queues.post_index = queues.index;
            Some(queues)
        })
    };
    spare(false).or_else(|| allow_combined.then(|| spare(true)).flatten()).or_else(|| shared_queues(families, infos)).or_else(|| {
        if !allow_combined {
            return None;
        }
        {
            if !shared_queue::allowed() {
                return None;
            }
            let app_family = infos
                .iter()
                .find(|q| {
                    q.flags.is_empty()
                        && q.queue_count > 0
                        && families
                            .get(q.queue_family_index as usize)
                            .is_some_and(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
                })?
                .queue_family_index;
            let q = infos.iter().find(|q| q.queue_family_index == app_family)?;
            let index = q.queue_count - 1;
            Some(ExtraQueues {
                app_family,
                family: app_family,
                index,
                post_index: index,
                shared: Some(shared_queue::SharedQueue::new(app_family, index)),
                infos: infos.to_vec(),
                _priorities: Vec::new(),
            })
        }
    })
}

/// The family to add the optical-flow queue in (`preupscale::post_flow::queue_family`), from what the
/// physical device offers.
///
/// # Safety
/// `gipa` is the next layer's for `instance`, which `physical_device` belongs to.
#[cfg(target_arch = "x86_64")]
unsafe fn flow_family(
    instance: &InstanceContext,
    gipa: vk::PFN_vkGetInstanceProcAddr,
    physical_device: vk::PhysicalDevice,
    families: &[vk::QueueFamilyProperties],
    queues: &[vk::DeviceQueueCreateInfo],
) -> Result<u32, String> {
    // SAFETY: `physical_device` belongs to the instance.
    let extension = unsafe { instance.instance.enumerate_device_extension_properties(physical_device) }.is_ok_and(|list| {
        list.iter().any(|e| {
            // SAFETY: a NUL-terminated, driver-supplied name.
            (unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }) == preupscale::post_flow::EXTENSION
        })
    });
    // SAFETY: forwarded.
    let feature = extension && unsafe { preupscale::post_flow::feature(gipa, instance.instance.handle(), physical_device, instance.properties2) };
    preupscale::post_flow::queue_family(extension, feature, families, queues)
}

/// `create_info`'s queue requests, and the physical device's families.
fn queue_requests<'a>(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    create_info: &'a vk::DeviceCreateInfo<'_>,
) -> (&'a [vk::DeviceQueueCreateInfo<'a>], Vec<vk::QueueFamilyProperties>) {
    let infos = if create_info.queue_create_info_count == 0 || create_info.p_queue_create_infos.is_null() {
        &[][..]
    } else {
        // SAFETY: a non-null `pQueueCreateInfos` holds `queueCreateInfoCount` valid structures.
        unsafe { std::slice::from_raw_parts(create_info.p_queue_create_infos, create_info.queue_create_info_count as usize) }
    };
    // SAFETY: `physical_device` belongs to `instance`.
    (infos, unsafe { instance.get_physical_device_queue_family_properties(physical_device) })
}

/// The loader's `VkLayerDeviceCreateInfo` (`vk_layer.h`), which `vulkan_layer` does not export:
/// the `VK_LAYER_LINK_INFO` node of a `VkDeviceCreateInfo`'s chain.
#[repr(C)]
struct LoaderDeviceCreateInfo {
    s_type: vk::StructureType,
    p_next: *const std::ffi::c_void,
    function: i32,
    layer_info: *mut VkLayerDeviceLink,
}

/// `VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO` and `VK_LAYER_LINK_INFO`.
const LOADER_DEVICE_CREATE_INFO: vk::StructureType = vk::StructureType::from_raw(48);
const LAYER_LINK_INFO: i32 = 0;

/// The link node of a `vkCreateDevice` request and the `pLayerInfo` the framework left in it for
/// the layer below. Every layer below advances `pLayerInfo` in place on each `vkCreateDevice` it
/// receives, so when one application call is tried more than once (with the layer's additions,
/// then without), each attempt must start from this value again, or the layer below reads its own
/// successor's link (a crash, or a layer skipped).
struct DeviceLink {
    node: *mut LoaderDeviceCreateInfo,
    info: *mut VkLayerDeviceLink,
}

impl DeviceLink {
    /// # Safety
    /// `create_info`'s chain is valid and its link node writable (the loader's own).
    unsafe fn find(create_info: &vk::DeviceCreateInfo) -> Option<Self> {
        let mut next = create_info.p_next.cast::<LoaderDeviceCreateInfo>();
        while !next.is_null() {
            // SAFETY: every node of a valid chain starts with `sType` and `pNext`; the fields past
            // them are read only on the loader's own node.
            let node = unsafe { &*next };
            if node.s_type == LOADER_DEVICE_CREATE_INFO && node.function == LAYER_LINK_INFO {
                return Some(Self { node: next.cast_mut(), info: node.layer_info });
            }
            next = node.p_next.cast();
        }
        None
    }

    fn restore(&self) {
        // SAFETY: the node `find` found, alive for the `vkCreateDevice` call this is made in.
        unsafe { (*self.node).layer_info = self.info };
    }
}

/// Calls the next layer's `vkCreateDevice` with `link` (if the request has one) put back first: the
/// one way this layer's device creation reaches the layer below, however many attempts it makes.
///
/// # Safety
/// As `vkCreateDevice`; `link` was found in `info`'s chain.
unsafe fn call_next_create_device(
    next: vk::PFN_vkCreateDevice,
    link: Option<&DeviceLink>,
    physical_device: vk::PhysicalDevice,
    info: &vk::DeviceCreateInfo,
    allocator: *const vk::AllocationCallbacks,
    p_device: &mut std::mem::MaybeUninit<vk::Device>,
) -> vk::Result {
    if let Some(link) = link {
        link.restore();
        // A request built from a copy of the application's chain (the native backend's,
        // `neural_forge_native::device_extend`) carries its own copy of the link node, holding the
        // `pLayerInfo` of the moment it was copied: after an attempt the layer below advanced, that
        // is the wrong one. The copy's node gets the framework's link too.
        // SAFETY: the request's chain is valid and its link node (the application's or the copy)
        // writable for this call.
        if let Some(copy) = unsafe { DeviceLink::find(info) }.filter(|copy| copy.node != link.node) {
            unsafe { (*copy.node).layer_info = link.info };
        }
    }
    // SAFETY: forwarded from this function's contract.
    unsafe { next(physical_device, info, allocator, p_device.as_mut_ptr()) }
}

/// Per-instance hooks, carrying that instance's own context. Dropped by the framework when
/// the application destroys the instance.
#[derive(Default)]
struct NeuralForgeInstanceHooks {
    ctx: Option<InstanceContext>,
}

impl NeuralForgeInstanceHooks {
    /// Records `physical_device` as belonging to this instance, for `create_device_info`.
    fn remember(&self, physical_device: vk::PhysicalDevice) {
        if let Some(ctx) = &self.ctx {
            PHYSICAL_DEVICE_INSTANCES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(physical_device, ctx.clone());
        }
    }
}

impl Drop for NeuralForgeInstanceHooks {
    fn drop(&mut self) {
        if let Some(ctx) = &self.ctx {
            let handle = ctx.instance.handle();

            PHYSICAL_DEVICE_INSTANCES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain(|_, owner| owner.instance.handle() != handle);
            // Its GPUs' handles die with it (`gpu2_present`'s refusal must never query them).
            #[cfg(target_arch = "x86_64")]
            preupscale::offload::forget_gpus(handle);
        }
    }
}

impl InstanceHooks for NeuralForgeInstanceHooks {
    /// In a process the layer is on in and the target filter admits, adds what the layer needs to
    /// the game's own `vkCreateDevice` call: [`EXTERNAL_MEMORY_HOST_EXTENSION`] when the physical
    /// device advertises it, the native backend's extensions, features and queues, and on an NVIDIA
    /// device `swapchainMaintenance1` for the layer's present fences (`swapchain_maintenance`). Every other case returns
    /// [`LayerResult::Unhandled`], which hands the *unmodified* call straight to the framework's
    /// own default `create_device` path -- identical to this hook not existing at all. It never
    /// makes a request that would otherwise have succeeded start failing: an addition the driver
    /// refuses is dropped and the request made again, down to the application's own, every attempt
    /// through [`call_next_create_device`].
    fn create_device(
        &self,
        physical_device: vk::PhysicalDevice,
        create_info: &vk::DeviceCreateInfo,
        layer_device_link: &VkLayerDeviceLink,
        allocator: Option<&vk::AllocationCallbacks>,
        p_device: &mut std::mem::MaybeUninit<vk::Device>,
    ) -> LayerResult<ash::prelude::VkResult<()>> {
        self.remember(physical_device);
        // The device the layer makes for the model on a second GPU, should the loader route it through this layer:
        // made as asked (`preupscale::offload`).
        #[cfg(target_arch = "x86_64")]
        if preupscale::offload::making() {
            return LayerResult::Unhandled;
        }
        // A process the layer is off in, or one the target filter excludes (launchers, overlays),
        // gets its device exactly as it asked for it: no queues, features, extensions or worker.
        if !(layer_enabled() && ownership::eligible()) {
            return LayerResult::Unhandled;
        }
        // From the first device the layer works on, a panic leaves its message in the log (`logging`).
        logging::install_panic_hook();
        let Some(instance) = self.ctx.clone() else {
            return LayerResult::Unhandled;
        };
        // `swapchainMaintenance1`, for the layer's present fences (`swapchain_maintenance`): on an NVIDIA
        // or RDNA 4 device that offers it, added when the application
        // did not enable it, under everything else the hook adds; a request refused with it is made
        // again without.
        let gipa = layer_device_link.pfnNextGetInstanceProcAddr;
        // SAFETY: `physical_device` belongs to this instance; the request is the framework's, valid
        // for this call.
        let plan = unsafe {
            let properties = instance.instance.get_physical_device_properties(physical_device);
            let presents = properties.vendor_id == 0x10de || (properties.vendor_id == 0x1002 && (0x7550..=0x75ff).contains(&properties.device_id));
            let requested = swapchain_maintenance::extension_names(create_info.pp_enabled_extension_names, create_info.enabled_extension_count);
            let app_feature = swapchain_maintenance::app_feature(create_info);
            if !presents {
                None
            } else {
                let list = instance.instance.enumerate_device_extension_properties(physical_device).unwrap_or_default();
                let extensions: Vec<&CStr> = list.iter().map(|e| CStr::from_ptr(e.extension_name.as_ptr())).collect();
                let offered = swapchain_maintenance::offered(gipa, instance.instance.handle(), physical_device, instance.properties2, &extensions);
                Some(swapchain_maintenance::plan(
                    &requested,
                    app_feature,
                    offered,
                    instance.surface_maintenance,
                    instance.properties2 != vram::Properties2::None,
                ))
            }
        };
        // The framework's link, found once before any attempt: an attempt the layer below refuses has
        // advanced it in place, so a later search would find the link for the layer under that one.
        // Every attempt, the retry without `swapchainMaintenance1` included, starts from this.
        // SAFETY: the framework's copy of the request, whose chain is the loader's.
        let link = unsafe { DeviceLink::find(create_info) };
        let link = link.as_ref();
        let created = |result: &LayerResult<ash::prelude::VkResult<()>>| matches!(result, LayerResult::Handled(Ok(())));
        match plan {
            Some(swapchain_maintenance::Plan::Add { extension }) => {
                // SAFETY: the framework's request, valid for this call; `addition` outlives it.
                let addition = unsafe { swapchain_maintenance::Addition::new(create_info, extension) };
                let result = Self::create_device_with(&instance, physical_device, &addition.info, layer_device_link, link, allocator, p_device, true);
                if created(&result) {
                    // SAFETY: written by the successful call.
                    swapchain_maintenance::note_enabled(unsafe { p_device.assume_init() });
                    log!(
                        "[present] {}the swapchainMaintenance1 feature added to the device: present semaphores of destroyed swapchains are freed once their present's fence signals",
                        extension.map_or(String::new(), |e| format!("{} and ", e.to_string_lossy()))
                    );
                    return result;
                }
                let refused = match result {
                    LayerResult::Handled(Err(refused)) => refused,
                    _ => return result,
                };
                log!("[present] creating the device with swapchainMaintenance1 was refused ({refused:?}); creating it without");
                // Handled here, never left to the framework: the refused attempt advanced the link
                // in place, and only an attempt made here puts it back first.
                Self::create_device_with(&instance, physical_device, create_info, layer_device_link, link, allocator, p_device, true)
            }
            Some(swapchain_maintenance::Plan::AsIs(Ok(()))) => {
                let result = Self::create_device_with(&instance, physical_device, create_info, layer_device_link, link, allocator, p_device, true);
                if created(&result) {
                    // SAFETY: written by the successful call.
                    swapchain_maintenance::note_enabled(unsafe { p_device.assume_init() });
                    log!(
                        "[present] the application enables swapchainMaintenance1: present semaphores of destroyed swapchains are freed once their present's fence signals"
                    );
                }
                result
            }
            plan => {
                if let Some(swapchain_maintenance::Plan::AsIs(Err(why))) = plan {
                    log!(
                        "[present] no swapchainMaintenance1 on the device ({why}): present semaphores of destroyed swapchains are kept until the device is destroyed"
                    );
                }
                Self::create_device_with(&instance, physical_device, create_info, layer_device_link, link, allocator, p_device, false)
            }
        }
    }
}

impl NeuralForgeInstanceHooks {
    /// The rest of `create_device`, for `create_info` (the application's request, or it with
    /// `swapchainMaintenance1` added). `handled`: the device is created here even where nothing else
    /// is added (never [`LayerResult::Unhandled`] for that reason), so the caller learns its handle.
    /// `link`: the request's link node as the framework left it, found before the first attempt
    /// (`create_device`).
    #[allow(clippy::too_many_arguments)]
    fn create_device_with(
        instance: &InstanceContext,
        physical_device: vk::PhysicalDevice,
        create_info: &vk::DeviceCreateInfo,
        layer_device_link: &VkLayerDeviceLink,
        link: Option<&DeviceLink>,
        allocator: Option<&vk::AllocationCallbacks>,
        p_device: &mut std::mem::MaybeUninit<vk::Device>,
        handled: bool,
    ) -> LayerResult<ash::prelude::VkResult<()>> {
        // A `VkDeviceCreateInfo` requesting zero extensions may legitimately leave
        // `pp_enabled_extension_names` null (confirmed live: `vkcube` does exactly
        // this) -- `slice::from_raw_parts` requires a non-null pointer even for a
        // zero-length slice, unlike C's own more permissive "null + 0 means empty"
        // convention, so this has to be checked before it's ever dereferenced. Found
        // via `cargo xtask smoke-test`'s debug-mode UB check aborting the process --
        // real, live UB in every release-mode run before this fix too, just silent.
        let requested: &[*const std::ffi::c_char] = if create_info.enabled_extension_count == 0 {
            &[]
        } else {
            // SAFETY: `create_info` is the framework's own, valid for this call;
            // `pp_enabled_extension_names` is a valid, non-null array of
            // `enabled_extension_count` C strings per its own contract as a
            // `VkDeviceCreateInfo`, `enabled_extension_count` just confirmed > 0.
            unsafe { std::slice::from_raw_parts(create_info.pp_enabled_extension_names, create_info.enabled_extension_count as usize) }
        };
        // SAFETY: resolved exactly like the framework's own default `create_device`
        // path resolves it (see `vulkan_layer::Global::create_device`) -- the next
        // layer/driver's real `vkCreateDevice`, through the instance this physical
        // device belongs to.
        let next_create_device: vk::PFN_vkCreateDevice =
            match unsafe { (layer_device_link.pfnNextGetInstanceProcAddr)(instance.instance.handle(), c"vkCreateDevice".as_ptr()) } {
                // SAFETY: a non-null `vkGetInstanceProcAddr(instance, "vkCreateDevice")`
                // result is guaranteed by the Vulkan spec to have this exact signature.
                Some(f) => unsafe { std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkCreateDevice>(f) },
                None => return LayerResult::Unhandled,
            };
        let allocator_ptr = allocator.map_or(std::ptr::null(), std::ptr::from_ref);
        // SAFETY: `vkCreateDevice` for this call's physical device, with the request each attempt
        // passes and the framework's out-parameter.
        let next_create_device = |info: &vk::DeviceCreateInfo, p_device: &mut std::mem::MaybeUninit<vk::Device>| unsafe {
            let (queues, families) = queue_requests(&instance.instance, physical_device, info);
            let copy = (preupscale::offload::Choice::current() != preupscale::offload::Choice::Off && requests_extension(info, c"VK_KHR_swapchain"))
                .then(|| transfer_queues(&families, queues))
                .flatten();
            if let Some(copy) = copy {
                let mut extended = *info;
                extended.queue_create_info_count = copy.infos.len() as u32;
                extended.p_queue_create_infos = copy.infos.as_ptr();
                let result = call_next_create_device(next_create_device, link, physical_device, &extended, allocator_ptr, p_device);
                if result == vk::Result::SUCCESS {
                    gpu2_copy::note(p_device.assume_init(), copy.family, copy.index);
                    log!("[present2] reserved transfer-only queue {} of family {} for the host copy", copy.index, copy.family);
                    return result;
                }
                log!("[present2] transfer queue addition refused ({result:?}); retaining the present-queue copy");
            }
            call_next_create_device(next_create_device, link, physical_device, info, allocator_ptr, p_device)
        };
        // SAFETY: `physical_device` belongs to this instance.
        let nvidia = unsafe { instance.instance.get_physical_device_properties(physical_device) }.vendor_id == 0x10DE;
        if !create_info.p_queue_create_infos.is_null() {
            // SAFETY: `pQueueCreateInfos` holds `queueCreateInfoCount` valid structures (checked non-null).
            let asked: Vec<String> = unsafe { std::slice::from_raw_parts(create_info.p_queue_create_infos, create_info.queue_create_info_count as usize) }
                .iter()
                .map(|q| format!("family {} x{}", q.queue_family_index, q.queue_count))
                .collect();
            log!("[queues] the application asks for {}", asked.join(", "));
        }
        let (app_queues, families) = queue_requests(&instance.instance, physical_device, create_info);
        // The native backend: the network's extensions and features and a loading queue of its own.
        // A request with them that the driver refuses is made again without (frames then go to DLSS
        // untouched in native mode, and the log says why).
        #[cfg(target_arch = "x86_64")]
        let native = nvidia && preupscale::active();
        #[cfg(target_arch = "x86_64")]
        let amd = !nvidia && preupscale::active() && unsafe { instance.instance.get_physical_device_properties(physical_device) }.vendor_id == 0x1002;
        // With `NEURAL_FORGE_PREUPSCALE=off` the network is never loaded (no model server either), so
        // every frame goes out as the game made it. Said once, under `[native]`: the off mode logs no
        // `[preupscale]` line (smoke test).
        #[cfg(target_arch = "x86_64")]
        if nvidia && !native && crate::env_flag("NEURAL_FORGE_ENABLE") && !crate::env_flag("NEURAL_FORGE_DISABLE") {
            static OFF_NOTED: std::sync::Once = std::sync::Once::new();
            OFF_NOTED.call_once(|| log!("[native] NEURAL_FORGE_PREUPSCALE=off: the network is not loaded, so frames are presented as the game made them; the model on the finished frame is the placement setting's `present`"));
        }
        // The instance's GPUs in the log (once per process, where there is more than one), whatever this device turns
        // out to be: the indices `NEURAL_FORGE_OFFLOAD_GPU` takes.
        // SAFETY: `physical_device` belongs to this instance.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            preupscale::offload::log_gpus(&instance.instance, physical_device, instance.properties2 == vram::Properties2::Core)
        };
        // Why the model cannot move to another GPU from this device, where the network does not run on it.
        #[cfg(target_arch = "x86_64")]
        let no_offload: std::cell::RefCell<String> = std::cell::RefCell::new("the game's GPU is not NVIDIA, or the network is off".into());
        let create = |info: &vk::DeviceCreateInfo, p_device: &mut std::mem::MaybeUninit<vk::Device>| -> vk::Result {
            #[cfg(target_arch = "x86_64")]
            if amd {
                let gipa = layer_device_link.pfnNextGetInstanceProcAddr;
                let entry = unsafe { ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: gipa }) };
                if let Some(ExtraQueues { app_family: frame_family, family, index, post_index, shared, infos: queues, .. }) =
                    network_queues(&families, app_queues, true)
                {
                    let mut with = *info;
                    with.queue_create_info_count = queues.len() as u32;
                    with.p_queue_create_infos = queues.as_ptr();
                    match unsafe { neural_forge_amd_network::device_contract::extend(&entry, &instance.instance, physical_device, &with) } {
                        Ok(request) => {
                            let result = next_create_device(&request.extension.info, p_device);
                            if result == vk::Result::SUCCESS {
                                let device = unsafe { p_device.assume_init() };
                                let setup = preupscale::native::Setup {
                                    gipa,
                                    instance: instance.instance.handle(),
                                    physical: physical_device,
                                    frame_family,
                                    family,
                                    index,
                                    post_index,
                                    properties2: instance.properties2,
                                    flow: None,
                                    shared,
                                    post_lock: None,
                                    bda_ext: false,
                                    amd: true,
                                };
                                NATIVE_DEVICES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get_or_insert_default().insert(device, setup);
                                log!("[native] AMD: finished frame only. Inside the upscaler: NVIDIA only; RADV device admitted");
                                return result;
                            }
                            log!("[native] AMD device additions refused: {result:?}; network unavailable");
                        }
                        Err(why) => {
                            log!("[native] AMD device cannot run the network: {why}");
                            note_native_unavailable(physical_device, &why);
                        }
                    }
                } else {
                    note_native_unavailable(physical_device, "AMD finished frames require a compute queue to reserve or share (queue sharing may be disabled)");
                }
            }
            #[cfg(target_arch = "x86_64")]
            if native {
                let gipa = layer_device_link.pfnNextGetInstanceProcAddr;
                // Two more: the network's loading, and the after-the-upscaler path's frames.
                // SAFETY: the next loader and physical device belong to this live instance.
                let launch = unsafe { neural_forge_native::device_launch(gipa, instance.instance.handle(), instance.api_version, physical_device) };
                let queues = launch.as_ref().ok().and_then(|kind| network_queues(&families, app_queues, *kind == neural_forge_native::LaunchKind::Binary));
                match queues {
                    None if launch.is_err() => {
                        let why = launch.unwrap_err();
                        *no_offload.borrow_mut() = why.clone();
                        note_native_unavailable(physical_device, &why);
                        log!("[native] the device cannot run the network: {why}; native backend off on this device");
                    }
                    None => {
                        *no_offload.borrow_mut() = "the game's device has no compute queue to spare for the network".into();
                        log!(
                            "[native] no compute queue to spare for the network's loading{}; native backend off on this device",
                            if shared_queue::allowed() { " and none of the application's to share" } else { " (NEURAL_FORGE_SHARE_QUEUE=off)" }
                        )
                    }
                    Some(ExtraQueues { app_family: frame_family, family, index, post_index, shared, infos: queues, .. }) => {
                        if shared.is_some() {
                            log!(
                                "[native] no compute queue to spare: the network shares the application's queue {index} of family {family}, every submit to it locked (NEURAL_FORGE_SHARE_QUEUE=off turns it off)"
                            );
                        }
                        let mut with = *info;
                        with.queue_create_info_count = queues.len() as u32;
                        with.p_queue_create_infos = queues.as_ptr();
                        // The model on another GPU at the finished frame: sync-fd semaphores on the game's device too,
                        // where it has them, so a present can wait on the GPU for the other device's frame
                        // (`composition::pace`). Only asked for with `NEURAL_FORGE_OFFLOAD_GPU` set and the GPU wait
                        // chosen (`NEURAL_FORGE_OFFLOAD_PACING=gpu`).
                        let semaphore_fd = ash::khr::external_semaphore_fd::NAME;
                        // The game's GPU imports the other's sync fds: asked of the driver, not read off the extension's name.
                        let gpu_wait = preupscale::offload::Choice::current() != preupscale::offload::Choice::Off
                            && composition::pace::gpu_wait_wanted()
                            && core_1_1(instance.api_version, vk::API_VERSION_1_1)
                            // SAFETY: the instance's own physical device; the instance is 1.1 or newer (checked just above).
                            && unsafe { composition::pace::sync_fd_capable(&instance.instance, physical_device, false) };
                        let has_semaphore_fd = requests_extension(info, semaphore_fd);
                        let add_semaphore_fd = !has_semaphore_fd && gpu_wait;
                        let mut names_with_fd: Vec<*const std::ffi::c_char> = if info.enabled_extension_count == 0 || info.pp_enabled_extension_names.is_null()
                        {
                            Vec::new()
                        } else {
                            // SAFETY: the application's own array of that many names.
                            unsafe { std::slice::from_raw_parts(info.pp_enabled_extension_names, info.enabled_extension_count as usize) }.to_vec()
                        };
                        if add_semaphore_fd {
                            names_with_fd.push(semaphore_fd.as_ptr());
                            with.enabled_extension_count = names_with_fd.len() as u32;
                            with.pp_enabled_extension_names = names_with_fd.as_ptr();
                        }
                        // SAFETY: the next layer's gipa for this instance; `with` and everything it
                        // points to outlive the extension, which outlives the call.
                        match unsafe { neural_forge_native::device_extend(gipa, instance.instance.handle(), instance.api_version, physical_device, &with) } {
                            Err(why) => {
                                *no_offload.borrow_mut() = format!("the game's device cannot run the network ({why})");
                                log!("[native] the device cannot run the network: {why}; native backend off on this device");
                                note_native_unavailable(physical_device, &why);
                            }
                            Ok(extension) => {
                                // NEURAL_FORGE_POST_MOTION=flow: the optical flow's extension, feature and queue on
                                // top, where the device has them (`post_flow`); refused, the request is made
                                // again without, and `flow` runs as `zero`.
                                let mut flow = None;
                                let mut result = vk::Result::ERROR_INITIALIZATION_FAILED;
                                if preupscale::post_history::motion() == preupscale::post_history::Motion::Flow {
                                    // SAFETY: the next layer's gipa for this instance and device; `queues` is the
                                    // request's queue list.
                                    let family = unsafe { flow_family(instance, gipa, physical_device, &families, &queues) };
                                    match family {
                                        Err(why) => log!("[native] no optical flow after the upscaler: {why}"),
                                        // SAFETY: the extended request is valid and outlives the call.
                                        Ok(family) => match unsafe { preupscale::post_flow::Request::new(&extension.info, family) } {
                                            None => log!("[native] no optical flow after the upscaler: the application chains its own optical-flow features"),
                                            Some(request) => {
                                                result = next_create_device(&request.info, p_device);
                                                if result == vk::Result::SUCCESS {
                                                    flow = Some(preupscale::post_flow::FlowQueue { family, index: 0 });
                                                    log!("[native] the optical flow's extension, feature and queue 0 of family {family} added");
                                                } else {
                                                    log!("[native] adding the optical flow was refused ({result:?}); creating the device without it");
                                                }
                                            }
                                        },
                                    }
                                }
                                if flow.is_none() {
                                    result = next_create_device(&extension.info, p_device);
                                }
                                drop(extension);
                                if result == vk::Result::SUCCESS {
                                    // SAFETY: written by the successful call.
                                    let device = unsafe { p_device.assume_init() };
                                    let setup = preupscale::native::Setup {
                                        gipa,
                                        instance: instance.instance.handle(),
                                        physical: physical_device,
                                        frame_family,
                                        family,
                                        index,
                                        post_index,
                                        properties2: instance.properties2,
                                        flow,
                                        shared,
                                        post_lock: None,
                                        bda_ext: requests_extension(info, c"VK_EXT_buffer_device_address"),
                                        amd: false,
                                    };
                                    NATIVE_DEVICES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get_or_insert_default().insert(device, setup);
                                    composition::pace::note_semaphore_fd(device, gpu_wait);
                                    // The device for the model on another GPU, made now: inside vkCreateDevice the loader
                                    // holds the lock its device callbacks need (`preupscale::offload::make_for`).
                                    // SAFETY: inside vkCreateDevice for `device`, with its request.
                                    // Only for a device that presents (a game makes several; the one it draws its frames
                                    // with asks for swapchains).
                                    if requests_extension(info, c"VK_KHR_swapchain") {
                                        unsafe { preupscale::offload::make_for(&instance.instance, setup, device, info) };
                                    }
                                    log!("[native] device created with the network's extensions and features, loading queue {index} of family {family}");
                                    return result;
                                }
                                log!("[native] creating the device with the network's additions was refused ({result:?}); creating it without");
                                *no_offload.borrow_mut() = format!("the game's device with the network's additions was refused ({result:?})");
                            }
                        }
                    }
                }
            }
            // The model on another GPU needs the network on the game's device too (the fall-back, and the device's setup it is
            // made from): said once where it was asked for.
            #[cfg(target_arch = "x86_64")]
            if preupscale::offload::Choice::current() != preupscale::offload::Choice::Off && requests_extension(info, c"VK_KHR_swapchain") {
                static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    log!("[offload] NEURAL_FORGE_OFFLOAD_GPU is set, but the model cannot move to another GPU from this device: {}", no_offload.borrow());
                }
            }
            next_create_device(info, p_device)
        };
        // The application already enables it (vkd3d-proton does): nothing to add, but the
        // device is created here, unmodified, so it can be recorded like one this hook
        // extended. `NeuralForgeDeviceInfo::new` must not look at the request's extension
        // list itself: on the framework's own (`Unhandled`) path that list has already been
        // freed by the time it is called, and reading it crashed the Rockstar launcher's GPU
        // process (0.1.96).
        if requests_extension(create_info, EXTERNAL_MEMORY_HOST_EXTENSION) {
            // `create_info` is the application's own request.
            let result = create(create_info, p_device);
            if result.result().is_ok() {
                // SAFETY: `p_device` was just written by the successful call above.
                let device = unsafe { p_device.assume_init() };
                EXTERNAL_MEMORY_HOST_DEVICES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get_or_insert_default().insert(device);
            }
            return LayerResult::Handled(result.result());
        }
        // SAFETY: `physical_device` is the one this exact `vkCreateDevice` call is
        // for; `instance.instance` is its owning instance (these are this instance's
        // own hooks).
        let supported = unsafe { instance.instance.enumerate_device_extension_properties(physical_device) }.is_ok_and(|extensions| {
            extensions.iter().any(|extension| {
                // SAFETY: `extension_name` is a NUL-terminated, driver-supplied C
                // string per the Vulkan spec's own contract on this struct.
                let name = unsafe { CStr::from_ptr(extension.extension_name.as_ptr()) };
                name == EXTERNAL_MEMORY_HOST_EXTENSION
            })
        });
        // VK_EXT_external_memory_host requires VK_KHR_external_memory, core in Vulkan 1.1: below that
        // effective version (the lower of the application's instance version, 0 meaning 1.0, and the
        // device's) it may only be added beside an application that enables VK_KHR_external_memory itself
        // (VUID-vkCreateDevice-ppEnabledExtensionNames-01387; vkcube's 1.0 device).
        let supported = supported && {
            // SAFETY: `physical_device` belongs to this instance.
            let device_version = unsafe { instance.instance.get_physical_device_properties(physical_device) }.api_version;
            external_memory_host_allowed(instance.api_version, device_version, requests_extension(create_info, c"VK_KHR_external_memory"))
        };
        if !supported {
            #[cfg(target_arch = "x86_64")]
            let unhandled = !native && !handled;
            #[cfg(not(target_arch = "x86_64"))]
            let unhandled = !handled;
            if unhandled {
                return LayerResult::Unhandled;
            }
            return LayerResult::Handled(create(create_info, p_device).result());
        }

        let mut names: Vec<*const std::ffi::c_char> = requested.to_vec();
        names.push(EXTERNAL_MEMORY_HOST_EXTENSION.as_ptr());
        let mut extended = *create_info;
        extended.enabled_extension_count = names.len() as u32;
        extended.pp_enabled_extension_names = names.as_ptr();

        // SAFETY: `extended` borrows `names`, which outlives this call; `p_device` is
        // the framework's own out-parameter, valid for this call; `physical_device`
        // was validated above via a successful query against it.
        let result = create(&extended, p_device);
        if result.result().is_ok() {
            // SAFETY: `p_device` was just written by the successful call above.
            let device = unsafe { p_device.assume_init() };
            EXTERNAL_MEMORY_HOST_DEVICES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get_or_insert_default().insert(device);
            return LayerResult::Handled(Ok(()));
        }
        // The driver refused device creation with the extra extension for some reason
        // the earlier query didn't predict. Retry with the caller's own, completely
        // unmodified request -- this optimization attempt must never be the reason a
        // device creation that would otherwise have succeeded now fails.
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::log!(
                "[layer] adding {EXTERNAL_MEMORY_HOST_EXTENSION:?} was refused ({result:?}); creating the device as requested, without zero-copy capture"
            );
        }
        // Same as the call above, with `create_info` (the original request) this time.
        let result = create(create_info, p_device);
        LayerResult::Handled(result.result())
    }
}

impl InstanceInfo for NeuralForgeInstanceHooks {
    type HooksType = Self;
    type HooksRefType<'a> = &'a Self;

    fn hooked_commands() -> &'static [LayerVulkanCommand] {
        &[LayerVulkanCommand::CreateDevice]
    }

    fn hooks(&self) -> Self::HooksRefType<'_> {
        self
    }
}

#[derive(Default)]
struct NeuralForgeLayer(NeuralForgeGlobalHooks);

impl Layer for NeuralForgeLayer {
    type GlobalHooksInfo = NeuralForgeGlobalHooks;
    type InstanceInfo = NeuralForgeInstanceHooks;
    type DeviceInfo = NeuralForgeDeviceInfo;
    type InstanceInfoContainer = NeuralForgeInstanceHooks;
    type DeviceInfoContainer = NeuralForgeDeviceInfo;

    fn global_instance() -> impl Deref<Target = Global<Self>> + 'static {
        static GLOBAL: LazyLock<Global<NeuralForgeLayer>> = LazyLock::new(Default::default);
        &*GLOBAL
    }

    fn manifest() -> LayerManifest {
        let mut manifest = LayerManifest::default();
        manifest.name = LAYER_NAME;
        // What `vkEnumerate*LayerProperties` reports: the same as the installed manifest
        // (`data/neural_forge_layer.json`), checked by `manifest_tests`.
        manifest.spec_version = vk::make_api_version(0, 1, 3, 277);
        manifest.implementation_version = 1;
        manifest.description = "Neural Forge neural rendering injection layer (Linux side)";
        manifest
    }

    fn global_hooks_info(&self) -> &Self::GlobalHooksInfo {
        &self.0
    }

    /// The framework's default (`DeviceInfo::hooked_commands`), plus the
    /// `NEURAL_FORGE_PROBE_NGX` probe's commands only when the probe is on, and the
    /// `NEURAL_FORGE_PREUPSCALE` tracking commands only when a mode is selected and, for a
    /// device's own table, only on a device that got the tracking (one with
    /// `VK_NVX_image_view_handle`). With both off (`NEURAL_FORGE_PREUPSCALE=off`) the list is exactly
    /// the default, so the framework hands out the next layer's pointers for every NVX entry point,
    /// as in 1.1.0; a device without NVX gets the default list under the default mode too.
    fn hooked_device_commands(
        &self,
        _instance_info: &Self::InstanceInfo,
        device_info: Option<&Self::DeviceInfo>,
    ) -> Box<dyn Iterator<Item = LayerVulkanCommand>> {
        device_commands(
            probe_ngx::enabled(),
            preupscale_hooks(preupscale::active(), device_info.map(NeuralForgeDeviceInfo::preupscale_tracked)),
            second_gpu_asked(),
        )
    }

    fn create_instance_info(
        &self,
        create_info: &vk::InstanceCreateInfo,
        _allocator: Option<&vk::AllocationCallbacks>,
        instance: Arc<ash::Instance>,
        next_get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
    ) -> Self::InstanceInfoContainer {
        // Resolve below this layer: the physical-device handle supplied by the
        // framework belongs to that chain, not the loader's outer trampoline.
        let surface_caps = unsafe {
            next_get_instance_proc_addr(instance.handle(), c"vkGetPhysicalDeviceSurfaceCapabilitiesKHR".as_ptr())
                .map(|p| std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>(p))
        };
        // SAFETY: as above; the name matches the PFN type.
        let surface_formats = unsafe {
            next_get_instance_proc_addr(instance.handle(), c"vkGetPhysicalDeviceSurfaceFormatsKHR".as_ptr())
                .map(|p| std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkGetPhysicalDeviceSurfaceFormatsKHR>(p))
        };
        // SAFETY: the application's create info, valid for the call; its application info is null or valid.
        let mut api_version = unsafe { create_info.p_application_info.as_ref() }.map_or(0, |app| app.api_version);
        if RAISED_INSTANCES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).contains(&instance.handle()) {
            api_version = api_version.max(vk::API_VERSION_1_3);
        }
        let surface_maintenance = swapchain_maintenance::take_instance(instance.handle());
        // The loader's device callback, for the model on a second GPU (`preupscale::offload`).
        // SAFETY: the application's create info, valid for the call, its chain the loader's.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            preupscale::offload::note_instance(instance.handle(), create_info)
        };
        NeuralForgeInstanceHooks {
            ctx: Some(InstanceContext {
                instance,
                surface_caps,
                surface_formats,
                properties2: vram::Properties2::of(create_info),
                api_version,
                surface_maintenance,
            }),
        }
    }

    fn create_device_info(
        &self,
        physical_device: vk::PhysicalDevice,
        create_info: &vk::DeviceCreateInfo,
        _allocator: Option<&vk::AllocationCallbacks>,
        device: Arc<ash::Device>,
        next_get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
    ) -> Self::DeviceInfoContainer {
        // The owning instance's `create_device` hook recorded it just before this call, so
        // this is always `Some` in practice; `None` only for a device created against an
        // instance from before this layer was loaded, which never happens for an implicit
        // layer, and then capture is simply skipped.
        let instance = PHYSICAL_DEVICE_INSTANCES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&physical_device).cloned();
        // SAFETY: `physical_device` belongs to the instance it was recorded with.
        let extended_usage =
            instance.as_ref().is_some_and(|ctx| core_1_1(ctx.api_version, unsafe { ctx.instance.get_physical_device_properties(physical_device) }.api_version));
        NeuralForgeDeviceInfo::new(
            instance.as_ref().map(|ctx| ctx.instance.clone()),
            device::SurfaceQueries { caps: instance.as_ref().and_then(|ctx| ctx.surface_caps), formats: instance.as_ref().and_then(|ctx| ctx.surface_formats) },
            physical_device,
            device,
            next_get_device_proc_addr,
            create_info,
            extended_usage,
        )
    }
}

declare_introspection_queries!(entry_points::EntryPoints);

/// Whether the pre-upscaler path's commands are hooked: a mode is on and, for a device's own table
/// (`tracked` is `Some`), that device got the tracking. The instance-level table (`None`) follows
/// the mode alone; its hooks find no tracking on a device without it and forward the call.
fn preupscale_hooks(mode_on: bool, tracked: Option<bool>) -> bool {
    mode_on && tracked.unwrap_or(true)
}

/// Whether a second GPU is asked for (`NEURAL_FORGE_OFFLOAD_GPU`): the commands that name a swapchain are hooked
/// only then (`gpu2_present::commands`), for the swapchain the layer may own when that GPU shows the frames.
pub(crate) fn second_gpu_asked() -> bool {
    #[cfg(target_arch = "x86_64")]
    return preupscale::offload::Choice::current() != preupscale::offload::Choice::Off;
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// The device commands the framework routes to this layer's hooks: the default set, then the
/// probe's and the pre-upscaler path's when they are on, each command once.
fn device_commands(probe: bool, preupscale: bool, second_gpu: bool) -> Box<dyn Iterator<Item = LayerVulkanCommand>> {
    use vulkan_layer::DeviceInfo;
    let mut seen: Vec<LayerVulkanCommand> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    let present2 = gpu2_present::commands(second_gpu);
    #[cfg(not(target_arch = "x86_64"))]
    let present2: &[LayerVulkanCommand] = &[];
    #[cfg(not(target_arch = "x86_64"))]
    let _ = second_gpu;
    for command in
        NeuralForgeDeviceInfo::hooked_commands().iter().chain(probe_ngx::probe_commands(probe)).chain(preupscale::commands(preupscale)).chain(present2)
    {
        if !seen.contains(command) {
            seen.push(command.clone());
        }
    }
    Box::new(seen.into_iter())
}

#[cfg(test)]
mod probe_command_tests {
    use super::*;
    use vulkan_layer::DeviceInfo;

    #[test]
    fn probe_off_hooks_exactly_the_default_set() {
        let off: Vec<_> = device_commands(false, false, false).collect();
        assert_eq!(off, NeuralForgeDeviceInfo::hooked_commands().to_vec());
        for command in probe_ngx::PROBE_COMMANDS {
            assert!(!off.contains(command), "{command:?} must not be hooked with the probe off");
        }
        let on: Vec<_> = device_commands(true, false, false).collect();
        assert_eq!(on.len(), off.len() + probe_ngx::PROBE_COMMANDS.len());
        assert!(probe_ngx::PROBE_COMMANDS.iter().all(|command| on.contains(command)));
        for command in preupscale::COMMANDS {
            assert!(!off.contains(command), "{command:?} must not be hooked with the pre-upscaler path off");
        }
        let pre: Vec<_> = device_commands(false, true, false).collect();
        assert_eq!(pre.len(), off.len() + preupscale::COMMANDS.len());
        assert!(preupscale::COMMANDS.iter().all(|command| pre.contains(command)));
        // Both: the union, each command once.
        let both: Vec<_> = device_commands(true, true, false).collect();
        let only_pre = preupscale::COMMANDS.iter().filter(|command| !probe_ngx::PROBE_COMMANDS.contains(command)).count();
        assert_eq!(both.len(), on.len() + only_pre);
        assert!(preupscale::COMMANDS.iter().all(|command| both.contains(command)));
        assert_eq!(both.iter().filter(|c| **c == LayerVulkanCommand::CmdBeginRendering).count(), 1, "each command once");
    }

    /// `NEURAL_FORGE_PREUPSCALE=off` hooks exactly 1.1.0's list everywhere; the default mode hooks
    /// the tracking commands only on a device that got the tracking (one with NVX).
    /// The commands that name a swapchain are hooked only with a second GPU asked for, each once, after the default set.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_swapchain_commands_are_hooked_only_with_a_second_gpu() {
        let off: Vec<_> = device_commands(false, false, false).collect();
        let on: Vec<_> = device_commands(false, false, true).collect();
        assert_eq!(off, NeuralForgeDeviceInfo::hooked_commands().to_vec());
        assert_eq!(on[..off.len()], off[..]);
        assert_eq!(on[off.len()..], *gpu2_present::commands(true));
        for c in [LayerVulkanCommand::AcquireNextImageKhr, LayerVulkanCommand::GetSwapchainImagesKhr, LayerVulkanCommand::LatencySleepNv] {
            assert_eq!(on.iter().filter(|x| **x == c).count(), 1, "{c:?}");
            assert!(!off.contains(&c));
        }
    }

    #[test]
    fn the_pre_upscaler_commands_follow_the_mode_and_the_device() {
        assert!(!preupscale_hooks(false, None));
        assert!(!preupscale_hooks(false, Some(true)));
        assert!(!preupscale_hooks(false, Some(false)));
        assert!(preupscale_hooks(true, None), "instance level: the mode alone");
        assert!(preupscale_hooks(true, Some(true)));
        assert!(!preupscale_hooks(true, Some(false)), "a device without NVX keeps the default list");
        assert_eq!(device_commands(false, preupscale_hooks(true, Some(false)), false).collect::<Vec<_>>(), NeuralForgeDeviceInfo::hooked_commands().to_vec());
        assert!(preupscale::wanted_on_device(true, true));
        assert!(!preupscale::wanted_on_device(true, false));
        assert!(!preupscale::wanted_on_device(false, true));
    }
}

#[cfg(test)]
mod requests_extension_tests {
    use super::*;

    #[test]
    fn finds_an_extension_the_application_requested_and_tolerates_a_null_list() {
        let other = c"VK_KHR_swapchain";
        let names = [other.as_ptr(), EXTERNAL_MEMORY_HOST_EXTENSION.as_ptr()];
        let with = vk::DeviceCreateInfo { enabled_extension_count: 2, pp_enabled_extension_names: names.as_ptr(), ..Default::default() };
        assert!(requests_extension(&with, EXTERNAL_MEMORY_HOST_EXTENSION));
        let without = vk::DeviceCreateInfo { enabled_extension_count: 1, pp_enabled_extension_names: names.as_ptr(), ..Default::default() };
        assert!(!requests_extension(&without, EXTERNAL_MEMORY_HOST_EXTENSION));
        // Zero extensions with a null list, as `vkcube` passes it.
        assert!(!requests_extension(&vk::DeviceCreateInfo::default(), EXTERNAL_MEMORY_HOST_EXTENSION));
    }

    /// External memory host only where its dependency VK_KHR_external_memory is there: Vulkan 1.1 on both
    /// the instance and the device, or the application enabling it.
    #[test]
    fn external_memory_host_needs_vulkan_1_1_or_the_applications_external_memory() {
        let (v10, v11, v13) = (vk::API_VERSION_1_0, vk::API_VERSION_1_1, vk::API_VERSION_1_3);
        assert!(!external_memory_host_allowed(0, v13, false), "no application info: a 1.0 instance");
        assert!(!external_memory_host_allowed(v10, v13, false));
        assert!(!external_memory_host_allowed(v13, v10, false), "a 1.0 device");
        assert!(external_memory_host_allowed(v11, v13, false));
        assert!(external_memory_host_allowed(v13, v13, false), "Proton's DXVK and vkd3d-proton");
        assert!(external_memory_host_allowed(v10, v10, true), "the application enables VK_KHR_external_memory");
    }
}

#[cfg(test)]
mod instance_table_tests {
    use super::*;
    use ash::vk::Handle;

    /// A device is resolved through the instance that owns its physical device, not whichever
    /// instance was created last, and an instance's entries go when it is destroyed.
    #[test]
    fn devices_resolve_through_their_own_instance_and_forget_a_destroyed_one() {
        let Some(entry) = (unsafe { ash::Entry::load() }).ok() else {
            eprintln!("instance table test: no Vulkan loader, skipping");
            return;
        };
        let create = || unsafe { entry.create_instance(&vk::InstanceCreateInfo::default(), None) }.ok().map(Arc::new);
        let (Some(real), Some(probe)) = (create(), create()) else {
            eprintln!("instance table test: no Vulkan ICD, skipping");
            return;
        };
        let hooks = |instance: &Arc<ash::Instance>| NeuralForgeInstanceHooks {
            ctx: Some(InstanceContext {
                instance: instance.clone(),
                surface_caps: None,
                surface_formats: None,
                properties2: vram::Properties2::None,
                api_version: 0,
                surface_maintenance: Default::default(),
            }),
        };
        // Stand-in handles: the table is keyed by whatever the framework hands over.
        let (real_gpu, probe_gpu) = (vk::PhysicalDevice::from_raw(0x5100), vk::PhysicalDevice::from_raw(0x5200));
        let real_hooks = hooks(&real);
        let probe_hooks = hooks(&probe);
        real_hooks.remember(real_gpu);
        probe_hooks.remember(probe_gpu);
        let owner = |gpu: vk::PhysicalDevice| PHYSICAL_DEVICE_INSTANCES.lock().unwrap().get(&gpu).map(|c| c.instance.handle());
        assert_eq!(owner(real_gpu), Some(real.handle()), "the real instance's device is not resolved through the later probe");
        assert_eq!(owner(probe_gpu), Some(probe.handle()));
        drop(probe_hooks);
        assert_eq!(owner(probe_gpu), None, "a destroyed instance's devices are forgotten");
        assert_eq!(owner(real_gpu), Some(real.handle()));
        drop(real_hooks);
        assert_eq!(owner(real_gpu), None);
        unsafe {
            probe.destroy_instance(None);
            real.destroy_instance(None);
        }
    }
}

#[cfg(test)]
mod duplicate_copy_tests {
    use super::*;

    #[test]
    fn other_copies_are_same_named_objects_at_other_paths() {
        let own = "/opt/nf/lib/neural-forge/libneural_forge_layer.so";
        let maps = "\
7f00-7f01 r--p 00000000 08:01 11 /opt/nf/lib/neural-forge/libneural_forge_layer.so
7f01-7f02 r-xp 00001000 08:01 11 /opt/nf/lib/neural-forge/libneural_forge_layer.so
7f10-7f11 r--p 00000000 08:01 22 /home/a/dev tree/target/release/libneural_forge_layer.so
7f11-7f12 r-xp 00001000 08:01 22 /home/a/dev tree/target/release/libneural_forge_layer.so
7f20-7f21 r--p 00000000 08:01 33 /usr/lib/libvulkan.so.1
7f30-7f31 rw-p 00000000 00:00 0
7f40-7f41 rw-p 00000000 00:00 0 [heap]
";
        assert_eq!(other_copies(maps, own), vec!["/home/a/dev tree/target/release/libneural_forge_layer.so".to_string()]);
        assert!(other_copies(maps, "/home/a/dev tree/target/release/libneural_forge_layer.so").contains(&own.to_string()));
    }

    #[test]
    fn an_object_that_is_not_loaded_is_not_live() {
        assert!(!copy_is_live("/nonexistent/libneural_forge_layer.so"));
    }
}

#[cfg(test)]
mod device_lost_tests {
    use super::*;

    /// Held by the tests that latch devices lost: the latch is process-wide.
    static LOST_STATE: Mutex<()> = Mutex::new(());

    /// A lost device the layer made for the model on another GPU marks neither the game's devices nor the session.
    #[test]
    fn a_lost_offload_device_is_not_the_sessions_loss() {
        let _state = LOST_STATE.lock().unwrap_or_else(|e| e.into_inner());
        use ash::vk::Handle;
        let offload = vk::Device::from_raw(0xdead_0003);
        note_secondary_device(offload, true);
        assert_eq!(note_vk::<()>(offload, Err(vk::Result::ERROR_DEVICE_LOST)), Err(vk::Result::ERROR_DEVICE_LOST));
        assert!(!any_device_lost(), "the session is not marked lost");
        assert!(!device_lost(offload));
        note_secondary_device(offload, false);
    }

    #[test]
    fn note_vk_passes_results_through_and_latches_only_the_lost_device() {
        let _state = LOST_STATE.lock().unwrap_or_else(|e| e.into_inner());
        use ash::vk::Handle;
        // Handles no other test uses; the latch is process-wide state.
        let (lost, other) = (vk::Device::from_raw(0xdead_0001), vk::Device::from_raw(0xdead_0002));
        assert_eq!(note_vk::<()>(lost, Ok(())), Ok(()));
        assert_eq!(note_vk::<()>(lost, Err(vk::Result::ERROR_OUT_OF_DATE_KHR)), Err(vk::Result::ERROR_OUT_OF_DATE_KHR));
        assert!(!device_lost(lost), "an ordinary error must not latch the layer inert");
        assert_eq!(note_vk::<u32>(lost, Err(vk::Result::ERROR_DEVICE_LOST)), Err(vk::Result::ERROR_DEVICE_LOST));
        assert!(device_lost(lost));
        assert!(!device_lost(other), "another device of the process keeps working");
        assert!(any_device_lost());
        forget_lost_device(lost);
        assert!(!device_lost(lost), "a destroyed device's handle starts unlatched");
        assert!(!any_device_lost(), "with the lost device destroyed the process has none lost");
    }

    /// The process counts as having a lost device until the last lost one is destroyed.
    #[test]
    fn the_process_is_lost_until_its_last_lost_device_is_destroyed() {
        let _state = LOST_STATE.lock().unwrap_or_else(|e| e.into_inner());
        use ash::vk::Handle;
        let (a, b) = (vk::Device::from_raw(0xdead_0011), vk::Device::from_raw(0xdead_0012));
        let _ = note_vk::<()>(a, Err(vk::Result::ERROR_DEVICE_LOST));
        let _ = note_vk::<()>(b, Err(vk::Result::ERROR_DEVICE_LOST));
        forget_lost_device(a);
        assert!(any_device_lost() && device_lost(b), "b is still lost");
        forget_lost_device(b);
        assert!(!any_device_lost());
    }

    #[test]
    fn the_cannot_run_line_names_the_first_missing_requirement() {
        assert_eq!(cannot_run_line("the device lacks VK_EXT_shader_float8"), "device cannot run the network: VK_EXT_shader_float8");
        assert_eq!(cannot_run_line("Vulkan 1.3 (the device reports 1.2)"), "device cannot run the network: Vulkan 1.3 (the device reports 1.2)");
        use ash::vk::Handle;
        let unsupported = vk::PhysicalDevice::from_raw(0x1002);
        let supported = vk::PhysicalDevice::from_raw(0x10de);
        note_native_unavailable(unsupported, "the device lacks shaderInt64");
        assert_eq!(native_unavailable(unsupported).as_deref(), Some("device cannot run the network: shaderInt64"));
        assert!(native_unavailable(supported).is_none());
        NATIVE_UNAVAILABLE.lock().unwrap().remove(&unsupported);
    }
}

#[cfg(test)]
mod device_link_tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::ffi::c_char;

    thread_local! {
        static SEEN: RefCell<Vec<*mut VkLayerDeviceLink>> = const { RefCell::new(Vec::new()) };
        static REFUSE: Cell<u32> = const { Cell::new(0) };
        static CALLED: Cell<u32> = const { Cell::new(0) };
    }

    unsafe extern "system" fn gipa(_: vk::Instance, _: *const c_char) -> vk::PFN_vkVoidFunction {
        None
    }

    unsafe extern "system" fn gdpa(_: vk::Device, _: *const c_char) -> vk::PFN_vkVoidFunction {
        None
    }

    /// The layer below, as a real one behaves: it takes its link and advances `pLayerInfo` in place
    /// for the layer under it, then refuses the first `REFUSE` requests.
    unsafe extern "system" fn next_layer(
        _: vk::PhysicalDevice,
        info: *const vk::DeviceCreateInfo,
        _: *const vk::AllocationCallbacks,
        _: *mut vk::Device,
    ) -> vk::Result {
        CALLED.set(CALLED.get() + 1);
        // SAFETY: the test's own request. Without a link node (a request the hook made itself, in
        // the ineligible-process test) it is refused; unwinding out of here would abort.
        let Some(link) = (unsafe { DeviceLink::find(&*info) }) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        // SAFETY: the test's node and links, alive for the call.
        unsafe {
            let node = &mut *link.node;
            SEEN.with_borrow_mut(|seen| seen.push(node.layer_info));
            if !node.layer_info.is_null() {
                node.layer_info = (*node.layer_info).pNext;
            }
        }
        let refuse = REFUSE.get();
        if refuse > 0 {
            REFUSE.set(refuse - 1);
            return vk::Result::ERROR_FEATURE_NOT_PRESENT;
        }
        vk::Result::SUCCESS
    }

    /// Every attempt of one application call reaches the layer below with the link the framework
    /// left for it, however many attempts were refused before it.
    #[test]
    fn every_attempt_sees_the_original_link() {
        let mut lower = VkLayerDeviceLink { pNext: std::ptr::null_mut(), pfnNextGetInstanceProcAddr: gipa, pfnNextGetDeviceProcAddr: gdpa };
        let mut below = VkLayerDeviceLink { pNext: &mut lower, pfnNextGetInstanceProcAddr: gipa, pfnNextGetDeviceProcAddr: gdpa };
        let original: *mut VkLayerDeviceLink = &mut below;
        let mut node = LoaderDeviceCreateInfo { s_type: LOADER_DEVICE_CREATE_INFO, p_next: std::ptr::null(), function: LAYER_LINK_INFO, layer_info: original };
        // Another structure ahead of the link node, as applications chain features.
        let mut features = vk::PhysicalDeviceFeatures2 { p_next: std::ptr::from_mut(&mut node).cast(), ..Default::default() };
        let info = vk::DeviceCreateInfo { p_next: std::ptr::from_mut(&mut features).cast(), ..Default::default() };
        // SAFETY: the chain above.
        let link = unsafe { DeviceLink::find(&info) }.expect("found past the features");
        assert_eq!(link.info, original);
        REFUSE.set(5);
        let mut p_device = std::mem::MaybeUninit::uninit();
        // Six attempts, as `create_device` can make: the first five refused, each with its own copy
        // of the request (the additions differ, the chain is the application's).
        let mut results = Vec::new();
        for _ in 0..6 {
            let with = info;
            // SAFETY: the fake layer below; the request and link above.
            results.push(unsafe { call_next_create_device(next_layer, Some(&link), vk::PhysicalDevice::null(), &with, std::ptr::null(), &mut p_device) });
        }
        assert_eq!(results.last(), Some(&vk::Result::SUCCESS));
        SEEN.with_borrow(|seen| {
            assert_eq!(seen.len(), 6);
            assert!(seen.iter().all(|&l| l == original), "an attempt saw an advanced link: {seen:?} (original {original:?})");
        });
    }

    /// A request built from a copy of the chain (as the native backend's is), copied after an
    /// attempt that the layer below advanced the original for, still reaches it with the original link.
    #[test]
    fn a_copied_chain_made_after_a_refused_attempt_sees_the_original_link() {
        let mut lower = VkLayerDeviceLink { pNext: std::ptr::null_mut(), pfnNextGetInstanceProcAddr: gipa, pfnNextGetDeviceProcAddr: gdpa };
        let mut below = VkLayerDeviceLink { pNext: &mut lower, pfnNextGetInstanceProcAddr: gipa, pfnNextGetDeviceProcAddr: gdpa };
        let original: *mut VkLayerDeviceLink = &mut below;
        let mut node = LoaderDeviceCreateInfo { s_type: LOADER_DEVICE_CREATE_INFO, p_next: std::ptr::null(), function: LAYER_LINK_INFO, layer_info: original };
        let info = vk::DeviceCreateInfo { p_next: std::ptr::from_mut(&mut node).cast(), ..Default::default() };
        // SAFETY: the chain above.
        let link = unsafe { DeviceLink::find(&info) }.unwrap();
        SEEN.with_borrow_mut(Vec::clear);
        REFUSE.set(1);
        let mut p_device = std::mem::MaybeUninit::uninit();
        // The first attempt, on the application's chain, is refused after the layer below advanced it.
        // SAFETY: the fake layer below; the request and link above.
        let first = unsafe { call_next_create_device(next_layer, Some(&link), vk::PhysicalDevice::null(), &info, std::ptr::null(), &mut p_device) };
        assert_eq!(first, vk::Result::ERROR_FEATURE_NOT_PRESENT);
        // The retry copies the chain now, link node and its advanced `pLayerInfo` included.
        // SAFETY: the node above, written by the layer below through the request.
        let advanced = unsafe { (*link.node).layer_info };
        let mut copied =
            LoaderDeviceCreateInfo { s_type: LOADER_DEVICE_CREATE_INFO, p_next: std::ptr::null(), function: LAYER_LINK_INFO, layer_info: advanced };
        assert_ne!(copied.layer_info, original, "the layer below advanced the application's node");
        let retry = vk::DeviceCreateInfo { p_next: std::ptr::from_mut(&mut copied).cast(), ..Default::default() };
        // SAFETY: as above, with the copied chain.
        let second = unsafe { call_next_create_device(next_layer, Some(&link), vk::PhysicalDevice::null(), &retry, std::ptr::null(), &mut p_device) };
        assert_eq!(second, vk::Result::SUCCESS);
        SEEN.with_borrow(|seen| assert_eq!(seen.as_slice(), [original, original], "an attempt saw an advanced link"));
    }

    /// The retry without `swapchainMaintenance1` (`create_device`'s `Plan::Add` refused): the request
    /// with the addition, then the application's own, each through every attempt `create_device_with`
    /// makes, reach the layer below with the link the framework left, although the refused attempts
    /// advanced it.
    #[test]
    fn the_retry_without_the_addition_sees_the_original_link() {
        let Some(entry) = (unsafe { ash::Entry::load() }).ok() else {
            eprintln!("device link retry test: no Vulkan loader, skipping");
            return;
        };
        let Some(instance) = (unsafe { entry.create_instance(&vk::InstanceCreateInfo::default(), None) }).ok().map(Arc::new) else {
            eprintln!("device link retry test: no Vulkan ICD, skipping");
            return;
        };
        let Some(&physical) = unsafe { instance.enumerate_physical_devices() }.ok().as_ref().and_then(|d| d.first()) else {
            eprintln!("device link retry test: no physical device, skipping");
            unsafe { instance.destroy_instance(None) };
            return;
        };
        unsafe extern "system" fn gipa_next(_: vk::Instance, name: *const c_char) -> vk::PFN_vkVoidFunction {
            // SAFETY: a NUL-terminated name from the hook.
            (unsafe { CStr::from_ptr(name) } == c"vkCreateDevice")
                // SAFETY: the same signature as `vkCreateDevice`, which the caller transmutes back.
                .then(|| unsafe { std::mem::transmute::<vk::PFN_vkCreateDevice, unsafe extern "system" fn()>(next_layer) })
        }
        let mut lower = VkLayerDeviceLink { pNext: std::ptr::null_mut(), pfnNextGetInstanceProcAddr: gipa_next, pfnNextGetDeviceProcAddr: gdpa };
        let mut below = VkLayerDeviceLink { pNext: &mut lower, pfnNextGetInstanceProcAddr: gipa_next, pfnNextGetDeviceProcAddr: gdpa };
        let original: *mut VkLayerDeviceLink = &mut below;
        let mut node = LoaderDeviceCreateInfo { s_type: LOADER_DEVICE_CREATE_INFO, p_next: std::ptr::null(), function: LAYER_LINK_INFO, layer_info: original };
        let priorities = [1.0];
        let queue = vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&priorities);
        let names = [c"VK_KHR_swapchain".as_ptr()];
        let info = vk::DeviceCreateInfo { p_next: std::ptr::from_mut(&mut node).cast(), ..Default::default() }
            .queue_create_infos(std::slice::from_ref(&queue))
            .enabled_extension_names(&names);
        let ctx = InstanceContext {
            instance: instance.clone(),
            surface_caps: None,
            surface_formats: None,
            properties2: vram::Properties2::None,
            api_version: 0,
            surface_maintenance: Default::default(),
        };
        // As `create_device` does: the link found once, before the first attempt.
        // SAFETY: the chain above.
        let link = unsafe { DeviceLink::find(&info) };
        // SAFETY: the request above, valid for the call; `addition` outlives it.
        let addition = unsafe { swapchain_maintenance::Addition::new(&info, Some(c"VK_KHR_swapchain_maintenance1")) };
        SEEN.with_borrow_mut(Vec::clear);
        REFUSE.set(u32::MAX);
        let mut p_device = std::mem::MaybeUninit::uninit();
        let with = NeuralForgeInstanceHooks::create_device_with(&ctx, physical, &addition.info, &below, link.as_ref(), None, &mut p_device, true);
        assert!(matches!(with, LayerResult::Handled(Err(_))), "refused");
        let tried = SEEN.with_borrow(Vec::len);
        assert!(tried > 0);
        // SAFETY: the node above, written by the layer below through the request.
        assert_ne!(unsafe { node_info(&info) }, original, "the refused attempts advanced the link");
        let without = NeuralForgeInstanceHooks::create_device_with(&ctx, physical, &info, &below, link.as_ref(), None, &mut p_device, true);
        assert!(matches!(without, LayerResult::Handled(Err(_))));
        REFUSE.set(0);
        SEEN.with_borrow(|seen| {
            assert!(seen.len() > tried, "the retry reached the layer below");
            assert!(seen.iter().all(|&l| l == original), "an attempt saw an advanced link: {seen:?} (original {original:?})");
        });
        drop(addition);
        drop(ctx);
        unsafe { instance.destroy_instance(None) };
    }

    /// The `pLayerInfo` in `info`'s link node now.
    ///
    /// # Safety
    /// `info`'s chain is valid and has a link node.
    unsafe fn node_info(info: &vk::DeviceCreateInfo) -> *mut VkLayerDeviceLink {
        // SAFETY: per this function's contract.
        unsafe { (*DeviceLink::find(info).unwrap().node).layer_info }
    }

    /// In a process the layer is off in (`NEURAL_FORGE_ENABLE` is unset in tests), the hook hands the
    /// request to the framework untouched and never calls the layer below itself.
    #[test]
    fn an_ineligible_process_gets_its_device_unmodified() {
        let Some(entry) = (unsafe { ash::Entry::load() }).ok() else {
            eprintln!("ineligible device test: no Vulkan loader, skipping");
            return;
        };
        let Some(instance) = (unsafe { entry.create_instance(&vk::InstanceCreateInfo::default(), None) }).ok().map(Arc::new) else {
            eprintln!("ineligible device test: no Vulkan ICD, skipping");
            return;
        };
        let Some(&physical) = unsafe { instance.enumerate_physical_devices() }.ok().as_ref().and_then(|d| d.first()) else {
            eprintln!("ineligible device test: no physical device, skipping");
            unsafe { instance.destroy_instance(None) };
            return;
        };
        assert!(!layer_enabled(), "tests run with the layer off");
        unsafe extern "system" fn gipa_next(_: vk::Instance, name: *const c_char) -> vk::PFN_vkVoidFunction {
            // SAFETY: a NUL-terminated name from the hook.
            (unsafe { CStr::from_ptr(name) } == c"vkCreateDevice")
                // SAFETY: the same signature as `vkCreateDevice`, which the caller transmutes back.
                .then(|| unsafe { std::mem::transmute::<vk::PFN_vkCreateDevice, unsafe extern "system" fn()>(next_layer) })
        }
        let link = VkLayerDeviceLink { pNext: std::ptr::null_mut(), pfnNextGetInstanceProcAddr: gipa_next, pfnNextGetDeviceProcAddr: gdpa };
        let priorities = [1.0];
        let queue = vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&priorities);
        let info = vk::DeviceCreateInfo::default().queue_create_infos(std::slice::from_ref(&queue));
        let hooks = NeuralForgeInstanceHooks {
            ctx: Some(InstanceContext {
                instance: instance.clone(),
                surface_caps: None,
                surface_formats: None,
                properties2: vram::Properties2::None,
                api_version: 0,
                surface_maintenance: Default::default(),
            }),
        };
        let mut p_device = std::mem::MaybeUninit::uninit();
        CALLED.set(0);
        let result = hooks.create_device(physical, &info, &link, None, &mut p_device);
        assert!(matches!(result, LayerResult::Unhandled), "the framework forwards the application's own request");
        assert_eq!(CALLED.get(), 0, "the hook made no request of its own");
        drop(hooks);
        unsafe { instance.destroy_instance(None) };
    }
}

#[cfg(test)]
mod extra_queue_tests {
    use super::*;

    fn family(flags: vk::QueueFlags, queue_count: u32) -> vk::QueueFamilyProperties {
        vk::QueueFamilyProperties { queue_flags: flags, queue_count, ..Default::default() }
    }

    const GRAPHICS: vk::QueueFlags =
        vk::QueueFlags::from_raw(vk::QueueFlags::GRAPHICS.as_raw() | vk::QueueFlags::COMPUTE.as_raw() | vk::QueueFlags::TRANSFER.as_raw());
    const COMPUTE: vk::QueueFlags = vk::QueueFlags::from_raw(vk::QueueFlags::COMPUTE.as_raw() | vk::QueueFlags::TRANSFER.as_raw());

    #[test]
    fn bridge_dma_reserves_only_unused_transfer_only_queues() {
        let p = [0.25, 0.75];
        let families = [family(GRAPHICS, 16), family(vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING, 2), family(COMPUTE, 8)];
        let graphics = vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&p[..1]);
        let app = [graphics];
        let added = transfer_queues(&families, &app).unwrap();
        assert_eq!((added.family, added.index), (1, 0));
        let separate = [family(vk::QueueFlags::GRAPHICS, 1), families[1], family(COMPUTE, 2)];
        assert!(transfer_queues(&separate, &app).is_some(), "DMA reservation does not need a combined graphics/compute family");
        assert_eq!(added.infos[0].queue_count, 1, "no extra graphics context");
        assert_eq!(added.infos[1].queue_count, 1);
        let one = [graphics, vk::DeviceQueueCreateInfo::default().queue_family_index(1).queue_priorities(&p[..1])];
        let added = transfer_queues(&families, &one).unwrap();
        assert_eq!((added.family, added.index), (1, 1));
        assert_eq!(unsafe { std::slice::from_raw_parts(added.infos[1].p_queue_priorities, 2) }, &[0.25, 1.0]);
        let all = [graphics, vk::DeviceQueueCreateInfo::default().queue_family_index(1).queue_priorities(&p)];
        assert!(transfer_queues(&families, &all).is_none(), "never share the game's DMA queues");
        let protected = [graphics, one[1].flags(vk::DeviceQueueCreateFlags::PROTECTED)];
        assert!(transfer_queues(&families, &protected).is_none());
        assert!(transfer_queues(&[family(GRAPHICS, 16), family(COMPUTE, 8)], &app).is_none(), "no compute/graphics fallback");
    }

    /// Binary import and AMD can reserve or share combined queues, including a single
    /// presenting queue. The CUDA backend keeps its dedicated-compute policy.
    #[test]
    fn compute_backends_can_use_a_combined_family_without_changing_cuda_policy() {
        let priorities = [1.0];
        let app = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&priorities)];
        let families = [family(GRAPHICS, 3)];
        assert!(network_queues(&families, &app, false).is_none());
        let own = network_queues(&families, &app, true).unwrap();
        assert_eq!((own.family, own.index, own.post_index), (0, 1, 2));
        assert!(own.shared.is_none());
        let families = [family(GRAPHICS, 2), family(COMPUTE, 1)];
        let own = network_queues(&families, &app, true).unwrap();
        assert_eq!((own.family, own.index, own.post_index), (1, 0, 0), "an unrequested single compute queue beats sharing");
        assert!(own.shared.is_none());
        let families = [family(GRAPHICS, 2)];
        let own = network_queues(&families, &app, true).unwrap();
        assert_eq!((own.family, own.index, own.post_index), (0, 1, 1), "one spare combined queue also beats sharing");
        assert!(own.shared.is_none());
        let families = [family(GRAPHICS, 1)];
        let shared = network_queues(&families, &app, true).unwrap();
        assert_eq!((shared.family, shared.index, shared.post_index), (0, 0, 0));
        assert!(shared.shared.is_some());
        assert_eq!(shared.infos[0].queue_count, 1);
    }

    #[test]
    fn a_full_compute_family_is_passed_over_for_one_with_room() {
        let families = [family(GRAPHICS, 16), family(COMPUTE, 2), family(vk::QueueFlags::TRANSFER, 2), family(COMPUTE, 8)];
        let priorities = [1.0f32; 2];
        let app = [
            vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&priorities[..1]),
            vk::DeviceQueueCreateInfo::default().queue_family_index(1).queue_priorities(&priorities),
        ];
        let q = extra_queues(&families, &app, 2).expect("family 3 has room");
        assert_eq!((q.app_family, q.family, q.index), (0, 3, 0));
        assert_eq!(q.infos.len(), 3);
        assert_eq!((q.infos[2].queue_family_index, q.infos[2].queue_count), (3, 2));
        // One more in family 1 would fit only without the application's two.
        assert!(extra_queues(&families[..3], &app, 1).is_none());
        // The application's own request for the family is extended when it has room.
        let one = [app[0], vk::DeviceQueueCreateInfo::default().queue_family_index(1).queue_priorities(&priorities[..1])];
        let q = extra_queues(&families, &one, 1).expect("family 1 has one to spare");
        assert_eq!((q.family, q.index, q.infos.len(), q.infos[1].queue_count), (1, 1, 2, 2));
        // SAFETY: the extended priorities hold the new count.
        assert_eq!(unsafe { std::slice::from_raw_parts(q.infos[1].p_queue_priorities, 2) }, &[1.0, 1.0]);
        // No graphics family requested: nothing to add beside.
        assert!(extra_queues(&families, &app[1..], 1).is_none());
    }
    /// Red Dead Redemption 2 (Vulkan, RTX 5070, 2026-11-10) asks for family 0 x1, family 2 x8 and family 1 x2: no
    /// compute-only family has room, so the network shares the application's last queue of family 2, both its uses on
    /// it, with the application's requests unchanged (#49).
    #[test]
    fn with_no_room_the_application_s_last_compute_queue_is_shared() {
        let families = [family(GRAPHICS, 16), family(vk::QueueFlags::TRANSFER, 2), family(COMPUTE, 8)];
        let priorities = [1.0f32; 8];
        let app = [
            vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&priorities[..1]),
            vk::DeviceQueueCreateInfo::default().queue_family_index(2).queue_priorities(&priorities),
            vk::DeviceQueueCreateInfo::default().queue_family_index(1).queue_priorities(&priorities[..2]),
        ];
        assert!(extra_queues(&families, &app, 2).is_none(), "no room");
        let q = shared_queues(&families, &app).expect("a queue to share");
        assert_eq!((q.app_family, q.family, q.index, q.post_index), (0, 2, 7, 7));
        let shared = q.shared.expect("shared");
        assert_eq!((shared.family, shared.index), (2, 7));
        assert_eq!(q.infos.len(), 3, "the application's requests as they were");
        assert!(q
            .infos
            .iter()
            .zip(&app)
            .all(|(a, b)| (a.queue_family_index, a.queue_count, a.p_queue_priorities) == (b.queue_family_index, b.queue_count, b.p_queue_priorities)));
        // With room the network keeps queues of its own.
        let fewer = [app[0], vk::DeviceQueueCreateInfo::default().queue_family_index(2).queue_priorities(&priorities[..6])];
        let own = extra_queues(&families, &fewer, 2).expect("two to spare");
        assert!(own.shared.is_none() && (own.index, own.post_index) == (6, 7));
        // No graphics family requested: nothing.
        assert!(shared_queues(&families, &app[1..]).is_none());
    }
}

#[cfg(test)]
mod manifest_tests {
    use super::*;

    /// The layer properties the layer reports itself and the manifest the loader reads agree:
    /// name, API version, implementation version and description.
    #[test]
    fn the_reported_layer_properties_match_the_installed_manifest() {
        let json = include_str!("../../../data/neural_forge_layer.json");
        let field = |key: &str| {
            let at = json.find(&format!("\"{key}\"")).unwrap_or_else(|| panic!("{key} in the manifest"));
            let rest = &json[at + key.len() + 2..];
            let start = rest.find('"').unwrap() + 1;
            rest[start..start + rest[start..].find('"').unwrap()].to_string()
        };
        let manifest = <NeuralForgeLayer as Layer>::manifest();
        assert_eq!(field("name"), manifest.name);
        let v = manifest.spec_version;
        assert_eq!(field("api_version"), format!("{}.{}.{}", vk::api_version_major(v), vk::api_version_minor(v), vk::api_version_patch(v)));
        assert_eq!(field("implementation_version"), manifest.implementation_version.to_string());
        assert_eq!(field("description"), manifest.description);
    }
}
