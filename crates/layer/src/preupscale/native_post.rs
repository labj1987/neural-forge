//! The native backend after the upscaler (docs/NATIVE_BACKEND.md, "2.1"): the requests the after-the-upscaler
//! path writes into shared memory for the model server are answered here, in the game's process, by the native
//! network, so the capture and the composition stay exactly as they are.
//!
//! [`PostServer`] is the model server, the after-the-upscaler path's request loop:
//! per slot, a new `seq_req` is read with its size and format; an 8-bit frame the model is wanted for runs
//! through `native_post_preprocess.comp`, the network (its recording for the layer's own compute family) and
//! `native_post_composite.comp`, on a compute queue of the layer's own, waited for (bounded); anything else is
//! echoed (failing open). Then `answered_w/h`, `seq_eval`, `server_busy_us` and `seq_resp` are published in that
//! order, and the heartbeat keeps the layer's `server_alive` true.
//!
//! With more than one pass (the Passes setting) the frame runs through the network again for each, every pass
//! after the first reading the previous pass's answer (copied into the slot's `scratch`) where the first reads
//! the frame; each pass has its own settings (the Model tab's with that pass's overrides).
//!
//! There are no motion vectors after the upscaler. With `NEURAL_FORGE_POST_MOTION=none` every frame
//! runs without history, with a fixed seed (a seed that changed every frame, with nothing blending frames,
//! would shimmer). `zero` (the default) and `flow` give each pass a history of its own ([`super::post_history`],
//! [`super::post_flow`]): its previous output at the same pixel or where the GPU's optical flow says the pixel
//! was, blended toward as before the upscaler, rejected per pixel where the frame changed, reset as a whole
//! on a cut and the other reset rules, with the seed counting frames since the reset. It never runs the
//! network while the pre-upscaler path uses it, nor the other way round
//! ([`super::native::Loader::claim_post`]).
//!
//! The presented frame carries the game's HUD (docs/NATIVE_BACKEND.md, "The HUD at present"): the user's
//! regions (`hud_regions`) and the detection (`hud_detect`, on by default) give each pixel a scale of the edit
//! (`native_post_hud.comp`, [`Hud`]), which the last pass's composite applies and the preprocess's history
//! rejection honours.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ash::vk;
use neural_forge_protocol::enums::proxy_format;
use neural_forge_protocol::Slot;

use super::native::{Built, Conditioning, Loader, OwnBuffer, Setup};
use super::post_flow;
use super::post_history::{self, Motion, SlotHistory};
use super::{region_buffer, HostBuffer};
use crate::shm::ShmView;

const PREPROCESS_SPV: &[u8] = include_bytes!("../../shaders/native_post_preprocess.spv");
const COMPOSITE_SPV: &[u8] = include_bytes!("../../shaders/native_post_composite.spv");
const FEEDBACK_SPV: &[u8] = include_bytes!("../../shaders/native_post_feedback.spv");
const HUD_SPV: &[u8] = include_bytes!("../../shaders/native_post_hud.spv");
const HDR_SPV: &[u8] = include_bytes!("../../shaders/native_post_hdr.spv");
const SUMMARY_SPV: &[u8] = include_bytes!("../../shaders/native_post_summary.spv");

/// The model server's smallest frame (`ngx::MIN_FEATURE_DIM`): smaller ones are echoed.
const MIN_DIM: u32 = 64;

/// The descriptor sets: each pass's preprocess and composite (2k, 2k + 1), then pass feedback's from the
/// frame and from the scratch.
const SETS: usize = 2 * neural_forge_protocol::MAX_PASSES + 3;
const SUMMARY_SET: usize = SETS - 1;

/// The set layout's bindings (the shaders': 0 input, 1 features or head, 2 answer, 3 the pass's history,
/// 4 the reprojected history, 5 the frame's proxy, 6 the previous frame's, 7 the optical flow, 8 the look-up
/// table, 9 the HUD's scale of the edit, 10 the resident frame's scene-cut summary).
const BINDINGS: u32 = 11;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PreprocessPush {
    dims: [u32; 4],
    frame: [u32; 4],
    control: [f32; 4],
    more: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CompositePush {
    dims: [u32; 4],
    frame: [u32; 4],
    control: [f32; 4],
    /// The colour of the edit ([`super::colour::PassColour`]; native_post_composite.comp's). `colour.w` is the
    /// hue protection (the block is at the 128 bytes every device takes; `hud.yzw` hold the other three).
    colour: [f32; 4],
    colour_flags: [u32; 4],
    lut_scale: [f32; 4],
    lut_offset: [f32; 4],
    /// The HUD: x 1 applies its scale of the edit (the last pass); y, z, w the near-grey chroma, shadow and
    /// highlight protections ([`super::colour::PassColour::protect`]).
    hud: [f32; 4],
}

impl CompositePush {
    /// `apply_hud`: the HUD's scale applies on this pass (the last).
    fn with_colour(self, c: super::colour::PassColour, apply_hud: bool) -> Self {
        Self {
            colour: [c.colour[0], c.colour[1], c.colour[2], c.protect[0]],
            colour_flags: c.flags,
            lut_scale: c.lut_scale,
            lut_offset: c.lut_offset,
            hud: [if apply_hud { 1.0 } else { 0.0 }, c.protect[1], c.protect[2], c.protect[3]],
            ..self
        }
    }
}

const _: () = assert!(std::mem::size_of::<CompositePush>() <= 128, "native_post_composite.comp's push block must stay within 128 bytes");

/// `native_post_hdr.comp`'s push constants, field for field.
#[repr(C)]
#[derive(Clone, Copy)]
struct HdrConvertPush {
    size: [u32; 2],
    b_low: u32,
    reference_nits: f32,
    transfer: u32,
}

/// A raw 10-bit frame: HDR10 (`proxy_format::PQ10_RGB`/`PQ10_BGR`; docs/NATIVE_BACKEND.md, "HDR on the finished
/// frame (3.10.0)") or 10-bit SDR (`SDR10_RGB`/`SDR10_BGR`), converted to the 8-bit SDR picture every pass reads
/// (`native_post_hdr.comp`) before the passes run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Pq10 {
    /// Blue in bits 0-9 (`A2R10G10B10`).
    pub b_low: bool,
    pub transfer: crate::hdr_present::Transfer,
}

/// Which server answers the after-the-upscaler requests in this process: the channel is the process's, so
/// two answerers (two devices' servers) would race for every request. Holds the owning device's handle, 0 for
/// none; the owner's worker clears it when it ends.
pub(crate) struct Owner(AtomicU64);

static OWNER: Owner = Owner::new();

impl Owner {
    pub(crate) const fn new() -> Self {
        Self(AtomicU64::new(0))
    }

    /// Takes the channel for `token` (non-zero), unless another server holds it.
    pub(crate) fn claim(&self, token: u64) -> Option<Claim<'_>> {
        self.0.compare_exchange(0, token, Ordering::AcqRel, Ordering::Acquire).ok().map(|_| Claim(self))
    }
}

/// The channel held by one server, until dropped.
pub(crate) struct Claim<'a>(&'a Owner);

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        self.0 .0.store(0, Ordering::Release);
    }
}

/// How a server's worker is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Status {
    /// Setting up.
    Starting = 0,
    /// Answering requests.
    Serving = 1,
    /// Ended for a reason that may pass (its pipelines could not be built, or another server holds the
    /// channel): another start is worth making later.
    Retry = 2,
    /// Ended because a frame did not finish in time: the device's work may still be running, so nothing
    /// starts on it again.
    Stalled = 3,
    /// The model on a second GPU ([`super::offload`]) could not start or was given up (a failed setup, a lost device,
    /// frames too slow): the network runs on the game's GPU from now on.
    Unavailable = 4,
}

impl Status {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Serving,
            2 => Self::Retry,
            3 => Self::Stalled,
            4 => Self::Unavailable,
            _ => Self::Starting,
        }
    }
}

/// The after-the-upscaler requests' server on one device.
pub(crate) struct PostServer {
    quit: Arc<AtomicBool>,
    status: Arc<AtomicU8>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl PostServer {
    /// Starts the server's worker, which takes the channel ([`Owner`]), checks that nothing outside the
    /// process answers it (its heartbeat stands still), builds its pipelines and serves. Nothing here waits:
    /// this is called from the present. `None` only when the thread could not be spawned.
    pub(crate) fn start(
        device: ash::Device,
        instance: ash::Instance,
        physical: vk::PhysicalDevice,
        setup: Setup,
        import: bool,
        loader: Arc<Loader>,
        view: ShmView,
    ) -> Option<Self> {
        Self::spawn(move |q, st| {
            let Some(claim) = claim_channel(view, ash::vk::Handle::as_raw(device.handle()).max(1), st) else { return };
            work(&device, &instance, physical, setup, import, &loader, view, q, st, claim, None);
        })
    }

    /// [`Self::start`] on the device of another GPU made with the game's device `game_device` (`offload::make_for`,
    /// taken here and given back when the worker ends). The worker ends with [`Status::Unavailable`] when there is no
    /// such device, it cannot serve, it is given up (too slow, the network not running there), or a frame that did not
    /// finish has since: the caller then runs the network on the game's GPU. While such a frame has not finished it
    /// reports [`Status::Stalled`] and stays.
    pub(crate) fn start_offload(instance: ash::Instance, game_device: vk::Device, view: ShmView) -> Option<Self> {
        Self::spawn(move |q, st| {
            let end = |s: Status| st.store(s as u8, Ordering::Release);
            // The channel first: a retry while another server holds it makes no device.
            let Some(claim) = claim_channel(view, u64::MAX, st) else { return };
            // Made with the game's device (`offload::make_for`, inside its vkCreateDevice, where the loader's lock is held).
            // The holds' runners have the device (Placement was before or after DLSS and became Finished frame while the
            // game runs): they are ended, which gives it back, and it is taken here.
            if super::offload::holder(game_device) == super::offload::Holder::Holds && super::offload_pre::release_for_finished(game_device) {
                crate::log!("[offload] Placement is Finished frame now: the holds' work on the other GPU ended, the finished frame's starts there");
                crate::logging::flush();
            }
            let off = match super::offload::take_for_finished(game_device) {
                Some(Ok(off)) => {
                    crate::log!("[offload] {}", off.plan);
                    crate::log!(
                        "[offload] the present shows each frame's answer one frame later: the game's GPU renders the next frame while the other GPU runs this one"
                    );
                    crate::logging::flush();
                    off
                }
                Some(Err(why)) => {
                    // A device whose frame never finished stays stalled (the Status says so): no fall-back noted over it.
                    if !super::offload::is_busy(game_device) {
                        super::offload::note_state(super::offload::State::FellBack(why));
                    }
                    drop(claim);
                    return end(Status::Unavailable);
                }
                None if super::offload::holder(game_device) == super::offload::Holder::Holds => {
                    // Still with a hold's runner (it could not be ended yet): tried again on the retry schedule, the
                    // second GPU not given up.
                    drop(claim);
                    return end(Status::Retry);
                }
                None => {
                    let why = "no device was made for it with the game's device".to_string();
                    crate::log!("[offload] the model stays on the game's GPU: {why}");
                    super::offload::note_state(super::offload::State::FellBack(why));
                    drop(claim);
                    return end(Status::Unavailable);
                }
            };
            super::offload::note_state(super::offload::State::Starting(off.name.clone()));
            // Barriers between the network's launches, never counter chaining: chained launches spin on the GPU waiting for
            // each other, and beside another context on the same GPU (the game's, in the `same` test) the frame never
            // finished (2560x1440 on an RTX 5070: no answer in 20 s; with barriers 21 ms).
            let loader = Arc::new(Loader::start(off.device.handle(), off.setup, super::native::HoldCounts::default(), false));
            loader.register(off.device.handle());
            let standin = if off.standin {
                // SAFETY: the device just made, with the queue family its setup names.
                match unsafe { super::offload::Standin::new(&off.device, &instance, off.physical, off.setup.family) } {
                    Some(s) => Some(s),
                    None => {
                        crate::log!("[offload] the stand-in's objects could not be made; the model stays on the game's GPU");
                        super::offload::note_state(super::offload::State::FellBack("the stand-in's objects could not be made".into()));
                        loader.retire();
                        drop(loader);
                        super::offload::give_back(game_device, off, false);
                        drop(claim);
                        return end(Status::Unavailable);
                    }
                }
            } else {
                None
            };
            let extra = Offloaded { standin, name: off.name.clone(), game: game_device };
            let ended = work(&off.device, &instance, off.physical, off.setup, off.import, &loader, view, q, st, claim, Some(extra));
            loader.retire();
            loader.stop_worker();
            if ended == Ended::Leaked {
                // Its work may still run: the network and the device are left as they are (the process's end frees them),
                // never freed under the GPU (drain before free).
                crate::log!("[offload] the other GPU's last frame never finished: its network and device are left to the process's end");
                crate::logging::flush();
                std::mem::forget(loader);
                super::offload::give_back(game_device, off, true);
            } else {
                drop(loader);
                // Destroyed with the game's device (inside its vkDestroyDevice, the loader's lock held).
                super::offload::give_back(game_device, off, false);
            }
        })
    }

    fn spawn(body: impl FnOnce(&AtomicBool, &AtomicU8) + Send + 'static) -> Option<Self> {
        let quit = Arc::new(AtomicBool::new(false));
        let status = Arc::new(AtomicU8::new(Status::Starting as u8));
        let (q, st) = (quit.clone(), status.clone());
        let worker = std::thread::Builder::new().name("nf-native-post".into()).spawn(move || body(&q, &st)).ok()?;
        Some(Self { quit, status, worker: Some(worker) })
    }

    /// Asks the worker to end without waiting for it (the present must not join it): [`Self::ended`] says when it
    /// has, and dropping it then does not wait.
    pub(crate) fn stop_soon(&self) {
        self.quit.store(true, Ordering::Relaxed);
    }

    /// Whether the worker has ended.
    pub(crate) fn ended(&self) -> bool {
        self.worker.as_ref().is_none_or(std::thread::JoinHandle::is_finished)
    }

    pub(crate) fn status(&self) -> Status {
        Status::from_u8(self.status.load(Ordering::Acquire))
    }
}

/// What a server on another GPU adds ([`PostServer::start_offload`]).
struct Offloaded {
    standin: Option<super::offload::Standin>,
    name: String,
    /// The game's device the offload device was made with (`offload::asked_back`).
    game: vk::Device,
}

/// Takes the channel for `token` ([`Owner`]) and checks that nothing outside the process answers it (its heartbeat
/// stands still); `None` (the status set to [`Status::Retry`]) otherwise.
fn claim_channel(view: ShmView, token: u64, st: &AtomicU8) -> Option<Claim<'static>> {
    let end = |s: Status| st.store(s as u8, Ordering::Release);
    let Some(claim) = OWNER.claim(token) else {
        crate::log!("[native] another device's server is answering the after-the-upscaler requests: it keeps them");
        end(Status::Retry);
        return None;
    };
    let hdr = view.header();
    let before = hdr.server_heartbeat.load(Ordering::Relaxed);
    std::thread::sleep(Duration::from_millis(300));
    if hdr.server_heartbeat.load(Ordering::Relaxed) != before {
        crate::log!("[native] something else is answering the after-the-upscaler requests: it keeps them");
        drop(claim);
        end(Status::Retry);
        return None;
    }
    Some(claim)
}

/// How a server's worker ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ended {
    /// Nothing of its work may still run.
    Clean,
    /// A frame that never finished may still run on the device: nothing it uses may be freed.
    Leaked,
}

/// How long a server on another GPU waits, at the end, for a frame that did not finish in time ([`work`]).
const STALL_DRAIN: Duration = Duration::from_secs(5);

/// The server's worker, with the channel claimed: builds its pipelines and serves.
///
/// On another GPU (`offloaded`) a frame that does not finish in time (or a lost device) ends the serving with
/// [`Status::Stalled`] while it may still run, and the worker stays until it has: once it finished (or the device is
/// lost) everything is freed and the status turns [`Status::Unavailable`] (the network goes back to the game's GPU, its
/// shared regions no longer written by the other GPU). Asked to quit meanwhile, it waits [`STALL_DRAIN`] more and else
/// leaves everything to the process's end ([`Ended::Leaked`]).
#[allow(clippy::too_many_arguments)]
fn work(
    device: &ash::Device,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    setup: Setup,
    import: bool,
    loader: &Loader,
    view: ShmView,
    q: &AtomicBool,
    st: &AtomicU8,
    claim: Claim<'static>,
    offloaded: Option<Offloaded>,
) -> Ended {
    let end = |s: Status| st.store(s as u8, Ordering::Release);
    let offload = offloaded.is_some();
    // SAFETY: the device and the queue the setup names are live for this thread's life (joined in Drop,
    // before the device's teardown frees anything).
    let Some(mut gpu) = (unsafe { Gpu::new(device, setup) }).map(|mut gpu| {
        // On another GPU whose device exports sync fds and imports the regions (its frames write the answer themselves).
        if offload && import && crate::composition::pace::has_semaphore_fd(device.handle()) && crate::composition::pace::gpu_wait_wanted() {
            // SAFETY: the live offload device, made with the extension.
            gpu.export = unsafe { Export::new(device, instance, std::ptr::from_ref(view.header()) as usize) };
            if gpu.export.is_some() {
                crate::log!(
                    "[offload] each frame's submission on the other GPU is handed to the game's presents as a sync fd: they wait for the answers on the GPU"
                );
            }
        }
        gpu
    }) else {
        crate::log!("[native] the after-the-upscaler path's pipelines could not be built; it stays untouched for now");
        drop(claim);
        // On another GPU it would fail the same way again: the network goes back to the game's GPU.
        end(if offload { Status::Unavailable } else { Status::Retry });
        if offload {
            super::offload::note_state(super::offload::State::FellBack("its pipelines could not be built on the other GPU".into()));
        }
        return Ended::Clean;
    };
    let stalled_name = offloaded.as_ref().map(|o| o.name.clone());
    if let Some(o) = offloaded {
        gpu.standin = o.standin;
        gpu.offload_game = Some(o.game);
        gpu.slow = Some(super::offload::ServerRule::default());
        crate::log!("[offload] answering the after-the-upscaler path's requests on {}", o.name);
        super::offload::note_state(super::offload::State::Active(o.name));
    } else {
        crate::log!("[native] answering the after-the-upscaler path's requests on queue {} of family {}", setup.post_index, setup.family);
    }
    crate::logging::flush();
    end(Status::Serving);
    if offload {
        super::offload::set_active(true);
    }
    serve(device, instance, physical, import, loader, view, q, &mut gpu);
    if offload {
        super::offload::set_active(false);
    }
    let gave_up = gpu.give_up.take();
    let mut ended = Ended::Clean;
    let stall_waited = offload && (gpu.stalled || loader.dead());
    if stall_waited {
        crate::log!("[offload] a frame did not finish in time on the other GPU (or its device was lost): waiting for it before anything is freed");
        if let Some(o) = &stalled_name {
            super::offload::note_state(super::offload::State::Stalled(o.clone()));
        }
        crate::logging::flush();
        end(Status::Stalled);
        let fence = gpu.standin.as_ref().map_or(gpu.fence, super::offload::Standin::fence);
        // Finished, or the device lost (its work cannot run any more); the network's own queue must not be stalled.
        let finished = |timeout: Duration| {
            // SAFETY: the server's own fence, submitted by the frame that stalled.
            let waited = unsafe { device.wait_for_fences(&[fence], true, timeout.as_nanos() as u64) };
            !matches!(waited, Err(vk::Result::TIMEOUT)) && !loader.dead()
        };
        loop {
            if finished(Duration::from_millis(100)) {
                gpu.stalled = false;
                break;
            }
            if q.load(Ordering::Relaxed) {
                if finished(STALL_DRAIN) {
                    gpu.stalled = false;
                } else {
                    ended = Ended::Leaked;
                }
                break;
            }
        }
    }
    if let Some(why) = &gave_up {
        crate::log!("[offload] back to the game's GPU: {why}");
        crate::logging::flush();
    }
    if ended == Ended::Clean {
        // SAFETY: `serve` returns with nothing of `gpu` pending, or the stalled frame was just waited for (a stall on the
        // game's own GPU keeps `stalled`, and then nothing is freed).
        unsafe { gpu.destroy(device) };
    }
    drop(claim);
    let status = if !offload {
        if gpu.stalled {
            Status::Stalled
        } else {
            Status::Retry
        }
    } else if ended == Ended::Leaked {
        Status::Stalled
    } else if gave_up.is_some() || stall_waited {
        Status::Unavailable
    } else {
        Status::Retry
    };
    if offload && status != Status::Retry {
        let why = gave_up.unwrap_or_else(|| {
            if ended == Ended::Leaked {
                "its last frame never finished".into()
            } else {
                "a frame did not finish in time (or its device was lost)".into()
            }
        });
        super::offload::note_state(super::offload::State::FellBack(why));
    }
    end(status);
    let stalled = gpu.stalled;
    if stalled {
        crate::resident_frame::retain_stalled(device.handle());
        // Arc leases and any nested owners must survive along with the handles
        // intentionally retained by destroy on an uncompleted submission.
        std::mem::forget(gpu);
    }
    if !offload && stalled {
        Ended::Leaked
    } else {
        ended
    }
}

impl Drop for PostServer {
    fn drop(&mut self) {
        self.quit.store(true, Ordering::Relaxed);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

/// [`Gpu::lut`]: the table's entries in a host-visible buffer, and which table they are.
struct PostLut {
    buffer: HostBuffer,
    entries: usize,
    lut: Arc<super::colour::Lut>,
}

/// The per-request GPU objects.
struct Gpu {
    queue: vk::Queue,
    /// `queue` is the application's, shared: its submits hold this lock (`crate::shared_queue`).
    shared: Option<&'static crate::shared_queue::SharedQueue>,
    set_layout: vk::DescriptorSetLayout,
    layouts: [vk::PipelineLayout; 2],
    pipelines: [vk::Pipeline; 2],
    pool: vk::DescriptorPool,
    /// Each pass's preprocess and composite sets (2k, 2k + 1; the first pass's read the frame, the later ones
    /// `scratch`), then pass feedback's from the frame and from the scratch ([`SETS`]).
    sets: [vk::DescriptorSet; SETS],
    /// Pass feedback below 1 (`native_post_feedback.comp`): its pipeline layout and pipeline, built the first
    /// time it is.
    feedback: Option<(vk::PipelineLayout, vk::Pipeline)>,
    /// The colour of the edit's look-up table (binding 8 of the composite's sets), the last pass's.
    lut: Option<PostLut>,
    /// The HUD's pipeline and its one set (`native_post_hud.comp`), built the first time the HUD is wanted
    /// (`None` inside after a failed build: the frames run without it, logged once).
    hud: Option<Option<HudPipeline>>,
    /// The HDR10 conversion's pipeline and its one set (`native_post_hdr.comp`), built the first time an HDR10
    /// frame comes (`None` inside after a failed build: HDR10 frames are echoed then, logged once).
    hdr: Option<Option<HdrConvert>>,
    summary_pipeline: Option<vk::Pipeline>,
    timer: Option<crate::gpu_timer::GpuTimer>,
    gpu_ms: f32,
    white: Option<f32>,
    resident_reply: Option<(ShmView, Slot, u32, u32, u32)>,
    command_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    /// Per slot: the proxy and answer buffers over the shared-memory regions, for one frame size.
    slots: [Option<SlotBuffers>; 2],
    /// What the sets point at.
    bound: Option<Bound>,
    /// A wait that timed out: the buffers it used may still be in use, so they are never touched again.
    stalled: bool,
    /// Where the history comes from (`NEURAL_FORGE_POST_MOTION`), and the per-pixel rejection's threshold.
    motion: Motion,
    reject: f32,
    /// Per slot: the history's reset rules and seeds.
    history: [SlotHistory; 2],
    /// The tests' clock for the history's gap rule: each frame 16 ms after the last, however slow the
    /// test's device is.
    #[cfg(test)]
    clock: Option<Instant>,
    /// The optical flow (`flow`), set up on its first frame.
    flow: FlowState,
    /// What `create_device` added (the optical-flow queue).
    setup: Setup,
    /// Tests: a flow field (grid, S10.5 vectors) the preprocess reads instead of the GPU's.
    #[cfg(test)]
    synthetic_flow: Option<(u32, Vec<u32>)>,
    /// On another GPU with `NEURAL_FORGE_OFFLOAD_STANDIN`: the copy that runs in place of the network ([`super::offload`]).
    standin: Option<super::offload::Standin>,
    /// On another GPU: the rule that gives it up (a hung frame, the network not running), and why it was given up (the
    /// server ends).
    slow: Option<super::offload::ServerRule>,
    /// On another GPU: the game's device its device was made with (`offload::asked_back`).
    offload_game: Option<vk::Device>,
    give_up: Option<String>,
    /// On another GPU with sync-fd semaphores: each frame's submission signals this device's exportable semaphore,
    /// and its sync fd is published for the game's present to wait on (`composition::pace::publish`).
    export: Option<Export>,
    /// The request the next frame is for (slot, number) and its size, set by the server before [`evaluate`].
    publish_for: Option<(usize, u32, u32, u32)>,
    /// An exportable semaphore whose export failed with its signal pending: not signalled again, kept for the teardown.
    broken_export: Option<vk::Semaphore>,
}

/// A sync fd `vkGetSemaphoreFdKHR` gave, owned; `None` for -1 (or any negative value), which a `SYNC_FD` export may
/// return for a signal that is already done: nothing to wait for (and an `OwnedFd` must never hold -1).
fn owned_sync_fd(fd: std::os::fd::RawFd) -> Option<std::os::fd::OwnedFd> {
    // SAFETY: a new fd from the export, this call's to own.
    (fd >= 0).then(|| unsafe { <std::os::fd::OwnedFd as std::os::fd::FromRawFd>::from_raw_fd(fd) })
}

/// What the offload server exports each frame's submission with ([`Gpu::export`]).
struct Export {
    api: ash::khr::external_semaphore_fd::Device,
    /// Signalled by the frame's submission; exporting its sync fd takes the signal, so it is ready for the next frame.
    done: vk::Semaphore,
    /// The channel's header's address (`composition::pace::publish`'s key).
    channel: usize,
}

impl Export {
    /// # Safety
    /// `device` is live with `VK_KHR_external_semaphore_fd`.
    unsafe fn new(device: &ash::Device, instance: &ash::Instance, channel: usize) -> Option<Self> {
        let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
        // SAFETY: the contract.
        let done = unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut export), None) }.ok()?;
        Some(Self { api: ash::khr::external_semaphore_fd::Device::new(instance, device), done, channel })
    }
}

/// What [`Gpu::sets`] point at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bound {
    slot: usize,
    width: u32,
    height: u32,
    generation: u64,
    scratch: bool,
    passes: usize,
    /// How many passes' history buffers exist (0: none).
    history: usize,
    flow: bool,
    /// The look-up table's buffer (null: none).
    lut: vk::Buffer,
    /// The HUD's scale buffer (null: none).
    hud: vk::Buffer,
    /// The frame every pass reads: the proxy region's buffer, or an HDR10 frame's SDR picture.
    frame: vk::Buffer,
}

/// The optical flow's state on the server's device.
enum FlowState {
    /// Not wanted (`NEURAL_FORGE_POST_MOTION` is not `flow`).
    Off,
    /// Wanted, set up on the first frame that needs it.
    Pending,
    Ready(post_flow::FlowDevice),
    /// Not available, or given up (kept to destroy the sessions made with it): `zero` instead.
    Unavailable(Option<post_flow::FlowDevice>),
}

impl FlowState {
    fn unavailable(why: &str, fd: Option<post_flow::FlowDevice>) -> Self {
        note_flow_off(why);
        Self::Unavailable(fd)
    }

    fn device(&self) -> Option<&post_flow::FlowDevice> {
        match self {
            Self::Ready(fd) | Self::Unavailable(Some(fd)) => Some(fd),
            _ => None,
        }
    }

    /// A submit of the flow's failed: both queues drain, so nothing of the flow is pending, and `zero` runs from
    /// here on. `shared` is set when `compute` is the application's queue (`crate::shared_queue`): its wait is made
    /// under that queue's lock, as every use of it is.
    fn give_up(&mut self, device: &ash::Device, compute: vk::Queue, shared: Option<&'static crate::shared_queue::SharedQueue>, why: &str) {
        if let Self::Ready(fd) = std::mem::replace(self, Self::Off) {
            // SAFETY: the flow's queue is this thread's alone; `compute` is too, or used under its lock.
            unsafe {
                {
                    let _shared = shared.map(|q| q.guard());
                    let _ = device.queue_wait_idle(compute);
                }
                let _ = device.queue_wait_idle(fd.queue);
            }
            *self = Self::unavailable(why, Some(fd));
        }
    }
}

impl SlotBuffers {
    /// # Safety
    /// Nothing of it is pending; `flow` is the device its session was made with.
    unsafe fn destroy(self, device: &ash::Device, flow: Option<&post_flow::FlowDevice>) {
        // SAFETY: forwarded.
        unsafe {
            self.proxy.destroy(device);
            self.answer.destroy(device);
            if let Some(summary) = self.summary {
                summary.destroy(device);
            }
            if let Some(previous) = self.summary_previous {
                previous.destroy(device);
            }
            if let Some(s) = self.sdr {
                s.destroy(device);
            }
            if let Some(s) = self.scratch {
                s.destroy(device);
            }
            if let Some(h) = self.hud {
                h.destroy(device);
            }
            if let Some(h) = self.hist {
                h.previous.destroy(device);
                h.reproj.destroy(device);
                for p in h.passes {
                    p.destroy(device);
                }
                if let Some(f) = h.flow {
                    f.destroy(device);
                }
                if let (Some(session), Some(fd)) = (h.session, flow) {
                    session.destroy(device, fd);
                }
            }
        }
    }
}

impl SlotBuffers {
    /// The buffer holding the frame the passes read: the SDR picture of an HDR10 frame, else the proxy.
    fn frame(&self) -> vk::Buffer {
        self.sdr.as_ref().map_or(self.proxy.buffer, |s| s.buffer)
    }
}

struct SlotBuffers {
    width: u32,
    height: u32,
    proxy: HostBuffer,
    answer: HostBuffer,
    /// Reduced HUD/meter statistics, never a host-visible frame.
    summary: Option<HostBuffer>,
    summary_previous: Option<OwnBuffer>,
    summary_valid: bool,
    /// An HDR10 frame's SDR picture (`native_post_hdr.comp`'s output, host-visible for the thumbnail), which every
    /// pass reads in place of the proxy; made on the first HDR10 frame, freed on the next frame that is not one.
    sdr: Option<HostBuffer>,
    /// The previous pass's answer, for the next pass to read (built on the first frame with two or more).
    scratch: Option<OwnBuffer>,
    /// The history's (`zero` and `flow`), built on the first frame with one.
    hist: Option<HistBuffers>,
    /// The HUD's ([`Hud`]), built on the first frame that wants it.
    hud: Option<HudBuffers>,
}

/// One slot's history buffers, for its frame size.
struct HistBuffers {
    /// The previous frame's proxy (the per-pixel rejection's reference), copied at the end of each frame.
    previous: OwnBuffer,
    /// The preprocess's reprojected history for the composite (8 bytes a pixel).
    reproj: OwnBuffer,
    /// Each pass's history (8 bytes a pixel: RGB as halves), built as passes are.
    passes: Vec<OwnBuffer>,
    /// The optical flow's vectors as the preprocess reads them (host-visible), and its session (`flow`).
    flow: Option<HostBuffer>,
    session: Option<post_flow::Session>,
    /// The session could not be made at this size: zero motion (logged once).
    flow_failed: bool,
}

unsafe fn preprocess_pipeline(device: &ash::Device, layout: vk::PipelineLayout, resident_cut: bool) -> Option<vk::Pipeline> {
    let entry = [vk::SpecializationMapEntry { constant_id: 0, offset: 0, size: 4 }];
    let data = u32::from(resident_cut).to_ne_bytes();
    let spec = vk::SpecializationInfo::default().map_entries(&entry).data(&data);
    unsafe { super::hdr::compute_pipeline_with(device, layout, PREPROCESS_SPV, Some(&spec)) }
}

impl Gpu {
    /// # Safety
    /// `device` is live and has the queue `setup` names.
    unsafe fn new(device: &ash::Device, setup: Setup) -> Option<Self> {
        // Built piece by piece into `g`; on an early return its drop destroys whatever exists (the server is
        // started again after a failure, so a failed attempt must not leave anything behind).
        let mut g = Partial { device, gpu: Self::empty(setup) };
        let step = |n: u32| -> Option<()> {
            #[cfg(test)]
            if tests::FAIL_AT.get() == Some(n) {
                return None;
            }
            let _ = n;
            Some(())
        };
        // SAFETY: valid create infos throughout; every handle goes into `g` as soon as it exists.
        unsafe {
            step(0)?;
            g.gpu.queue = device.get_device_queue(setup.family, setup.post_index);
            g.gpu.shared = setup.post_queue_lock();
            crate::loader_data::initialize_queue(device.handle(), g.gpu.queue).ok()?;
            let binding = |n: u32| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(n)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            };
            let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..BINDINGS).map(binding).collect();
            step(1)?;
            g.gpu.set_layout = device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).ok()?;
            let set_layout = g.gpu.set_layout;
            let layout = |bytes: usize| {
                let push = vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(bytes as u32);
                device
                    .create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default()
                            .set_layouts(std::slice::from_ref(&set_layout))
                            .push_constant_ranges(std::slice::from_ref(&push)),
                        None,
                    )
                    .ok()
            };
            step(2)?;
            g.gpu.layouts[0] = layout(std::mem::size_of::<PreprocessPush>())?;
            step(3)?;
            g.gpu.layouts[1] = layout(std::mem::size_of::<CompositePush>())?;
            step(4)?;
            g.gpu.pipelines[0] = preprocess_pipeline(device, g.gpu.layouts[0], setup.shared.is_some())?;
            step(5)?;
            g.gpu.pipelines[1] = super::hdr::compute_pipeline(device, g.gpu.layouts[1], COMPOSITE_SPV)?;
            let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: SETS as u32 * BINDINGS }];
            step(6)?;
            g.gpu.pool = device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(SETS as u32).pool_sizes(&sizes), None).ok()?;
            let set_layouts = [set_layout; SETS];
            step(7)?;
            let sets = device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(g.gpu.pool).set_layouts(&set_layouts)).ok()?;
            g.gpu.sets.copy_from_slice(&sets);
            step(8)?;
            g.gpu.command_pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(setup.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .ok()?;
            step(9)?;
            g.gpu.cmd = crate::loader_data::allocate_commands(
                device,
                &vk::CommandBufferAllocateInfo::default().command_pool(g.gpu.command_pool).command_buffer_count(1),
            )
            .ok()?[0];
            step(10)?;
            g.gpu.fence = device.create_fence(&vk::FenceCreateInfo::default(), None).ok()?;
        }
        let motion = if setup.amd { Motion::None } else { post_history::motion() };
        g.gpu.motion = motion;
        g.gpu.reject = post_history::reject();
        g.gpu.flow = if motion == Motion::Flow { FlowState::Pending } else { FlowState::Off };
        Some(std::mem::replace(&mut g.gpu, Self::empty(setup)))
    }

    /// The objects it owns that are destroyed one by one (the sets and the command buffer go with their pools).
    #[cfg(test)]
    fn live(&self) -> usize {
        use ash::vk::Handle;
        let handles = [
            self.set_layout.as_raw(),
            self.layouts[0].as_raw(),
            self.layouts[1].as_raw(),
            self.pipelines[0].as_raw(),
            self.pipelines[1].as_raw(),
            self.pool.as_raw(),
            self.command_pool.as_raw(),
            self.fence.as_raw(),
        ];
        handles.iter().filter(|&&h| h != 0).count()
    }

    /// No objects (every handle null).
    fn empty(setup: Setup) -> Self {
        Self {
            queue: vk::Queue::null(),
            shared: None,
            set_layout: vk::DescriptorSetLayout::null(),
            layouts: [vk::PipelineLayout::null(); 2],
            pipelines: [vk::Pipeline::null(); 2],
            pool: vk::DescriptorPool::null(),
            sets: [vk::DescriptorSet::null(); SETS],
            feedback: None,
            lut: None,
            hud: None,
            hdr: None,
            summary_pipeline: None,
            timer: None,
            gpu_ms: 0.,
            white: None,
            resident_reply: None,
            command_pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            slots: [None, None],
            bound: None,
            stalled: false,
            motion: Motion::None,
            reject: post_history::REJECT,
            history: [SlotHistory::default(), SlotHistory::default()],
            #[cfg(test)]
            clock: None,
            flow: FlowState::Off,
            setup,
            #[cfg(test)]
            synthetic_flow: None,
            standin: None,
            slow: None,
            offload_game: None,
            give_up: None,
            export: None,
            publish_for: None,
            broken_export: None,
        }
    }

    /// # Safety
    /// Nothing of it is pending.
    unsafe fn destroy(&mut self, device: &ash::Device) {
        if self.stalled {
            crate::resident_frame::retain_stalled(device.handle());
            return;
        }
        // SAFETY: forwarded.
        unsafe {
            if let Some(pipeline) = self.summary_pipeline.take() {
                device.destroy_pipeline(pipeline, None);
            }
            if let Some(timer) = self.timer.take() {
                timer.destroy(device);
            }
            if let Some(e) = self.export.take() {
                device.destroy_semaphore(e.done, None);
            }
            if let Some(s) = self.broken_export.take() {
                device.destroy_semaphore(s, None);
            }
            let flow = std::mem::replace(&mut self.flow, FlowState::Off);
            for s in self.slots.iter_mut().filter_map(Option::take) {
                s.destroy(device, flow.device());
            }
            if let Some(fd) = flow.device() {
                fd.destroy(device);
            }
            if let Some((layout, pipeline)) = self.feedback.take() {
                device.destroy_pipeline(pipeline, None);
                device.destroy_pipeline_layout(layout, None);
            }
            if let Some(l) = self.lut.take() {
                l.buffer.destroy(device);
            }
            if let Some(Some(h)) = self.hud.take() {
                h.destroy(device);
            }
            if let Some(Some(h)) = self.hdr.take() {
                h.destroy(device);
            }
            if let Some(s) = self.standin.take() {
                s.destroy(device);
            }
            device.destroy_fence(self.fence, None);
            device.destroy_command_pool(self.command_pool, None);
            device.destroy_descriptor_pool(self.pool, None);
            for p in self.pipelines {
                device.destroy_pipeline(p, None);
            }
            for l in self.layouts {
                device.destroy_pipeline_layout(l, None);
            }
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// [`Gpu::new`]'s objects so far; destroys them unless taken out.
struct Partial<'a> {
    device: &'a ash::Device,
    gpu: Gpu,
}

impl Drop for Partial<'_> {
    fn drop(&mut self) {
        #[cfg(test)]
        tests::DESTROYED.set(self.gpu.live());
        // SAFETY: nothing of a `Gpu` being built was ever submitted; null handles are ignored.
        unsafe { self.gpu.destroy(self.device) };
    }
}

/// The request each slot's server starts out having seen: the last one answered (`seq_resp`), so a request
/// posted before it started is served.
fn first_seen(hdr: &neural_forge_protocol::ShmHeader) -> [u32; Slot::COUNT] {
    Slot::ALL.map(|s| hdr.seq_resp_slot(s).load(Ordering::Acquire))
}

#[allow(clippy::too_many_arguments)]
fn serve(
    device: &ash::Device,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    import: bool,
    loader: &Loader,
    view: ShmView,
    quit: &AtomicBool,
    gpu: &mut Gpu,
) {
    let hdr = view.header();
    // A request the layer posted before this thread started (it posts in the present that starts the
    // server) is still unanswered: `seq_resp` behind `seq_req`. Starting from `seq_resp` serves it.
    // Starting from `seq_req` lost it, and a layer whose channel still showed the previous session's
    // server running waited on it for good: after the first game on a channel, the after-the-upscaler
    // path never answered again.
    let mut last = first_seen(hdr);
    let mut frames: u64 = 0;
    let mut last_request = Instant::now();
    while !quit.load(Ordering::Relaxed) && !gpu.stalled && gpu.give_up.is_none() {
        if gpu.slow.is_some() {
            if let Some(why) = super::offload::take_give_up() {
                gpu.give_up = Some(why);
                break;
            }
            // The finished frame's trial on the game's GPU (`offload_trial::finished_present`): this server ends
            // without giving the other GPU up (its device is given back and may serve again), and the game's GPU's
            // server answers from the next present.
            if super::offload_trial::finished_local() {
                crate::log!("[offload] the other GPU's server stops for the trial: the game's GPU runs the model on the finished frame");
                crate::logging::flush();
                break;
            }
            // Placement left the finished frame while the game runs, and a hold needs the other GPU's device
            // (`offload::ask_back`): this server ends and gives it back, the second GPU not given up.
            if gpu.offload_game.is_some_and(super::offload::asked_back) {
                crate::log!("[offload] the other GPU's server ends: Placement left Finished frame, and the model's hold takes the second GPU");
                crate::logging::flush();
                break;
            }
        }
        if !view.usable() {
            // The process let the channel go (it stopped presenting): another game's layer may own
            // it now, and its requests are not this server's. Picked up again once this process
            // presents and takes the lease back.
            last = Slot::ALL.map(|s| hdr.seq_req_slot(s).load(Ordering::Acquire));
            std::thread::sleep(Duration::from_millis(50));
            continue;
        }
        hdr.server_state.store(neural_forge_protocol::enums::server_state::RUNNING, Ordering::Relaxed);
        hdr.model_up.store(u32::from(loader.network_open() && loader.failed().is_none()), Ordering::Relaxed);
        if !loader.network_open() || loader.failed().is_some() {
            let why = loader.waiting_reason();
            hdr.set_layer_reason(&why);
        }
        for slot in Slot::ALL {
            let seq = hdr.seq_req_slot(slot).load(Ordering::Acquire);
            if seq == last[slot.index()] {
                continue;
            }
            last[slot.index()] = seq;
            last_request = Instant::now();
            process(device, instance, physical, import, loader, view, gpu, slot, seq, &mut frames);
            if !gpu.stalled {
                // Includes final publication and command retirement, not just
                // the early submitted-answer notification inside evaluate.
                crate::resident_frame::set_busy(device.handle(), false);
            }
        }
        if let Some(why) = release_idle(device, loader, gpu) {
            crate::log!("[native] {why}");
            crate::logging::flush();
        }
        hdr.server_heartbeat.fetch_add(1, Ordering::Relaxed);
        // The model server's idle policy, simplified: poll fast while requests come, slowly when none have for a while.
        if last_request.elapsed() < Duration::from_secs(1) {
            std::thread::sleep(Duration::from_micros(200));
        } else {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    // Stopped: the channel no longer says this server runs (unless another process's layer owns it now).
    if view.usable() {
        hdr.server_state.store(neural_forge_protocol::enums::server_state::STOPPED, Ordering::Relaxed);
        hdr.model_up.store(0, Ordering::Relaxed);
    }
}

/// Frees this path's buffers between its requests when nothing needs them ([`serve`]), and says why. Paused by the VRAM
/// guard: they go so the game gets all of Neural Forge's memory back; built again by the first request after the resume.
/// The same once the holds took the network over (DLSS started after its loading screens or menus, or came back after a
/// pause, [`Loader::holds_took_over`]): they are not needed while the holds run, and kept they sat in VRAM beside the
/// holds' (Cyberpunk 2077 at 4K with Ray Reconstruction spilled, #59). Never after a frame that did not finish in time
/// (`gpu.stalled`): its work may still use them.
fn release_idle(device: &ash::Device, loader: &Loader, gpu: &mut Gpu) -> Option<&'static str> {
    if gpu.stalled || gpu.slots.iter().all(Option::is_none) {
        return None;
    }
    let why = if loader.paused() {
        "VRAM guard: the after-the-upscaler path's buffers are freed until the network resumes"
    } else if loader.holds_took_over() {
        "the holds in the game's frame took the network over: the after-the-upscaler path's buffers are freed"
    } else {
        return None;
    };
    // SAFETY: nothing pending: every request waits for its own work, and one that did not (stalled) returned above.
    unsafe { free_slots(device, gpu) };
    Some(why)
}

/// Frees every slot's buffers ([`serve`]); the next request builds them again, its history afresh.
///
/// # Safety
/// Nothing of `gpu`'s is pending.
unsafe fn free_slots(device: &ash::Device, gpu: &mut Gpu) {
    for s in 0..gpu.slots.len() {
        if let Some(old) = gpu.slots[s].take() {
            // SAFETY: nothing pending (the caller's contract).
            unsafe { old.destroy(device, gpu.flow.device()) };
        }
        gpu.history[s].skipped();
    }
    gpu.bound = None;
}

#[allow(clippy::too_many_arguments)]
fn process(
    device: &ash::Device,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    import: bool,
    loader: &Loader,
    view: ShmView,
    gpu: &mut Gpu,
    slot: Slot,
    seq: u32,
    frames: &mut u64,
) {
    let hdr = view.header();
    let t = Instant::now();
    let cpu = thread_cpu_time();
    let width = hdr.width_slot(slot).load(Ordering::Relaxed);
    let height = hdr.height_slot(slot).load(Ordering::Relaxed);
    let format = hdr.proxy_format_slot(slot).load(Ordering::Relaxed);
    let dims_ok = neural_forge_protocol::frame_dims_valid(width, height, format);
    let bytes = if dims_ok { proxy_format::bytes_per_pixel(format) * width as usize * height as usize } else { 0 };
    // A 10-bit frame runs through the network as its 8-bit picture (`Pq10`): HDR10 unless the HDR path is switched
    // off, 10-bit SDR always.
    let pq10 = crate::hdr_present::Transfer::for_format(format).map(|transfer| Pq10 { b_low: proxy_format::is_ten_bit_b_low(format), transfer });
    let wanted = dims_ok
        && (proxy_format::is_8bit(format) || pq10.is_some())
        && width >= MIN_DIM
        && height >= MIN_DIM
        && hdr.neural_enabled()
        && hdr.apply_model.load(Ordering::Relaxed) != 0;
    if dims_ok {
        // A size or format change resets the history (`post_history`).
        gpu.history[slot.index()].note_request(width, height, format);
    }
    // The finished frame is after DLSS: the After DLSS group's passes and values (#73).
    let tunings = hdr.pass_tunings().after_dlss();
    let passes: Vec<Conditioning> = tunings.passes().iter().map(|&t| Conditioning::from(t)).collect();
    let feedback = tunings.feedback;
    // The colour of the edit, and its look-up table (read from config.ini's `edit_lut` in the background).
    let colour = tunings.colour;
    let lut = super::colour::current(&colour);
    // The HUD's regions and detection (the presented frame carries the game's HUD).
    let hud = hdr.hud_settings_for_frame();
    // The claim is released whatever happens after it (a claim held while the network is not built at
    // this size would keep the pre-upscaler path off it for good), except after a frame that did not
    // finish in time: its work may still use the network, so the claim stays until its fence signals
    // (`Loader::post_stalled`, checked by the pre-upscaler path's claim).
    let standin = gpu.standin.is_some();
    // The build the frame ran with (the stand-in has none: 1).
    let mut generation = 1;
    let mut ran_network = None;
    let evaluated = if standin {
        // The stand-in on another GPU (`NEURAL_FORGE_OFFLOAD_STANDIN`): the frame copied in and back out there. An HDR10
        // frame's copy would be its raw words, no SDR answer: echoed below as on any failure.
        wanted && pq10.is_none() && {
            let mut stalled = false;
            let regions = (view.regions(slot).0, view.regions(slot).1, view.capacity());
            let queue = gpu.queue;
            // SAFETY: the regions are mapped for the process's life; this thread owns the slot's request now, and the
            // stand-in's last copy was waited for.
            let copied = unsafe { gpu.standin.as_mut().expect("checked").run(device, instance, physical, queue, import, regions, bytes as u64, &mut stalled) };
            gpu.stalled |= stalled;
            if let Some((copy_in, copy_out)) = copied {
                super::offload::STATS.copy_in_us.fetch_add(copy_in.as_micros() as u64, Ordering::Relaxed);
                super::offload::STATS.copy_out_us.fetch_add(copy_out.as_micros() as u64, Ordering::Relaxed);
            }
            copied.is_some()
        }
    } else {
        wanted && loader.claim_post() && {
            // The Network setting: a switch frees the current build here, once this path's previous frame
            // was waited for (`evaluate` waits for each) and the other path is kept off by the claim.
            let ok = loader.ready(width, height, hdr.network_choice()).is_some_and(|built| {
                generation = built.generation;
                ran_network = Some(built.network);
                // The frame's submission is published for this request (`Gpu::export`).
                gpu.publish_for = Some((slot.index(), seq, width, height));
                gpu.resident_reply = crate::resident_frame::active(device.handle()).then_some((view, slot, seq, width, height));
                // SAFETY: the regions are mapped for the process's life; this thread owns the slot's request now.
                unsafe {
                    evaluate(
                        device,
                        instance,
                        physical,
                        import,
                        Some(loader),
                        (view.regions(slot).0, view.regions(slot).1, view.capacity()),
                        gpu,
                        slot,
                        &built,
                        width,
                        height,
                        format == proxy_format::BGRA8,
                        pq10,
                        &passes,
                        feedback,
                        &colour,
                        lut.as_ref(),
                        &hud,
                    )
                }
            });
            if gpu.stalled {
                loader.post_stalled(device, gpu.fence);
            } else {
                loader.release_post();
            }
            ok
        }
    };
    loader.note_post_result(ran_network.filter(|_| evaluated));
    if evaluated && hdr.settings_group.load(Ordering::Relaxed) != neural_forge_protocol::enums::settings_group::AFTER {
        // For the Status tab: this frame used the After DLSS group.
        hdr.settings_group.store(neural_forge_protocol::enums::settings_group::AFTER, Ordering::Relaxed);
    }
    if evaluated && gpu.slow.is_some() {
        super::offload::STATS.server_frames.fetch_add(1, Ordering::Relaxed);
        super::offload::STATS.server_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    if let Some(rule) = gpu.slow.as_mut() {
        let why = if evaluated {
            rule.ran(generation, t.elapsed())
        } else if wanted {
            let reason = loader.failed().or_else(|| loader.paused().then(|| "paused by the VRAM guard".to_string()));
            rule.missed(Instant::now(), reason.as_deref())
        } else {
            None
        };
        if why.is_some() {
            gpu.give_up = why;
        }
    }
    if gpu.stalled && gpu.slow.is_some() && gpu.give_up.is_none() {
        gpu.give_up = Some("a frame did not finish in time on the other GPU (or its device was lost)".into());
    }
    if !loader.setup().amd {
        if evaluated {
            hdr.set_layer_reason(if ran_network == Some(neural_forge_protocol::enums::network::SMALL) {
                "NVIDIA: running small network on the finished frame"
            } else {
                "NVIDIA: running full network on the finished frame"
            });
        } else if wanted {
            hdr.set_layer_reason(&loader.waiting_reason());
        } else {
            hdr.set_layer_reason("Network disabled or frame unavailable; presenting untouched");
        }
    }
    if !evaluated {
        // The effect off, the model not ready, a failed frame: the next frame starts afresh.
        gpu.history[slot.index()].skipped();
    }
    if !evaluated && gpu.stalled && gpu.slots[slot.index()].as_ref().is_some_and(|b| !b.answer.staged) {
        // The frame that did not finish writes the shared answer region itself (imported, zero-copy) and may
        // still be running: no echo into it and no answer published. The client's deadline presents the frame
        // untouched.
        return;
    }
    let (proxy, answer) = view.regions(slot);
    if !evaluated && bytes > 0 && !crate::resident_frame::active(device.handle()) {
        // Fail open, as the model server does: the frame itself comes back. For an HDR10 frame these are its raw
        // words, no SDR answer: the layer composes only an answer `seq_eval` names (`ShmClient::answer_evaluated`).
        // SAFETY: both regions hold at least `bytes` (`frame_dims_valid` bounds the frame by the region size).
        unsafe { std::ptr::copy_nonoverlapping(proxy, answer, bytes) };
    }
    hdr.seq_ok.store(seq, Ordering::Relaxed);
    // The model server's per-stage times, as the `[sync]` line and the Status tab read them: the whole frame on
    // the GPU, waited for, counts as the evaluate; nothing is uploaded or read back separately.
    if evaluated {
        // The VRAM guard judges a spill by the network's time: this path's frames count too (the frame waited for, on
        // the GPU), or a game whose network runs only here, at the output size, was never stepped down however far
        // it spilled (Cyberpunk 2077 at 4K with Ray Reconstruction and path tracing: 1-8 fps).
        loader.note_gpu_ms(t.elapsed().as_secs_f32() * 1000.0);
        let ms = |v: f32| v.to_bits();
        hdr.server_upload_ms_bits.store(ms(0.0), Ordering::Relaxed);
        hdr.server_eval_ms_bits.store(ms(t.elapsed().as_secs_f32() * 1000.0), Ordering::Relaxed);
        hdr.server_gpu_ms_bits.store(ms(gpu.gpu_ms), Ordering::Relaxed);
        hdr.server_cpu_ms_bits.store(ms(thread_cpu_time().saturating_sub(cpu).as_secs_f32() * 1000.0), Ordering::Relaxed);
        hdr.server_readback_ms_bits.store(ms(0.0), Ordering::Relaxed);
        if crate::resident_frame::active(device.handle()) && (*frames).is_multiple_of(8) {
            if let Some(white) = gpu.white {
                let prev = f32::from_bits(hdr.layer_measured_white_bits.load(Ordering::Relaxed));
                let next = if prev.is_finite() && prev > 1e-4 { prev + (white - prev) * 0.3 } else { white };
                hdr.layer_measured_white_bits.store(next.to_bits(), Ordering::Relaxed);
            }
        }
    }
    if slot == Slot::Primary {
        if evaluated {
            hdr.seq_eval.store(seq, Ordering::Relaxed);
        }
        hdr.answered_w.store(if dims_ok { width } else { 0 }, Ordering::Relaxed);
        hdr.answered_h.store(if dims_ok { height } else { 0 }, Ordering::Relaxed);
        hdr.server_busy_us.store(u32::try_from(t.elapsed().as_micros()).unwrap_or(u32::MAX), Ordering::Relaxed);
    }
    hdr.seq_resp_slot(slot).store(seq, Ordering::Release);
    if evaluated {
        *frames += 1;
    }
    neural_forge_protocol::store64(&hdr.server_frames_lo, &hdr.server_frames_hi, *frames);
}

fn thread_cpu_time() -> Duration {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: valid output; this clock measures only the current worker thread.
    if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) } == 0 {
        Duration::new(t.tv_sec.max(0) as u64, t.tv_nsec.max(0) as u32)
    } else {
        Duration::ZERO
    }
}

/// Puts `lut` in [`Gpu::lut`] when it is another table than the one there (a new buffer for another size: the
/// sets are bound again). `None` keeps what is there (the strength may come back up).
///
/// # Safety
/// Nothing of `gpu`'s is pending.
unsafe fn upload_lut(device: &ash::Device, instance: &ash::Instance, physical: vk::PhysicalDevice, gpu: &mut Gpu, lut: Option<&Arc<super::colour::Lut>>) {
    let Some(l) = lut else { return };
    if gpu.lut.as_ref().is_some_and(|g| g.lut.generation == l.generation) {
        return;
    }
    let entries = l.entries();
    if gpu.lut.as_ref().is_some_and(|g| g.entries != entries.len()) {
        if let Some(old) = gpu.lut.take() {
            // SAFETY: not pending (contract).
            unsafe { old.buffer.destroy(device) };
        }
    }
    if gpu.lut.is_none() {
        let Some(buffer) = super::own_host_buffer_with(device, instance, physical, (entries.len() * 16) as u64, vk::BufferUsageFlags::STORAGE_BUFFER) else {
            crate::log!("[colour] no buffer for the look-up table after the upscaler; it is left out");
            return;
        };
        gpu.lut = Some(PostLut { buffer, entries: entries.len(), lut: Arc::clone(l) });
        // The sets name the table by its handle, and a destroyed buffer's handle comes back for the next one
        // made: written again whatever handle the new buffer has.
        gpu.bound = None;
    }
    if let Some(g) = gpu.lut.as_mut() {
        // SAFETY: host-coherent, mapped and sized for `entries`; not in use (contract).
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr().cast::<u8>(), g.buffer.ptr, entries.len() * 16) };
        g.lut = Arc::clone(l);
    }
}

/// The table this frame's colour applies: the one `colour::current` gave now, once it is in [`Gpu::lut`]. None
/// when it gave none (the strength at 0, no table named, or one that could not be read): the table still in the
/// buffer is not applied then, as the holds before the upscaler apply none.
fn applied_lut<'a>(uploaded: Option<&'a PostLut>, now: Option<&Arc<super::colour::Lut>>) -> Option<&'a super::colour::Lut> {
    let now = now?;
    uploaded.filter(|g| g.lut.generation == now.generation).map(|g| &*g.lut)
}

/// Setup only, with the previous recording retired. These resources and sets
/// are reused by every frame of this extent.
unsafe fn prepare_summary(
    device: &ash::Device,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    gpu: &mut Gpu,
    slot: usize,
    width: u32,
    height: u32,
) -> Option<()> {
    let tiles = super::scene_cut::samples(width, height);
    let words = tiles as usize + 4098;
    if gpu.summary_pipeline.is_none() {
        gpu.summary_pipeline = super::hdr::compute_pipeline(device, gpu.layouts[0], SUMMARY_SPV);
    }
    gpu.summary_pipeline?;
    let b = gpu.slots[slot].as_mut()?;
    if b.summary.is_none() {
        b.summary = super::own_host_buffer_with(
            device,
            instance,
            physical,
            words as u64 * 4,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        );
    }
    if b.summary_previous.is_none() {
        b.summary_previous = unsafe {
            OwnBuffer::new(device, instance, physical, u64::from(tiles + 1) * 4, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST)
        };
    }
    let summary = b.summary.as_ref()?;
    let infos = [
        [vk::DescriptorBufferInfo::default().buffer(b.frame()).range(vk::WHOLE_SIZE)],
        [vk::DescriptorBufferInfo::default().buffer(summary.buffer).range(vk::WHOLE_SIZE)],
        [vk::DescriptorBufferInfo::default().buffer(b.summary_previous.as_ref()?.buffer).range(vk::WHOLE_SIZE)],
    ];
    let writes = [0, 1, 2].map(|i| {
        vk::WriteDescriptorSet::default()
            .dst_set(gpu.sets[SUMMARY_SET])
            .dst_binding(i as u32)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&infos[i])
    });
    unsafe { device.update_descriptor_sets(&writes, &[]) };
    Some(())
}

unsafe fn record_summary(device: &ash::Device, gpu: &Gpu, slot: usize, cmd: vk::CommandBuffer, width: u32, height: u32, bgra: bool) {
    let tiles = super::scene_cut::samples(width, height);
    let b = gpu.slots[slot].as_ref().unwrap();
    let summary = b.summary.as_ref().unwrap();
    let previous = b.summary_previous.as_ref().unwrap();
    let push = [width, height, u32::from(bgra), tiles, 0, u32::from(b.summary_valid), super::scene_cut::threshold()];
    unsafe {
        if !b.summary_valid {
            device.cmd_fill_buffer(cmd, previous.buffer, 0, vk::WHOLE_SIZE, 0);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ)],
                &[],
                &[],
            );
        }
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, gpu.summary_pipeline.unwrap());
        device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, gpu.layouts[0], 0, &[gpu.sets[SUMMARY_SET]], &[]);
        device.cmd_push_constants(cmd, gpu.layouts[0], vk::ShaderStageFlags::COMPUTE, 0, std::slice::from_raw_parts(push.as_ptr().cast(), 28));
        device.cmd_dispatch(cmd, tiles.max(4096).div_ceil(64), 1, 1);
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ)],
            &[],
            &[],
        );
        let push = [width, height, u32::from(bgra), tiles, 1, u32::from(b.summary_valid), super::scene_cut::threshold()];
        device.cmd_push_constants(cmd, gpu.layouts[0], vk::ShaderStageFlags::COMPUTE, 0, std::slice::from_raw_parts(push.as_ptr().cast(), 28));
        device.cmd_dispatch(cmd, 1, 1, 1);
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_READ)],
            &[],
            &[],
        );
        device.cmd_copy_buffer(cmd, summary.buffer, previous.buffer, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: u64::from(tiles) * 4 }]);
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ)],
            &[],
            &[],
        );
    }
}

unsafe fn read_summary(gpu: &Gpu, slot: usize, width: u32, height: u32) -> (Vec<u8>, Option<f32>) {
    let tiles = super::scene_cut::samples(width, height) as usize;
    let summary = gpu.slots[slot].as_ref().unwrap().summary.as_ref().unwrap();
    // SAFETY: the summary's coherent write was waited for; it contains exactly
    // these words. This reads no frame or neural tensor allocation.
    let data = unsafe { std::slice::from_raw_parts(summary.ptr.cast::<u32>(), tiles + 4097) };
    let thumb = data[..tiles].iter().map(|&v| v as u8).collect();
    let mut peaks: Vec<f32> = data[tiles..tiles + 4096].iter().map(|&v| f32::from_bits(v)).collect();
    let top = peaks.iter().copied().fold(0., f32::max);
    let lit = peaks.iter().filter(|&&p| p > top * 0.1).count();
    peaks.sort_by(f32::total_cmp);
    let white = peaks[(peaks.len() - 1) * 9 / 10];
    (thumb, (width >= 64 && height >= 64 && top > 1e-6 && lit * 5 >= peaks.len() && white > 1e-4).then_some(white))
}

/// One frame through the network, once per entry of `passes` (each pass's settings, at least one). `false`
/// (and the caller echoes) on anything short of a written answer. `regions` are the slot's proxy and answer
/// regions and their size; `loader` (`None` in tests) is told about counter-chain timeouts.
///
/// With a history ([`Gpu::motion`] not `none`; docs/NATIVE_BACKEND.md, "History after the upscaler") each
/// pass reads its own previous output (`HistBuffers::passes`) and writes it again, the frame's proxy is kept
/// for the next frame's rejection, and with the optical flow the frame's proxy goes into the flow session
/// first (its own submit, then the flow on its queue, then the frame waiting for it).
///
/// `pq10`: the proxy region holds a 10-bit frame's raw words (HDR10 or 10-bit SDR); [`convert_hdr10`] turns it into its SDR picture
/// first, and everything after (the passes, the history, the HUD, the flow, the thumbnail) reads that picture in
/// place of the proxy. The answer is 8-bit RGBA as for an 8-bit frame (`bgra` is false then).
///
/// # Safety
/// The regions are live; nothing of `gpu`'s is pending.
#[allow(clippy::too_many_arguments)]
unsafe fn evaluate(
    device: &ash::Device,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    import: bool,
    loader: Option<&Loader>,
    regions: (*mut u8, *mut u8, usize),
    gpu: &mut Gpu,
    slot: Slot,
    built: &Built,
    width: u32,
    height: u32,
    bgra: bool,
    pq10: Option<Pq10>,
    passes: &[Conditioning],
    feedback: f32,
    colour: &neural_forge_protocol::ColourSettings,
    lut: Option<&Arc<super::colour::Lut>>,
    hud: &neural_forge_protocol::HudSettings,
) -> bool {
    let s = slot.index();
    let bytes = u64::from(width) * u64::from(height) * 4;
    let (proxy_region, answer_region, capacity) = regions;
    if gpu.timer.is_none() {
        gpu.timer = crate::gpu_timer::GpuTimer::new(device, instance, physical, gpu.setup.family);
    }
    let resident = crate::resident_frame::active(device.handle());
    gpu.gpu_ms = 0.;
    gpu.white = None;
    if gpu.slots[s].as_ref().is_none_or(|b| (b.width, b.height) != (width, height) || b.proxy.resident.is_some() != resident) {
        if let Some(old) = gpu.slots[s].take() {
            // SAFETY: nothing pending (every request waits for its own work).
            unsafe { old.destroy(device, gpu.flow.device()) };
            gpu.bound = None;
        }
        // SAFETY: the regions are mapped for the process's life with room for `bytes`.
        let buffers = unsafe {
            let storage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC;
            (
                region_buffer(device, instance, physical, import, proxy_region, capacity, bytes, storage),
                region_buffer(device, instance, physical, import, answer_region, capacity, bytes, storage),
            )
        };
        let (proxy, answer) = match buffers {
            (Some(proxy), Some(answer)) => (proxy, answer),
            (proxy, answer) => {
                // SAFETY: just created, never used.
                unsafe {
                    for b in [proxy, answer].into_iter().flatten() {
                        b.destroy(device);
                    }
                }
                return false;
            }
        };
        gpu.slots[s] = Some(SlotBuffers {
            width,
            height,
            proxy,
            answer,
            summary: None,
            summary_previous: None,
            summary_valid: false,
            sdr: None,
            scratch: None,
            hist: None,
            hud: None,
        });
    }
    // An HDR10 frame's SDR picture: made on the first one, freed on a frame that is not one (the sets name it).
    if pq10.is_some() != gpu.slots[s].as_ref().is_some_and(|b| b.sdr.is_some()) {
        if let Some(b) = gpu.slots[s].as_mut() {
            match b.sdr.take() {
                // SAFETY: nothing pending (every request waits for its own work).
                Some(old) => unsafe { old.destroy(device) },
                None => {
                    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC;
                    let Some(sdr) = super::own_buffer_with(device, instance, physical, bytes, usage, !resident) else { return false };
                    b.sdr = Some(sdr);
                }
            }
        }
        gpu.bound = None;
    }
    if pq10.is_some() && gpu.hdr.is_none() {
        // SAFETY: `device` is live.
        gpu.hdr = Some(unsafe { HdrConvert::build(device) });
        if gpu.hdr.as_ref().is_some_and(Option::is_none) {
            crate::log!("[native] the HDR10 conversion's pipeline could not be built; HDR10 frames present untouched");
            crate::logging::flush();
        }
    }
    if let Some(p) = pq10 {
        // SAFETY: the proxy region holds the frame; nothing of `gpu`'s is pending (contract).
        let ok = if resident {
            unsafe { prepare_hdr10(device, gpu, s, width, height, p) }.is_some()
        } else {
            unsafe { convert_hdr10(device, gpu, s, proxy_region, width, height, p) }
        };
        if !ok {
            return false;
        }
    }
    let more = passes.len() > 1;
    if more && gpu.slots[s].as_ref().is_some_and(|b| b.scratch.is_none()) {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        // SAFETY: `device` is live.
        let Some(scratch) = (unsafe { OwnBuffer::new(device, instance, physical, bytes, usage) }) else { return false };
        if let Some(b) = gpu.slots[s].as_mut() {
            b.scratch = Some(scratch);
        }
        gpu.bound = None;
    }
    let blend = feedback < 1.0 && passes.len() > 1;
    if blend && gpu.feedback.is_none() {
        let push = vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(8);
        // SAFETY: valid create infos; the layout is destroyed again if the pipeline fails.
        let built = unsafe {
            device
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[gpu.set_layout]).push_constant_ranges(&[push]), None)
                .ok()
                .and_then(|layout| match super::hdr::compute_pipeline(device, layout, FEEDBACK_SPV) {
                    Some(pipeline) => Some((layout, pipeline)),
                    None => {
                        device.destroy_pipeline_layout(layout, None);
                        None
                    }
                })
        };
        let Some(built) = built else { return false };
        gpu.feedback = Some(built);
    }
    if passes.is_empty() {
        return false;
    }
    let history = gpu.motion != Motion::None;
    // SAFETY: nothing of the slot's is pending.
    if history && !unsafe { ensure_history(device, instance, physical, gpu, s, width, height, passes.len()) } {
        return false;
    }
    // The HUD (module docs): its buffers, and whether the scene moves as a whole since the last frame (the
    // detection runs only then; a still frame holds every confidence).
    // SAFETY: nothing of the slot's is pending.
    let hud_on = (hud.detect || !hud.regions.is_empty())
        && (unsafe { ensure_hud(device, instance, physical, gpu, s, width, height) } || {
            note_hud_off();
            false
        });
    // The frame's thumbnail, made once for the HUD's detection and the history's cut test.
    let detect = hud_on && hud.detect && gpu.slots[s].as_ref().is_some_and(|b| b.hud.is_some());
    // The frame the passes read: an HDR10 frame's SDR picture (converted and waited for above), else the proxy region.
    let frame_ptr: *const u8 = gpu.slots[s].as_ref().and_then(|b| b.sdr.as_ref()).map_or(proxy_region.cast_const(), |sdr| sdr.ptr.cast_const());
    // SAFETY: either holds the frame's `bytes`: the proxy region was written before the request was posted, the
    // picture by the conversion, which completed.
    let thumb = if resident {
        if unsafe { prepare_summary(device, instance, physical, gpu, s, width, height) }.is_none() {
            return false;
        }
        // CPU gap/network/pass bookkeeping still runs, but the scene-cut
        // decision uses this frame's GPU thumbnail below, with no readback wait.
        history.then(Vec::new)
    } else {
        (detect || history).then(|| post_history::thumbnail(unsafe { std::slice::from_raw_parts(frame_ptr, bytes as usize) }, width, height))
    };
    let hud_moving = match gpu.slots[s].as_mut().and_then(|b| b.hud.as_mut()) {
        Some(h) if detect && !resident => {
            let thumb = thumb.as_ref().expect("made for the detection");
            // The previous proxy is the history's while it keeps one, else the HUD's own: a switch has none yet.
            let moving = h.from_history == history && h.thumb.as_deref().is_some_and(|last| Hud::moving(last, thumb));
            h.thumb = Some(thumb.clone());
            h.from_history = history;
            let words = Hud::region_words(&hud.regions, width, height);
            // SAFETY: host-coherent, sized for every region; not in use (contract).
            unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), h.regions.ptr, words.len() * 16) };
            moving
        }
        Some(h) => {
            // Without the detection its thumbnails are not kept: when it is switched on, its first frame holds.
            h.thumb = None;
            let words = Hud::region_words(&hud.regions, width, height);
            // SAFETY: as above.
            unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), h.regions.ptr, words.len() * 16) };
            false
        }
        None => false,
    };
    let lut = lut.filter(|_| colour.lut_strength > 0.0);
    // SAFETY: nothing of `gpu`'s is pending (contract).
    unsafe { upload_lut(device, instance, physical, gpu, lut) };
    let lut = applied_lut(gpu.lut.as_ref(), lut);
    let lut_buffer = gpu.lut.as_ref().map_or(vk::Buffer::null(), |l| l.buffer.buffer);
    let Some(b) = gpu.slots[s].as_ref() else { return false };
    let hist = b.hist.as_ref().filter(|_| history);
    // The flow's vectors: the session's (on a frame whose passes have a history) or, in the tests, the
    // synthetic field already in the buffer.
    let session = hist.and_then(|h| h.session.as_ref()).filter(|_| matches!(gpu.flow, FlowState::Ready(_)));
    let session_live = session.is_some();
    #[cfg(test)]
    let synthetic = gpu.synthetic_flow.as_ref().map(|(grid, _)| *grid);
    #[cfg(not(test))]
    let synthetic: Option<u32> = None;
    let mode = match gpu.motion {
        Motion::Flow if session_live || synthetic.is_some() => Motion::Flow,
        Motion::None => Motion::None,
        _ => Motion::Zero,
    };
    let grid = hist.and_then(|h| h.session.as_ref().map(|x| x.grid)).or(synthetic).unwrap_or(0);
    // The history's decision for this frame: the cut test on the frame's thumbnail, the reset rules, each
    // pass's seed.
    let decision = if history {
        let thumb = thumb.expect("made for the history");
        #[cfg(not(test))]
        let now = Instant::now();
        #[cfg(test)]
        let now = *gpu.clock.insert(gpu.clock.map_or_else(Instant::now, |t| t + Duration::from_millis(16)));
        let d = gpu.history[s].begin(now, thumb, super::scene_cut::threshold(), (built.network, built.generation), passes.len());
        if let Some(reset) = d.reset {
            post_history::note_reset(reset);
        }
        d
    } else {
        post_history::Decision { reset: None, passes: vec![(false, 0); passes.len()] }
    };
    let any_history = decision.passes.iter().any(|&(has, _)| has);
    let f = built.frame;
    let scratch = b.scratch.as_ref().map(|o| o.buffer);
    let flow_buffer = hist.and_then(|h| h.flow.as_ref()).map(|x| x.buffer);
    let hud_buffers = b.hud.as_ref().filter(|_| hud_on);
    let hud_buffer = hud_buffers.map_or(vk::Buffer::null(), |h| h.scale.buffer);
    let key = Bound {
        slot: s,
        width,
        height,
        generation: built.generation,
        scratch: scratch.is_some(),
        passes: passes.len(),
        history: hist.map_or(0, |h| h.passes.len()),
        flow: flow_buffer.is_some(),
        lut: lut_buffer,
        hud: hud_buffer,
        frame: b.frame(),
    };
    if gpu.bound != Some(key) {
        let info = |buffer| [vk::DescriptorBufferInfo { buffer, offset: 0, range: vk::WHOLE_SIZE }];
        let proxy_i = info(b.frame());
        let (feat_i, head_i, ans_i) = (info(f.features), info(f.head), info(b.answer.buffer));
        let scratch_i = info(scratch.unwrap_or(b.frame()));
        // Without a history the shaders read none of its bindings: the proxy stands in for them.
        let or_proxy = |buffer: Option<vk::Buffer>| info(buffer.unwrap_or(b.frame()));
        let reproj_i = or_proxy(hist.map(|h| h.reproj.buffer));
        let previous_i = or_proxy(hist.map(|h| h.previous.buffer));
        let flow_i = or_proxy(flow_buffer);
        // The look-up table, or the proxy as a stand-in until there is one (nothing reads it then).
        let lut_i = or_proxy(Some(lut_buffer).filter(|l| *l != vk::Buffer::null()));
        // The HUD's scale of the edit, or the proxy as a stand-in (nothing reads it without the HUD).
        let hud_i = or_proxy(Some(hud_buffer).filter(|h| *h != vk::Buffer::null()));
        let summary_i = or_proxy(b.summary.as_ref().map(|s| s.buffer));
        let history_i: Vec<[vk::DescriptorBufferInfo; 1]> = (0..passes.len()).map(|k| or_proxy(hist.and_then(|h| h.passes.get(k)).map(|o| o.buffer))).collect();
        fn w(set: vk::DescriptorSet, n: u32, i: &[vk::DescriptorBufferInfo; 1]) -> vk::WriteDescriptorSet<'_> {
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(n).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(i)
        }
        let mut writes = Vec::new();
        for (k, history_k) in history_i.iter().enumerate() {
            // Every pass after the first reads the previous pass's answer from the scratch.
            let input = if k == 0 { &proxy_i } else { &scratch_i };
            let (pre, post) = (gpu.sets[2 * k], gpu.sets[2 * k + 1]);
            writes.extend([
                w(pre, 0, input),
                w(pre, 1, &feat_i),
                w(pre, 3, history_k),
                w(pre, 4, &reproj_i),
                w(pre, 5, &proxy_i),
                w(pre, 6, &previous_i),
                w(pre, 7, &flow_i),
                w(pre, 9, &hud_i),
                w(pre, 10, &summary_i),
            ]);
            writes.extend([
                w(post, 0, input),
                w(post, 1, &head_i),
                w(post, 2, &ans_i),
                w(post, 3, history_k),
                w(post, 4, &reproj_i),
                w(post, 5, &proxy_i),
                w(post, 8, &lut_i),
                w(post, 9, &hud_i),
            ]);
        }
        if scratch.is_some() {
            // Pass feedback: from the frame (pass 2) and from the scratch in place (after), into the scratch.
            let (from_frame, from_scratch) = (gpu.sets[SETS - 3], gpu.sets[SETS - 2]);
            writes.extend([w(from_frame, 0, &proxy_i), w(from_frame, 1, &ans_i), w(from_frame, 2, &scratch_i)]);
            writes.extend([w(from_scratch, 0, &scratch_i), w(from_scratch, 1, &ans_i), w(from_scratch, 2, &scratch_i)]);
        }
        // SAFETY: the sets are not in use; every buffer is live.
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        gpu.bound = Some(key);
    }
    if b.proxy.staged && pq10.is_none() {
        // (An HDR10 frame's was copied for its conversion.)
        // SAFETY: both hold `bytes`; the staging buffer is host-coherent and not in use.
        unsafe { std::ptr::copy_nonoverlapping(proxy_region, b.proxy.ptr, bytes as usize) };
    }
    #[cfg(test)]
    if let (Some((_, field)), Some(out)) = (gpu.synthetic_flow.as_ref(), hist.and_then(|h| h.flow.as_ref())) {
        // SAFETY: the buffer was sized for the field; not in use.
        unsafe { std::ptr::copy_nonoverlapping(field.as_ptr().cast::<u8>(), out.ptr, field.len() * 4) };
    }
    // The HUD's set: this frame's proxy, the previous one (the history's, or the HUD's own), the confidence, the
    // scale and the regions.
    let hud_rec = match (hud_buffers, gpu.hud.as_ref().and_then(Option::as_ref)) {
        (Some(h), Some(pipe)) => {
            let info = |buffer| [vk::DescriptorBufferInfo { buffer, offset: 0, range: vk::WHOLE_SIZE }];
            let previous = hist.map_or(h.previous.buffer, |x| x.previous.buffer);
            let infos = [
                info(b.frame()),
                info(previous),
                info(h.confidence.buffer),
                info(h.scale.buffer),
                info(h.regions.buffer),
                info(h.near.buffer),
                info(b.summary.as_ref().map_or(h.near.buffer, |s| s.buffer)),
            ];
            let writes: Vec<vk::WriteDescriptorSet> = infos
                .iter()
                .enumerate()
                .map(|(n, i)| {
                    vk::WriteDescriptorSet::default().dst_set(pipe.set).dst_binding(n as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(i)
                })
                .collect();
            // SAFETY: the set is not in use (every frame waits for its own work); the buffers are live.
            unsafe { device.update_descriptor_sets(&writes, &[]) };
            let push = HudPush {
                dims: [width, height, 0, hud.regions.len() as u32],
                flags: [u32::from(hud.detect), u32::from(bgra), u32::from(resident), super::scene_cut::samples(width, height) + 4096],
                detect: [Hud::STILL, Hud::SHARP, Hud::RISE, Hud::FALL],
                shape: [Hud::THRESHOLD, 0.0, Hud::region_feather(height), 0.0],
            };
            Some((pipe.layout, pipe.pipeline, pipe.set, push, h.fresh, h.confidence.buffer, (hist.is_none() && hud.detect).then_some(h.previous.buffer)))
        }
        _ => None,
    };
    let blend_scale = f.blend_scale;
    let reject = gpu.reject;
    let push = |c: &Conditioning, (has, seed): (bool, u32)| {
        let pre = PreprocessPush {
            dims: [f.field_width, f.field_height, width, height],
            frame: [seed, u32::from(bgra), if has { mode.shader_mode() } else { 0 }, if history { grid } else { 0 }],
            control: [c.style as f32, c.local_tone, c.local_structure, c.skin_structure],
            more: [
                if c.auto_mask { 1.0 } else { 0.0 },
                if history { reject } else { 0.0 },
                if history && hud_rec.is_some() { 1.0 } else { 0.0 },
                if resident && history { (super::scene_cut::samples(width, height) + 4097) as f32 } else { 0.0 },
            ],
        };
        let post = CompositePush {
            dims: pre.dims,
            frame: [0, u32::from(bgra), u32::from(has), u32::from(history)],
            control: [c.style as f32, c.local_tone, c.intensity, if history { blend_scale } else { 0.0 }],
            ..Default::default()
        };
        (pre, post)
    };
    let runs = passes.len();
    let barrier = |src: vk::AccessFlags, dst: vk::AccessFlags| [vk::MemoryBarrier::default().src_access_mask(src).dst_access_mask(dst)];
    // The optical flow runs on frames whose passes have a history; every frame's proxy goes into the session
    // (the next frame's reference): in its own submit before the flow, else in the frame's.
    let flow_frame = mode == Motion::Flow && session_live && any_history;
    let cmd = gpu.cmd;
    // The frame's buffer carries the proxy's upload into the session (a frame without a flow): the session moves
    // on once it was submitted (`FlowSession::uploaded`).
    let mut uploaded_in_frame = false;
    // SAFETY: the layer's own buffer, not pending; every handle is live.
    let recorded: ash::prelude::VkResult<()> = unsafe {
        (|| {
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barrier(vk::AccessFlags::HOST_WRITE | vk::AccessFlags::MEMORY_WRITE, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE),
                &[],
                &[],
            );
            if let Some(timer) = &gpu.timer {
                timer.record_start(device, cmd);
            }
            if resident {
                if let Some(p) = pq10 {
                    let push = HdrConvertPush {
                        size: [width, height],
                        b_low: u32::from(p.b_low),
                        reference_nits: p.transfer.reference_nits(),
                        transfer: p.transfer.code(),
                    };
                    record_hdr10(device, gpu.hdr.as_ref().and_then(Option::as_ref).unwrap(), cmd, push);
                }
                record_summary(device, gpu, s, cmd, width, height, bgra);
            }
            if let Some((layout, pipeline, set, push, fresh, confidence, _)) = hud_rec {
                // The HUD's scale of the edit, before every pass (the preprocess and the last composite read it).
                if fresh {
                    // A new confidence starts at 0 everywhere: nothing is HUD before the detection saw it.
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &barrier(vk::AccessFlags::SHADER_READ, vk::AccessFlags::TRANSFER_WRITE),
                        &[],
                        &[],
                    );
                    device.cmd_fill_buffer(cmd, confidence, 0, vk::WHOLE_SIZE, 0);
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &barrier(vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE),
                        &[],
                        &[],
                    );
                }
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
                let groups = (width.div_ceil(8), height.div_ceil(8));
                if hud_moving || (resident && detect) {
                    device.cmd_push_constants(
                        cmd,
                        layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        std::slice::from_raw_parts(std::ptr::from_ref(&push).cast::<u8>(), std::mem::size_of::<HudPush>()),
                    );
                    device.cmd_dispatch(cmd, groups.0, groups.1, 1);
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &barrier(vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ),
                        &[],
                        &[],
                    );
                }
                // Phase 1 (the detection's rows) with the detection on, then phase 2 (the scale).
                for phase in if push.flags[0] != 0 { 1..3 } else { 2..3 } {
                    let at = HudPush { dims: [push.dims[0], push.dims[1], phase, push.dims[3]], ..push };
                    device.cmd_push_constants(
                        cmd,
                        layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        std::slice::from_raw_parts(std::ptr::from_ref(&at).cast::<u8>(), std::mem::size_of::<HudPush>()),
                    );
                    device.cmd_dispatch(cmd, groups.0, groups.1, 1);
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &barrier(vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE),
                        &[],
                        &[],
                    );
                }
            }
            if let (Some(session), Some(out)) = (session, flow_buffer) {
                if flow_frame {
                    // The frame waits for the flow's semaphore at the transfer stage.
                    session.record_readback(device, cmd, out);
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &barrier(vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::SHADER_READ),
                        &[],
                        &[],
                    );
                } else {
                    // No flow on this frame (no pass has a history): its proxy still becomes the next frame's
                    // reference, and the next flow starts without the previous one's hints.
                    session.restart();
                    session.record_upload(device, cmd, b.frame());
                    uploaded_in_frame = true;
                }
            }
            for (k, c) in passes.iter().enumerate() {
                let (pre, post) = push(c, decision.passes[k]);
                let mut post = post.with_colour(super::colour::PassColour::of(colour, k, k + 1 == runs, lut, true), hud_rec.is_some() && k + 1 == runs);
                let amd = loader.is_some_and(|l| l.setup().amd);
                post.frame[0] = u32::from(amd);
                // Every pass after the first reads the previous one's answer: copied into `scratch`, after the
                // composite wrote it and before this pass's shaders read it (and the next composite rewrites it).
                if k > 0 {
                    let Some(scratch) = scratch else { return Err(vk::Result::ERROR_INITIALIZATION_FAILED) };
                    match gpu.feedback.filter(|_| blend) {
                        // Feedback below 1: the scratch is the pass's input moved toward its answer.
                        Some((layout, pipeline)) => {
                            device.cmd_pipeline_barrier(
                                cmd,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::DependencyFlags::empty(),
                                &barrier(
                                    vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ,
                                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                                ),
                                &[],
                                &[],
                            );
                            let push: [u32; 2] = [width * height, feedback.to_bits()];
                            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                            device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                layout,
                                0,
                                &[if k == 1 { gpu.sets[SETS - 3] } else { gpu.sets[SETS - 2] }],
                                &[],
                            );
                            device.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, std::slice::from_raw_parts(push.as_ptr().cast::<u8>(), 8));
                            let (x, y) = feedback_groups(width * height);
                            device.cmd_dispatch(cmd, x, y, 1);
                            device.cmd_pipeline_barrier(
                                cmd,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::DependencyFlags::empty(),
                                &barrier(vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE),
                                &[],
                                &[],
                            );
                        }
                        None => {
                            device.cmd_pipeline_barrier(
                                cmd,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::PipelineStageFlags::TRANSFER,
                                vk::DependencyFlags::empty(),
                                &barrier(
                                    vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ,
                                    vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                                ),
                                &[],
                                &[],
                            );
                            device.cmd_copy_buffer(cmd, b.answer.buffer, scratch, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }]);
                            device.cmd_pipeline_barrier(
                                cmd,
                                vk::PipelineStageFlags::TRANSFER,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::DependencyFlags::empty(),
                                &barrier(
                                    vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::TRANSFER_READ,
                                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                                ),
                                &[],
                                &[],
                            );
                        }
                    }
                }
                let (pre_set, post_set) = (gpu.sets[2 * k], gpu.sets[2 * k + 1]);
                if amd {
                    let input = if k == 0 { b.frame() } else { scratch.ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)? };
                    loader.ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?.record_amd_post(cmd, input, bgra, c).map_err(|why| {
                        crate::log!("[native] AMD finished frame refused: {why}");
                        vk::Result::ERROR_INITIALIZATION_FAILED
                    })?;
                } else {
                    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, gpu.pipelines[0]);
                    device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, gpu.layouts[0], 0, &[pre_set], &[]);
                    device.cmd_push_constants(
                        cmd,
                        gpu.layouts[0],
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        std::slice::from_raw_parts(std::ptr::from_ref(&pre).cast::<u8>(), std::mem::size_of::<PreprocessPush>()),
                    );
                    device.cmd_dispatch(cmd, f.field_width.div_ceil(8), f.field_height.div_ceil(8), 1);
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &barrier(vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE),
                        &[],
                        &[],
                    );
                    device.cmd_execute_commands(cmd, &[built.graph_own]);
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &barrier(vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ),
                        &[],
                        &[],
                    );
                }
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, gpu.pipelines[1]);
                device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, gpu.layouts[1], 0, &[post_set], &[]);
                device.cmd_push_constants(
                    cmd,
                    gpu.layouts[1],
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    std::slice::from_raw_parts(std::ptr::from_ref(&post).cast::<u8>(), std::mem::size_of::<CompositePush>()),
                );
                device.cmd_dispatch(cmd, width.div_ceil(8), height.div_ceil(8), 1);
            }
            let mut last = vk::PipelineStageFlags::COMPUTE_SHADER;
            if let Some(h) = hist {
                // The frame's proxy is the next frame's previous one, copied once every pass read this one.
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &barrier(vk::AccessFlags::SHADER_READ, vk::AccessFlags::TRANSFER_WRITE),
                    &[],
                    &[],
                );
                device.cmd_copy_buffer(cmd, b.frame(), h.previous.buffer, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }]);
                last |= vk::PipelineStageFlags::TRANSFER;
            }
            if let Some((.., Some(previous))) = hud_rec {
                // The HUD's own previous proxy (no history keeps one), for the next frame's detection.
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &barrier(vk::AccessFlags::SHADER_READ, vk::AccessFlags::TRANSFER_WRITE),
                    &[],
                    &[],
                );
                device.cmd_copy_buffer(cmd, b.frame(), previous, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }]);
                last |= vk::PipelineStageFlags::TRANSFER;
            }
            device.cmd_pipeline_barrier(
                cmd,
                last,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &barrier(vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ),
                &[],
                &[],
            );
            if let Some(timer) = &gpu.timer {
                timer.record_end(device, cmd);
            }
            device.end_command_buffer(cmd)
        })()
    };
    if recorded.is_err() {
        // No submit: release the recording before the loader can rebuild its resources.
        unsafe {
            let _ = device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty());
        }
        return false;
    }
    // The flow's two submits before the frame's: the proxy into the session, then the flow.
    let waits = if flow_frame {
        // SAFETY: nothing of the session's is pending.
        match unsafe { flow_submits(device, gpu, s) } {
            Ok(waits) => Some(waits),
            Err(why) => {
                gpu.flow.give_up(device, gpu.queue, gpu.shared, &why);
                return false;
            }
        }
    } else {
        None
    };
    let resident_waits = [b.proxy.resident.as_ref(), b.answer.resident.as_ref()].into_iter().flatten().filter_map(|b| b.take_ready());
    let all_waits: Vec<_> = waits.into_iter().chain(resident_waits).collect();
    let wait_stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; all_waits.len()];
    let mut submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
    if !all_waits.is_empty() {
        submit = submit.wait_semaphores(&all_waits).wait_dst_stage_mask(&wait_stages);
    }
    // On another GPU: this submission, the frame's last, writes the answer region itself (imported; not when it is
    // staged and copied after) and signals the exportable semaphore, whose sync fd goes to the game's present.
    let publish = gpu.publish_for.take().filter(|_| !b.answer.staged && gpu.export.is_some());
    let signal_resident = !crate::resident_frame::same_queue(device.handle());
    let signals: Vec<_> = publish
        .iter()
        .filter_map(|_| gpu.export.as_ref().map(|e| e.done))
        .chain(b.answer.resident.as_ref().filter(|_| signal_resident).map(|b| b.semaphore()))
        .collect();
    if !signals.is_empty() {
        submit = submit.signal_semaphores(&signals);
    }
    // SAFETY: the fence is the layer's own and idle; the queue is this thread's alone.
    let submitted = unsafe {
        device.reset_fences(&[gpu.fence]).and_then(|()| {
            // The application's queue when shared (`crate::shared_queue`): the submit under its lock, the wait after it not.
            let _shared = gpu.shared.map(|q| q.guard());
            device.queue_submit(gpu.queue, &[submit], gpu.fence)
        })
    };
    if crate::note_vk(device.handle(), submitted).is_err() {
        for buffer in [b.proxy.resident.as_ref(), b.answer.resident.as_ref()].into_iter().flatten() {
            if all_waits.contains(&buffer.semaphore()) {
                buffer.signalled(true);
            }
        }
        if resident || loader.is_some_and(|l| l.setup().amd) {
            // No successful submission names the recording. Retire it before
            // releasing the finished-frame claim, including this error path.
            if unsafe { device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()) }.is_err() {
                gpu.stalled = true;
            }
        }
        if waits.is_some() {
            // The flow ran (or runs) with nothing waiting for it: its queue drains, and the flow is not used again.
            gpu.flow.give_up(device, gpu.queue, gpu.shared, "the frame's submit after the flow failed");
        }
        return false;
    }
    if let Some(timer) = gpu.timer.as_mut() {
        timer.mark_submitted();
    }
    if let Some(buffer) = &b.answer.resident {
        buffer.signalled(signal_resident);
    }
    if let Some((view, slot, seq, w, h)) = gpu.resident_reply.take().filter(|_| resident) {
        // The output's signal is already submitted. The game can compose and
        // present behind it now, while this worker alone waits for retirement.
        let hdr = view.header();
        hdr.answered_w.store(w, Ordering::Relaxed);
        hdr.answered_h.store(h, Ordering::Relaxed);
        hdr.seq_eval.store(seq, Ordering::Relaxed);
        hdr.seq_resp_slot(slot).store(seq, Ordering::Release);
    }
    let mut export_failed = false;
    if let (Some((slot, seq, width, height)), Some(e)) = (publish, gpu.export.as_ref()) {
        let info = vk::SemaphoreGetFdInfoKHR::default().semaphore(e.done).handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
        // SAFETY: the semaphore's signal was just submitted, with everything it depends on (the flow's submits).
        match unsafe { e.api.get_semaphore_fd(&info) }.map(owned_sync_fd) {
            Ok(Some(fd)) => {
                crate::composition::pace::publish(e.channel, slot, seq, crate::composition::pace::Submitted { fd, dims: (width, height), evaluated: true });
            }
            // -1: the submission was already done, the signal taken with it (the export is fine). Nothing to wait
            // for on the GPU: the relay resolves the frame on its answer.
            Ok(None) => {}
            Err(why) => {
                // The semaphore keeps its signal: it is not signalled again (and freed with the device's other objects).
                crate::log!("[offload] the frame's sync fd could not be exported ({why:?}): the presents wait for the answers on the game's thread");
                export_failed = true;
            }
        }
    }
    if export_failed {
        if let Some(e) = gpu.export.take() {
            gpu.broken_export = Some(e.done);
        }
    }
    if uploaded_in_frame {
        // The frame's own upload into the session (a frame without a flow) went to the queue with it.
        if let Some(session) = gpu.slots[s].as_ref().and_then(|b| b.hist.as_ref()).and_then(|h| h.session.as_ref()) {
            session.uploaded();
        }
    }
    // SAFETY: the fence was just submitted.
    let waited = unsafe { device.wait_for_fences(&[gpu.fence], true, crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64) };
    if crate::note_fence_wait(device.handle(), waited, "native::post").is_err() {
        gpu.stalled = true;
        crate::log!("[native] the after-the-upscaler network frame did not finish in time; the after-the-upscaler path is not served from here on");
        return false;
    }
    if let Some(timer) = gpu.timer.as_mut() {
        timer.read_if_pending(device);
        gpu.gpu_ms += timer.take_reading().unwrap_or(0.);
    }
    if resident {
        gpu.white = unsafe { read_summary(gpu, s, width, height) }.1;
        if history {
            let cut_at = super::scene_cut::samples(width, height) as usize + 4097;
            let summary = gpu.slots[s].as_ref().unwrap().summary.as_ref().unwrap();
            if unsafe { *summary.ptr.cast::<u32>().add(cut_at) } != 0 {
                gpu.history[s].cut_on_gpu();
            }
        }
    }
    // AMD owners require completion AND recording retirement before resize or
    // close. The frame's readback remains valid after the primary is reset.
    if (resident || loader.is_some_and(|l| l.setup().amd)) && unsafe { device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()) }.is_err() {
        gpu.stalled = true;
        return false;
    }
    if let Some((loader, (waits, at))) = loader.and_then(|l| l.chain_timeouts().filter(|(n, _)| *n > 0).map(|t| (l, t))) {
        crate::log!("[native] {waits} counter-chain wait(s) gave up ({at}); rebuilding the network with barriers between its launches");
        loader.fall_back(0);
        return false;
    }
    if b.answer.staged {
        // SAFETY: both hold `bytes`; the work that wrote the staging buffer completed.
        unsafe { std::ptr::copy_nonoverlapping(b.answer.ptr, answer_region, bytes as usize) };
    }
    if hud_rec.is_some() {
        // The confidence was zeroed by this frame's work, which completed.
        if let Some(h) = gpu.slots[s].as_mut().and_then(|b| b.hud.as_mut()) {
            h.fresh = false;
        }
    }
    if let Some(b) = gpu.slots[s].as_mut() {
        b.summary_valid = resident && (detect || history);
    }
    true
}

/// Converts slot `s`'s HDR10 frame (the proxy region's raw words) into its SDR picture (`SlotBuffers::sdr`) with
/// `native_post_hdr.comp`, in a submit of its own, waited for (bounded) so the thumbnail can be read from the
/// picture. `false` when it could not run; a wait that timed out marks the server stalled.
///
/// # Safety
/// The proxy region holds the frame's `width * height` words; nothing of `gpu`'s is pending.
unsafe fn convert_hdr10(device: &ash::Device, gpu: &mut Gpu, s: usize, proxy_region: *mut u8, width: u32, height: u32, pq10: Pq10) -> bool {
    let bytes = u64::from(width) * u64::from(height) * 4;
    let (Some(b), Some(Some(conv))) = (gpu.slots[s].as_ref(), gpu.hdr.as_ref()) else { return false };
    if b.proxy.staged {
        // SAFETY: both hold `bytes`; the staging buffer is host-coherent and not in use.
        unsafe { std::ptr::copy_nonoverlapping(proxy_region, b.proxy.ptr, bytes as usize) };
    }
    let Some(push) = (unsafe { prepare_hdr10(device, gpu, s, width, height, pq10) }) else { return false };
    let barrier = |src: vk::AccessFlags, dst: vk::AccessFlags| [vk::MemoryBarrier::default().src_access_mask(src).dst_access_mask(dst)];
    let cmd = gpu.cmd;
    // SAFETY: the layer's own buffer, not pending; every handle is live.
    let recorded: ash::prelude::VkResult<()> = unsafe {
        (|| {
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barrier(vk::AccessFlags::HOST_WRITE | vk::AccessFlags::MEMORY_WRITE, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE),
                &[],
                &[],
            );
            record_hdr10(device, conv, cmd, push);
            device.end_command_buffer(cmd)
        })()
    };
    if recorded.is_err() {
        return false;
    }
    let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
    // SAFETY: the fence is the layer's own and idle; the queue is this thread's alone.
    let submitted = unsafe {
        device.reset_fences(&[gpu.fence]).and_then(|()| {
            // The application's queue when shared (`crate::shared_queue`): the submit under its lock, the wait after it not.
            let _shared = gpu.shared.map(|q| q.guard());
            device.queue_submit(gpu.queue, &[submit], gpu.fence)
        })
    };
    if crate::note_vk(device.handle(), submitted).is_err() {
        return false;
    }
    // SAFETY: the fence was just submitted.
    let waited = unsafe { device.wait_for_fences(&[gpu.fence], true, crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64) };
    if crate::note_fence_wait(device.handle(), waited, "native::post hdr10").is_err() {
        gpu.stalled = true;
        crate::log!("[native] the HDR10 conversion did not finish in time; the after-the-upscaler path is not served from here on");
        return false;
    }
    true
}

unsafe fn prepare_hdr10(device: &ash::Device, gpu: &Gpu, slot: usize, width: u32, height: u32, pq10: Pq10) -> Option<HdrConvertPush> {
    let b = gpu.slots[slot].as_ref()?;
    let conv = gpu.hdr.as_ref()?.as_ref()?;
    let sdr = b.sdr.as_ref()?;
    let infos = [
        [vk::DescriptorBufferInfo::default().buffer(b.proxy.buffer).range(vk::WHOLE_SIZE)],
        [vk::DescriptorBufferInfo::default().buffer(sdr.buffer).range(vk::WHOLE_SIZE)],
    ];
    let writes = [0, 1].map(|i| {
        vk::WriteDescriptorSet::default().dst_set(conv.set).dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&infos[i])
    });
    unsafe { device.update_descriptor_sets(&writes, &[]) };
    Some(HdrConvertPush { size: [width, height], b_low: u32::from(pq10.b_low), reference_nits: pq10.transfer.reference_nits(), transfer: pq10.transfer.code() })
}

unsafe fn record_hdr10(device: &ash::Device, conv: &HdrConvert, cmd: vk::CommandBuffer, push: HdrConvertPush) {
    unsafe {
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, conv.pipeline);
        device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, conv.layout, 0, &[conv.set], &[]);
        device.cmd_push_constants(
            cmd,
            conv.layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            std::slice::from_raw_parts(std::ptr::from_ref(&push).cast(), std::mem::size_of::<HdrConvertPush>()),
        );
        device.cmd_dispatch(cmd, push.size[0].div_ceil(8), push.size[1].div_ceil(8), 1);
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::HOST_READ)],
            &[],
            &[],
        );
    }
}

/// The flow's submits before a flow frame on slot `s`: the upload of the frame's proxy into the session
/// (compute queue, signalling `uploaded`), then the flow (its queue, waiting for that, signalling `flowed`).
/// The semaphore the frame waits for, or why a submit failed.
///
/// # Safety
/// Nothing of the session's or the flow device's is pending.
unsafe fn flow_submits(device: &ash::Device, gpu: &Gpu, s: usize) -> Result<vk::Semaphore, String> {
    let FlowState::Ready(fd) = &gpu.flow else { return Err("no flow device".into()) };
    let Some(b) = gpu.slots[s].as_ref() else { return Err("no buffers".into()) };
    let Some(session) = b.hist.as_ref().and_then(|h| h.session.as_ref()) else { return Err("no session".into()) };
    // SAFETY: the caller's contract; the buffers are the device's own and idle.
    unsafe {
        device.reset_command_buffer(fd.upload, vk::CommandBufferResetFlags::empty()).map_err(|e| format!("{e:?}"))?;
        device
            .begin_command_buffer(fd.upload, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
            .map_err(|e| format!("{e:?}"))?;
        let host = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::HOST_WRITE | vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
        device.cmd_pipeline_barrier(
            fd.upload,
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &host,
            &[],
            &[],
        );
        session.record_upload(device, fd.upload, b.frame());
        device.end_command_buffer(fd.upload).map_err(|e| format!("{e:?}"))?;
        session.record_flow(device, fd)?;
        let upload = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&fd.upload)).signal_semaphores(std::slice::from_ref(&fd.uploaded));
        {
            let _shared = gpu.shared.map(|q| q.guard());
            device.queue_submit(gpu.queue, &[upload], vk::Fence::null()).map_err(|e| format!("the upload's submit: {e:?}"))?;
        }
        session.uploaded();
        let stage = [vk::PipelineStageFlags::ALL_COMMANDS];
        let flow = vk::SubmitInfo::default()
            .command_buffers(std::slice::from_ref(&fd.cmd))
            .wait_semaphores(std::slice::from_ref(&fd.uploaded))
            .wait_dst_stage_mask(&stage)
            .signal_semaphores(std::slice::from_ref(&fd.flowed));
        device.queue_submit(fd.queue, &[flow], vk::Fence::null()).map_err(|e| format!("the flow's submit: {e:?}"))?;
        session.flowed();
    }
    Ok(fd.flowed)
}

/// Builds slot `s`'s history buffers for this size and `passes` passes (and the flow's device and
/// session with `flow`), as far as they are missing. `false` when a buffer could not be made (the frame is
/// echoed); the flow's failures make it `zero` instead, logged once.
///
/// # Safety
/// Nothing of the slot's is pending.
#[allow(clippy::too_many_arguments)]
unsafe fn ensure_history(
    device: &ash::Device,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    gpu: &mut Gpu,
    s: usize,
    width: u32,
    height: u32,
    passes: usize,
) -> bool {
    let pixels = u64::from(width) * u64::from(height);
    let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let Some(b) = gpu.slots[s].as_mut() else { return false };
    if b.hist.is_none() {
        // SAFETY: `device` is live; each is destroyed again if the other fails.
        let made = unsafe {
            (
                OwnBuffer::new(device, instance, physical, pixels * 4, storage | vk::BufferUsageFlags::TRANSFER_DST),
                OwnBuffer::new(device, instance, physical, pixels * 8, storage),
            )
        };
        match made {
            (Some(previous), Some(reproj)) => {
                b.hist = Some(HistBuffers { previous, reproj, passes: Vec::new(), flow: None, session: None, flow_failed: false })
            }
            (previous, reproj) => {
                // SAFETY: never used.
                unsafe {
                    for o in [previous, reproj].into_iter().flatten() {
                        o.destroy(device);
                    }
                }
                return false;
            }
        }
        gpu.bound = None;
    }
    let Some(h) = b.hist.as_mut() else { return false };
    while h.passes.len() < passes {
        // SAFETY: `device` is live.
        let Some(o) = (unsafe { OwnBuffer::new(device, instance, physical, pixels * 8, storage) }) else { return false };
        h.passes.push(o);
        gpu.bound = None;
    }
    #[cfg(test)]
    if let Some((_, field)) = gpu.synthetic_flow.as_ref() {
        if h.flow.is_none() {
            h.flow = super::own_host_buffer_with(device, instance, physical, field.len() as u64 * 4, storage);
            gpu.bound = None;
        }
        return h.flow.is_some();
    }
    if gpu.motion != Motion::Flow || h.flow_failed {
        return true;
    }
    if matches!(gpu.flow, FlowState::Pending) {
        gpu.flow = match gpu.setup.flow {
            None => FlowState::unavailable("the device was created without the optical flow (see the [queues] and [native] lines above)", None),
            // SAFETY: the device was created with this queue; the pool is the server's.
            Some(queue) => match unsafe { post_flow::FlowDevice::new(device, instance, &gpu.setup, queue, gpu.setup.family, gpu.command_pool) } {
                Ok(fd) => {
                    crate::log!("[native] after the upscaler: the history follows the optical flow (queue {} of family {})", queue.index, queue.family);
                    FlowState::Ready(fd)
                }
                Err(why) => FlowState::unavailable(&why, None),
            },
        };
    }
    let FlowState::Ready(fd) = &gpu.flow else { return true };
    if h.session.is_none() {
        // SAFETY: `device` is live and `fd` its.
        match unsafe { post_flow::Session::new(device, instance, physical, fd, width, height) } {
            Ok(session) => {
                let cells = u64::from(session.cells.0) * u64::from(session.cells.1);
                match super::own_host_buffer_with(device, instance, physical, cells * 4, storage | vk::BufferUsageFlags::TRANSFER_DST) {
                    Some(out) => {
                        crate::log!(
                            "[native] after the upscaler: optical flow at {width}x{height}, a {0}x{0} grid ({1}x{2} vectors)",
                            session.grid,
                            session.cells.0,
                            session.cells.1
                        );
                        h.session = Some(session);
                        h.flow = Some(out);
                        gpu.bound = None;
                    }
                    None => {
                        // SAFETY: never used.
                        unsafe { session.destroy(device, fd) };
                        h.flow_failed = true;
                        note_flow_off("no buffer for its vectors");
                    }
                }
            }
            Err(why) => {
                h.flow_failed = true;
                note_flow_off(&why);
            }
        }
    }
    true
}

/// The HUD at present (docs/NATIVE_BACKEND.md, "The HUD at present"; `native_post_hud.comp`): the detection's
/// constants. A pixel counts as still at a largest channel change of [`Hud::STILL`] or less, as sharp where nine
/// taps two pixels apart span [`Hud::SHARP`] of luma; its confidence rises by [`Hud::RISE`] on a moving frame
/// where it is both and falls by [`Hud::FALL`] where it is not, and above [`Hud::THRESHOLD`] it is HUD, the edit
/// kept off it and fading back over the two pixels around it (the shader's two passes of five taps). A frame
/// moves when at least [`Hud::MOVING_SHARE`] of its thumbnail cells changed by [`Hud::MOVING_LEVEL`] or more.
pub(crate) struct Hud;

impl Hud {
    pub(crate) const STILL: f32 = 2.0 / 255.0;
    pub(crate) const SHARP: f32 = 0.15;
    pub(crate) const RISE: f32 = 1.0 / 16.0;
    pub(crate) const FALL: f32 = 1.0 / 4.0;
    /// Nine moving frames in a row before a pixel is HUD: a new confidence detects nothing for eight.
    pub(crate) const THRESHOLD: f32 = 0.5;
    pub(crate) const MOVING_LEVEL: u8 = 4;
    pub(crate) const MOVING_SHARE: f32 = 0.3;

    /// A region's feather in pixels at an output `height`: 4 at 1440 lines, at least 2.
    pub(crate) fn region_feather(height: u32) -> f32 {
        (height as f32 / 360.0).round().max(2.0)
    }

    /// Whether the scene moves as a whole between the thumbnails `last` and `now` ([`post_history::thumbnail`]):
    /// enough of its cells changed. Still (or not comparable) holds every confidence.
    pub(crate) fn moving(last: &[u8], now: &[u8]) -> bool {
        if last.len() != now.len() || now.is_empty() {
            return false;
        }
        let changed = last.iter().zip(now).filter(|(a, b)| a.abs_diff(**b) >= Self::MOVING_LEVEL).count();
        changed as f32 >= Self::MOVING_SHARE * now.len() as f32
    }

    /// The regions as the shader reads them: per region its rectangle in pixels and (mode, strength, 0, 0).
    fn region_words(regions: &[neural_forge_protocol::HudRegion], width: u32, height: u32) -> Vec<[f32; 4]> {
        let (w, h) = (width as f32, height as f32);
        regions.iter().flat_map(|r| [[r.x * w, r.y * h, (r.x + r.w) * w, (r.y + r.h) * h], [r.mode as f32, r.strength, 0.0, 0.0]]).collect()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct HudPush {
    dims: [u32; 4],
    flags: [u32; 4],
    detect: [f32; 4],
    shape: [f32; 4],
}

/// [`Gpu::hud`]: `native_post_hud.comp`'s layout, pipeline and its one set.
struct HudPipeline {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
}

impl HudPipeline {
    /// # Safety
    /// `device` is live.
    unsafe fn build(device: &ash::Device) -> Option<Self> {
        let mut h = Self {
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
        };
        // SAFETY: valid create infos; on a failure what was made is destroyed (null handles are ignored).
        let built = unsafe {
            (|| {
                let binding = |n: u32| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(n)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                };
                let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..7).map(binding).collect();
                h.set_layout = device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).ok()?;
                let push = vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(std::mem::size_of::<HudPush>() as u32);
                h.layout = device
                    .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[h.set_layout]).push_constant_ranges(&[push]), None)
                    .ok()?;
                h.pipeline = super::hdr::compute_pipeline(device, h.layout, HUD_SPV)?;
                let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 7 }];
                h.pool = device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).ok()?;
                h.set =
                    device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(h.pool).set_layouts(&[h.set_layout])).ok()?[0];
                Some(())
            })()
        };
        match built {
            Some(()) => Some(h),
            None => {
                // SAFETY: nothing of it was used.
                unsafe { h.destroy(device) };
                None
            }
        }
    }

    /// # Safety
    /// Nothing of it is pending.
    unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: forwarded (null handles are ignored).
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// The HDR10 conversion's pipeline (`native_post_hdr.comp`) and its one set: binding 0 the frame's raw words,
/// 1 its SDR picture.
struct HdrConvert {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
}

impl HdrConvert {
    /// # Safety
    /// `device` is live.
    unsafe fn build(device: &ash::Device) -> Option<Self> {
        let mut h = Self {
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
        };
        // SAFETY: valid create infos; on a failure what was made is destroyed (null handles are ignored).
        let built = unsafe {
            (|| {
                let binding = |n: u32| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(n)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                };
                let bindings = [binding(0), binding(1)];
                h.set_layout = device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).ok()?;
                let push = vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(std::mem::size_of::<HdrConvertPush>() as u32);
                h.layout = device
                    .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[h.set_layout]).push_constant_ranges(&[push]), None)
                    .ok()?;
                h.pipeline = super::hdr::compute_pipeline(device, h.layout, HDR_SPV)?;
                let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 2 }];
                h.pool = device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).ok()?;
                h.set =
                    device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(h.pool).set_layouts(&[h.set_layout])).ok()?[0];
                Some(())
            })()
        };
        match built {
            Some(()) => Some(h),
            None => {
                // SAFETY: nothing of it was used.
                unsafe { h.destroy(device) };
                None
            }
        }
    }

    /// # Safety
    /// Nothing of it is pending.
    unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: forwarded (null handles are ignored).
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// One slot's HUD buffers, for its frame size.
struct HudBuffers {
    /// Per pixel, f32: the detection's confidence (0-1), kept from frame to frame.
    confidence: OwnBuffer,
    /// Per pixel, f32: the scale of the edit (1 untouched), written every frame.
    scale: OwnBuffer,
    /// Per pixel, f32: the detection's distance along the row to a confident pixel (the shader's phase 1).
    near: OwnBuffer,
    /// The previous frame's proxy while the history keeps none (the history's own otherwise), copied at the end
    /// of each frame.
    previous: OwnBuffer,
    /// The regions as the shader reads them ([`Hud::region_words`]).
    regions: HostBuffer,
    /// The confidence is undefined until the next frame zeroes it.
    fresh: bool,
    /// The last frame's thumbnail ([`Hud::moving`]), and whether its previous proxy was the history's.
    thumb: Option<Vec<u8>>,
    from_history: bool,
}

impl HudBuffers {
    /// # Safety
    /// Nothing of it is pending.
    unsafe fn destroy(self, device: &ash::Device) {
        // SAFETY: forwarded.
        unsafe {
            self.confidence.destroy(device);
            self.scale.destroy(device);
            self.near.destroy(device);
            self.previous.destroy(device);
            self.regions.destroy(device);
        }
    }
}

/// Builds slot `s`'s HUD buffers for this size (and the pipeline, once) as far as they are missing. `false`
/// when something could not be made: the frame then runs without the HUD (logged once).
///
/// # Safety
/// Nothing of the slot's is pending.
unsafe fn ensure_hud(device: &ash::Device, instance: &ash::Instance, physical: vk::PhysicalDevice, gpu: &mut Gpu, s: usize, width: u32, height: u32) -> bool {
    if gpu.hud.is_none() {
        // SAFETY: `device` is live.
        gpu.hud = Some(unsafe { HudPipeline::build(device) });
    }
    if !matches!(gpu.hud, Some(Some(_))) {
        return false;
    }
    let Some(b) = gpu.slots[s].as_mut() else { return false };
    if b.hud.is_some() {
        return true;
    }
    let pixels = u64::from(width) * u64::from(height);
    let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
    // SAFETY: `device` is live; whatever was made is destroyed again if anything fails.
    let made = unsafe {
        (
            OwnBuffer::new(device, instance, physical, pixels * 4, storage | vk::BufferUsageFlags::TRANSFER_DST),
            OwnBuffer::new(device, instance, physical, pixels * 4, storage),
            OwnBuffer::new(device, instance, physical, pixels * 4, storage),
            OwnBuffer::new(device, instance, physical, pixels * 4, storage | vk::BufferUsageFlags::TRANSFER_DST),
            super::own_host_buffer_with(device, instance, physical, (neural_forge_protocol::MAX_HUD_REGIONS * 32) as u64, storage),
        )
    };
    match made {
        (Some(confidence), Some(scale), Some(near), Some(previous), Some(regions)) => {
            b.hud = Some(HudBuffers { confidence, scale, near, previous, regions, fresh: true, thumb: None, from_history: false });
            gpu.bound = None;
            true
        }
        (confidence, scale, near, previous, regions) => {
            // SAFETY: never used.
            unsafe {
                for o in [confidence, scale, near, previous].into_iter().flatten() {
                    o.destroy(device);
                }
                if let Some(r) = regions {
                    r.destroy(device);
                }
            }
            false
        }
    }
}

/// Logs (once per process) that the HUD's buffers or pipeline could not be built.
fn note_hud_off() {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        crate::log!("[native] after the upscaler: the HUD's buffers or pipeline could not be built; frames run without the HUD regions and detection");
    }
}

/// Logs (once per process) why `flow` runs as `zero`.
fn note_flow_off(why: &str) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        crate::log!("[native] after the upscaler: no optical flow ({why}); the history keeps zero motion");
    }
}

/// The pass feedback's dispatch for `texels` (groups of 64): rows of at most [`FEEDBACK_ROW`] groups, as
/// `native_post_feedback.comp` indexes them. One row alone needs 129600 groups at 4K, past the 65535 a device has to
/// allow in X (`maxComputeWorkGroupCount`).
fn feedback_groups(texels: u32) -> (u32, u32) {
    let groups = texels.div_ceil(64).max(1);
    let x = groups.min(FEEDBACK_ROW);
    (x, groups.div_ceil(x))
}

/// The most groups in a row of the pass feedback's dispatch ([`feedback_groups`]).
const FEEDBACK_ROW: u32 = 1024;

/// The manager's card proof also exercises the actual request/evaluate/common
/// compositor and the same enabled gate that F11 writes. No keyboard is faked.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn card_process(
    device: &ash::Device,
    instance: &ash::Instance,
    setup: Setup,
    network: super::backend::Network,
    frame: neural_forge_native::Frame,
    choice: u32,
    size: [u32; 2],
    inputs: &[Vec<u8>],
    expected: &[Vec<u8>],
) -> Result<super::backend::Network, String> {
    let _clock = super::native::fixed_epoch_for_test(10_000);
    let built = Built {
        width: size[0],
        height: size[1],
        frame,
        graph: vk::CommandBuffer::null(),
        graph_own: vk::CommandBuffer::null(),
        generation: 1,
        network: choice,
    };
    let loader = Loader::for_card(setup, built, network);
    let path = std::env::temp_dir().join(format!("neural-forge-amd-channel-{}-{choice}.bin", std::process::id()));
    struct File(std::path::PathBuf);
    impl Drop for File {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let path = File(path);
    let mut shm = crate::shm::ShmClient::default();
    if !shm.test_open_at(&path.0.to_string_lossy()) {
        return Err("private AMD proof channel did not open".into());
    }
    let view = shm.view().ok_or("private AMD proof view missing")?;
    let h = view.header();
    let slot = Slot::Primary;
    h.width_slot(slot).store(size[0], Ordering::Relaxed);
    h.height_slot(slot).store(size[1], Ordering::Relaxed);
    h.proxy_format_slot(slot).store(proxy_format::RGBA8, Ordering::Relaxed);
    h.network.store(choice, Ordering::Relaxed);
    h.passes.store(1, Ordering::Relaxed);
    h.hud_detect.store(0, Ordering::Relaxed);
    h.apply_model.store(1, Ordering::Relaxed);
    let mut gpu = unsafe { Gpu::new(device, setup) }.ok_or("AMD common post pipelines did not build")?;
    let mut frames = 0;
    let result = (|| -> Result<(), String> {
        for (k, input) in inputs.iter().enumerate() {
            let seq = k as u32 + 1;
            h.enabled.store(1, Ordering::Relaxed);
            unsafe {
                std::ptr::copy_nonoverlapping(input.as_ptr(), view.regions(slot).0, input.len());
            }
            process(device, instance, setup.physical, false, &loader, view, &mut gpu, slot, seq, &mut frames);
            if gpu.stalled || h.seq_eval.load(Ordering::Relaxed) != seq {
                return Err(format!("AMD request {seq} was not evaluated"));
            }
            let answer = unsafe { std::slice::from_raw_parts(view.regions(slot).1, input.len()) };
            for (i, rgba) in answer.as_chunks::<4>().0.iter().enumerate() {
                for (c, &actual) in rgba.iter().enumerate().take(3) {
                    let at = i * 16 + c * 4;
                    let value = f32::from_ne_bytes(expected[k][at..at + 4].try_into().unwrap());
                    let expected = (value.clamp(0., 1.) * 255.).round() as u8;
                    if actual.abs_diff(expected) > 1 {
                        return Err(format!("AMD common composition differs at moving frame {k}, pixel {i}, channel {c}"));
                    }
                }
            }
        }
        h.enabled.store(0, Ordering::Relaxed);
        let seq = inputs.len() as u32 + 1;
        let input = &inputs[0];
        unsafe {
            std::ptr::copy_nonoverlapping(input.as_ptr(), view.regions(slot).0, input.len());
        }
        process(device, instance, setup.physical, false, &loader, view, &mut gpu, slot, seq, &mut frames);
        let answer = unsafe { std::slice::from_raw_parts(view.regions(slot).1, input.len()) };
        if answer != input || h.seq_eval.load(Ordering::Relaxed) == seq {
            return Err("AMD F11 enabled gate did not echo the frame byte for byte".into());
        }
        eprintln!("AMD request path: two moving frames, common composition and enabled-off echo PASS model={choice}");
        Ok(())
    })();
    if gpu.stalled {
        return Err("AMD request path stalled; objects retained until private device teardown".into());
    }
    unsafe {
        device.reset_command_buffer(gpu.cmd, vk::CommandBufferResetFlags::empty()).map_err(|e| e.to_string())?;
        gpu.destroy(device);
    }
    let network = loader.take_card_network();
    drop(loader);
    result?;
    Ok(network)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Virtual acquires and the post server use the same VkQueue. Private queues need the existing queue lock too;
    /// application-sharing mode must remain false (it also selects scheduling, timeout and shader behaviour).
    #[test]
    fn virtual_acquires_and_post_frames_share_one_queue_lock() {
        let Some((entry, instance, physical, device, queue, family)) = crate::composition::gpu::test_device() else { return };
        let mut setup = Setup::for_test(&entry, &instance, physical, family);
        setup.post_index = 0;
        setup.index = 0;
        let signal = crate::gpu2_present::Signal { queue, lock: setup.share_post_queue() };
        assert!(std::ptr::eq(signal.lock, setup.share_post_queue()), "asking twice reuses the same lock");
        assert!(setup.shared.is_none(), "a private queue keeps its private-queue scheduling and shader");
        let mut gpu = unsafe { Gpu::new(&device, setup) }.unwrap();
        assert_eq!(gpu.queue, signal.queue);
        assert!(std::ptr::eq(gpu.shared.expect("the post worker takes the acquire queue's lock"), signal.lock));
        assert!(std::ptr::eq(setup.load_queue_lock().unwrap(), signal.lock), "a loader using that same queue takes the lock too");
        setup.index = 1;
        assert!(setup.load_queue_lock().is_none(), "a separate loader queue does not take the post lock");
        unsafe {
            gpu.destroy(&device);
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    #[test]
    #[ignore = "offscreen RTX 5070, exclusive gpu.lock and explicit previous preprocess SPIR-V required"]
    fn spare_preprocess_cost_in_alternating_pairs() {
        let path = std::env::var_os("NEURAL_FORGE_TEST_PREPROCESS_BASE").expect("previous committed shader");
        let old = std::fs::read(path).unwrap();
        let Some((_entry, instance, physical, device, queue, family)) = crate::composition::gpu::test_device() else { panic!("card required") };
        unsafe {
            let mut setup = Setup::for_test(&_entry, &instance, physical, family);
            setup.post_index = 0;
            let mut gpu = Gpu::new(&device, setup).unwrap();
            let baseline = super::super::hdr::compute_pipeline(&device, gpu.layouts[0], &old).unwrap();
            let (w, h) = (1920u32, 1080u32);
            let input = super::super::own_host_buffer_with(&device, &instance, physical, u64::from(w * h) * 4, vk::BufferUsageFlags::STORAGE_BUFFER).unwrap();
            std::ptr::write_bytes(input.ptr, 128, (w * h * 4) as usize);
            let features = OwnBuffer::new(&device, &instance, physical, u64::from(w * h) * 64, vk::BufferUsageFlags::STORAGE_BUFFER).unwrap();
            let infos: Vec<_> = (0..BINDINGS)
                .map(|i| [vk::DescriptorBufferInfo::default().buffer(if i == 1 { features.buffer } else { input.buffer }).range(vk::WHOLE_SIZE)])
                .collect();
            let writes: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(gpu.sets[0])
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info)
                })
                .collect();
            device.update_descriptor_sets(&writes, &[]);
            let push = PreprocessPush { dims: [w, h, w, h], frame: [0; 4], control: [0., 1., 1., 1.], more: [1., 0., 0., 0.] };
            let pipelines = [baseline, gpu.pipelines[0]];
            let mut samples = [Vec::new(), Vec::new()];
            for round in 0..39 {
                let order = if round % 2 == 0 { [0, 1] } else { [1, 0] };
                for i in order {
                    device.reset_command_buffer(gpu.cmd, vk::CommandBufferResetFlags::empty()).unwrap();
                    device.begin_command_buffer(gpu.cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                    device.cmd_bind_pipeline(gpu.cmd, vk::PipelineBindPoint::COMPUTE, pipelines[i]);
                    device.cmd_bind_descriptor_sets(gpu.cmd, vk::PipelineBindPoint::COMPUTE, gpu.layouts[0], 0, &[gpu.sets[0]], &[]);
                    device.cmd_push_constants(
                        gpu.cmd,
                        gpu.layouts[0],
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        std::slice::from_raw_parts(std::ptr::from_ref(&push).cast::<u8>(), std::mem::size_of::<PreprocessPush>()),
                    );
                    for _ in 0..16 {
                        device.cmd_pipeline_barrier(
                            gpu.cmd,
                            vk::PipelineStageFlags::ALL_COMMANDS,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[vk::MemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)],
                            &[],
                            &[],
                        );
                        device.cmd_dispatch(gpu.cmd, w.div_ceil(8), h.div_ceil(8), 1);
                    }
                    device.reset_fences(&[gpu.fence]).unwrap();
                    let started = Instant::now();
                    device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[gpu.cmd])], gpu.fence).unwrap();
                    device.wait_for_fences(&[gpu.fence], true, 60_000_000_000).unwrap();
                    let ms = started.elapsed().as_secs_f32() * 1000. / 16.;
                    if round >= 8 {
                        samples[i].push(ms);
                    }
                }
            }
            let mut ratios: Vec<_> = samples[0].iter().zip(&samples[1]).map(|(a, b)| b / a).collect();
            ratios.sort_by(f32::total_cmp);
            let ratio = ratios[ratios.len() / 2];
            eprintln!("spare preprocess: 31 alternating 1080p pairs, submit-to-fence wall time, median delta {:.3}%", (ratio - 1.) * 100.);
            assert!(ratio <= 1.02, "spare preprocessing exceeds the 2% bound");
            device.reset_command_buffer(gpu.cmd, vk::CommandBufferResetFlags::empty()).unwrap();
            input.destroy(&device);
            features.destroy(&device);
            device.destroy_pipeline(baseline, None);
            gpu.destroy(&device);
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    /// The pass feedback's dispatch covers every texel and stays within the X limit every device allows, at 4K too.
    #[test]
    fn the_feedback_dispatch_fits_the_group_count_limit_at_4k() {
        for (w, h) in [(1u32, 1u32), (64, 1), (1920, 1080), (3840, 2160), (7680, 4320)] {
            let (x, y) = feedback_groups(w * h);
            assert!(x <= 65535 && y <= 65535, "{w}x{h}: {x}x{y}");
            assert!(u64::from(x) * u64::from(y) * 64 >= u64::from(w * h), "{w}x{h}: every texel");
        }
    }
    use std::cell::Cell;

    /// A `SYNC_FD` export may give -1 for a signal that is already done: nothing to publish, and never an `OwnedFd`
    /// holding -1. A real fd is owned (closed with it).
    #[test]
    fn an_export_of_minus_one_publishes_nothing() {
        use std::os::fd::{AsRawFd, IntoRawFd};
        assert!(owned_sync_fd(-1).is_none());
        let raw = std::fs::File::open("/dev/null").unwrap().into_raw_fd();
        let owned = owned_sync_fd(raw).expect("a real fd is kept");
        assert_eq!(owned.as_raw_fd(), raw);
    }

    thread_local! {
        /// Makes [`Gpu::new`] fail at this step.
        pub(super) static FAIL_AT: Cell<Option<u32>> = const { Cell::new(None) };
        /// How many objects the last failed [`Gpu::new`]'s guard held, all destroyed.
        pub(super) static DESTROYED: Cell<usize> = const { Cell::new(usize::MAX) };
    }

    /// A failed setup destroys everything it created before the failure, at every step, so starting the
    /// server again after one leaks nothing.
    #[test]
    fn a_failed_setup_destroys_what_it_created() {
        let Some((_entry, _instance, physical, device, _queue, family)) = crate::composition::gpu::test_device() else { return };
        unsafe extern "system" fn gipa(_: vk::Instance, _: *const std::ffi::c_char) -> vk::PFN_vkVoidFunction {
            None
        }
        let setup = Setup {
            gipa,
            instance: vk::Instance::null(),
            physical,
            frame_family: family,
            family,
            index: 0,
            post_index: 0,
            properties2: crate::vram::Properties2::None,
            flow: None,
            shared: None,
            post_lock: None,
            bda_ext: false,
            amd: false,
        };
        // Objects that exist when each step fails (the sets and the command buffer go with their pools).
        let before = [0, 0, 1, 2, 3, 4, 5, 6, 6, 7, 7];
        for (step, &created) in before.iter().enumerate() {
            FAIL_AT.set(Some(step as u32));
            DESTROYED.set(usize::MAX);
            // SAFETY: a live test device whose queue 0 of `family` exists.
            assert!(unsafe { Gpu::new(&device, setup) }.is_none(), "step {step} did not fail");
            assert_eq!(DESTROYED.get(), created, "failing at step {step}");
        }
        FAIL_AT.set(None);
        // SAFETY: as above.
        let mut gpu = unsafe { Gpu::new(&device, setup) }.expect("builds without the injected failure");
        assert_eq!(gpu.live(), 8);
        // SAFETY: nothing of it was submitted.
        unsafe { gpu.destroy(&device) };
        unsafe { device.destroy_device(None) };
    }

    /// The colour of the edit after the upscaler (`native_post_composite.comp` with its colour bits), on the
    /// real pipeline and an RGBA8 proxy with a head the test writes: the step bits with neutral values give
    /// the plain answer bit for bit; saturation 0 leaves a grey change; the dither moves a level by at most one
    /// step (each pixel the level below or above the value), uses both over a flat area and averages to it,
    /// where without it every pixel is the same rounded level.
    #[test]
    fn the_colour_of_the_edit_after_the_upscaler_reshapes_and_dithers_the_8_bit_answer() {
        let Some((_entry, _instance, physical, device, _queue, family)) = crate::composition::gpu::test_device() else { return };
        let instance = &_instance;
        unsafe extern "system" fn gipa(_: vk::Instance, _: *const std::ffi::c_char) -> vk::PFN_vkVoidFunction {
            None
        }
        let setup = Setup {
            gipa,
            instance: vk::Instance::null(),
            physical,
            frame_family: family,
            family,
            index: 0,
            post_index: 0,
            properties2: crate::vram::Properties2::None,
            flow: None,
            shared: None,
            post_lock: None,
            bda_ext: false,
            amd: false,
        };
        const W: u32 = 16;
        const H: u32 = 16;
        // SAFETY: a live test device whose queue 0 of `family` exists; every object is waited for.
        unsafe {
            let mut gpu = Gpu::new(&device, setup).expect("builds");
            let host = |bytes: u64| super::super::own_host_buffer_with(&device, instance, physical, bytes, vk::BufferUsageFlags::STORAGE_BUFFER).unwrap();
            let (proxy, head, answer, lut, history) =
                (host(u64::from(W * H) * 4), host(u64::from(W * H) * 16), host(u64::from(W * H) * 4), host(64), host(u64::from(W * H) * 8));
            let info = |buffer| [vk::DescriptorBufferInfo { buffer, offset: 0, range: vk::WHOLE_SIZE }];
            let (pi, hi, ai, li, si) = (info(proxy.buffer), info(head.buffer), info(answer.buffer), info(lut.buffer), info(history.buffer));
            let set = gpu.sets[1];
            fn write(set: vk::DescriptorSet, n: u32, i: &[vk::DescriptorBufferInfo; 1]) -> vk::WriteDescriptorSet<'_> {
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(n).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(i)
            }
            let w = |n, i| write(set, n, i);
            // No history (frame.z and .w 0): its two bindings point at a buffer nothing reads.
            // Nor the frame's proxy and the HUD's scale (no HUD: p.hud.x 0).
            device.update_descriptor_sets(&[w(0, &pi), w(1, &hi), w(2, &ai), w(3, &si), w(4, &si), w(5, &pi), w(8, &li), w(9, &si)], &[]);
            let fill = |proxy_of: &dyn Fn(u32, u32, u32) -> u8, edit: &dyn Fn(u32, u32, u32) -> f32| {
                let p: Vec<u8> = (0..H).flat_map(|y| (0..W).flat_map(move |x| [proxy_of(x, y, 0), proxy_of(x, y, 1), proxy_of(x, y, 2), 255])).collect();
                std::ptr::copy_nonoverlapping(p.as_ptr(), proxy.ptr, p.len());
                let h: Vec<f32> = (0..H).flat_map(|y| (0..W).flat_map(move |x| [4.0 * edit(x, y, 0), 4.0 * edit(x, y, 1), 4.0 * edit(x, y, 2), 0.0])).collect();
                std::ptr::copy_nonoverlapping(h.as_ptr().cast::<u8>(), head.ptr, h.len() * 4);
            };
            let run_backend = |c: super::super::colour::PassColour, direct: bool| -> Vec<u8> {
                let push = CompositePush { dims: [W, H, W, H], frame: [u32::from(direct), 0, 0, 0], control: [0.0, 1.0, 1.0, 0.0], ..Default::default() }
                    .with_colour(c, false);
                let cmd = gpu.cmd;
                device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
                device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, gpu.pipelines[1]);
                device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, gpu.layouts[1], 0, &[gpu.sets[1]], &[]);
                device.cmd_push_constants(
                    cmd,
                    gpu.layouts[1],
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    std::slice::from_raw_parts(std::ptr::from_ref(&push).cast::<u8>(), std::mem::size_of::<CompositePush>()),
                );
                device.cmd_dispatch(cmd, W.div_ceil(8), H.div_ceil(8), 1);
                let to_host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[to_host],
                    &[],
                    &[],
                );
                device.end_command_buffer(cmd).unwrap();
                device.reset_fences(&[gpu.fence]).unwrap();
                device.queue_submit(gpu.queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], gpu.fence).unwrap();
                device.wait_for_fences(&[gpu.fence], true, u64::MAX).unwrap();
                std::slice::from_raw_parts(answer.ptr, (W * H * 4) as usize).to_vec()
            };
            let run = |c| run_backend(c, false);
            use super::super::colour::{PassColour, DITHER, GUARD, STEP};
            let flags = |f: u32| PassColour { colour: [1.0; 4], flags: [f, 0, 0, 0], lut_offset: [0.0, 0.0, 0.0, 0.05], ..PassColour::default() };
            // A varied proxy and an edit of up to 12/255 a channel, with chroma.
            let proxy_of = |x: u32, y: u32, c: u32| (60 + (x * 13 + y * 7 + c * 29) % 120) as u8;
            let edit = |x: u32, y: u32, c: u32| (((x * 5 + y * 3 + c * 2) % 7) as f32 - 3.0) * 4.0 / 255.0;
            fill(&proxy_of, &edit);
            let plain = run(PassColour::default());
            assert_eq!(run(flags(STEP | GUARD)), plain, "neutral values leave the 8-bit answer bit for bit");
            let at = |a: &[u8], x: u32, y: u32, c: u32| a[((y * W + x) * 4 + c) as usize];
            let grey = run(PassColour { colour: [0.0, 1.0, 1.0, 0.0], ..flags(STEP | GUARD) });
            for y in 0..H {
                for x in 0..W {
                    let d: Vec<i32> = (0..3).map(|c| i32::from(at(&grey, x, y, c)) - i32::from(proxy_of(x, y, c))).collect();
                    assert!((d[0] - d[1]).abs() <= 1 && (d[1] - d[2]).abs() <= 1, "saturation 0 leaves a grey change at {x},{y}: {d:?}");
                }
            }
            assert!(
                (0..W).any(|x| (0..3)
                    .map(|c| i32::from(at(&plain, x, 0, c)) - i32::from(proxy_of(x, 0, c)))
                    .collect::<Vec<_>>()
                    .windows(2)
                    .any(|w| (w[0] - w[1]).abs() > 2)),
                "the test's edit has chroma"
            );

            // The detail step's 3x3 low-pass of the change, across the 8x8 groups' edges and the frame's: bit for
            // bit what the shader gave when it worked out all nine neighbours per pixel (pinned from it).
            use super::super::colour::DETAIL;
            let digest = |a: &[u8]| a.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3));
            let detailed: Vec<u64> =
                [0.0f32, 0.5, 2.0].iter().map(|&d| digest(&run(PassColour { colour: [1.0, 1.0, d, 0.0], ..flags(STEP | GUARD | DETAIL) }))).collect();
            assert_eq!(detailed, DETAIL_PINNED, "the detail step moved");
            assert_ne!(detailed[0], digest(&plain), "detail 0 changes the answer");

            // The dither on a flat area whose answer lies a third of a step above level 100.
            fill(&|_, _, _| 100, &|_, _, _| 0.34 / 255.0);
            let level = |v: u8| f32::from(v);
            let undithered = run(PassColour::default());
            assert!(undithered.chunks(4).all(|p| p[..3] == [100, 100, 100]), "without the dither every pixel rounds to 100");
            let dithered = run(flags(DITHER));
            let values: Vec<f32> = dithered.chunks(4).flat_map(|p| p[..3].iter().map(|&v| level(v)).collect::<Vec<_>>()).collect();
            assert!(values.iter().all(|&v| v == 100.0 || v == 101.0), "a level below or above the value, never further");
            // The value on the CPU: the residual on the proxy, truncated to the half grid (a normal half here).
            let p = 100.0f32 / 255.0;
            let v = f32::from_bits((((4.0 * 0.34 / 255.0f32) * 0.03125 + (p * 0.125 - 0.0625)) * 8.0 + 0.5).to_bits() & !0x1fff) * 255.0;
            assert!(v > 100.2 && v < 100.4, "the test's value: {v}");
            let mean = values.iter().sum::<f32>() / values.len() as f32;
            assert!((mean - v).abs() < 0.025, "the dither averages to the value: {mean} against {v}");
            assert_eq!(dithered.chunks(4).map(|p| p[3]).collect::<Vec<_>>(), vec![255; (W * H) as usize], "alpha is the proxy's");

            // The protections, against Oklab on the CPU (the 8-bit values read as sRGB).
            use super::super::colour::PROTECT;
            let oklab = |rgb: [u8; 3]| -> [f32; 3] {
                let lin = rgb.map(|v| {
                    let s = f32::from(v) / 255.0;
                    if s <= 0.04045 {
                        s / 12.92
                    } else {
                        ((s + 0.055) / 1.055).powf(2.4)
                    }
                });
                let [r, g, b] = lin;
                let l = (0.412_221_47 * r + 0.536_332_55 * g + 0.051_445_99 * b).cbrt();
                let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
                let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
                [
                    0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
                    1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
                    0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
                ]
            };
            let hue = |o: [f32; 3]| o[2].atan2(o[1]).to_degrees();
            let chroma = |o: [f32; 3]| o[1].hypot(o[2]);
            let protect = |k: [f32; 4]| PassColour { protect: k, ..flags(STEP | GUARD | PROTECT) };
            let pixel = |a: &[u8]| [a[0], a[1], a[2]];
            // Hue: an orange the edit turns toward yellow keeps its hue, not its chroma or lightness unchanged.
            let orange = [200u8, 90, 60];
            fill(&|_, _, c| orange[c as usize], &|_, _, c| [6.0, 40.0, -10.0][c as usize] / 255.0);
            let free = pixel(&run(PassColour::default()));
            let kept = pixel(&run(protect([1.0, 0.0, 0.0, 0.0])));
            let half = pixel(&run(protect([0.5, 0.0, 0.0, 0.0])));
            let (h0, hf, hk, hh) = (hue(oklab(orange)), hue(oklab(free)), hue(oklab(kept)), hue(oklab(half)));
            assert!((hf - h0).abs() > 8.0, "the test's edit turns the hue: {h0} -> {hf}");
            assert!((hk - h0).abs() < 1.5, "full hue protection keeps it: {h0} -> {hk} ({kept:?})");
            assert!((hh - h0).abs() > 2.0 && (hh - h0).abs() < (hf - h0).abs() - 2.0, "half turns it part way: {hh}");
            assert!((oklab(kept)[0] - oklab(free)[0]).abs() < 0.01, "the network's lightness stays");
            // Near grey: a tint on a grey is taken away; a colourful pixel's chroma is not.
            fill(&|_, _, _| 120, &|_, _, c| [10.0, 0.0, -10.0][c as usize] / 255.0);
            let tinted = pixel(&run(PassColour::default()));
            let neutral = pixel(&run(protect([0.0, 1.0, 0.0, 0.0])));
            assert!(chroma(oklab(tinted)) > 0.015, "the test tints the grey: {tinted:?}");
            assert!(chroma(oklab(neutral)) < 0.004, "grey protection keeps it grey: {neutral:?}");
            fill(&|_, _, c| orange[c as usize], &|_, _, c| [6.0, 40.0, -10.0][c as usize] / 255.0);
            assert_eq!(pixel(&run(protect([0.0, 1.0, 0.0, 0.0]))), free, "a colourful pixel is no grey: unchanged");
            // Shadows: darkening a dark grey is held back, brightening it is not.
            fill(&|_, _, _| 30, &|_, _, _| -12.0 / 255.0);
            let dark = pixel(&run(PassColour::default()));
            let held = pixel(&run(protect([0.0, 0.0, 1.0, 0.0])));
            assert!(dark[0] < 22 && held[0].abs_diff(30) <= 1, "shadow protection: {dark:?} -> {held:?}");
            fill(&|_, _, _| 30, &|_, _, _| 12.0 / 255.0);
            assert_eq!(pixel(&run(protect([0.0, 0.0, 1.0, 0.0]))), pixel(&run(PassColour::default())), "brightening a shadow stays");
            // Highlights: brightening a near-white is held back, a mid grey's is not.
            fill(&|_, _, _| 235, &|_, _, _| 14.0 / 255.0);
            let bright = pixel(&run(PassColour::default()));
            let capped = pixel(&run(protect([0.0, 0.0, 0.0, 1.0])));
            assert!(bright[0] > 245 && capped[0].abs_diff(235) <= 1, "highlight protection: {bright:?} -> {capped:?}");
            fill(&|_, _, _| 120, &|_, _, _| 14.0 / 255.0);
            assert_eq!(pixel(&run(protect([0.0, 0.0, 0.0, 1.0]))), pixel(&run(PassColour::default())), "a mid grey brightens freely");

            // AMD's already-composed float output enters the common colour
            // stage directly, without the NVIDIA residual/style calculation.
            let direct: Vec<f32> = (0..W * H).flat_map(|_| [0.125, 0.5, 0.875, 1.]).collect();
            std::ptr::copy_nonoverlapping(direct.as_ptr().cast::<u8>(), head.ptr, direct.len() * 4);
            let direct_answer = run_backend(PassColour::default(), true);
            assert!(direct_answer.as_chunks::<4>().0.iter().all(|p| p[..3] == [32, 128, 223]), "AMD direct RGB is quantized once by the common compositor");
            device.reset_command_buffer(gpu.cmd, vk::CommandBufferResetFlags::empty()).unwrap();
            for b in [&proxy, &head, &answer, &lut, &history] {
                b.destroy(&device);
            }
            gpu.destroy(&device);
            device.destroy_device(None);
        }
    }

    /// A table of another size gets a new buffer, and the sets name the table by its handle: a destroyed
    /// buffer's handle comes back for the next one made, so the sets are written again whatever handle the new
    /// buffer got (bound to the freed buffer, the composite read the larger table past its end). Another table
    /// of the same size goes into the same buffer, and the sets stay as they are.
    #[test]
    fn a_table_of_another_size_binds_the_sets_again() {
        let Some((_entry, instance, physical, device, _queue, family)) = crate::composition::gpu::test_device() else { return };
        unsafe extern "system" fn gipa(_: vk::Instance, _: *const std::ffi::c_char) -> vk::PFN_vkVoidFunction {
            None
        }
        let setup = Setup {
            gipa,
            instance: vk::Instance::null(),
            physical,
            frame_family: family,
            family,
            index: 0,
            post_index: 0,
            properties2: crate::vram::Properties2::None,
            flow: None,
            shared: None,
            post_lock: None,
            bda_ext: false,
            amd: false,
        };
        let table = |generation: u64, size: usize| Arc::new(super::super::colour::Lut { generation, cube: neural_forge_protocol::cube::Cube::identity(size) });
        // SAFETY: a live test device whose queue 0 of `family` exists; nothing is submitted.
        unsafe {
            let mut gpu = Gpu::new(&device, setup).expect("builds");
            upload_lut(&device, &instance, physical, &mut gpu, Some(&table(1, 3)));
            let first = gpu.lut.as_ref().map(|l| l.buffer.buffer).expect("a buffer for the table");
            let key = Bound {
                slot: 0,
                width: 4,
                height: 4,
                generation: 1,
                scratch: false,
                passes: 1,
                history: 0,
                flow: false,
                lut: first,
                hud: vk::Buffer::null(),
                frame: vk::Buffer::null(),
            };
            gpu.bound = Some(key);
            upload_lut(&device, &instance, physical, &mut gpu, Some(&table(2, 3)));
            assert_eq!(gpu.lut.as_ref().map(|l| l.buffer.buffer), Some(first), "the same size: the same buffer");
            assert_eq!(gpu.bound, Some(key), "and the sets stay as they are");
            let five = table(3, 5);
            upload_lut(&device, &instance, physical, &mut gpu, Some(&five));
            assert_eq!(gpu.lut.as_ref().map(|l| l.entries), Some(125), "a new buffer for 5 points a side");
            assert_eq!(gpu.bound, None, "the sets are written again, whatever handle the new buffer has");
            // The table the frame applies is the one there now: none once it is removed or unreadable (nothing
            // uploaded, the old one still in the buffer), as before the upscaler.
            assert_eq!(applied_lut(gpu.lut.as_ref(), Some(&five)).map(|l| l.generation), Some(3));
            upload_lut(&device, &instance, physical, &mut gpu, None);
            assert!(gpu.lut.is_some(), "the buffer stays for when a table comes back");
            assert!(applied_lut(gpu.lut.as_ref(), None).is_none(), "no table now: none applied");
            assert!(applied_lut(gpu.lut.as_ref(), Some(&table(4, 5))).is_none(), "a newer table not uploaded yet is not the one in the buffer");
            gpu.destroy(&device);
            device.destroy_device(None);
        }
    }

    /// [`the_colour_of_the_edit_after_the_upscaler_reshapes_and_dithers_the_8_bit_answer`]'s detail digests (detail
    /// 0, 0.5 and 2), from the shader before the low-pass read its neighbours from the group's tile.
    const DETAIL_PINNED: [u64; 3] = [0x7eba_f3c3_00ce_9395, 0xb4cd_8291_8580_3b3d, 0xa980_19b8_4ead_d587];

    /// The layer posts its first request in the present that starts the server: one still unanswered when
    /// the server starts is served, whatever the previous session left in the channel.
    #[test]
    fn a_request_posted_before_the_server_started_is_served() {
        let hdr = neural_forge_protocol::ShmHeader::default();
        hdr.init_defaults();
        // The previous session answered request 7; this session's layer posted 8 before the server started.
        hdr.seq_resp_slot(Slot::Primary).store(7, Ordering::Relaxed);
        hdr.seq_req_slot(Slot::Primary).store(8, Ordering::Relaxed);
        let seen = first_seen(&hdr);
        assert_ne!(seen[Slot::Primary.index()], hdr.seq_req_slot(Slot::Primary).load(Ordering::Relaxed), "request 8 is still to serve");
        assert_eq!(seen[Slot::Secondary.index()], hdr.seq_req_slot(Slot::Secondary).load(Ordering::Relaxed), "an answered slot has nothing to serve");
    }

    /// The valid extent and the network's field of the GPU tests (the field pads by mirroring).
    const W: u32 = 40;
    const H: u32 = 24;
    const FW: u32 = 48;
    const FH: u32 = 32;

    /// A test device with the server's objects, a network "graph" that does nothing (the head is what the
    /// test writes) and host-visible features and head buffers.
    struct Rig {
        device: ash::Device,
        instance: ash::Instance,
        physical: vk::PhysicalDevice,
        gpu: Gpu,
        features: HostBuffer,
        head: HostBuffer,
        graph_pool: vk::CommandPool,
        built: Built,
        proxy: Vec<u8>,
        answer: Vec<u8>,
        /// The HUD settings the frames run with (the shipped default: the detection on, no region).
        hud: neural_forge_protocol::HudSettings,
        /// Keeps the Vulkan library loaded (dropped last).
        _entry: ash::Entry,
    }

    impl Rig {
        fn new() -> Option<Self> {
            let (entry, instance, physical, device, _queue, family) = crate::composition::gpu::test_device()?;
            unsafe extern "system" fn gipa(_: vk::Instance, _: *const std::ffi::c_char) -> vk::PFN_vkVoidFunction {
                None
            }
            let setup = Setup {
                gipa,
                instance: vk::Instance::null(),
                physical,
                frame_family: family,
                family,
                index: 0,
                post_index: 0,
                properties2: crate::vram::Properties2::None,
                flow: None,
                shared: None,
                post_lock: None,
                bda_ext: false,
                amd: false,
            };
            // SAFETY: a live test device; every object below is destroyed in Drop after the device idles.
            unsafe {
                let gpu = Gpu::new(&device, setup).expect("the server's objects build");
                // The tests start from no history (`none`) whatever the process default; `Rig::with` picks one.
                let mut gpu = gpu;
                gpu.motion = Motion::None;
                gpu.flow = FlowState::Off;
                let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
                let features = super::super::own_host_buffer_with(&device, &instance, physical, u64::from(FW * FH) * 64, usage).unwrap();
                let head = super::super::own_host_buffer_with(&device, &instance, physical, u64::from(FW * FH) * 16, usage).unwrap();
                let graph_pool = device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None).unwrap();
                let graph = device
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default().command_pool(graph_pool).level(vk::CommandBufferLevel::SECONDARY).command_buffer_count(1),
                    )
                    .unwrap()[0];
                let inheritance = vk::CommandBufferInheritanceInfo::default();
                device
                    .begin_command_buffer(
                        graph,
                        &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE).inheritance_info(&inheritance),
                    )
                    .unwrap();
                device.end_command_buffer(graph).unwrap();
                let frame = neural_forge_native::Frame {
                    field_width: FW,
                    field_height: FH,
                    features: features.buffer,
                    features_bytes: u64::from(FW * FH) * 64,
                    head: head.buffer,
                    head_bytes: u64::from(FW * FH) * 16,
                    blend_scale: 0.5,
                    chained: 0,
                };
                let built = Built { width: W, height: H, frame, graph, graph_own: graph, generation: 1, network: neural_forge_protocol::enums::network::FULL };
                let bytes = (W * H * 4) as usize;
                let hud = neural_forge_protocol::HudSettings { detect: true, regions: Vec::new() };
                Some(Self {
                    device,
                    instance,
                    physical,
                    gpu,
                    features,
                    head,
                    graph_pool,
                    built,
                    proxy: vec![0; bytes],
                    answer: vec![0; bytes],
                    hud,
                    _entry: entry,
                })
            }
        }

        /// The head the "network" answers with: RGB residual and blend logit per field pixel.
        fn write_head(&self, head: impl Fn(u32, u32) -> [f32; 4]) {
            let h: Vec<f32> = (0..FH).flat_map(|y| (0..FW).flat_map(move |x| (0..4).map(move |c| (x, y, c)))).map(|(x, y, c)| head(x, y)[c]).collect();
            // SAFETY: host-coherent, sized for the field's four lanes; nothing pending.
            unsafe { std::ptr::copy_nonoverlapping(h.as_ptr().cast::<u8>(), self.head.ptr, h.len() * 4) };
        }

        /// One frame of `proxy` (RGBA8 texels of the valid extent) through `passes`; the answer's texels.
        fn frame(&mut self, proxy: &[u32], passes: &[Conditioning]) -> Vec<u32> {
            self.frame_with(proxy, passes, None)
        }

        /// [`Self::frame`], with `proxy` an HDR10 frame's words when `pq10` is set.
        fn frame_with(&mut self, proxy: &[u32], passes: &[Conditioning], pq10: Option<Pq10>) -> Vec<u32> {
            for (i, t) in proxy.iter().enumerate() {
                self.proxy[i * 4..i * 4 + 4].copy_from_slice(&t.to_le_bytes());
            }
            let regions = (self.proxy.as_mut_ptr(), self.answer.as_mut_ptr(), self.proxy.len());
            // SAFETY: the regions live as long as the rig; nothing of the rig's is pending.
            let ok = unsafe {
                evaluate(
                    &self.device,
                    &self.instance,
                    self.physical,
                    false,
                    None,
                    regions,
                    &mut self.gpu,
                    Slot::Primary,
                    &self.built,
                    W,
                    H,
                    false,
                    pq10,
                    passes,
                    1.0,
                    &neural_forge_protocol::ColourSettings::DEFAULT,
                    None,
                    &self.hud,
                )
            };
            assert!(ok, "the frame was answered");
            self.answer.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect()
        }

        /// The 16 input lanes the last pass's preprocess wrote at field pixel (x, y).
        fn lanes(&self, x: u32, y: u32) -> [f32; 16] {
            let mut l = [0.0; 16];
            // SAFETY: host-coherent, sized for the field; the frame was waited for.
            unsafe { std::ptr::copy_nonoverlapping(self.features.ptr.cast::<f32>().add(((y * FW + x) * 16) as usize), l.as_mut_ptr(), 16) };
            l
        }
    }

    impl Drop for Rig {
        fn drop(&mut self) {
            // SAFETY: every frame was waited for; the device idles before anything is freed.
            unsafe {
                let _ = self.device.device_wait_idle();
                self.gpu.destroy(&self.device);
                self.device.destroy_command_pool(self.graph_pool, None);
                self.features.destroy(&self.device);
                self.head.destroy(&self.device);
                self.device.destroy_device(None);
            }
        }
    }

    #[test]
    fn an_unprepared_or_disabled_network_echoes_without_counting_server_frames() {
        let Some(mut rig) = Rig::new() else { return };
        let family = unsafe { rig.instance.get_physical_device_queue_family_properties(rig.physical) }
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .unwrap() as u32;
        let setup = Setup::for_test(&rig._entry, &rig.instance, rig.physical, family);
        let loader = Loader::for_test(setup, Vec::new(), Default::default(), Box::new(|_, _| {}));
        let root = std::env::temp_dir().join(format!("neural-forge-post-count-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
        struct Scratch(std::path::PathBuf);
        impl Drop for Scratch {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let root = Scratch(root);
        let path = root.0.join("shm.bin");
        let mut shm = crate::shm::ShmClient::default();
        assert!(shm.test_open_at(&path.to_string_lossy()));
        let view = shm.view().unwrap();
        let hdr = view.header();
        hdr.width.store(64, Ordering::Relaxed);
        hdr.height.store(64, Ordering::Relaxed);
        hdr.proxy_format.store(proxy_format::RGBA8, Ordering::Relaxed);
        let mut frames = 0;
        for (seq, enabled) in [(1, 1), (2, 0)] {
            hdr.enabled.store(enabled, Ordering::Relaxed);
            unsafe {
                std::slice::from_raw_parts_mut(view.regions(Slot::Primary).0, 64 * 64 * 4).fill(73);
            }
            process(&rig.device, &rig.instance, rig.physical, false, &loader, view, &mut rig.gpu, Slot::Primary, seq, &mut frames);
            assert_eq!(hdr.seq_resp.load(Ordering::Acquire), seq);
            assert_ne!(hdr.seq_eval.load(Ordering::Relaxed), seq);
            assert_eq!(frames, 0);
            assert_eq!(hdr.server_frames_lo.load(Ordering::Relaxed), 0);
            assert!(!hdr.layer_reason().is_empty());
            assert!(unsafe { std::slice::from_raw_parts(view.regions(Slot::Primary).1, 64 * 64 * 4) }.iter().all(|&b| b == 73));
        }
        drop(shm);
    }

    /// A deterministic RGBA8 test picture (alpha varies too: it must come back as it was).
    fn picture(seed: u32) -> Vec<u32> {
        (0..W * H)
            .map(|i| {
                let (x, y) = (i % W, i / W);
                let r = (x * 6 + y * 3 + seed * 17) % 256;
                let g = (x * 2 + y * 9 + seed * 5 + 40) % 256;
                let b = (255 - x * 4 - y) % 256;
                let a = (x + y * 7) % 256;
                r | (g << 8) | (b << 16) | (a << 24)
            })
            .collect()
    }

    /// A residual and logit pattern of the "network".
    fn head_pattern(k: f32) -> impl Fn(u32, u32) -> [f32; 4] {
        move |x, y| [((x % 7) as f32 - 3.0) * 0.25 * k, ((y % 5) as f32 - 2.0) * 0.5, (((x + y) % 3) as f32 - 1.0) * 0.75, 0.0]
    }

    #[test]
    fn resident_frames_match_host_frames_without_accessing_host_frame_regions() {
        for motion in [Motion::None, Motion::Zero] {
            resident_case(motion);
        }
    }

    #[test]
    fn a_failed_resident_submit_retires_the_recording_before_releasing_the_network() {
        thread_local! {
            static RESET: std::cell::Cell<Option<vk::PFN_vkResetCommandBuffer>> = const { std::cell::Cell::new(None) };
            static RESETS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        }
        unsafe extern "system" fn fail_submit(_: vk::Queue, _: u32, _: *const vk::SubmitInfo<'_>, _: vk::Fence) -> vk::Result {
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
        }
        unsafe extern "system" fn reset(cmd: vk::CommandBuffer, flags: vk::CommandBufferResetFlags) -> vk::Result {
            RESETS.with(|n| n.set(n.get() + 1));
            unsafe { RESET.with(|f| f.get().unwrap()(cmd, flags)) }
        }
        let Some(mut rig) = Rig::new() else { return };
        let device = &rig.device;
        crate::resident_frame::enable(device.handle(), vec![rig.gpu.setup.family]);
        crate::resident_frame::set_active(device.handle(), true);
        RESET.set(Some(device.fp_v1_0().reset_command_buffer));
        unsafe {
            let failed = ash::Device::load_with(
                |name| {
                    if name == c"vkQueueSubmit" {
                        fail_submit as *const () as *const std::ffi::c_void
                    } else if name == c"vkResetCommandBuffer" {
                        reset as *const () as *const std::ffi::c_void
                    } else {
                        std::mem::transmute::<vk::PFN_vkVoidFunction, *const std::ffi::c_void>((rig.instance.fp_v1_0().get_device_proc_addr)(
                            device.handle(),
                            name.as_ptr(),
                        ))
                    }
                },
                device.handle(),
            );
            assert!(!evaluate(
                &failed,
                &rig.instance,
                rig.physical,
                false,
                None,
                (rig.proxy.as_mut_ptr().cast(), rig.answer.as_mut_ptr().cast(), rig.proxy.len() * 4),
                &mut rig.gpu,
                Slot::Primary,
                &rig.built,
                W,
                H,
                false,
                None,
                &[Conditioning::default()],
                1.,
                &neural_forge_protocol::ColourSettings::DEFAULT,
                None,
                &rig.hud
            ));
        }
        assert_eq!(RESETS.get(), 2, "the primary resets before recording and after the failed submit");
        assert!(!rig.gpu.stalled, "no submitted work remains");
        crate::resident_frame::forget(device.handle());
        RESET.set(None);
    }

    fn resident_case(motion: Motion) {
        let Some(mut rig) = Rig::with(motion) else { return };
        unsafe {
            let pipeline = preprocess_pipeline(&rig.device, rig.gpu.layouts[0], true).unwrap();
            rig.device.destroy_pipeline(rig.gpu.pipelines[0], None);
            rig.gpu.pipelines[0] = pipeline;
        }
        let passes = [Conditioning::default(), Conditioning { intensity: 0.7, ..Default::default() }];
        rig.write_head(head_pattern(0.5));
        let Some(mut reference) = Rig::with(motion) else { return };
        reference.write_head(head_pattern(0.5));
        let expected = reference.frame(&picture(3), &passes);
        let expected_moving = reference.frame(&picture(4), &passes);
        let device = &rig.device;
        // These identities deliberately cannot be read or written by the CPU.
        // A stale thumbnail, staging memcpy or answer readback faults this test.
        let bytes = u64::from(W * H * 4);
        let guard = unsafe { libc::mmap(std::ptr::null_mut(), 131072, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
        assert_ne!(guard, libc::MAP_FAILED);
        let proxy = guard.cast::<u8>();
        let answer = unsafe { proxy.add(65536) };
        crate::resident_frame::enable(device.handle(), vec![rig.gpu.setup.family]);
        crate::resident_frame::set_active(device.handle(), true);
        let input = crate::resident_frame::acquire(device, &rig.instance, rig.physical, proxy, bytes).unwrap().unwrap();
        let output = crate::resident_frame::acquire(device, &rig.instance, rig.physical, answer, bytes).unwrap().unwrap();
        let alias = crate::resident_frame::acquire(device, &rig.instance, rig.physical, proxy, bytes).unwrap().unwrap();
        assert!(Arc::ptr_eq(&input, &alias), "capture and worker share one allocation");
        drop(alias);
        let larger = crate::resident_frame::acquire(device, &rig.instance, rig.physical, proxy, bytes + 65536).unwrap().unwrap();
        assert!(!Arc::ptr_eq(&input, &larger), "resize keeps a still-owned allocation alive");
        drop(larger);
        let input_lifetime = Arc::downgrade(&input);
        let output_lifetime = Arc::downgrade(&output);
        let staging = super::super::own_host_buffer(device, &rig.instance, rig.physical, bytes).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(picture(3).as_ptr().cast::<u8>(), staging.ptr, bytes as usize);
            let cmd = rig.gpu.cmd;
            let fence = rig.gpu.fence;
            let queue = rig.gpu.queue;
            let transfer = |src, dst| {
                device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
                device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::HOST_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)],
                    &[],
                    &[],
                );
                device.cmd_copy_buffer(cmd, src, dst, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }]);
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::HOST_READ)],
                    &[],
                    &[],
                );
                device.end_command_buffer(cmd).unwrap();
                device.reset_fences(&[fence]).unwrap();
                device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence).unwrap();
                device.wait_for_fences(&[fence], true, crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64).unwrap();
                device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
            };
            transfer(staging.buffer, input.raw);
            assert!(evaluate(
                device,
                &rig.instance,
                rig.physical,
                false,
                None,
                (proxy, answer, 65536),
                &mut rig.gpu,
                Slot::Primary,
                &rig.built,
                W,
                H,
                false,
                None,
                &passes,
                1.,
                &neural_forge_protocol::ColourSettings::DEFAULT,
                None,
                &rig.hud,
            ));
            // Readback here belongs only to this assertion, not the production
            // frame path. The production compositor consumes output.raw itself.
            let cmd = rig.gpu.cmd;
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
                &[],
                &[],
            );
            device.cmd_copy_buffer(cmd, output.raw, staging.buffer, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }]);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)],
                &[],
                &[],
            );
            device.end_command_buffer(cmd).unwrap();
            device.reset_fences(&[rig.gpu.fence]).unwrap();
            device.queue_submit(rig.gpu.queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], rig.gpu.fence).unwrap();
            device.wait_for_fences(&[rig.gpu.fence], true, crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64).unwrap();
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
            assert_eq!(std::slice::from_raw_parts(staging.ptr.cast::<u32>(), expected.len()), expected);
            let (thumb, _) = read_summary(&rig.gpu, 0, W, H);
            let first_picture = picture(3);
            let raw = std::slice::from_raw_parts(first_picture.as_ptr().cast::<u8>(), bytes as usize);
            assert_eq!(thumb, post_history::thumbnail(raw, W, H), "GPU thumbnail keeps every integer mean");
            let next = picture(4);
            std::ptr::copy_nonoverlapping(next.as_ptr().cast::<u8>(), staging.ptr, bytes as usize);
            transfer(staging.buffer, input.raw);
            assert!(evaluate(
                device,
                &rig.instance,
                rig.physical,
                false,
                None,
                (proxy, answer, 65536),
                &mut rig.gpu,
                Slot::Primary,
                &rig.built,
                W,
                H,
                false,
                None,
                &passes,
                1.,
                &neural_forge_protocol::ColourSettings::DEFAULT,
                None,
                &rig.hud,
            ));
            transfer(output.raw, staging.buffer);
            assert_eq!(std::slice::from_raw_parts(staging.ptr.cast::<u32>(), expected_moving.len()), expected_moving);
            let next_bytes = std::slice::from_raw_parts(next.as_ptr().cast::<u8>(), bytes as usize);
            let next_thumb = post_history::thumbnail(next_bytes, W, H);
            let b = rig.gpu.slots[0].as_ref().unwrap();
            let moving = *b.summary.as_ref().unwrap().ptr.cast::<u32>().add(next_thumb.len() + 4096) != 0;
            assert_eq!(moving, Hud::moving(&thumb, &next_thumb), "compute keeps the same movement decision on the second moving frame");
            for next in [vec![0xff000000u32; (W * H) as usize], vec![0xffffffff; (W * H) as usize], vec![0xff000000; (W * H) as usize], picture(5)] {
                let expected = reference.frame(&next, &passes);
                std::ptr::copy_nonoverlapping(next.as_ptr().cast::<u8>(), staging.ptr, bytes as usize);
                transfer(staging.buffer, input.raw);
                assert!(evaluate(
                    device,
                    &rig.instance,
                    rig.physical,
                    false,
                    None,
                    (proxy, answer, 65536),
                    &mut rig.gpu,
                    Slot::Primary,
                    &rig.built,
                    W,
                    H,
                    false,
                    None,
                    &passes,
                    1.,
                    &neural_forge_protocol::ColourSettings::DEFAULT,
                    None,
                    &rig.hud
                ));
                transfer(output.raw, staging.buffer);
                assert_eq!(std::slice::from_raw_parts(staging.ptr.cast::<u32>(), expected.len()), expected, "resident history/cut/fade output");
                assert_eq!(
                    std::slice::from_raw_parts(rig.features.ptr, (FW * FH * 64) as usize),
                    std::slice::from_raw_parts(reference.features.ptr, (FW * FH * 64) as usize),
                    "all preprocess lanes, including history and seed, stay exact"
                );
            }
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
            free_slots(device, &mut rig.gpu);
            staging.destroy(device);
            drop(input);
            drop(output);
            assert!(input_lifetime.upgrade().is_none() && output_lifetime.upgrade().is_none(), "the exchange keeps no allocation after close");
            crate::resident_frame::forget(device.handle());
            libc::munmap(guard, 131072);
        }
    }

    /// FNV-1a over the answer's texels and the exact-arithmetic lanes (3 to 15: the noise lanes 0 to 2 go
    /// through log2 and cos, whose last bits differ between Vulkan implementations) of every field pixel.
    fn digest(answer: &[u32], rig: &Rig) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut eat = |v: u32| {
            for b in v.to_le_bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        answer.iter().for_each(|&t| eat(t));
        for y in 0..FH {
            for x in 0..FW {
                rig.lanes(x, y)[3..].iter().for_each(|v| eat(v.to_bits()));
            }
        }
        h
    }

    /// The shipped after-the-upscaler frame (3.7.0, no history), as `NEURAL_FORGE_POST_MOTION=none` must
    /// keep it bit for bit: the answers and lanes of a one-pass and a three-pass frame with the Model tab's
    /// defaults and with an intensity and conditioning, pinned from 3.7.0's shaders.
    /// Once the holds took the network over, this path's buffers are freed between its requests; not while it is the
    /// one running frames. Fails without the release (the buffers stayed until a VRAM guard pause).
    #[test]
    fn the_buffers_go_once_the_holds_take_the_network_over() {
        let Some(mut rig) = Rig::new() else { return };
        let loader = Loader::idle_for_test();
        rig.frame(&picture(1), &[Conditioning::default()]);
        assert!(rig.gpu.slots[Slot::Primary.index()].is_some(), "a frame builds its slot's buffers");
        // This path ran a frame just now; no hold since.
        loader.stamp_for_test(0, 10_000, false);
        assert_eq!(release_idle(&rig.device, &loader, &mut rig.gpu), None);
        assert!(rig.gpu.slots[Slot::Primary.index()].is_some(), "kept while this path runs the frames");
        // A hold asked within the path switch of this path's last frame: the paths may still be trading.
        loader.stamp_for_test(10_500, 10_000, false);
        assert_eq!(release_idle(&rig.device, &loader, &mut rig.gpu), None);
        // A frame of this path running now.
        loader.stamp_for_test(12_000, 10_000, true);
        assert_eq!(release_idle(&rig.device, &loader, &mut rig.gpu), None);
        // The holds asked a second or more after this path's last frame: freed.
        loader.stamp_for_test(11_000, 10_000, false);
        assert!(release_idle(&rig.device, &loader, &mut rig.gpu).is_some_and(|w| w.contains("took the network over")));
        assert!(rig.gpu.slots.iter().all(Option::is_none), "every slot's buffers are freed");
        assert_eq!(release_idle(&rig.device, &loader, &mut rig.gpu), None, "nothing left to free");
        // The next frame builds them again and runs.
        rig.frame(&picture(2), &[Conditioning::default()]);
        assert!(rig.gpu.slots[Slot::Primary.index()].is_some());
    }

    #[test]
    fn the_shipped_frame_stays_bit_for_bit() {
        let Some(mut rig) = Rig::new() else { return };
        rig.write_head(head_pattern(1.0));
        // Style 0: the style operator's exp2 and log2 differ in their last bits between Vulkan implementations.
        let styled = Conditioning { style: 0, intensity: 0.6, local_tone: 0.7, local_structure: 1.3, skin_structure: 0.5, auto_mask: false };
        let mut got = Vec::new();
        for passes in [vec![Conditioning::default()], vec![styled], vec![Conditioning::default(), styled, Conditioning::default()]] {
            for seed in [0, 1] {
                let answer = rig.frame(&picture(seed), &passes);
                got.push(digest(&answer, &rig));
                // The noise lanes: a fixed seed, every frame the same.
                let first = rig.lanes(5, 3);
                let _ = rig.frame(&picture(seed + 7), &passes);
                assert_eq!(rig.lanes(5, 3)[..3], first[..3], "the noise lanes do not change between frames");
                // Lanes 7 to 9 copy the proxy (4 to 6).
                for (x, y) in [(0, 0), (5, 3), (W - 1, H - 1), (FW - 1, FH - 1)] {
                    let l = rig.lanes(x, y);
                    assert_eq!(l[7..10], l[4..7], "no history at ({x}, {y})");
                }
            }
        }
        assert_eq!(got, SHIPPED, "the frame moved");
    }

    /// A varied HDR10 frame (codes over the whole range, every channel its own, the alpha bits varying).
    fn hdr_picture(b_low: bool) -> Vec<u32> {
        use crate::hdr_present::reference::pack;
        (0..W * H).map(|i| pack([(i * 37 + 11) % 1024, (i * 101 + 300) % 1024, (i * 53 + 700) % 1024], i % 4, b_low)).collect()
    }

    /// The 8-bit SDR values (per channel, lowest and highest) single-precision maths may give `word`: the CPU
    /// reference with each channel's BT.709 light moved by 1e-4 of the pixel's brightest BT.2020 channel (the PQ
    /// decode's float error, which the BT.2020 to BT.709 matrix turns into a large one where it subtracts two
    /// bright channels to give a dark one), widened by a code of rounding.
    fn sdr8_bounds(word: u32, b_low: bool, reference: f64) -> ([u8; 3], [u8; 3]) {
        use crate::hdr_present::reference::{linear_2020, mul, shoulder, srgb_oetf, BT2020_TO_BT709};
        let lin = linear_2020(word, b_low);
        let err = 1e-4 * lin.iter().copied().fold(0.0, f64::max);
        let l709 = mul(&BT2020_TO_BT709, lin);
        let code = |l: f64| srgb_oetf(shoulder(l.max(0.0) / reference)) * 255.0;
        (l709.map(|l| (code(l - err).round() as u8).saturating_sub(1)), l709.map(|l| (code(l + err).round() as u8).saturating_add(1)))
    }

    /// An HDR10 frame runs through the passes as its SDR picture: the conversion matches the CPU reference (within a
    /// code of rounding, alpha 255), the answer is the one the picture gets as an 8-bit frame, and an 8-bit frame
    /// after it frees the picture. In both channel orders, and a higher reference white darkens the picture.
    #[test]
    fn an_hdr10_frame_runs_as_its_sdr_picture() {
        use crate::hdr_present::reference::sdr8;
        let one = [Conditioning::default()];
        for b_low in [false, true] {
            let Some(mut rig) = Rig::new() else { return };
            rig.write_head(head_pattern(1.0));
            let words = hdr_picture(b_low);
            let answer = rig.frame_with(&words, &one, Some(Pq10 { b_low, transfer: crate::hdr_present::Transfer::Pq { reference_nits: 203.0 } }));
            let read = |rig: &Rig| -> Vec<u32> {
                let sdr = rig.gpu.slots[0].as_ref().and_then(|b| b.sdr.as_ref()).expect("the picture");
                // SAFETY: host-coherent, sized for the frame; the frame was waited for.
                let bytes = unsafe { std::slice::from_raw_parts(sdr.ptr, (W * H * 4) as usize) };
                bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect()
            };
            let shown = read(&rig);
            let mut off = 0;
            for (i, (&w, &t)) in words.iter().zip(&shown).enumerate() {
                let (want, got) = (sdr8(w, b_low, 203.0), t.to_le_bytes());
                let (lo, hi) = sdr8_bounds(w, b_low, 203.0);
                for c in 0..3 {
                    assert!((lo[c]..=hi[c]).contains(&got[c]), "pixel {i} channel {c}: {} vs the reference's {} ({}..={})", got[c], want[c], lo[c], hi[c]);
                    off += usize::from(got[c] != want[c]);
                }
                assert_eq!(got[3], 255, "alpha");
            }
            assert!(off < words.len() / 10, "{off} channels a code off the reference");
            let Some(mut plain) = Rig::new() else { return };
            plain.write_head(head_pattern(1.0));
            assert_eq!(plain.frame(&shown, &one), answer, "the passes read the picture as they read an 8-bit frame");
            let darker = {
                let _ = rig.frame_with(&words, &one, Some(Pq10 { b_low, transfer: crate::hdr_present::Transfer::Pq { reference_nits: 400.0 } }));
                read(&rig)
            };
            let sum = |p: &[u32]| p.iter().map(|t| t.to_le_bytes()[..3].iter().map(|&v| u64::from(v)).sum::<u64>()).sum::<u64>();
            assert!(sum(&darker) < sum(&shown), "a higher reference white darkens the picture");
            let _ = rig.frame(&picture(0), &one);
            assert!(rig.gpu.slots[0].as_ref().is_some_and(|b| b.sdr.is_none()), "an 8-bit frame frees the picture");
        }
    }

    /// A 10-bit SDR frame (#51) runs through the passes as its 8-bit picture: each code to 8 bits, exactly, alpha 255,
    /// and the answer is the one that picture gets as an 8-bit frame. In both channel orders.
    #[test]
    fn a_10bit_sdr_frame_runs_as_its_8bit_picture() {
        use crate::hdr_present::reference::sdr10_8;
        let one = [Conditioning::default()];
        for b_low in [false, true] {
            let Some(mut rig) = Rig::new() else { return };
            rig.write_head(head_pattern(1.0));
            let words = hdr_picture(b_low);
            let answer = rig.frame_with(&words, &one, Some(Pq10 { b_low, transfer: crate::hdr_present::Transfer::Srgb }));
            let sdr = rig.gpu.slots[0].as_ref().and_then(|b| b.sdr.as_ref()).expect("the picture");
            // SAFETY: host-coherent, sized for the frame; the frame was waited for.
            let bytes = unsafe { std::slice::from_raw_parts(sdr.ptr, (W * H * 4) as usize) };
            let shown: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
            for (i, (&w, &t)) in words.iter().zip(&shown).enumerate() {
                let (want, got) = (sdr10_8(w, b_low), t.to_le_bytes());
                assert_eq!(got[..3], want, "pixel {i}");
                assert_eq!(got[3], 255, "alpha");
            }
            let Some(mut plain) = Rig::new() else { return };
            plain.write_head(head_pattern(1.0));
            assert_eq!(plain.frame(&shown, &one), answer, "the passes read the picture as they read an 8-bit frame");
        }
    }

    /// [`the_shipped_frame_stays_bit_for_bit`]'s digests, from 3.7.0's shaders (commit 140c7a2).
    const SHIPPED: [u64; 6] =
        [0xafea_81f1_9746_c790, 0xbaf4_583a_665d_da89, 0xb04e_20c6_c636_d0f5, 0x1d9c_9395_0c08_6565, 0x80ee_55d5_8453_dfd5, 0x1756_013e_f379_6ca2];

    impl Rig {
        /// A rig whose frames keep a history (`motion`), with the default rejection.
        fn with(motion: Motion) -> Option<Self> {
            let mut rig = Self::new()?;
            rig.gpu.motion = motion;
            rig.gpu.flow = if motion == Motion::Flow { FlowState::Pending } else { FlowState::Off };
            Some(rig)
        }
    }

    /// A head with logit 0: the blend weight is sigmoid(0) x the rig's blend scale 0.5 = 0.25.
    const WEIGHT: f32 = 0.25;

    fn channel(t: u32, c: usize) -> f32 {
        f32::from(t.to_le_bytes()[c]) / 255.0
    }

    /// `picture` with `delta` added to every colour channel inside the rectangle.
    fn changed(base: &[u32], (x0, y0, x1, y1): (u32, u32, u32, u32), delta: u8) -> Vec<u32> {
        base.iter()
            .enumerate()
            .map(|(i, &t)| {
                let (x, y) = (i as u32 % W, i as u32 / W);
                if (x0..x1).contains(&x) && (y0..y1).contains(&y) {
                    let b = t.to_le_bytes();
                    u32::from_le_bytes([b[0].saturating_add(delta), b[1].saturating_add(delta), b[2].saturating_add(delta), b[3]])
                } else {
                    t
                }
            })
            .collect()
    }

    /// The frame `none` answers for `proxy` with `head` (no history: what a reset frame must give).
    fn without_history(proxy: &[u32], head: impl Fn(u32, u32) -> [f32; 4], passes: &[Conditioning]) -> Option<(Vec<u32>, Rig)> {
        let mut rig = Rig::new()?;
        rig.write_head(head);
        let a = rig.frame(proxy, passes);
        Some((a, rig))
    }

    /// `NEURAL_FORGE_POST_MOTION=zero`: a still sequence's second frame blends toward the first frame's
    /// output by the composite's weight; lanes 7 to 9 carry that output (centred).
    #[test]
    fn zero_motion_blends_a_still_frame_toward_the_previous_output() {
        let Some(mut rig) = Rig::with(Motion::Zero) else { return };
        let one = [Conditioning::default()];
        let p = picture(0);
        rig.write_head(head_pattern(1.0));
        let first = rig.frame(&p, &one);
        let l1 = rig.lanes(5, 3);
        assert_eq!(l1[7..10], l1[4..7], "the first frame has no history");
        rig.write_head(head_pattern(-1.0));
        let second = rig.frame(&p, &one);
        let Some((plain, _)) = without_history(&p, head_pattern(-1.0), &one) else { return };
        let mut moved = 0;
        for i in 0..(W * H) as usize {
            for c in 0..3 {
                let expected = plain[i].to_le_bytes()[c] as f32 / 255.0 * (1.0 - WEIGHT) + channel(first[i], c) * WEIGHT;
                assert!((channel(second[i], c) - expected).abs() <= 1.5 / 255.0, "pixel {i} channel {c}: {} against {expected}", channel(second[i], c));
            }
            moved += usize::from(second[i] != plain[i]);
            assert_eq!(second[i] >> 24, p[i] >> 24, "alpha comes back as it was");
        }
        assert!(moved > (W * H) as usize / 2, "the history moved most pixels ({moved})");
        for (x, y) in [(5, 3), (W - 1, H - 1), (17, 11)] {
            let l = rig.lanes(x, y);
            let t = first[(y * W + x) as usize];
            for c in 0..3 {
                let centred = (channel(t, c) - 0.5) * 0.125;
                assert!((l[7 + c] - centred).abs() <= 0.125 / 255.0 + 0.001, "lane {} at ({x}, {y})", 7 + c);
            }
        }
    }

    /// A NaN head (residual and logit) at one pixel, with a history kept (`NEURAL_FORGE_POST_MOTION=zero`): clamp()
    /// of a NaN is undefined, so the composite reads it as 0. The answer there is 0 (alpha kept) and the history
    /// the next frame reads is 0, not NaN, which would reach the network's input lanes frame after frame.
    /// (Lavapipe's clamp() happens to return 0 for a NaN too; the shader no longer relies on it.)
    #[test]
    fn a_nan_head_answers_0_and_never_reaches_the_history() {
        let Some(mut rig) = Rig::with(Motion::Zero) else { return };
        let one = [Conditioning::default()];
        let p = picture(0);
        let pattern = head_pattern(1.0);
        rig.write_head(|x, y| if (x, y) == (5, 3) { [f32::NAN; 4] } else { pattern(x, y) });
        let first = rig.frame(&p, &one);
        let at = (3 * W + 5) as usize;
        assert_eq!(first[at] & 0x00ff_ffff, 0, "a NaN head answers 0");
        assert_eq!(first[at] >> 24, p[at] >> 24, "alpha comes back as it was");
        rig.write_head(head_pattern(-1.0));
        let _ = rig.frame(&p, &one);
        let l = rig.lanes(5, 3);
        for c in 0..3 {
            assert!((l[7 + c] - (0.0 - 0.5) * 0.125).abs() <= 0.001, "history lane {} after a NaN head: {}", 7 + c, l[7 + c]);
        }
    }

    /// A pixel that changed by more than the threshold since the previous frame gets no history (its lanes
    /// and answer are a first frame's); one that changed by less keeps it. The threshold is the setting's.
    #[test]
    fn a_changed_pixel_is_rejected() {
        let one = [Conditioning::default()];
        let p = picture(0);
        let big = (2, 2, 10, 8); // +60 of 255: 0.235
        let small = (20, 10, 30, 20); // +20 of 255: 0.078
        let next = changed(&changed(&p, big, 60), small, 20);
        let Some((plain, _)) = without_history(&next, head_pattern(-1.0), &one) else { return };
        let run = |reject: f32| {
            let mut rig = Rig::with(Motion::Zero).unwrap();
            rig.gpu.reject = reject;
            rig.write_head(head_pattern(1.0));
            rig.frame(&p, &one);
            rig.write_head(head_pattern(-1.0));
            let a = rig.frame(&next, &one);
            (a, rig)
        };
        let at = |x: u32, y: u32| (y * W + x) as usize;
        for (reject, big_kept, small_kept) in [(0.12, false, true), (0.06, false, false), (0.25, true, true)] {
            let (a, rig) = run(reject);
            for (rect, kept) in [(big, big_kept), (small, small_kept)] {
                // x % 7 != 3: the two heads' residuals differ there, so a kept history shows.
                let (x, y) = (rect.0 + 2, rect.1 + 1);
                let l = rig.lanes(x, y);
                if kept {
                    assert_ne!(a[at(x, y)], plain[at(x, y)], "threshold {reject}: kept at ({x}, {y})");
                    assert_ne!(l[7..10], l[4..7]);
                } else {
                    assert_eq!(a[at(x, y)], plain[at(x, y)], "threshold {reject}: rejected at ({x}, {y})");
                    assert_eq!(l[7..10], l[4..7]);
                }
            }
            // Unchanged pixels keep their history.
            assert_ne!(a[at(35, 2)], plain[at(35, 2)], "threshold {reject}: an unchanged pixel");
        }
    }

    /// The cut test resets the whole frame: every pixel answers as a first frame (seed 0, no blend), and the
    /// frame after it has a history again, with seed 1.
    #[test]
    fn a_scene_cut_resets_the_history_and_the_seed() {
        let Some(mut rig) = Rig::with(Motion::Zero) else { return };
        let one = [Conditioning::default()];
        rig.write_head(head_pattern(1.0));
        rig.frame(&picture(0), &one);
        let noise0 = rig.lanes(5, 3);
        rig.frame(&picture(0), &one);
        let noise1 = rig.lanes(5, 3);
        assert_ne!(noise1[..3], noise0[..3], "seed 1");
        // Black (the picture's mean luma is far above 40 of 255). The per-pixel rejection is turned off, to
        // see the cut's own effect.
        rig.gpu.reject = 1.0;
        let cut: Vec<u32> = picture(0).iter().map(|&t| t & 0xff00_0000).collect();
        let a = rig.frame(&cut, &one);
        let Some((plain, reference)) = without_history(&cut, head_pattern(1.0), &one) else { return };
        assert_eq!(a, plain, "the cut frame answers as a first frame");
        assert_eq!(rig.lanes(5, 3), reference.lanes(5, 3), "every lane, the noise's seed 0 included");
        rig.frame(&cut, &one);
        assert_eq!(rig.lanes(5, 3)[..3], noise1[..3], "seed 1 after the cut");
        assert_ne!(rig.lanes(5, 3)[7..10], rig.lanes(5, 3)[4..7], "a history again");
    }

    /// The seed counts frames since the last reset, and a request that did not reach the network (the effect
    /// off) resets it.
    #[test]
    fn the_seed_counts_and_resets() {
        let Some(mut rig) = Rig::with(Motion::Zero) else { return };
        let one = [Conditioning::default()];
        rig.write_head(head_pattern(1.0));
        let mut noise = Vec::new();
        for _ in 0..3 {
            rig.frame(&picture(0), &one);
            noise.push(rig.lanes(5, 3)[..3].to_vec());
        }
        assert!(noise[0] != noise[1] && noise[1] != noise[2] && noise[0] != noise[2], "seeds 0, 1, 2");
        rig.gpu.history[0].skipped();
        rig.frame(&picture(0), &one);
        assert_eq!(rig.lanes(5, 3)[..3], noise[0][..], "seed 0 after the reset");
        assert_eq!(rig.lanes(5, 3)[7..10], rig.lanes(5, 3)[4..7], "and no history");
        rig.frame(&picture(0), &one);
        assert_eq!(rig.lanes(5, 3)[..3], noise[1][..], "seed 1");
        // `none` keeps the shipped fixed seed.
        let Some(mut none) = Rig::new() else { return };
        none.write_head(head_pattern(1.0));
        for _ in 0..3 {
            none.frame(&picture(0), &one);
            assert_eq!(none.lanes(5, 3)[..3], noise[0][..]);
        }
    }

    /// Every pass of a multi-pass frame keeps its own history: the last pass's lanes 7 to 9 carry its own
    /// previous output (the frame's answer), not the first pass's.
    #[test]
    fn every_pass_keeps_its_own_history() {
        let two = [Conditioning::default(), Conditioning::default()];
        let one = [Conditioning::default()];
        let Some(mut rig) = Rig::with(Motion::Zero) else { return };
        rig.write_head(head_pattern(1.0));
        let answer = rig.frame(&picture(0), &two);
        let Some(mut first_pass) = Rig::with(Motion::Zero) else { return };
        first_pass.write_head(head_pattern(1.0));
        let pass1 = first_pass.frame(&picture(0), &one);
        rig.frame(&picture(0), &two);
        let mut differ = 0;
        for (x, y) in (0..W).flat_map(|x| (0..H).map(move |y| (x, y))) {
            let l = rig.lanes(x, y);
            let (own, other) = (answer[(y * W + x) as usize], pass1[(y * W + x) as usize]);
            for c in 0..3 {
                let centred = (channel(own, c) - 0.5) * 0.125;
                assert!((l[7 + c] - centred).abs() <= 0.125 / 255.0 + 0.001, "pass 2's own history at ({x}, {y})");
            }
            differ += usize::from(own != other);
        }
        assert!(differ > (W * H) as usize / 2, "the passes' outputs differ ({differ})");
    }

    /// The S10.5 encoding of a flow vector (x low, y high).
    fn vector(x: f32, y: f32) -> u32 {
        let q = |v: f32| u32::from((v * 32.0).round() as i16 as u16);
        q(x) | (q(y) << 16)
    }

    /// `flow`: the history is reprojected by the optical flow's vectors (a synthetic field through the same
    /// shader path; lavapipe has no optical flow). A pan of 3 pixels with the matching flow keeps every pixel
    /// whose previous position is on screen, reading the first frame's output 3 pixels back; zero motion
    /// rejects them.
    #[test]
    fn the_flow_reprojects_the_history() {
        let one = [Conditioning::default()];
        // Strong horizontal structure, so a 3-pixel shift changes every pixel by far more than 0.12.
        let p: Vec<u32> = (0..W * H)
            .map(|i| {
                let (x, y) = (i % W, i / W);
                let v = (x * 50 + y * 3) % 256;
                v | ((255 - v) << 8) | (((x * 13) % 256) << 16) | (0xff << 24)
            })
            .collect();
        let pan: Vec<u32> = (0..W * H)
            .map(|i| {
                let (x, y) = (i % W, i / W);
                if x >= 3 {
                    p[(y * W + x - 3) as usize]
                } else {
                    p[(y * W) as usize]
                }
            })
            .collect();
        let grid = 4;
        let cells = W.div_ceil(grid) * H.div_ceil(grid);
        let Some(mut flow) = Rig::with(Motion::Flow) else { return };
        flow.gpu.synthetic_flow = Some((grid, vec![vector(-3.0, 0.0); cells as usize]));
        flow.write_head(head_pattern(1.0));
        flow.frame(&p, &one);
        flow.write_head(head_pattern(-1.0));
        let a = flow.frame(&pan, &one);
        // The reference: the same first frame, then still (its lanes 7 to 9 are the first output at each pixel).
        let Some(mut still) = Rig::with(Motion::Zero) else { return };
        still.write_head(head_pattern(1.0));
        still.frame(&p, &one);
        still.write_head(head_pattern(-1.0));
        still.frame(&p, &one);
        let Some((plain, _)) = without_history(&pan, head_pattern(-1.0), &one) else { return };
        for y in 0..H {
            for x in 0..W {
                let l = flow.lanes(x, y);
                if x >= 3 {
                    assert_eq!(l[7..10], still.lanes(x - 3, y)[7..10], "({x}, {y}) reads the output 3 pixels back");
                } else {
                    assert_eq!(l[7..10], l[4..7], "({x}, {y}): its previous position is off screen");
                    assert_eq!(a[(y * W + x) as usize], plain[(y * W + x) as usize]);
                }
            }
        }
        assert_ne!(a[(5 * W + 20) as usize], plain[(5 * W + 20) as usize], "the flow's history blends");
        // Zero motion on the same pan rejects the moved pixels.
        let Some(mut zero) = Rig::with(Motion::Zero) else { return };
        zero.write_head(head_pattern(1.0));
        zero.frame(&p, &one);
        zero.write_head(head_pattern(-1.0));
        let z = zero.frame(&pan, &one);
        assert_eq!(z[(5 * W + 20) as usize], plain[(5 * W + 20) as usize], "zero motion rejects it");
    }

    /// `flow` on a device without the optical flow (lavapipe: no extension, so `create_device` added no
    /// queue) runs as `zero`.
    #[test]
    fn flow_without_the_extension_runs_as_zero_motion() {
        let one = [Conditioning::default()];
        let run = |motion| {
            let mut rig = Rig::with(motion).unwrap();
            rig.write_head(head_pattern(1.0));
            rig.frame(&picture(0), &one);
            rig.write_head(head_pattern(-1.0));
            let a = rig.frame(&picture(0), &one);
            let unavailable = matches!(rig.gpu.flow, FlowState::Unavailable(None));
            (a, unavailable)
        };
        if Rig::new().is_none() {
            return;
        }
        let (flow, unavailable) = run(Motion::Flow);
        assert!(unavailable, "no flow device");
        assert_eq!(flow, run(Motion::Zero).0);
    }

    /// The HUD settings of a test: the detection and the regions (normalised to the test frame).
    fn hud(detect: bool, regions: &[(u32, u32, u32, u32, u32, f32)]) -> neural_forge_protocol::HudSettings {
        let regions = regions
            .iter()
            .map(|&(x, y, w, h, mode, strength)| neural_forge_protocol::HudRegion {
                x: x as f32 / W as f32,
                y: y as f32 / H as f32,
                w: w as f32 / W as f32,
                h: h as f32 / H as f32,
                mode,
                strength,
            })
            .collect();
        neural_forge_protocol::HudSettings { detect, regions }
    }

    /// How far pixel (x, y)'s centre lies outside the rectangle (pixels, Chebyshev; 0 inside), as the shader
    /// measures it.
    fn outside(x: u32, y: u32, (x0, y0, w, h): (u32, u32, u32, u32)) -> f32 {
        let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
        let dx = (x0 as f32 - cx).max(cx - (x0 + w) as f32).max(0.0);
        let dy = (y0 as f32 - cy).max(cy - (y0 + h) as f32).max(0.0);
        dx.max(dy)
    }

    /// HUD regions at present: inside a `keep` rectangle the answer is the frame's own texel exactly (no edit),
    /// inside a `soften` one the edit is scaled by its strength, and outside the feather the answer is the one
    /// without regions bit for bit; with history the rejected history leaves no trace of the previous frame's
    /// edit under the region.
    #[test]
    fn hud_regions_keep_the_edit_off_or_scale_it_and_leave_the_rest() {
        let Some(mut rig) = Rig::new() else { return };
        let one = [Conditioning::default()];
        let p = picture(0);
        rig.write_head(head_pattern(1.0));
        rig.hud = hud(false, &[]);
        let plain = rig.frame(&p, &one);
        let keep = (8, 6, 8, 6);
        let soften = (26, 12, 8, 8);
        rig.hud = hud(
            false,
            &[
                (keep.0, keep.1, keep.2, keep.3, neural_forge_protocol::enums::hud_mode::KEEP, 0.0),
                (soften.0, soften.1, soften.2, soften.3, neural_forge_protocol::enums::hud_mode::SOFTEN, 0.5),
            ],
        );
        let a = rig.frame(&p, &one);
        let feather = Hud::region_feather(H);
        let (mut edited, mut kept, mut softened) = (0, 0, 0);
        for y in 0..H {
            for x in 0..W {
                let i = (y * W + x) as usize;
                let (dk, ds) = (outside(x, y, keep), outside(x, y, soften));
                if dk == 0.0 {
                    assert_eq!(a[i], p[i], "({x}, {y}) inside the keep region: the frame's texel");
                    kept += 1;
                    edited += usize::from(plain[i] != p[i]);
                } else if ds == 0.0 {
                    for c in 0..3 {
                        let (f, e) = (channel(p[i], c), channel(plain[i], c));
                        let want = f + 0.5 * (e - f);
                        assert!((channel(a[i], c) - want).abs() <= 1.0 / 255.0, "({x}, {y}) channel {c} softened: {} against {want}", channel(a[i], c));
                    }
                    softened += usize::from(plain[i] != p[i]);
                } else if dk >= feather && ds >= feather {
                    assert_eq!(a[i], plain[i], "({x}, {y}) outside the feather: unchanged");
                }
            }
        }
        assert_eq!(kept, 48);
        assert!(edited > 24 && softened > 32, "the test's edit reaches into both regions ({edited}, {softened})");
        // With a history the region's pixels never blend toward a history (rejected): the frame after one with
        // another edit answers there as a first frame does.
        let Some(mut hist) = Rig::with(Motion::Zero) else { return };
        hist.hud = rig.hud.clone();
        hist.write_head(head_pattern(-1.0));
        hist.frame(&p, &one);
        hist.write_head(head_pattern(1.0));
        hist.frame(&p, &one);
        for (x, y) in [(10, 8), (12, 9)] {
            let l = hist.lanes(x, y);
            assert_eq!(l[7..10], l[4..7], "({x}, {y}): no history under the region");
        }
        let l = hist.lanes(2, 20);
        assert_ne!(l[7..10], l[4..7], "a history outside it");
    }

    /// A 12x6 block of 2-pixel black and white cells (the HUD's text) over `background`.
    fn with_text(background: &[u32]) -> Vec<u32> {
        background
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                let (x, y) = (i as u32 % W, i as u32 / W);
                if (14..26).contains(&x) && (2..8).contains(&y) {
                    let on = (x / 2 + y / 2) % 2 == 0;
                    (if on { 0x00ff_ffff } else { 0 }) | (t & 0xff00_0000)
                } else {
                    t
                }
            })
            .collect()
    }

    /// The HUD detection: a static, sharp block over a scene that changes everywhere is found after nine
    /// moving frames (none before: a new confidence detects nothing for eight), and from then on gets no edit,
    /// while the scene is answered bit for bit as without the detection. A fully still sequence (sharp edges
    /// everywhere, nothing moving) grows no mask.
    #[test]
    fn the_hud_detection_finds_static_text_over_a_moving_scene_and_not_in_a_still_one() {
        let Some(mut rig) = Rig::new() else { return };
        let Some(mut off) = Rig::new() else { return };
        let one = [Conditioning::default()];
        for r in [&mut rig, &mut off] {
            r.write_head(head_pattern(1.0));
        }
        rig.hud = hud(true, &[]);
        off.hud = hud(false, &[]);
        // Inside the block, away from its edge (the detection needs sharp taps two pixels apart).
        let inner: Vec<(u32, u32)> = (16..24).flat_map(|x| (4..6).map(move |y| (x, y))).collect();
        let far = |x: u32, y: u32| !(11..29).contains(&x) || !(0..11).contains(&y);
        for k in 0..12u32 {
            let p = with_text(&picture(k));
            let a = rig.frame(&p, &one);
            let b = off.frame(&p, &one);
            for y in 0..H {
                for x in 0..W {
                    if far(x, y) {
                        assert_eq!(a[(y * W + x) as usize], b[(y * W + x) as usize], "frame {k}: ({x}, {y}) is scene, answered as without the detection");
                    }
                }
            }
            let held = inner.iter().filter(|&&(x, y)| a[(y * W + x) as usize] == p[(y * W + x) as usize]).count();
            let edited = inner.iter().filter(|&&(x, y)| b[(y * W + x) as usize] != p[(y * W + x) as usize]).count();
            if k < 9 {
                assert_eq!(a, b, "frame {k}: nothing is HUD yet");
            } else {
                assert_eq!(held, inner.len(), "frame {k}: the text gets no edit");
                assert!(edited > inner.len() / 2, "frame {k}: the test's edit reaches the text ({edited})");
            }
        }
        // Still: the same picture over and over.
        let Some(mut still) = Rig::new() else { return };
        still.write_head(head_pattern(1.0));
        still.hud = hud(true, &[]);
        let p = with_text(&picture(3));
        let b = off.frame(&p, &one);
        for k in 0..20 {
            assert_eq!(still.frame(&p, &one), b, "still frame {k}: no mask grows");
        }
    }

    /// One server answers at a time; once it ends, another can take over.
    #[test]
    fn one_server_owns_the_channel_until_it_ends() {
        let owner = Owner::new();
        let first = owner.claim(1).expect("free");
        assert!(owner.claim(2).is_none(), "a second server must not answer too");
        drop(first);
        let second = owner.claim(2).expect("free again after the first ended");
        assert!(owner.claim(1).is_none());
        drop(second);
    }
}
