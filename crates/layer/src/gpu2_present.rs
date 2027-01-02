//! The second GPU shows the frame (docs/NATIVE_BACKEND.md, "The second GPU shows the frame"): with the model on the
//! finished frame and a second GPU (`NEURAL_FORGE_OFFLOAD_GPU`), the setting `second_gpu_present` makes that GPU
//! present the model's output on a swapchain of its own. Each frame crosses to it once and nothing comes back, so
//! the game never waits for an answer; frames the link or the second GPU cannot carry are skipped.
//!
//! A surface takes one swapchain, and a swapchain belongs to one device. The real swapchain is therefore made on the
//! second device, and the game gets a swapchain the layer owns ([`Virtual`]): plain images on the game's device and
//! a handle of the layer's own, which the hooks of every command that names a swapchain answer themselves
//! (`crate::device`). The game's present becomes a hand-off: one copy of the image into host memory on the game's
//! queue, into one of [`SLOTS`] staging slots ([`Ring`]), and the call returns. A presenter thread takes the newest
//! finished slot, uploads it into the real swapchain's next image and presents it through a [`Shower`]: on the second device
//! that is the layer's own finished-frame path (its device has a record of its own, `crate::device`), so the capture,
//! the network, the composition and everything else of that path run there as they do on a game's device.
//!
//! Anything that fails before the swapchain exists leaves the game its own swapchain (the round trip, or the model
//! on its GPU); a failure while it runs makes the game's next acquire or present return `VK_ERROR_OUT_OF_DATE_KHR`,
//! and the swapchain it then creates is a real one ([`Shared::fail`]).

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use ash::vk;
use ash::vk::Handle;

mod upload;

/// One showing slot plus four queued render/copies (the CPU three frames ahead). The virtual-clock pacing test
/// measures the smaller rings too. Two extra 4K slots cost 63.3 MiB of shared host memory at 4 bytes/texel (twice
/// that for per-device staging, or scRGB); a present still never waits for a slot.
pub(crate) const SLOTS: usize = 5;

/// The device commands hooked for it, when a second GPU is asked for (`on`): everything else that names a swapchain.
/// Without `NEURAL_FORGE_OFFLOAD_GPU` none of them is hooked.
pub(crate) fn commands(on: bool) -> &'static [vulkan_layer::LayerVulkanCommand] {
    use vulkan_layer::LayerVulkanCommand as C;
    if on {
        &[
            C::GetSwapchainImagesKhr,
            C::AcquireNextImageKhr,
            C::AcquireNextImage2Khr,
            C::GetSwapchainStatusKhr,
            C::WaitForPresentKhr,
            C::ReleaseSwapchainImagesExt,
            C::SetLatencySleepModeNv,
            C::LatencySleepNv,
            C::SetLatencyMarkerNv,
            C::GetLatencyTimingsNv,
        ]
    } else {
        &[]
    }
}

/// A one-frame window failure keeps its Vulkan result until the retry decision. Only a lost device or a
/// prerequisite that this device cannot supply is final; allocation pressure, WSI changes and bounded waits can
/// pass on a replacement swapchain. SUBOPTIMAL is also returned by successful acquire/present calls.
#[derive(Debug)]
pub(crate) enum WindowError {
    Vulkan(vk::Result),
    Unsupported(&'static str),
}

impl From<vk::Result> for WindowError {
    fn from(result: vk::Result) -> Self {
        Self::Vulkan(result)
    }
}

impl std::fmt::Display for WindowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Vulkan(result) => write!(f, "{result:?}"),
            Self::Unsupported(why) => f.write_str(why),
        }
    }
}

/// Bytes per texel of the swapchain formats that can be handed over; `None` for any other (the game then keeps a
/// swapchain of its own).
pub(crate) fn texel_bytes(format: vk::Format) -> Option<u64> {
    match format {
        vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::B8G8R8A8_SRGB
        | vk::Format::A8B8G8R8_UNORM_PACK32
        | vk::Format::A8B8G8R8_SRGB_PACK32
        | vk::Format::A2B10G10R10_UNORM_PACK32
        | vk::Format::A2R10G10B10_UNORM_PACK32 => Some(4),
        vk::Format::R16G16B16A16_SFLOAT => Some(8),
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The hand-off.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    Free,
    /// Claimed by a present that has not submitted its copy yet.
    Writing,
    /// Holds this frame (its copy submitted, possibly still running; the presenter waits for it).
    Ready(Frame),
    /// The presenter works on it.
    Showing,
}

/// A waiting frame: its slot, the ring's sequence number for it, and the game's present number of the present that
/// copied it (the number the second GPU's present carries as `VK_KHR_present_id`). The number travels with the frame
/// in the slot it was copied into, so the two can never be mixed up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Frame {
    slot: usize,
    seq: u64,
    number: u64,
}

struct RingInner {
    slots: [SlotState; SLOTS],
    /// Ready slots reserved for the presenter's wait-any on their copy fences.
    waiting: [u32; SLOTS],
    next: u64,
    /// The game's presents counted so far (`Ring::count`): the swapchain's first present is `start + 1`.
    presents: u64,
    /// The sequence of the newest frame taken: a finished frame older than it is never shown.
    taken: u64,
    shown: u64,
    skipped: u64,
    closed: bool,
}

/// What the presenter gets from [`Ring::take`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Take {
    /// The newest frame whose copy finished, with the game's present number of the present that copied it.
    Frame(Frame),
    /// Nothing came within the wait.
    Idle,
    Closed,
}

/// The staging slots' states: which the game's present may write, which the presenter shows next. The newest frame
/// whose copy finished wins; only finished older frames count as skipped.
pub(crate) struct Ring {
    inner: Mutex<RingInner>,
    wake: Condvar,
}

impl Ring {
    /// `start`: the game's presents this swapchain's lineage already counted. A recreation carries the count on only
    /// where the game passes its old swapchain as `oldSwapchain` (the new ring starts where the old one stopped); a
    /// game that destroys the old swapchain first gets a fresh count from 1, which Vulkan allows because present ids
    /// belong to one swapchain. A consumer must treat a new swapchain as a new count.
    pub(crate) fn new(start: u64) -> Self {
        Self {
            inner: Mutex::new(RingInner {
                slots: [SlotState::Free; SLOTS],
                waiting: [0; SLOTS],
                next: 1,
                presents: start,
                taken: 0,
                shown: 0,
                skipped: 0,
                closed: false,
            }),
            wake: Condvar::new(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, RingInner> {
        self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// A slot for the present's frame: a free one, else the one holding the oldest waiting frame (that frame is
    /// skipped). `idle(k)`: nothing of slot `k` is still being written by the GPU, so it may be written again; a slot
    /// that is not idle is never given. `None`: no slot, the present's own frame is skipped.
    pub(crate) fn claim(&self, idle: impl Fn(usize) -> bool) -> Option<usize> {
        let mut r = self.lock();
        if r.closed {
            r.skipped += 1;
            return None;
        }
        let free = (0..SLOTS).find(|&k| r.slots[k] == SlotState::Free && r.waiting[k] == 0 && idle(k));
        let pick = free.or_else(|| {
            let oldest = (0..SLOTS)
                .filter_map(|k| if let SlotState::Ready(f) = r.slots[k] { Some((f.seq, k)) } else { None })
                .filter(|&(_, k)| r.waiting[k] == 0 && idle(k))
                .min();
            oldest.map(|(_, k)| k)
        });
        match pick {
            Some(k) => {
                if r.slots[k] != SlotState::Free {
                    r.skipped += 1;
                }
                r.slots[k] = SlotState::Writing;
                Some(k)
            }
            None => {
                r.skipped += 1;
                None
            }
        }
    }

    /// The game's next present number (1 for the first): called once per present the game makes, skipped ones too.
    pub(crate) fn count(&self) -> u64 {
        let mut r = self.lock();
        r.presents += 1;
        r.presents
    }

    /// The claimed slot's copy was submitted: its frame, with the game's present number `number`, waits for the
    /// presenter. Returns its sequence number.
    pub(crate) fn filled(&self, k: usize, number: u64) -> u64 {
        let mut r = self.lock();
        let seq = r.next;
        r.next += 1;
        if r.closed {
            r.slots[k] = SlotState::Free;
            r.skipped += 1;
        } else {
            r.slots[k] = SlotState::Ready(Frame { slot: k, seq, number });
        }
        self.wake.notify_all();
        seq
    }

    /// The claimed slot's copy could not be submitted: free again, the frame skipped.
    pub(crate) fn abandon(&self, k: usize) {
        let mut r = self.lock();
        r.slots[k] = SlotState::Free;
        r.skipped += 1;
    }

    /// The newest finished frame newer than the last one taken; older finished frames are dropped (a frame older than
    /// the last taken would put the screen back in time and lower `VkPresentIdKHR`). With copies in flight returns Idle so
    /// the presenter can wait for any of them through `wait_copies`; with no frames waits up to `wait` for a submit.
    pub(crate) fn take(&self, wait: Duration, mut finished: impl FnMut(usize) -> ash::prelude::VkResult<bool>) -> ash::prelude::VkResult<Take> {
        let mut r = self.lock();
        let deadline = Instant::now() + wait;
        loop {
            if r.closed {
                return Ok(Take::Closed);
            }
            let mut complete = [false; SLOTS];
            // claim marks a slot Writing under this same lock BEFORE resetting its fence. Only Ready fences are
            // queried here, under the lock, so the game's thread cannot be resetting any fence we query.
            for (k, state) in r.slots.iter().enumerate() {
                if matches!(state, SlotState::Ready(_)) {
                    complete[k] = finished(k)?;
                }
            }
            // A frame older than the last one taken is never shown (copies can finish out of order): the screen would go
            // back in time. Its slot is freed at once, or the wait for a finished copy would return for it for ever.
            for (k, done) in complete.iter_mut().enumerate() {
                if *done && matches!(r.slots[k], SlotState::Ready(f) if f.seq < r.taken) {
                    r.slots[k] = SlotState::Free;
                    r.skipped += 1;
                    *done = false;
                }
            }
            // The newest finished frame; the number that went with its pixels travels in the frame itself.
            let newest = (0..SLOTS)
                .filter(|&k| complete[k])
                .filter_map(|k| if let SlotState::Ready(f) = r.slots[k] { Some((f.seq, f)) } else { None })
                .max_by_key(|(seq, _)| *seq);
            if let Some((_, frame)) = newest {
                r.taken = frame.seq;
                for (j, &done) in complete.iter().enumerate() {
                    if j != frame.slot && done {
                        r.slots[j] = SlotState::Free;
                        r.skipped += 1;
                    }
                }
                r.slots[frame.slot] = SlotState::Showing;
                return Ok(Take::Frame(frame));
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() || r.slots.iter().any(|s| matches!(s, SlotState::Ready(_))) {
                return Ok(Take::Idle);
            }
            r = self.wake.wait_timeout(r, left).unwrap_or_else(std::sync::PoisonError::into_inner).0;
        }
    }

    /// Wait for any submitted copy without holding the ring lock. Reservations keep claim from reusing a Ready
    /// slot and resetting its fence until the wait has returned. New presents can still use every other slot.
    fn wait_copies(&self, wait: impl FnOnce(&[usize]) -> ash::prelude::VkResult<()>) -> ash::prelude::VkResult<()> {
        let mut r = self.lock();
        if r.closed {
            return Ok(());
        }
        let slots: Vec<_> = (0..SLOTS).filter(|&k| matches!(r.slots[k], SlotState::Ready(_))).collect();
        for &k in &slots {
            r.waiting[k] += 1;
        }
        drop(r);
        let result = if slots.is_empty() { Ok(()) } else { wait(&slots) };
        let mut r = self.lock();
        for k in slots {
            r.waiting[k] -= 1;
        }
        result
    }

    /// A source selected while uploads were disabled may be returned when the viewer releases
    /// an image during that selection. Preserve its identity and sequence; do not roll time back.
    fn put_back(&self, frame: Frame) {
        let mut r = self.lock();
        if r.closed {
            r.slots[frame.slot] = SlotState::Free;
            r.skipped += 1;
        } else {
            r.slots[frame.slot] = SlotState::Ready(frame);
        }
        self.wake.notify_all();
    }

    /// The presenter is done with slot `k`: its frame was shown, or not (`shown`).
    pub(crate) fn done(&self, k: usize, shown: bool) {
        let mut r = self.lock();
        r.slots[k] = SlotState::Free;
        if shown {
            r.shown += 1;
        } else {
            r.skipped += 1;
        }
    }

    /// No more frames: the presenter ends, presents skip.
    pub(crate) fn close(&self) {
        let mut r = self.lock();
        r.closed = true;
        for k in 0..SLOTS {
            if matches!(r.slots[k], SlotState::Ready(_)) {
                r.slots[k] = SlotState::Free;
                r.skipped += 1;
            }
        }
        self.wake.notify_all();
    }

    /// The game's presents counted so far: what a recreated swapchain's ring starts at.
    pub(crate) fn presents(&self) -> u64 {
        self.lock().presents
    }

    /// Frames shown and skipped so far.
    pub(crate) fn counts(&self) -> (u64, u64) {
        let r = self.lock();
        (r.shown, r.skipped)
    }

    /// The game's presents, frames shown and skipped so far, in one lock: what the Status line's last second
    /// takes its rates from.
    pub(crate) fn tally(&self) -> (u64, u64, u64) {
        let r = self.lock();
        (r.presents, r.shown, r.skipped)
    }
}

/// One of the game's images.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImageState {
    Free,
    /// The game has it (between its acquire and its present).
    Acquired,
    /// Presented: the copy `seq` into slot `slot` may still read it.
    Copying {
        slot: usize,
        seq: u64,
    },
}

/// The image the next acquire gives: the first from `cursor` on that is free or whose copy finished (`copied`).
pub(crate) fn pick_image(images: &[ImageState], cursor: usize, copied: impl Fn(usize, u64) -> bool) -> Option<usize> {
    (0..images.len()).map(|n| (cursor + n) % images.len()).find(|&i| match images[i] {
        ImageState::Free => true,
        ImageState::Acquired => false,
        ImageState::Copying { slot, seq } => copied(slot, seq),
    })
}

/// What a result of the real swapchain (its acquire or present) means for the game's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Shown,
    /// Shown, and the game is told the swapchain no longer matches the surface.
    Suboptimal,
    /// Not shown: the game must recreate the swapchain (the result it is given).
    Stale(vk::Result),
    /// Nothing was acquired in time: this frame is skipped, the next is tried.
    Busy,
    /// The second GPU cannot go on showing frames.
    Failed,
}

pub(crate) fn verdict(result: vk::Result) -> Verdict {
    match result {
        vk::Result::SUCCESS => Verdict::Shown,
        vk::Result::SUBOPTIMAL_KHR => Verdict::Suboptimal,
        vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::ERROR_SURFACE_LOST_KHR | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT => {
            Verdict::Stale(result)
        }
        vk::Result::TIMEOUT | vk::Result::NOT_READY => Verdict::Busy,
        _ => Verdict::Failed,
    }
}

/// [`verdict`] of an error while a frame is shown: only the acquire itself may find the swapchain busy (the frame is
/// skipped and the next tried). Once an image is acquired (`acquired`), a timeout before its present leaves that
/// image unpresented and the acquire's semaphore signalled, which the next acquire may not find: the second GPU
/// cannot go on.
pub(crate) fn frame_verdict(result: vk::Result, acquired: bool) -> Verdict {
    match verdict(result) {
        Verdict::Busy if acquired => Verdict::Failed,
        v => v,
    }
}

/// Why the mode cannot start for a swapchain, known before the second GPU's device is taken for it: the game names
/// an old swapchain (`names_old`) that is not the layer's (`old_is_layers`), so a swapchain of the game's own device
/// has the window, and the second GPU can only take a window from the start.
pub(crate) fn early_refusal(names_old: bool, old_is_layers: bool) -> Option<&'static str> {
    (names_old && !old_is_layers).then_some("the game already has a swapchain of its own on this window; it starts with the next game start")
}

/// The second GPU's side per game device, with what its owner keeps with it (`T`: the device taken for it, given
/// back at the end). The lock is never held while a side is made or torn down: both ask the registry themselves
/// (the second device's record is torn down like any device's, which looks its own handle up here).
pub(crate) struct Hosts<T> {
    all: Mutex<Vec<(vk::Device, Arc<Second>, T)>>,
}

impl<T> Hosts<T> {
    pub(crate) const fn new() -> Self {
        Self { all: Mutex::new(Vec::new()) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<(vk::Device, Arc<Second>, T)>> {
        self.all.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// `game`'s side: the one there is, else the one `make` makes (called unlocked: it may ask the registry). One
    /// thread creates swapchains for a game device at a time, and what `make` takes (the one device
    /// `preupscale::offload` made for the game's) is handed out once, so two sides are never made for one game.
    pub(crate) fn get_or_make(&self, game: vk::Device, make: impl FnOnce() -> Result<(Arc<Second>, T), String>) -> Result<Arc<Second>, String> {
        if let Some(second) = self.lock().iter().find(|(g, _, _)| *g == game).map(|(_, s, _)| s.clone()) {
            return Ok(second);
        }
        let (second, kept) = make()?;
        self.lock().push((game, second.clone(), kept));
        Ok(second)
    }

    /// Whether `device` is the second device of some game's side.
    pub(crate) fn hosts(&self, device: vk::Device) -> bool {
        self.lock().iter().any(|(_, s, _)| s.device.handle() == device)
    }

    /// Takes `game`'s side out, whatever it shows.
    pub(crate) fn take(&self, game: vk::Device) -> Option<(Arc<Second>, T)> {
        let mut all = self.lock();
        let k = all.iter().position(|(g, _, _)| *g == game)?;
        let (_, second, kept) = all.remove(k);
        Some((second, kept))
    }

    /// Takes `game`'s side out if it shows no swapchain (any more): after a refused create or a fall-back its device
    /// must go back to whoever lent it, or nothing else can use the second GPU for the rest of the session.
    /// Called from the game's `vkCreateSwapchainKHR` only, and assumes a single creator: one thread creates swapchains
    /// for a game device at a time (the mode supports one window), so no other create is about to show a swapchain
    /// on the side taken here.
    pub(crate) fn take_if_idle(&self, game: vk::Device) -> Option<(Arc<Second>, T)> {
        let mut all = self.lock();
        let k = all.iter().position(|(g, s, _)| *g == game && !s.busy.load(Ordering::Acquire))?;
        let (_, second, kept) = all.remove(k);
        Some((second, kept))
    }
}

/// What a refusal says while the finished frame's trial keeps the model on the game's GPU (`device`'s `gpu2_wanted`);
/// the line is cleared when the trial gives the model back ([`clear_trial_refusal`]).
pub(crate) const TRIAL_REFUSAL: &str = "the model runs on the game's GPU for the second GPU trial, or stays there after it (it was faster)";

/// A Status line of the trial's refusal ([`TRIAL_REFUSAL`]) was written and not yet cleared.
static TRIAL_LINE: AtomicBool = AtomicBool::new(false);

/// Whether the trial's refusal may be the Status line now: never over another refusal (the real reason, such as the
/// desktop drawing the window on the other GPU, stays). Notes that it is the line from now on.
pub(crate) fn trial_refusal_may_show(current: &str) -> bool {
    let free = current.is_empty() || current.contains(TRIAL_REFUSAL) || current.starts_with("second GPU shows the frames");
    if free {
        TRIAL_LINE.store(true, Ordering::Release);
    }
    free
}

/// Clears the trial's refusal from the Status line, if it is there (the trial no longer keeps the model on the game's
/// GPU). Cheap while it never was written.
pub(crate) fn clear_trial_refusal(header: &neural_forge_protocol::ShmHeader) {
    if TRIAL_LINE.swap(false, Ordering::AcqRel) {
        let line = header.second_gpu_present_line();
        if line.contains(TRIAL_REFUSAL) {
            header.set_second_gpu_present_line("");
        }
    }
}

/// Frames the second GPU delivered with the model's edit since the presenter's last line.
static EDITED: AtomicU64 = AtomicU64::new(0);

/// One delivered frame carries the model's edit (`device`'s shower).
pub(crate) fn note_edited() {
    EDITED.fetch_add(1, Ordering::Relaxed);
}

/// The numbers behind the Status lines over the last second: what the game presented and the presenter showed
/// between the last two lines (over `elapsed`), and the presenter's own time for them -- `work_us` from the upload
/// to the present, with the model where it runs, `copy_us` over `copies` uploads, `wait_us` spent waiting without a finished frame to take, and
/// `pool_full` frames the sink's pool could not take.
#[derive(Clone, Copy, Default)]
pub(crate) struct SecondStats {
    pub elapsed: Duration,
    pub presents: u64,
    pub shown: u64,
    pub work_us: u64,
    pub copy_us: u64,
    pub copies: u64,
    pub wait_us: u64,
    pub pool_full: u64,
    /// Frames that carried the model's edit, of the `shown` ones.
    pub edited: u64,
}

impl SecondStats {
    fn game_fps(&self) -> f64 {
        self.presents as f64 / self.elapsed.as_secs_f64().max(f64::EPSILON)
    }

    fn shown_fps(&self) -> f64 {
        self.shown as f64 / self.elapsed.as_secs_f64().max(f64::EPSILON)
    }

    /// Why the shown rate is clearly below the game's (under four fifths of it), in two or three words, from what
    /// was measured in this second; `None` when no cause is clear.
    fn reason(&self) -> Option<&'static str> {
        let game = self.game_fps();
        if game <= 0.0 || self.shown_fps() * 5.0 >= game * 4.0 {
            return None;
        }
        if self.pool_full > 0 {
            return Some("the viewer is slow");
        }
        if self.wait_us > self.work_us && u128::from(self.wait_us) * 10 >= self.elapsed.as_micros() {
            return Some("waiting for the game's GPU");
        }
        if self.shown > 0 && self.work_us as f64 / self.shown as f64 >= 0.8 * 1_000_000.0 / game {
            return Some("the second GPU is the limit");
        }
        None
    }
}

/// The Status tab's line while the second GPU shows the frames (`ShmHeader::second_gpu_present_line`): the rates of
/// the last second, not the totals since the start, and the reason when the shown rate is clearly below the game's.
pub(crate) fn showing_line(gpu: &str, s: &SecondStats) -> String {
    const HEAD: &str = "second GPU shows the frames: ";
    let mut tail = format!("; game {:.0} fps, shown {:.0} fps", s.game_fps(), s.shown_fps());
    if s.shown > 0 {
        tail += &format!(", {:.1} ms a frame there", s.work_us as f64 / s.shown as f64 / 1000.0);
        if s.copies > 0 {
            tail += &format!(", copy {:.1} ms", s.copy_us as f64 / s.copies as f64 / 1000.0);
        }
        tail += &format!(", waiting {:.1} ms", s.wait_us as f64 / s.shown as f64 / 1000.0);
        if let Some(why) = s.reason() {
            tail += &format!(", {why}");
        }
    }
    // The line must not be cut by the channel: the GPU name gives up the room the numbers and the reason take.
    let room = (neural_forge_protocol::REASON_BYTES - 1).saturating_sub(HEAD.len() + tail.len());
    let mut end = gpu.len().min(room);
    while !gpu.is_char_boundary(end) {
        end -= 1;
    }
    format!("{HEAD}{}{tail}", &gpu[..end])
}

/// The Status line while a viewer receives the frames: the game's and the sent rates over the last second.
pub(crate) fn viewer_line(s: &SecondStats) -> String {
    let why = s.reason().map(|w| format!(", {w}")).unwrap_or_default();
    let edited = s.edited as f64 / s.elapsed.as_secs_f64().max(f64::EPSILON);
    format!("sent to the viewer: game {:.0} fps, sent {:.0} fps, {edited:.0} with the model{why}", s.game_fps(), s.shown_fps())
}

/// The totals since the swapchain started, for the log line every 3600 shown frames (the Status line's rates cover
/// the last second only, which says nothing after a loading screen for the log's reader).
pub(crate) fn totals_line(gpu: &str, shown: u64, skipped: u64, copy_ms: f64) -> String {
    let total = shown + skipped;
    let pct = if total == 0 { 0.0 } else { skipped as f64 * 100.0 / total as f64 };
    format!("second GPU shows the frames: {gpu}; {shown} shown, {skipped} skipped ({pct:.0}%), copy {copy_ms:.1} ms")
}

/// The line when it does not (the frames come back to the game's GPU, or the model runs there).
pub(crate) fn not_showing_line(why: &str) -> String {
    const HEAD: &str = "second GPU does not show the frames: ";
    let room = neural_forge_protocol::REASON_BYTES - 1 - HEAD.len();
    let mut end = why.len().min(room);
    while !why.is_char_boundary(end) {
        end -= 1;
    }
    format!("{HEAD}{}", &why[..end])
}

// ---------------------------------------------------------------------------------------------------------------
// The second device's side.

/// Presents on the second device: the layer's finished-frame path there (`crate::device`), a plain present in tests.
pub(crate) trait Shower: Send + Sync {
    /// # Safety
    /// `info` is a valid create info for the shower's device.
    unsafe fn create_swapchain(&self, info: &vk::SwapchainCreateInfoKHR) -> ash::prelude::VkResult<vk::SwapchainKHR>;
    /// The finished-frame sink's target: `handle` (the layer's own, [`register_pool`]) stands for `pool`'s images from
    /// now on, and the finished-frame path works on them as it does on a real swapchain. No driver swapchain exists.
    ///
    /// # Safety
    /// `info` is a valid create info for the shower's device, `handle` is not in use by another thread.
    unsafe fn create_pool(&self, pool: &Arc<Mutex<crate::gpu2_sink::Pool>>, handle: vk::SwapchainKHR, info: &vk::SwapchainCreateInfoKHR);
    /// # Safety
    /// `queue` is the second device's present queue, used by this thread only; `info` is valid, for one swapchain.
    /// `steady`: the game renders steadily ([`Shared::game_present`]), so the model may work on this frame.
    unsafe fn present(&self, queue: vk::Queue, info: &vk::PresentInfoKHR, steady: bool) -> vk::Result;
    /// # Safety
    /// Nothing of `swapchain` is in use.
    unsafe fn destroy_swapchain(&self, swapchain: vk::SwapchainKHR);
    /// # Safety
    /// `swapchain` is the shower's own, not in use by another thread.
    unsafe fn set_hdr_metadata(&self, swapchain: vk::SwapchainKHR, metadata: &vk::HdrMetadataEXT);
    /// Gives back what the shower keeps on the second device for the delivery of a finished frame, once no delivery is
    /// pending. Called between two generations of a shown swapchain; the next delivery makes it again.
    ///
    /// # Safety
    /// `device` is the second device and the presenter that delivered on it was joined.
    unsafe fn free_delivery_commands(&self, device: &ash::Device);
    /// Whether the finished-frame path would work on a frame of `swapchain` now, as far as the game's steadiness goes.
    #[cfg(test)]
    fn engages(&self, _swapchain: vk::SwapchainKHR) -> bool {
        false
    }
}

/// `VK_KHR_surface`'s queries, from the next layer's `vkGetInstanceProcAddr`.
#[derive(Clone, Copy)]
pub(crate) struct SurfaceFns {
    pub support: vk::PFN_vkGetPhysicalDeviceSurfaceSupportKHR,
    pub caps: vk::PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR,
    pub formats: vk::PFN_vkGetPhysicalDeviceSurfaceFormatsKHR,
    pub modes: vk::PFN_vkGetPhysicalDeviceSurfacePresentModesKHR,
}

impl SurfaceFns {
    /// # Safety
    /// `gipa` is a `vkGetInstanceProcAddr` that serves `instance`.
    pub(crate) unsafe fn load(gipa: vk::PFN_vkGetInstanceProcAddr, instance: vk::Instance) -> Option<Self> {
        // SAFETY: as the contract; each name matches the PFN type it is cast to.
        unsafe {
            Some(Self {
                support: std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkGetPhysicalDeviceSurfaceSupportKHR>(gipa(
                    instance,
                    c"vkGetPhysicalDeviceSurfaceSupportKHR".as_ptr(),
                )?),
                caps: std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>(gipa(
                    instance,
                    c"vkGetPhysicalDeviceSurfaceCapabilitiesKHR".as_ptr(),
                )?),
                formats: std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkGetPhysicalDeviceSurfaceFormatsKHR>(gipa(
                    instance,
                    c"vkGetPhysicalDeviceSurfaceFormatsKHR".as_ptr(),
                )?),
                modes: std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkGetPhysicalDeviceSurfacePresentModesKHR>(gipa(
                    instance,
                    c"vkGetPhysicalDeviceSurfacePresentModesKHR".as_ptr(),
                )?),
            })
        }
    }
}

/// The second device, as the hand-off uses it.
pub(crate) struct Second {
    pub device: ash::Device,
    pub instance: ash::Instance,
    pub physical: vk::PhysicalDevice,
    /// Its present queue: the presenter thread's alone while a swapchain is shown.
    pub queue: vk::Queue,
    pub family: u32,
    pub upload: Option<crate::gpu2_copy::Queue>,
    pub surface: SurfaceFns,
    pub shower: Box<dyn Shower>,
    /// For the Status tab and the log.
    pub name: String,
    /// `VK_EXT_external_memory_host` is enabled on it: the staging can be host memory both devices import.
    pub import: bool,
    /// `VK_KHR_present_id` is enabled on it with its feature: its presents carry the game's present number
    /// (`present_loop`), so a program below the layer can tell which game frame a shown frame came from.
    pub present_id: bool,
    /// The frames go to a finished-frame sink's [`crate::gpu2_sink::Pool`] instead of a real swapchain: no surface query,
    /// no acquire and no present reaches the driver.
    sink: bool,
    /// The sink's connection to its consumer, when the sink is on: driven by the presenter thread, and kept across
    /// swapchains (a resize retires the generation, it does not end the session).
    session: Mutex<Option<Arc<Mutex<crate::gpu2_sink::Session>>>>,
    /// The sink's pool does not need the GPU to export timelines (the test rig's lavapipe device cannot): the
    /// production path always asks [`crate::gpu2_sink::Pool::new`], which refuses such a GPU.
    #[cfg(test)]
    sink_no_export: bool,
    /// The test's injected failure of the presenter's upload: its submit is refused.
    fail_upload: AtomicBool,
    /// A swapchain of the game is being shown on it (one at a time: its queue is one presenter's).
    busy: AtomicBool,
    /// Why it stopped showing frames, for the session.
    failed: Mutex<Option<String>>,
    /// Where the Status line goes (the channel's header), once the channel is open.
    pub header: Option<&'static neural_forge_protocol::ShmHeader>,
}

// SAFETY: handles and function pointers; the queue is used by one thread at a time (`busy`).
unsafe impl Send for Second {}
unsafe impl Sync for Second {}

impl Second {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: ash::Device,
        instance: ash::Instance,
        physical: vk::PhysicalDevice,
        queue: vk::Queue,
        family: u32,
        surface: SurfaceFns,
        shower: Box<dyn Shower>,
        name: String,
        import: bool,
        present_id: bool,
        sink: bool,
        header: Option<&'static neural_forge_protocol::ShmHeader>,
    ) -> Self {
        Self {
            device,
            instance,
            physical,
            queue,
            family,
            upload: None,
            surface,
            shower,
            name,
            import,
            present_id,
            sink,
            session: Mutex::new(None),
            #[cfg(test)]
            sink_no_export: false,
            fail_upload: AtomicBool::new(false),
            busy: AtomicBool::new(false),
            failed: Mutex::new(None),
            header,
        }
    }

    /// The sink's session, when the sink is on and a swapchain has been made: the presenter thread pumps it, and the
    /// frame path reads `ready` from it.
    pub(crate) fn sink_session(&self) -> Option<Arc<Mutex<crate::gpu2_sink::Session>>> {
        self.session.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    /// The game's end for the sink: END to the consumer and the pools destroyed, once every presenter is joined.
    pub(crate) fn shutdown(&self) {
        let Some(session) = self.sink_session() else { return };
        session.lock().unwrap_or_else(std::sync::PoisonError::into_inner).shutdown();
    }

    /// Why the second GPU stopped showing frames this session, if it did.
    pub(crate) fn failed(&self) -> Option<String> {
        self.failed.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    fn publish(&self, line: &str) {
        if let Some(h) = self.header {
            if h.second_gpu_present_line() != line {
                h.set_second_gpu_present_line(line);
            }
        }
    }

    /// The real swapchain for the game's `info`, replacing `old` (retired by the call, not destroyed): the game's
    /// format, colour space, extent, transform and alpha, its present mode where the second GPU has it (else FIFO),
    /// with the usage the upload and the finished-frame path need.
    ///
    /// # Safety
    /// `info` is the game's valid create info; `old` is null or a swapchain of this device not in use.
    unsafe fn create_swapchain(
        &self,
        info: &vk::SwapchainCreateInfoKHR,
        old: vk::SwapchainKHR,
    ) -> Result<(vk::SwapchainKHR, Vec<vk::Image>, vk::PresentModeKHR), String> {
        // The finished-frame sink: nothing of the window is queried (there is no window to present to), the frames go
        // into the pool's images under a handle of the layer's own.
        if self.sink {
            let generation = POOL_GENERATION.fetch_add(1, Ordering::Relaxed);
            // The session's budget, not the texel count: drivers align image memory, so the actual allocations run
            // above three times the texel bytes and a texel-priced budget refuses every real pool.
            let budget = crate::gpu2_sink::BUDGET;
            #[cfg(test)]
            let pool = if self.sink_no_export {
                crate::gpu2_sink::Pool::new_without_export(
                    &self.device,
                    &self.instance,
                    self.physical,
                    self.family,
                    self.queue,
                    info.image_extent,
                    info.image_format,
                    generation,
                    budget,
                )
            } else {
                crate::gpu2_sink::Pool::new(
                    &self.device,
                    &self.instance,
                    self.physical,
                    self.family,
                    self.queue,
                    info.image_extent,
                    info.image_format,
                    generation,
                    budget,
                )
            };
            #[cfg(not(test))]
            let pool = crate::gpu2_sink::Pool::new(
                &self.device,
                &self.instance,
                self.physical,
                self.family,
                self.queue,
                info.image_extent,
                info.image_format,
                generation,
                budget,
            );
            let pool = pool.map_err(|why| format!("the sink's pool could not be made ({why})"))?;
            let pool = Arc::new(Mutex::new(pool));
            let images = pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner).images();
            let handle = register_pool(pool.clone());
            // SAFETY: as the contract.
            unsafe { self.shower.create_pool(&pool, handle, info) };
            // The session outlives the swapchain: a resize retires the generation and CONFIGs a higher one, it does
            // not end the connection. A generation the budget cannot hold leaves the sink paused until one is freed.
            let mut session = self.session.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            match session.as_mut() {
                None => {
                    let (device_uuid, driver_uuid) = unsafe { crate::gpu2_sink::uuids(&self.instance, self.physical) };
                    let maker = {
                        let (device, instance, physical, family, queue) = (self.device.clone(), self.instance.clone(), self.physical, self.family, self.queue);
                        #[cfg(test)]
                        let export = pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner).timeline_export;
                        // The extent and format come from the session (the live swapchain's), not from the first
                        // swapchain: a resize followed by a reconnect must not make the old size.
                        move |generation: u64, extent: vk::Extent2D, format: vk::Format| {
                            // A GPU that cannot export timelines only happens in the test rig (production asks
                            // `Pool::new`, which refuses such a GPU), and there the pool is made without it.
                            #[cfg(test)]
                            let made = if export {
                                crate::gpu2_sink::Pool::new(&device, &instance, physical, family, queue, extent, format, generation, budget)
                            } else {
                                crate::gpu2_sink::Pool::new_without_export(&device, &instance, physical, family, queue, extent, format, generation, budget)
                            };
                            #[cfg(not(test))]
                            let made = crate::gpu2_sink::Pool::new(&device, &instance, physical, family, queue, extent, format, generation, budget);
                            made.map(|p| Arc::new(Mutex::new(p)))
                        }
                    };
                    let path = crate::gpu2_sink::sink_path().expect("the sink is on");
                    *session = Some(Arc::new(Mutex::new(crate::gpu2_sink::Session::new(path, device_uuid, driver_uuid, pool.clone(), maker))));
                }
                Some(session) => {
                    // A generation that cannot take the new pool pauses the session (frames are dropped before the
                    // upload) until the retired generation is gone; the presenter adopts the session's live pool
                    // (None while paused) after every pump.
                    if let Err(why) = session.lock().unwrap_or_else(std::sync::PoisonError::into_inner).replace(pool) {
                        crate::log!("[present2] the sink's resize failed: {why}");
                    }
                }
            }
            return Ok((handle, images.to_vec(), vk::PresentModeKHR::FIFO));
        }
        let s = &self.surface;
        let mut supported = vk::FALSE;
        // SAFETY: the instance's own physical device and the game's surface (an instance object).
        let r = unsafe { (s.support)(self.physical, self.family, info.surface, &mut supported) };
        if r != vk::Result::SUCCESS || supported == vk::FALSE {
            // SAFETY: the instance's own physical devices and the game's surface.
            let presenters = unsafe { self.presenters(info.surface) };
            return Err(cannot_present(&self.name, &presenters));
        }
        let mut caps = vk::SurfaceCapabilitiesKHR::default();
        // SAFETY: as above.
        let r = unsafe { (s.caps)(self.physical, info.surface, &mut caps) };
        if r != vk::Result::SUCCESS {
            return Err(format!("the surface's capabilities on the second GPU could not be read ({r:?})"));
        }
        // SAFETY: the two-call enumeration of each query.
        let formats = unsafe { enumerate(|n, p| (s.formats)(self.physical, info.surface, n, p)) };
        if !formats.iter().any(|f| f.format == info.image_format && f.color_space == info.image_color_space) {
            return Err(format!("the second GPU does not offer {:?} with {:?} on this surface", info.image_format, info.image_color_space));
        }
        // SAFETY: as above.
        let modes = unsafe { enumerate(|n, p| (s.modes)(self.physical, info.surface, n, p)) };
        let mode = if modes.contains(&info.present_mode) { info.present_mode } else { vk::PresentModeKHR::FIFO };
        let usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        if !caps.supported_usage_flags.contains(usage) {
            return Err("the surface on the second GPU cannot be copied into".into());
        }
        let mut count = info.min_image_count.max(caps.min_image_count);
        if caps.max_image_count != 0 {
            count = count.min(caps.max_image_count);
        }
        let transform = if caps.supported_transforms.contains(info.pre_transform) { info.pre_transform } else { caps.current_transform };
        let alpha = if caps.supported_composite_alpha.contains(info.composite_alpha) {
            info.composite_alpha
        } else if caps.supported_composite_alpha.contains(vk::CompositeAlphaFlagsKHR::OPAQUE) {
            vk::CompositeAlphaFlagsKHR::OPAQUE
        } else {
            vk::CompositeAlphaFlagsKHR::INHERIT
        };
        // Nothing of the game's chain or flags: they are for its device (format lists, present-mode lists, full-screen
        // info), and the finished-frame path only takes a swapchain without them.
        let ci = vk::SwapchainCreateInfoKHR::default()
            .surface(info.surface)
            .min_image_count(count)
            .image_format(info.image_format)
            .image_color_space(info.image_color_space)
            .image_extent(info.image_extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(transform)
            .composite_alpha(alpha)
            .present_mode(mode)
            .clipped(info.clipped != vk::FALSE)
            .old_swapchain(old);
        // SAFETY: a valid create info for the shower's device.
        let sc = unsafe { self.shower.create_swapchain(&ci) }.map_err(|e| format!("creating the swapchain on the second GPU failed ({e:?})"))?;
        let fns = ash::khr::swapchain::Device::new(&self.instance, &self.device);
        // SAFETY: the swapchain just made.
        match unsafe { fns.get_swapchain_images(sc) } {
            Ok(images) if !images.is_empty() => Ok((sc, images, mode)),
            other => {
                // SAFETY: just made, nothing of it used.
                unsafe { self.shower.destroy_swapchain(sc) };
                Err(format!("the second GPU's swapchain has no images ({:?})", other.err()))
            }
        }
    }
}

impl Second {
    /// The names of the instance's GPUs that may present to `surface` (any queue family): the GPU the desktop draws
    /// the window on, for [`cannot_present`].
    ///
    /// # Safety
    /// `surface` is a live surface of the instance.
    unsafe fn presenters(&self, surface: vk::SurfaceKHR) -> Vec<String> {
        let families = |p: vk::PhysicalDevice| {
            // SAFETY: the instance's own physical device.
            unsafe { self.instance.get_physical_device_queue_family_properties(p) }.len() as u32
        };
        let support = |p: vk::PhysicalDevice, f: u32| {
            let mut yes = vk::FALSE;
            // SAFETY: the instance's own physical device and the game's live surface.
            unsafe { (self.surface.support)(p, f, surface, &mut yes) == vk::Result::SUCCESS && yes == vk::TRUE }
        };
        can_present(&crate::preupscale::offload::gpus(self.instance.handle()), self.physical, families, support)
    }
}

/// The names of `gpus` (the instance's real GPUs, `offload::gpus`) other than `own` with a queue family that `support`
/// says may present: [`Second::presenters`].
fn can_present(
    gpus: &[(vk::PhysicalDevice, String)],
    own: vk::PhysicalDevice,
    families: impl Fn(vk::PhysicalDevice) -> u32,
    support: impl Fn(vk::PhysicalDevice, u32) -> bool,
) -> Vec<String> {
    gpus.iter().filter(|(p, _)| *p != own && (0..families(*p)).any(|f| support(*p, f))).map(|(_, n)| n.clone()).collect()
}

/// Why the second GPU (`gpu`) cannot show the game's window, with what to do, in the user's words: `presenters` are
/// the GPUs that can ([`Second::presenters`]). On Linux the window's server decides: an X11 window (Xwayland under a
/// Wayland desktop) can only be presented to from the GPU the desktop itself renders on (KDE's KWin: its first DRM
/// device; #63's 4090 and 5080: the 4090 presented where the 5080 could not, with the monitor on the 5080), whichever
/// card the monitor is plugged into. The first words are what the Status line keeps. It names no desktop setting:
/// moving KWin's rendering (`KWIN_DRM_DEVICES`) did not make the mode work on #63's machine and moves all of the
/// desktop's drawing, so that step is the user guide's, as an option with its warning.
pub(crate) fn cannot_present(gpu: &str, presenters: &[String]) -> String {
    match presenters {
        [] => format!("{gpu} cannot present to the game's window, and no other GPU says it can (is the monitor plugged into it?)"),
        some => format!(
            "the desktop draws the game's window on {}, so {gpu} cannot present to it: this mode needs the desktop to draw the window on {gpu} (the user guide's second GPU steps say what can be tried)",
            some.join(", ")
        ),
    }
}

/// A two-call enumeration.
unsafe fn enumerate<T: Default + Clone>(f: impl Fn(*mut u32, *mut T) -> vk::Result) -> Vec<T> {
    let mut n = 0u32;
    if f(&mut n, std::ptr::null_mut()) != vk::Result::SUCCESS || n == 0 {
        return Vec::new();
    }
    let mut out = vec![T::default(); n as usize];
    let r = f(&mut n, out.as_mut_ptr());
    if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
        return Vec::new();
    }
    out.truncate(n as usize);
    out
}

fn memory_type(props: &vk::PhysicalDeviceMemoryProperties, bits: u32, want: &[vk::MemoryPropertyFlags]) -> Option<u32> {
    want.iter().find_map(|&w| (0..props.memory_type_count).find(|&i| bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(w)))
}

/// A mapped host-visible buffer.
struct Stage {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
}

impl Stage {
    /// # Safety
    /// `physical` is `device`'s.
    unsafe fn new(
        device: &ash::Device,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        bytes: u64,
        usage: vk::BufferUsageFlags,
        cached: bool,
    ) -> Result<Self, String> {
        // SAFETY: valid create infos; everything made is destroyed on failure.
        unsafe {
            let buffer = device
                .create_buffer(&vk::BufferCreateInfo::default().size(bytes).usage(usage), None)
                .map_err(|e| format!("a staging buffer failed ({e:?})"))?;
            let reqs = device.get_buffer_memory_requirements(buffer);
            let props = instance.get_physical_device_memory_properties(physical);
            let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let want = if cached { vec![hv | vk::MemoryPropertyFlags::HOST_CACHED, hv] } else { vec![hv] };
            let made = memory_type(&props, reqs.memory_type_bits, &want)
                .ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)
                .and_then(|t| device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(t), None));
            let memory = match made {
                Ok(m) => m,
                Err(e) => {
                    device.destroy_buffer(buffer, None);
                    return Err(format!("staging memory failed ({e:?})"));
                }
            };
            let mapped = device.bind_buffer_memory(buffer, memory, 0).and_then(|()| device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()));
            match mapped {
                Ok(p) => Ok(Self { buffer, memory, ptr: p.cast() }),
                Err(e) => {
                    device.destroy_buffer(buffer, None);
                    device.free_memory(memory, None);
                    Err(format!("mapping staging memory failed ({e:?})"))
                }
            }
        }
    }

    /// # Safety
    /// Nothing submitted still uses it.
    unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: as the contract (freeing the memory unmaps it).
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// Host memory for one staging slot that both devices import (`VK_EXT_external_memory_host`): the game's GPU writes
/// the frame into it and the second GPU reads it from there, with no copy by the CPU.
struct Pages {
    ptr: *mut u8,
    len: usize,
}

impl Pages {
    fn new(len: usize) -> Option<Self> {
        // SAFETY: an anonymous private mapping of `len` bytes (page-aligned by the kernel).
        let ptr = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
        (ptr != libc::MAP_FAILED).then_some(Self { ptr: ptr.cast(), len })
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        // SAFETY: this mapping, made by `new`; every buffer imported from it was destroyed (or it was leaked instead).
        unsafe { libc::munmap(self.ptr.cast(), self.len) };
    }
}

/// One slot's staging on both devices from the same host pages, where both import host memory: the game's side, the
/// second device's and the pages. `None`: this slot is staged in a buffer per device and copied by the presenter.
///
/// # Safety
/// Both devices are live and have `VK_EXT_external_memory_host` enabled.
unsafe fn shared_stage(game: &GameDevice, second: &Second, bytes: u64) -> Option<(Stage, Stage, Pages)> {
    let a = crate::capture::min_imported_host_pointer_alignment(game.instance, game.physical)?;
    let b = crate::capture::min_imported_host_pointer_alignment(&second.instance, second.physical)?;
    let align = a.max(b).max(4096);
    let len = bytes.div_ceil(align) * align;
    let pages = Pages::new(len as usize)?;
    // SAFETY: the pages are `len` bytes, aligned to both devices' import alignment, and outlive both buffers.
    unsafe {
        let (buffer, memory) =
            crate::capture::import_host_buffer(game.device, game.instance, game.physical, pages.ptr, len, vk::BufferUsageFlags::TRANSFER_DST)?;
        let ours = Stage { buffer, memory, ptr: pages.ptr };
        match crate::capture::import_host_buffer(&second.device, &second.instance, second.physical, pages.ptr, len, vk::BufferUsageFlags::TRANSFER_SRC) {
            Some((buffer, memory)) => Some((ours, Stage { buffer, memory, ptr: pages.ptr }, pages)),
            None => {
                ours.destroy(game.device);
                None
            }
        }
    }
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }
}

fn layout_barrier(image: vk::Image, old: vk::ImageLayout, new: vk::ImageLayout, src: vk::AccessFlags, dst: vk::AccessFlags) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .image(image)
        .old_layout(old)
        .new_layout(new)
        .src_access_mask(src)
        .dst_access_mask(dst)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .subresource_range(color_range())
}

fn whole(extent: vk::Extent2D) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
        .image_extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
}

/// What the game's side and the presenter share.
pub(crate) struct Shared {
    /// What the game's presents return (a `vk::Result`): success, or what the real swapchain last said.
    status: AtomicI32,
    /// The copies' time (µs) and count since the last line: host copy and upload to the second GPU.
    copy_us: AtomicU64,
    copies: AtomicU64,
    /// The last copy time published (µs).
    last_copy_us: AtomicU64,
    /// The presenter's time (µs) from the upload to the present, since the last line.
    work_us: AtomicU64,
    /// The presenter's time (µs) without a finished frame to take, since the last line.
    wait_us: AtomicU64,
    /// Frames the sink's pool could not take, since the last line.
    pool_full: AtomicU64,
    hdr: Mutex<Option<Metadata>>,
    /// The game's window, where a viewer gets the frames ([`Virtual::window_check_due`]).
    window: Mutex<Window>,
    /// The game's warm-up, timed at its presents ([`Shared::game_present`]), and its last answer.
    warmup: Mutex<crate::swapchain::Warmup>,
    steady: AtomicBool,
    /// A test's time of the game's next present.
    #[cfg(test)]
    now: Mutex<Option<Instant>>,
    /// Test rendezvous after all notifications of the preceding frame have finished.
    #[cfg(test)]
    passes: AtomicU64,
}

/// The size of the game's window when it was last asked for, and as first seen.
#[derive(Default)]
struct Window {
    asked: Option<Instant>,
    first: Option<vk::Extent2D>,
}

struct Metadata(vk::HdrMetadataEXT<'static>);
// SAFETY: plain numbers; its chain pointer is null.
unsafe impl Send for Metadata {}

impl Shared {
    fn new() -> Self {
        Self {
            status: AtomicI32::new(vk::Result::SUCCESS.as_raw()),
            copy_us: AtomicU64::new(0),
            copies: AtomicU64::new(0),
            last_copy_us: AtomicU64::new(0),
            work_us: AtomicU64::new(0),
            wait_us: AtomicU64::new(0),
            pool_full: AtomicU64::new(0),
            hdr: Mutex::new(None),
            window: Mutex::default(),
            warmup: Mutex::default(),
            steady: AtomicBool::new(false),
            #[cfg(test)]
            now: Mutex::new(None),
            #[cfg(test)]
            passes: AtomicU64::new(0),
        }
    }

    /// The game's window is `extent` large now. Another size than at the swapchain's start is said as a driver says it
    /// (`VK_SUBOPTIMAL_KHR`: the frames still go out), so the game makes a swapchain of the new size. A surface
    /// without a size of its own (Wayland) or a minimised window says nothing.
    fn note_window(&self, extent: vk::Extent2D) {
        if extent.width == u32::MAX || extent.height == u32::MAX || extent.width == 0 || extent.height == 0 {
            return;
        }
        let first = *self.window.lock().unwrap_or_else(std::sync::PoisonError::into_inner).first.get_or_insert(extent);
        if first != extent {
            self.note(vk::Result::SUBOPTIMAL_KHR);
        }
    }

    /// One present of the game: whether it renders steadily (`swapchain::Warmup`) is judged here and not where the
    /// second device presents. That one sees the frames a viewer had room for: a viewer that pauses (one that saves
    /// a picture a second, say) would look like a game that loads, and the model would never start. The game's
    /// presents never wait for the layer here, so none of its time is the layer's.
    fn game_present(&self) {
        let now = Instant::now();
        #[cfg(test)]
        let now = self.now.lock().unwrap().unwrap_or(now);
        let steady = self.warmup.lock().unwrap_or_else(std::sync::PoisonError::into_inner).on_present(now, Duration::ZERO);
        self.steady.store(steady, Ordering::Release);
    }

    pub(crate) fn status(&self) -> vk::Result {
        vk::Result::from_raw(self.status.load(Ordering::Acquire))
    }

    /// A stale or failed swapchain stays so; suboptimal never replaces either.
    fn note(&self, result: vk::Result) {
        let now = self.status();
        if now == vk::Result::SUCCESS || (now == vk::Result::SUBOPTIMAL_KHR && result != vk::Result::SUCCESS) {
            self.status.store(result.as_raw(), Ordering::Release);
        }
    }

    /// The second GPU cannot go on: said once, the game's next acquire or present asks it for a new swapchain
    /// (`VK_ERROR_OUT_OF_DATE_KHR`), which is then made on its own device.
    fn fail(&self, second: &Second, why: String) {
        self.status.store(vk::Result::ERROR_OUT_OF_DATE_KHR.as_raw(), Ordering::Release);
        let mut failed = second.failed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if failed.is_none() {
            crate::log!("[present2] {} no longer shows the frames: {why}; the game is asked for a new swapchain, made on its own GPU", second.name);
            crate::logging::flush();
            second.publish(&not_showing_line(&format!("given up ({why})")));
            *failed = Some(why);
        }
    }
}

/// The presenter's resources on the second device.
struct SecondSide {
    swapchain: vk::SwapchainKHR,
    /// The finished-frame sink's pool the frames go into, when there is one (else `swapchain` is real). The session
    /// owns the live pool and the presenter adopts it after a pump when it changed (a pause's resume, a new
    /// generation): `admit` carries the swapchain's numbers the shower's record is made with, so the new pool's
    /// images are admitted under the same handle.
    sink: Option<Arc<Mutex<crate::gpu2_sink::Pool>>>,
    admit: Option<(vk::Format, vk::ColorSpaceKHR, vk::Extent2D, vk::ImageUsageFlags)>,
    images: Vec<vk::Image>,
    stages: Vec<Stage>,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    acquired: vk::Semaphore,
}

// SAFETY: handles and mapped pointers into memory it owns, used by one thread at a time.
unsafe impl Send for SecondSide {}

impl SecondSide {
    /// # Safety
    /// The presenter was joined; the second device's queue is idle.
    unsafe fn destroy(self, second: &Second, keep_swapchain: bool) -> vk::SwapchainKHR {
        // SAFETY: as the contract.
        unsafe {
            let _ = second.device.queue_wait_idle(second.queue);
            if let Some(upload) = second.upload {
                let _queue = upload.lock.guard();
                let _ = second.device.queue_wait_idle(upload.queue);
            }
            for s in &self.stages {
                s.destroy(&second.device);
            }
            second.device.destroy_fence(self.fence, None);
            second.device.destroy_semaphore(self.acquired, None);
            second.device.destroy_command_pool(self.pool, None);
            // The shower's own delivery commands of the frame that just went: nothing is recorded into them any more.
            // SAFETY: the queue was waited idle just above and the presenter was joined.
            second.shower.free_delivery_commands(&second.device);
            if !keep_swapchain {
                if let Some(pool) = &self.sink {
                    // The generation is done: no new offer, and an image whose frame never finished is quarantined.
                    pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retire();
                }
                second.shower.destroy_swapchain(self.swapchain);
            }
        }
        self.swapchain
    }
}

/// The game's side of one staging slot.
struct GameStage {
    stage: Stage,
    fence: vk::Fence,
}

struct Inner {
    images: Vec<ImageState>,
    cursor: usize,
    /// The command pool and one buffer per slot, for the queue family the game presents on.
    pool: Option<(u32, vk::CommandPool, Vec<vk::CommandBuffer>)>,
    copy: Option<crate::gpu2_copy::Out>,
    /// Per slot: the frame its last submitted copy carries (0: none submitted yet).
    slot_seq: [u64; SLOTS],
    /// Acquire waits reserve fences against reuse, as Ring::wait_copies does for the presenter.
    acquire_waits: [u32; SLOTS],
    presenter: Option<std::thread::JoinHandle<SecondSide>>,
    /// The second device's side once the presenter was joined ([`Virtual::retire`]).
    second_side: Option<SecondSide>,
    retired: bool,
}

/// The layer's own queue on the game's device, for the acquires' semaphores and fences.
#[derive(Clone)]
pub(crate) struct Signal {
    pub queue: vk::Queue,
    pub lock: &'static crate::shared_queue::SharedQueue,
}

/// The swapchain the game gets: images on its device, and the hand-off to the second.
pub(crate) struct Virtual {
    game: ash::Device,
    physical: vk::PhysicalDevice,
    copy_queue: Option<crate::gpu2_copy::Queue>,
    /// The game's surface, which the real swapchain holds.
    pub surface: vk::SurfaceKHR,
    pub extent: vk::Extent2D,
    images: Vec<(vk::Image, vk::DeviceMemory)>,
    stages: Vec<GameStage>,
    /// The host pages of the slots both devices import (the others are copied by the presenter).
    pages: Mutex<Vec<Pages>>,
    bytes: u64,
    ring: Arc<Ring>,
    pub shared: Arc<Shared>,
    second: Arc<Second>,
    signal: Signal,
    /// The game's own window: a real swapchain of the game's device for this surface, with one frame shown in it.
    window: Mutex<Option<(vk::SwapchainKHR, bool)>>,
    /// Resource lease: acquire may drop `inner` while waiting, but teardown cannot free its fences or images.
    game_use: RwLock<()>,
    inner: Mutex<Inner>,
}

// SAFETY: handles and mapped pointers into memory it owns; the mutable parts are behind `inner`.
unsafe impl Send for Virtual {}
unsafe impl Sync for Virtual {}

static VIRTUALS: RwLock<Vec<(vk::SwapchainKHR, Arc<Virtual>)>> = RwLock::new(Vec::new());
static LIVE: AtomicUsize = AtomicUsize::new(0);

// ---------------------------------------------------------------------------------------------------------------
// The finished-frame sink's target: a `crate::gpu2_sink::Pool` behind a handle of the layer's own.

/// The top bit of the handle: a driver's swapchain handle and a [`Virtual`]'s (an `Arc`'s address) both live far
/// below it in this process, so neither can ever be mistaken for one of the layer's pools, and the reverse.
const POOL_BIT: u64 = 1 << 63;
static POOLS: RwLock<Vec<(vk::SwapchainKHR, Arc<Mutex<crate::gpu2_sink::Pool>>)>> = RwLock::new(Vec::new());
static POOL_NEXT: AtomicU64 = AtomicU64::new(1);
/// A new generation for every replacement (a pool that dies is never reused).
static POOL_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Whether `swapchain` is the layer's handle for a sink's pool.
pub(crate) fn is_pool(swapchain: vk::SwapchainKHR) -> bool {
    swapchain.as_raw() & POOL_BIT != 0
}

/// The pool of one of the layer's pool handles.
pub(crate) fn pool(swapchain: vk::SwapchainKHR) -> Option<Arc<Mutex<crate::gpu2_sink::Pool>>> {
    if !is_pool(swapchain) {
        return None;
    }
    POOLS.read().unwrap_or_else(std::sync::PoisonError::into_inner).iter().find(|(h, _)| *h == swapchain).map(|(_, p)| p.clone())
}

/// Registers `pool` and returns the layer's handle for it.
fn register_pool(pool: Arc<Mutex<crate::gpu2_sink::Pool>>) -> vk::SwapchainKHR {
    let handle = vk::SwapchainKHR::from_raw(POOL_BIT | POOL_NEXT.fetch_add(1, Ordering::Relaxed));
    POOLS.write().unwrap_or_else(std::sync::PoisonError::into_inner).push((handle, pool));
    handle
}

/// The game's present number of `info`'s frame and the present fence it chained (null for none), for the sink's
/// delivery: `present_loop` chains the number for every sink frame, whether the second device has
/// `VK_KHR_present_id` or not.
///
/// # Safety
/// `info` is the presenter's valid `VkPresentInfoKHR` for one swapchain.
pub(crate) unsafe fn sink_frame(info: &vk::PresentInfoKHR) -> u64 {
    let mut number = 0;
    let mut next = info.p_next.cast::<vk::BaseInStructure>();
    while !next.is_null() {
        // SAFETY: every node of a valid chain starts with `sType` and `pNext`; one of each type is what is asked for.
        let node = unsafe { &*next };
        if node.s_type == vk::StructureType::PRESENT_ID_KHR {
            let id = unsafe { &*next.cast::<vk::PresentIdKHR>() };
            if !id.p_present_ids.is_null() {
                number = unsafe { *id.p_present_ids };
            }
        }
        next = node.p_next;
    }
    number
}

/// Points the layer's handle at `pool` instead of the pool it stood for: the session's live pool changed (a pause's
/// resume, a new generation), and the game's handle stands for the new one from now on.
fn retarget_pool(swapchain: vk::SwapchainKHR, pool: Arc<Mutex<crate::gpu2_sink::Pool>>) {
    let mut all = POOLS.write().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(entry) = all.iter_mut().find(|(h, _)| *h == swapchain) {
        entry.1 = pool;
    }
}

/// Unregisters the pool of one of the layer's pool handles.
pub(crate) fn unregister_pool(swapchain: vk::SwapchainKHR) -> Option<Arc<Mutex<crate::gpu2_sink::Pool>>> {
    let mut all = POOLS.write().unwrap_or_else(std::sync::PoisonError::into_inner);
    let k = all.iter().position(|(h, _)| *h == swapchain)?;
    Some(all.remove(k).1)
}

/// The layer's swapchain with this handle, if it is one.
pub(crate) fn lookup(swapchain: vk::SwapchainKHR) -> Option<Arc<Virtual>> {
    if LIVE.load(Ordering::Acquire) == 0 || swapchain == vk::SwapchainKHR::null() {
        return None;
    }
    VIRTUALS.read().unwrap_or_else(std::sync::PoisonError::into_inner).iter().find(|(h, _)| *h == swapchain).map(|(_, v)| v.clone())
}

/// Whether any swapchain is the layer's (the hooks' quick check).
pub(crate) fn any() -> bool {
    LIVE.load(Ordering::Acquire) != 0
}

/// The layer's swapchains whose real swapchain still holds `surface`.
pub(crate) fn on_surface(surface: vk::SurfaceKHR) -> Vec<Arc<Virtual>> {
    if !any() {
        return Vec::new();
    }
    VIRTUALS.read().unwrap_or_else(std::sync::PoisonError::into_inner).iter().filter(|(_, v)| v.surface == surface).map(|(_, v)| v.clone()).collect()
}

/// Every swapchain of the layer's.
pub(crate) fn all() -> Vec<Arc<Virtual>> {
    VIRTUALS.read().unwrap_or_else(std::sync::PoisonError::into_inner).iter().map(|(_, v)| v.clone()).collect()
}

/// What a swapchain of the game's needs from its device.
pub(crate) struct GameDevice<'a> {
    pub device: &'a ash::Device,
    pub instance: &'a ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub signal: Signal,
    pub copy: Option<crate::gpu2_copy::Queue>,
    /// `VK_EXT_external_memory_host` is enabled on it.
    pub import: bool,
}

impl Virtual {
    /// The game's swapchain for `info`, shown by `second`; `old`: the one it replaces (the game's `oldSwapchain`,
    /// one of the layer's), retired by the call. `Err`: why not; nothing is left behind, `old` is retired and its
    /// real swapchain destroyed, so the game's surface is free for a swapchain of its own device.
    ///
    /// # Safety
    /// `info` is the game's valid create info for `game.device`; `second` is not in use by anything else.
    pub(crate) unsafe fn create(
        game: &GameDevice,
        second: &Arc<Second>,
        info: &vk::SwapchainCreateInfoKHR,
        old: Option<&Arc<Virtual>>,
    ) -> Result<vk::SwapchainKHR, String> {
        // The old swapchain's presenter first: the second device's queue and the surface are then this call's.
        let mut old_side = old.and_then(|o| o.retire());
        // Whether the old swapchain still had the second device (not when it was released before: another swapchain
        // may have it by now).
        let held = old_side.is_some();
        let refuse = |side: &mut Option<SecondSide>, why: String| {
            if let Some(side) = side.take() {
                // SAFETY: the old presenter was joined by `retire`.
                unsafe { side.destroy(second, false) };
            }
            if held {
                second.busy.store(false, Ordering::Release);
            }
            Err(why)
        };
        if let Some(why) = second.failed() {
            return refuse(&mut old_side, format!("given up earlier ({why})"));
        }
        let Some(texel) = texel_bytes(info.image_format) else {
            return refuse(&mut old_side, format!("the swapchain's format {:?} is not one it can carry", info.image_format));
        };
        if info.image_array_layers != 1 {
            return refuse(&mut old_side, "a swapchain with more than one layer".into());
        }
        if !held && second.busy.swap(true, Ordering::AcqRel) {
            return Err("the second GPU already shows another swapchain of the game".into());
        }
        let old_swapchain = old_side.as_ref().map_or(vk::SwapchainKHR::null(), |s| s.swapchain);
        // SAFETY: the game's create info; the old real swapchain is idle.
        let made = unsafe { second.create_swapchain(info, old_swapchain) };
        // The old one goes either way: replaced, or retired by the failed attempt.
        if let Some(side) = old_side.take() {
            // SAFETY: the old presenter was joined by `retire`.
            unsafe { side.destroy(second, false) };
        }
        let (swapchain, second_images, mode) = match made {
            Ok(m) => m,
            Err(why) => {
                second.busy.store(false, Ordering::Release);
                return Err(why);
            }
        };
        // Whatever `old` was: the second device shows this swapchain from here on.
        second.busy.store(true, Ordering::Release);
        let extent = info.image_extent;
        let bytes = u64::from(extent.width) * u64::from(extent.height) * texel;
        // The game's presents of the old swapchain carry on: the second GPU's present ids must keep increasing.
        let counted = old.map_or(0, |o| o.ring.presents());
        // SAFETY: both devices are live; everything made is destroyed on failure.
        let built = unsafe { Self::build(game, second, info, bytes, swapchain, second_images, counted) };
        match built {
            Ok(v) => {
                let v = Arc::new(v);
                let handle = vk::SwapchainKHR::from_raw(Arc::as_ptr(&v) as u64);
                // SAFETY: the presenter owns the second side until it is joined.
                unsafe { v.start() };
                VIRTUALS.write().unwrap_or_else(std::sync::PoisonError::into_inner).push((handle, v.clone()));
                LIVE.fetch_add(1, Ordering::AcqRel);
                crate::log!(
                    "[present2] the game's swapchain {}x{} {:?} {:?} is shown by {}: {} images for the game, present mode {mode:?} there{}; each frame crosses once ({:.1} MB, {}), the game never waits",
                    extent.width,
                    extent.height,
                    info.image_format,
                    info.image_color_space,
                    second.name,
                    v.images.len(),
                    if mode == info.present_mode { String::new() } else { format!(" (the game asked for {:?})", info.present_mode) },
                    bytes as f64 / 1e6,
                    match v.shared_slots() {
                        SLOTS => "through host memory both GPUs import, no CPU copy",
                        0 => "through a buffer on each GPU and one CPU copy",
                        _ => "some slots through host memory both GPUs import, the others with one CPU copy",
                    }
                );
                crate::logging::flush();
                second.publish(&showing_line(&second.name, &SecondStats::default()));
                Ok(handle)
            }
            Err(why) => {
                // SAFETY: nothing of the new swapchain was used.
                unsafe { second.shower.destroy_swapchain(swapchain) };
                second.busy.store(false, Ordering::Release);
                Err(why)
            }
        }
    }

    unsafe fn build(
        game: &GameDevice,
        second: &Arc<Second>,
        info: &vk::SwapchainCreateInfoKHR,
        bytes: u64,
        swapchain: vk::SwapchainKHR,
        second_images: Vec<vk::Image>,
        counted: u64,
    ) -> Result<Self, String> {
        let d = game.device;
        let extent = info.image_extent;
        let mut images: Vec<(vk::Image, vk::DeviceMemory)> = Vec::new();
        let mut stages: Vec<GameStage> = Vec::new();
        let mut second_stages: Vec<Stage> = Vec::new();
        // Dropped (unmapped) after `undo` destroyed the buffers imported from them, on every failure below.
        let mut pages: Vec<Pages> = Vec::new();
        // SAFETY: valid create infos on live devices; `undo` destroys what was made.
        unsafe {
            let undo = |images: &[(vk::Image, vk::DeviceMemory)], stages: &[GameStage], second_stages: &[Stage]| {
                for (i, m) in images {
                    d.destroy_image(*i, None);
                    d.free_memory(*m, None);
                }
                for s in stages {
                    s.stage.destroy(d);
                    d.destroy_fence(s.fence, None);
                }
                for s in second_stages {
                    s.destroy(&second.device);
                }
            };
            // The game's format list, if its swapchain's views may have other formats.
            let mut view_formats: Vec<vk::Format> = Vec::new();
            let mut node = info.p_next.cast::<vk::BaseInStructure>();
            while !node.is_null() {
                if (*node).s_type == vk::StructureType::IMAGE_FORMAT_LIST_CREATE_INFO {
                    let list = &*node.cast::<vk::ImageFormatListCreateInfo>();
                    if list.view_format_count > 0 && !list.p_view_formats.is_null() {
                        view_formats = std::slice::from_raw_parts(list.p_view_formats, list.view_format_count as usize).to_vec();
                    }
                }
                node = (*node).p_next;
            }
            let mutable = info.flags.contains(vk::SwapchainCreateFlagsKHR::MUTABLE_FORMAT);
            let families: &[u32] = if info.image_sharing_mode == vk::SharingMode::CONCURRENT && !info.p_queue_family_indices.is_null() {
                std::slice::from_raw_parts(info.p_queue_family_indices, info.queue_family_index_count as usize)
            } else {
                &[]
            };
            let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);
            let mut ci = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(info.image_format)
                .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(info.image_usage | vk::ImageUsageFlags::TRANSFER_SRC)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .flags(if mutable { vk::ImageCreateFlags::MUTABLE_FORMAT } else { vk::ImageCreateFlags::empty() });
            ci = if families.len() > 1 {
                ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(families)
            } else {
                ci.sharing_mode(vk::SharingMode::EXCLUSIVE)
            };
            if mutable && !view_formats.is_empty() {
                ci = ci.push_next(&mut list);
            }
            let props = game.instance.get_physical_device_memory_properties(game.physical);
            let count = info.min_image_count.max(3) as usize;
            for _ in 0..count {
                let made = d.create_image(&ci, None).map_err(|e| format!("an image for the game failed ({e:?})")).and_then(|image| {
                    let reqs = d.get_image_memory_requirements(image);
                    let memory = memory_type(&props, reqs.memory_type_bits, &[vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty()])
                        .ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)
                        .and_then(|t| d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(t), None))
                        .and_then(|m| d.bind_image_memory(image, m, 0).map(|()| m).inspect_err(|_| d.free_memory(m, None)));
                    memory.map(|m| (image, m)).map_err(|e| {
                        d.destroy_image(image, None);
                        format!("memory for the game's images failed ({e:?})")
                    })
                });
                match made {
                    Ok(pair) => images.push(pair),
                    Err(why) => {
                        undo(&images, &stages, &second_stages);
                        return Err(why);
                    }
                }
            }
            for _ in 0..SLOTS {
                // Host pages both devices import, where both can: nothing is copied by the CPU. Else a buffer per
                // device, copied by the presenter.
                let both = if game.import && second.import { shared_stage(game, second, bytes) } else { None };
                let (ours, other) = match both {
                    Some((ours, other, host)) => {
                        pages.push(host);
                        (Ok(ours), Ok(other))
                    }
                    None => (
                        Stage::new(d, game.instance, game.physical, bytes, vk::BufferUsageFlags::TRANSFER_DST, true),
                        Stage::new(&second.device, &second.instance, second.physical, bytes, vk::BufferUsageFlags::TRANSFER_SRC, false),
                    ),
                };
                let made = ours.and_then(|stage| match d.create_fence(&vk::FenceCreateInfo::default(), None) {
                    Ok(fence) => Ok(GameStage { stage, fence }),
                    Err(e) => {
                        stage.destroy(d);
                        Err(format!("a fence failed ({e:?})"))
                    }
                });
                match (made, other) {
                    (Ok(a), Ok(b)) => {
                        stages.push(a);
                        second_stages.push(b);
                    }
                    (a, b) => {
                        let why = a.as_ref().err().or(b.as_ref().err()).cloned().unwrap_or_default();
                        if let Ok(a) = a {
                            stages.push(a);
                        }
                        if let Ok(b) = b {
                            second_stages.push(b);
                        }
                        undo(&images, &stages, &second_stages);
                        return Err(why);
                    }
                }
            }
            // The presenter's own: a pool for its queue's family, one buffer, a fence, the acquire's semaphore.
            let sink = crate::gpu2_present::pool(swapchain);
            let admit = sink.as_ref().map(|_| (info.image_format, info.image_color_space, info.image_extent, info.image_usage));
            let sd = &second.device;
            let side = (|| -> ash::prelude::VkResult<SecondSide> {
                let pool = sd.create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(second.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )?;
                let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
                let made = crate::loader_data::allocate_commands(sd, &info).and_then(|cmds| {
                    let fence = sd.create_fence(&vk::FenceCreateInfo::default(), None)?;
                    let acquired = sd.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).inspect_err(|_| sd.destroy_fence(fence, None))?;
                    Ok((cmds[0], fence, acquired))
                });
                match made {
                    Ok((cmd, fence, acquired)) => Ok(SecondSide { swapchain, sink, admit, images: Vec::new(), stages: Vec::new(), pool, cmd, fence, acquired }),
                    Err(e) => {
                        sd.destroy_command_pool(pool, None);
                        Err(e)
                    }
                }
            })();
            let mut side = match side {
                Ok(s) => s,
                Err(e) => {
                    undo(&images, &stages, &second_stages);
                    return Err(format!("the presenter's resources on the second GPU failed ({e:?})"));
                }
            };
            side.images = second_images;
            side.stages = second_stages;
            Ok(Self {
                game: d.clone(),
                physical: game.physical,
                copy_queue: game.copy,
                surface: info.surface,
                extent,
                inner: Mutex::new(Inner {
                    images: vec![ImageState::Free; images.len()],
                    cursor: 0,
                    pool: None,
                    copy: None,
                    slot_seq: [0; SLOTS],
                    acquire_waits: [0; SLOTS],
                    presenter: None,
                    second_side: Some(side),
                    retired: false,
                }),
                images,
                stages,
                pages: Mutex::new(pages),
                bytes,
                ring: Arc::new(Ring::new(counted)),
                shared: Arc::new(Shared::new()),
                second: second.clone(),
                signal: game.signal.clone(),
                window: Mutex::new(None),
                game_use: RwLock::new(()),
            })
        }
    }

    /// The game's window swapchain, replacing any it has (destroyed here): the sink shows the game's frames to its
    /// consumer, so the window would never get a buffer of its own without one.
    ///
    /// # Safety
    /// `sc` is a real swapchain of the game's device for this surface and nothing of it is in use.
    pub(crate) unsafe fn set_window(&self, sc: vk::SwapchainKHR) {
        let old = self.window.lock().unwrap_or_else(std::sync::PoisonError::into_inner).replace((sc, false));
        if let Some((old, _)) = old {
            // SAFETY: as the contract; the game's device is live until it is destroyed.
            unsafe { crate::device::gpu2_destroy_window(&self.game, &self.second.instance, old) };
        }
    }

    /// The window swapchain, taken (null without one): the game recreated its swapchain, and this one is destroyed
    /// once its successor -- made with it as `oldSwapchain` -- is.
    pub(crate) fn take_window(&self) -> vk::SwapchainKHR {
        self.window.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take().map_or(vk::SwapchainKHR::null(), |(sc, _)| sc)
    }

    /// The window gets its one frame from the game's first present, whose queue the game synchronizes.
    /// Taking/replacing the window waits for this call, so it cannot be destroyed while being shown.
    pub(crate) fn show_window(&self, show: impl FnOnce(vk::SwapchainKHR) -> Result<bool, WindowError>) {
        let mut window = self.window.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((sc, shown)) = window.as_mut().filter(|(_, shown)| !*shown) {
            *shown = true;
            match show(*sc) {
                Ok(false) => {}
                Ok(true) | Err(WindowError::Vulkan(vk::Result::SUBOPTIMAL_KHR)) => self.shared.note(vk::Result::SUBOPTIMAL_KHR),
                Err(WindowError::Vulkan(result)) if result != vk::Result::ERROR_DEVICE_LOST => {
                    crate::log!("[present2] the window's one frame needs a new swapchain ({result:?}); second GPU presentation will be tried again");
                    self.shared.note(match verdict(result) {
                        Verdict::Stale(result) => result,
                        _ => vk::Result::ERROR_OUT_OF_DATE_KHR,
                    });
                }
                Err(why) => self.shared.fail(&self.second, format!("the game's window could not show its one frame: {why}")),
            }
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Starts the presenter with the second device's side.
    ///
    /// # Safety
    /// Called once, before the handle is given out.
    unsafe fn start(self: &Arc<Self>) {
        let mut inner = self.lock();
        let Some(side) = inner.second_side.take() else { return };
        let (ring, shared, second, game) = (self.ring.clone(), self.shared.clone(), self.second.clone(), self.game.clone());
        let sources: Vec<(usize, vk::Fence)> = self.stages.iter().map(|s| (s.stage.ptr as usize, s.fence)).collect();
        let (bytes, extent) = (self.bytes, self.extent);
        let spawned = std::thread::Builder::new().name("nf-present2".into()).spawn(move || {
            // SAFETY: the second device's queue and `side` are this thread's until it ends; the game's stages outlive
            // it (the swapchain joins it before it frees them).
            unsafe { present_loop(&game, &second, &ring, &shared, side, &sources, bytes, extent) }
        });
        match spawned {
            Ok(handle) => inner.presenter = Some(handle),
            Err(e) => {
                // The side went with the closure: nothing shows; the game is asked for a new swapchain.
                self.shared.fail(&self.second, format!("the presenter thread could not start ({e})"));
            }
        }
    }

    /// How many staging slots are host memory both devices import.
    pub(crate) fn shared_slots(&self) -> usize {
        self.pages.lock().unwrap_or_else(std::sync::PoisonError::into_inner).len()
    }

    /// The game's images.
    pub(crate) fn images(&self) -> Vec<vk::Image> {
        self.images.iter().map(|(i, _)| *i).collect()
    }

    fn fence_done(&self, slot: usize) -> bool {
        // SAFETY: the slot's own fence on the live game device.
        unsafe { self.game.get_fence_status(self.stages[slot].fence) }.unwrap_or(true)
    }

    fn image_fence(&self, inner: &Inner, slot: usize) -> vk::Fence {
        inner.copy.as_ref().map_or(self.stages[slot].fence, |copy| copy.slots[slot].source)
    }

    /// `vkAcquireNextImageKHR`: the next image the game may render into, its semaphore and fence signalled.
    pub(crate) fn acquire(&self, timeout: u64, semaphore: vk::Semaphore, fence: vk::Fence) -> ash::prelude::VkResult<u32> {
        let _lease = self.game_use.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut inner = self.lock();
        let started = Instant::now();
        let limit = Duration::from_nanos(timeout).min(crate::FENCE_WAIT_TIMEOUT);
        let index = loop {
            if inner.retired {
                return Err(vk::Result::ERROR_OUT_OF_DATE_KHR);
            }
            match verdict(self.shared.status()) {
                Verdict::Stale(r) => return Err(r),
                Verdict::Failed => return Err(vk::Result::ERROR_OUT_OF_DATE_KHR),
                _ => {}
            }
            let seqs = inner.slot_seq;
            let picked = pick_image(&inner.images, inner.cursor, |slot, seq| {
                seqs[slot] != seq || unsafe { self.game.get_fence_status(self.image_fence(&inner, slot)) }.unwrap_or(true)
            });
            if let Some(i) = picked {
                break i;
            }
            let slots: Vec<usize> = inner.images.iter().filter_map(|s| if let ImageState::Copying { slot, .. } = s { Some(*slot) } else { None }).collect();
            let left = limit.saturating_sub(started.elapsed());
            if slots.is_empty() || left.is_zero() {
                return Err(if timeout == 0 { vk::Result::NOT_READY } else { vk::Result::TIMEOUT });
            }
            for &k in &slots {
                inner.acquire_waits[k] += 1;
            }
            let pending: Vec<vk::Fence> = slots.iter().map(|&k| self.image_fence(&inner, k)).collect();
            drop(inner);
            // The resource lease prevents free, and the reservations prevent reset. Short waits also notice
            // release, retirement and status changes that do not signal any of these fences.
            let waited = unsafe { self.game.wait_for_fences(&pending, false, left.min(Duration::from_millis(10)).as_nanos() as u64) };
            inner = self.lock();
            for k in slots {
                inner.acquire_waits[k] -= 1;
            }
            match waited {
                Ok(()) | Err(vk::Result::TIMEOUT) => {}
                Err(e) => return Err(e),
            }
        };
        if semaphore != vk::Semaphore::null() || fence != vk::Fence::null() {
            let signals = [semaphore];
            let submit = [vk::SubmitInfo::default().signal_semaphores(if semaphore == vk::Semaphore::null() { &[] } else { &signals })];
            let _queue = self.signal.lock.guard();
            // SAFETY: the layer's own queue, under its lock; the game's semaphore and fence are unsignalled, as its
            // acquire requires.
            unsafe { self.game.queue_submit(self.signal.queue, if semaphore == vk::Semaphore::null() { &[] } else { &submit }, fence) }?;
        }
        inner.images[index] = ImageState::Acquired;
        inner.cursor = (index + 1) % inner.images.len();
        Ok(index as u32)
    }

    /// `vkReleaseSwapchainImagesEXT`: the images go back unpresented.
    pub(crate) fn release(&self, indices: &[u32]) {
        let mut inner = self.lock();
        for &i in indices {
            if let Some(s) = inner.images.get_mut(i as usize) {
                *s = ImageState::Free;
            }
        }
    }

    /// Asks for the size of the game's window, twice a second at most ([`Shared::note_window`]). Only where a viewer
    /// gets the frames: elsewhere a real swapchain on the window says when it no longer fits.
    ///
    /// # Safety
    /// `query` is the next layer's, for `physical` of the game's instance; the game's surface is live (it outlives the
    /// swapchain on it).
    pub(crate) unsafe fn check_window(&self, query: vk::PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR, physical: vk::PhysicalDevice) {
        if !self.second.sink {
            return;
        }
        {
            let mut window = self.shared.window.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if window.asked.is_some_and(|t| t.elapsed() < Duration::from_millis(500)) {
                return;
            }
            window.asked = Some(Instant::now());
        }
        let mut caps = vk::SurfaceCapabilitiesKHR::default();
        // SAFETY: as the contract.
        if unsafe { query(physical, self.surface, &mut caps) } == vk::Result::SUCCESS {
            self.shared.note_window(caps.current_extent);
        }
    }

    /// The game's present of image `index` on `queue` (of `family`): the copy into a staging slot is submitted
    /// behind `waits`, and the call returns; with no slot (or a retired or stale swapchain) the frame is skipped
    /// and only the waits are consumed. `present_fence` (`VK_EXT_swapchain_maintenance1`) is signalled behind it.
    ///
    /// # Safety
    /// `queue` is the game's, externally synchronized by its present; `waits` are its present's semaphores.
    pub(crate) unsafe fn present(&self, queue: vk::Queue, family: Option<u32>, index: u32, waits: &[vk::Semaphore], present_fence: vk::Fence) -> vk::Result {
        let _lease = self.game_use.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        self.shared.game_present();
        let mut inner = self.lock();
        let d = &self.game;
        let Some(&(image, _)) = self.images.get(index as usize) else { return vk::Result::ERROR_VALIDATION_FAILED_EXT };
        let status = self.shared.status();
        let live = !inner.retired && matches!(verdict(status), Verdict::Shown | Verdict::Suboptimal);
        // SAFETY: the game device is live; the pool and buffers are this swapchain's own.
        let pool_ok = live && family.is_some_and(|family| unsafe { self.ensure_pool(&mut inner, family) });
        if live && !pool_ok {
            // No way to copy the frames out (the queue's family is unknown or another than the first present's, or
            // its pool could not be made): nothing would ever be shown again, so the game gets its own swapchain.
            self.shared.fail(&self.second, format!("the game's frames cannot be copied out on the queue it presents on (family {family:?})"));
        }
        // Every present the game makes gets a number, skipped frames too: the second GPU's present carries the one of
        // the frame in the slot it shows.
        let number = self.ring.count();
        let status = self.shared.status();
        let seqs = inner.slot_seq;
        let slot = if pool_ok {
            self.ring.claim(|k| {
                inner.acquire_waits[k] == 0
                    && (seqs[k] == 0 || self.fence_done(k))
                    // The transfer semaphore does not order the source fence's host signal.
                    // Both submissions must finish before either recording/fence is reused.
                    && inner.copy.as_ref().is_none_or(|copy| {
                        !copy.slots[k].submitted || unsafe { d.get_fence_status(copy.slots[k].source) }.unwrap_or(false)
                    })
            })
        } else {
            None
        };
        let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
        let mut result = vk::Result::SUCCESS;
        let mut consumed = false;
        match slot {
            Some(k) => {
                // Its previous copy finished before claim. Once reset, the fence no longer describes that copy;
                // only a successful submit may publish a new sequence for teardown/acquire to wait on.
                inner.slot_seq[k] = 0;
                let cmd = inner.pool.as_ref().map(|(_, _, cmds)| cmds[k]).unwrap_or_default();
                let fence = self.stages[k].fence;
                // SAFETY: slot `k` is idle (its last copy finished), so its buffer and fence may be used again.
                let submitted = unsafe {
                    (|| -> ash::prelude::VkResult<()> {
                        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                        let (present, src) = (vk::ImageLayout::PRESENT_SRC_KHR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                        let to_src = [layout_barrier(image, present, src, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_READ)];
                        d.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::ALL_COMMANDS,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &to_src,
                        );
                        let target = inner.copy.as_ref().map_or(self.stages[k].stage.buffer, |copy| copy.slots[k].local.buffer);
                        d.cmd_copy_image_to_buffer(cmd, image, src, target, &[whole(self.extent)]);
                        let back = [layout_barrier(image, src, present, vk::AccessFlags::TRANSFER_READ, vk::AccessFlags::empty())];
                        d.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::ALL_COMMANDS,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &back,
                        );
                        d.end_command_buffer(cmd)?;
                        let cmds = [cmd];
                        let mut submit = vk::SubmitInfo::default().wait_semaphores(waits).wait_dst_stage_mask(&stages).command_buffers(&cmds);
                        d.reset_fences(&[fence])?;
                        if let Some(copy) = &mut inner.copy {
                            let slot = &mut copy.slots[k];
                            // Record everything before consuming the game's binary waits. Images and layout
                            // transitions never leave the game's queue; the long host write is buffer-to-buffer.
                            d.begin_command_buffer(slot.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                            d.cmd_copy_buffer(slot.cmd, slot.local.buffer, self.stages[k].stage.buffer, &[vk::BufferCopy::default().size(self.bytes)]);
                            d.end_command_buffer(slot.cmd)?;
                            slot.submitted = false;
                            d.reset_fences(&[slot.source])?;
                            let ready = [slot.ready];
                            submit = submit.signal_semaphores(&ready);
                            d.queue_submit(queue, &[submit], slot.source)?;
                            consumed = true;
                            slot.submitted = true;
                            let cmds = [slot.cmd];
                            let transfer = vk::SubmitInfo::default()
                                .wait_semaphores(&ready)
                                .wait_dst_stage_mask(&[vk::PipelineStageFlags::TRANSFER])
                                .command_buffers(&cmds);
                            let _queue = copy.queue.lock.guard();
                            d.queue_submit(copy.queue.queue, &[transfer], fence)
                        } else {
                            d.queue_submit(queue, &[submit], fence)
                        }
                    })()
                };
                match submitted {
                    Ok(()) => {
                        consumed = true;
                        let seq = self.ring.filled(k, number);
                        inner.slot_seq[k] = seq;
                        inner.images[index as usize] = ImageState::Copying { slot: k, seq };
                    }
                    Err(e) => {
                        self.ring.abandon(k);
                        inner.images[index as usize] = ImageState::Free;
                        self.shared.fail(&self.second, format!("copying the game's frame failed ({e:?})"));
                        result = e;
                    }
                }
            }
            None => inner.images[index as usize] = ImageState::Free,
        }
        // Failed recordings/submits never consumed the binary present waits. Drain them just as a skipped frame
        // does, so the game's next signal/reuse is legal. On device loss even this submit may fail.
        if !consumed && !waits.is_empty() {
            let submit = [vk::SubmitInfo::default().wait_semaphores(waits).wait_dst_stage_mask(&stages)];
            // SAFETY: the game's queue, synchronized by its present: its semaphores are consumed as a present does.
            if let Err(e) = unsafe { d.queue_submit(queue, &submit, vk::Fence::null()) } {
                result = e;
            }
        }
        if present_fence != vk::Fence::null() {
            // SAFETY: as above; an empty submit signals the fence behind the queue's work.
            if let Err(e) = unsafe { d.queue_submit(queue, &[], present_fence) } {
                result = e;
            }
        }
        if result != vk::Result::SUCCESS {
            return result;
        }
        if inner.retired {
            return vk::Result::ERROR_OUT_OF_DATE_KHR;
        }
        match verdict(status) {
            Verdict::Shown => vk::Result::SUCCESS,
            Verdict::Suboptimal => vk::Result::SUBOPTIMAL_KHR,
            Verdict::Stale(r) => r,
            Verdict::Busy | Verdict::Failed => vk::Result::ERROR_OUT_OF_DATE_KHR,
        }
    }

    /// The pool and the slots' command buffers for `family`.
    unsafe fn ensure_pool(&self, inner: &mut Inner, family: u32) -> bool {
        if let Some((f, _, _)) = &inner.pool {
            // Another family would need the copies of the first to finish before their buffers go: never seen (a
            // game presents on one queue); such presents are skipped.
            return *f == family;
        }
        let d = &self.game;
        // SAFETY: valid create infos on the live game device.
        unsafe {
            let Ok(pool) = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            ) else {
                return false;
            };
            let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(SLOTS as u32);
            match crate::loader_data::allocate_commands(d, &info) {
                Ok(cmds) => {
                    inner.pool = Some((family, pool, cmds));
                    if let Some(queue) = self.copy_queue {
                        match crate::gpu2_copy::Out::new(d, &self.second.instance, self.physical, queue, family, self.bytes, SLOTS) {
                            Ok(copy) => inner.copy = Some(copy),
                            Err(e) => crate::log!("[present2] local copy buffers unavailable ({e:?}); retaining the present-queue copy"),
                        }
                    }
                    true
                }
                Err(_) => {
                    d.destroy_command_pool(pool, None);
                    false
                }
            }
        }
    }

    /// The game's HDR metadata for it: given to the real swapchain before its next present.
    pub(crate) fn set_hdr_metadata(&self, metadata: &vk::HdrMetadataEXT) {
        let mut m = *metadata;
        m.p_next = std::ptr::null();
        // SAFETY: the copy's chain is null, so no lifetime of the caller's is kept.
        let m = unsafe { std::mem::transmute::<vk::HdrMetadataEXT<'_>, vk::HdrMetadataEXT<'static>>(m) };
        *self.shared.hdr.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Metadata(m));
    }

    /// No more frames from this swapchain: the presenter is stopped and joined. Returns the second device's side
    /// the first time (the real swapchain and the presenter's resources), for the caller to destroy or replace.
    fn retire(&self) -> Option<SecondSide> {
        self.ring.close();
        let (handle, side) = {
            let mut inner = self.lock();
            inner.retired = true;
            (inner.presenter.take(), inner.second_side.take())
        };
        match handle {
            Some(h) => h.join().ok(),
            None => side,
        }
    }

    /// Retires it and frees the second device's side with the real swapchain: the game's surface is free again.
    pub(crate) fn release_second(&self) {
        if let Some(side) = self.retire() {
            // SAFETY: the presenter was joined.
            unsafe { side.destroy(&self.second, false) };
            self.second.busy.store(false, Ordering::Release);
        }
    }

    /// [`Self::release_second`], if `second` is the device that shows it.
    pub(crate) fn release_second_of(&self, second: &Arc<Second>) {
        if Arc::ptr_eq(&self.second, second) {
            self.release_second();
        }
    }

    /// Frees the game's side.
    ///
    /// # Safety
    /// The game destroys the swapchain: nothing of its still uses the images.
    unsafe fn free_game(&self) {
        let _lease = self.game_use.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        let d = &self.game;
        let mut inner = self.lock();
        // Drain before free: the copies still running read the images and write the buffers.
        let mut pending: Vec<vk::Fence> = (0..SLOTS).filter(|&k| inner.slot_seq[k] != 0).map(|k| self.stages[k].fence).collect();
        if let Some(copy) = &inner.copy {
            pending.extend(copy.slots.iter().filter(|slot| slot.submitted).map(|slot| slot.source));
        }
        // SAFETY: as the contract; the fences are this swapchain's own.
        unsafe {
            if !pending.is_empty() {
                match crate::note_fence_wait(d.handle(), d.wait_for_fences(&pending, true, crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64), "present2 teardown") {
                    Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST) => {}
                    Err(_) => {
                        crate::log!("[present2] the copies of a destroyed swapchain did not finish: its staging is left to the device's end");
                        // The pages too: the GPU may still write them. Device loss, unlike a timeout,
                        // terminates those accesses and permits the ordinary cleanup below.
                        std::mem::forget(std::mem::take(&mut *self.pages.lock().unwrap_or_else(std::sync::PoisonError::into_inner)));
                        return;
                    }
                }
            }
            if let Some((_, pool, _)) = inner.pool.take() {
                d.destroy_command_pool(pool, None);
            }
            if let Some(copy) = inner.copy.take() {
                copy.destroy(d);
            }
            if let Some((window, _)) = self.window.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take() {
                crate::device::gpu2_destroy_window(d, &self.second.instance, window);
            }
            for s in &self.stages {
                s.stage.destroy(d);
                d.destroy_fence(s.fence, None);
            }
            for (i, m) in &self.images {
                d.destroy_image(*i, None);
                d.free_memory(*m, None);
            }
        }
        // The buffers imported from them are gone on both devices (the second side went first): unmapped.
        self.pages.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
    }
}

/// `vkDestroySwapchainKHR` for one of the layer's: `true` when `swapchain` was one.
///
/// # Safety
/// The game's destroy: nothing of the swapchain is in use by it.
pub(crate) unsafe fn destroy(swapchain: vk::SwapchainKHR) -> bool {
    let Some(v) = lookup(swapchain) else { return false };
    VIRTUALS.write().unwrap_or_else(std::sync::PoisonError::into_inner).retain(|(h, _)| *h != swapchain);
    LIVE.fetch_sub(1, Ordering::AcqRel);
    v.release_second();
    // SAFETY: as the contract.
    unsafe { v.free_game() };
    true
}

struct UploadCredit<'a> {
    worker: Option<&'a upload::Worker>,
    loaded: Option<upload::Loaded>,
    consumed: bool,
    completed: bool,
    reader: vk::Fence,
}
impl UploadCredit<'_> {
    fn release(&mut self) {
        if let (Some(worker), Some(loaded)) = (self.worker, self.loaded.take()) {
            if self.consumed && !self.completed {
                worker.quarantine(self.reader);
            } else {
                worker.release(loaded.id, self.consumed);
            }
        }
    }
}
impl Drop for UploadCredit<'_> {
    fn drop(&mut self) {
        self.release();
    }
}

/// The presenter: shows the newest frame of `ring` on the second device until the ring closes, then gives its side
/// back.
#[allow(clippy::too_many_arguments)]
unsafe fn present_loop(
    game: &ash::Device,
    second: &Second,
    ring: &Arc<Ring>,
    shared: &Arc<Shared>,
    mut side: SecondSide,
    sources: &[(usize, vk::Fence)],
    bytes: u64,
    extent: vk::Extent2D,
) -> SecondSide {
    let fns = ash::khr::swapchain::Device::new(&second.instance, &second.device);
    let d = &second.device;
    let mut said = Instant::now();
    let mut logged = 0u64;
    let mut presents = 0u64;
    // The ring's (presents, shown, skipped) at the last line: the rates are the difference to it. A recreated swapchain
    // carries the game's count on, so it does not start at 0.
    let mut prev_ring = ring.tally();
    EDITED.store(0, Ordering::Relaxed);
    let mut uploader = match unsafe { upload::Worker::new(second, ring, shared, sources, &side.stages, bytes, game, side.cmd) } {
        Ok(worker) => worker,
        Err(why) => {
            crate::log!("[present2] {why}; using serial uploads");
            None
        }
    };
    loop {
        #[cfg(test)]
        shared.passes.fetch_add(1, Ordering::Release);
        // The sink's connection, driven here and never blocking: a consumer that is not there costs the game nothing.
        if second.sink_session().is_some() {
            let session = second.sink_session().expect("just checked");
            let mut session = session.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            // SAFETY: the second device is live and this thread owns its queue until the side is given back.
            if let Err(why) = unsafe { session.pump() } {
                shared.fail(second, format!("the sink's session failed ({why})"));
                ring.close();
                break;
            }
            // The session owns the live pool: a pause's resume, or a fresh generation after a refused resize,
            // changes it. The presenter adopts the new one here -- the registry entry behind the game's handle
            // follows it, and the shower's finished-frame path is admitted to the new pool's images.
            if let Some(live) = session.pool() {
                let changed = side.sink.as_ref().is_none_or(|old| !Arc::ptr_eq(old, &live));
                if changed {
                    let (format, color_space, extent, usage) = side.admit.expect("a sink side carries its admission");
                    let info = vk::SwapchainCreateInfoKHR::default()
                        .image_format(format)
                        .image_color_space(color_space)
                        .image_extent(extent)
                        .image_usage(usage)
                        .min_image_count(3);
                    // SAFETY: the second device is live, `side.swapchain` is this thread's handle, and no game
                    // frame is in flight for it (the ring's slots are the presenter's alone between takes).
                    unsafe { second.shower.create_pool(&live, side.swapchain, &info) };
                    retarget_pool(side.swapchain, live.clone());
                    side.sink = Some(live.clone());
                    side.images = live.lock().unwrap_or_else(std::sync::PoisonError::into_inner).images().to_vec();
                }
            }
        }
        if said.elapsed() >= Duration::from_secs(1) {
            let now = Instant::now();
            let elapsed = now - said;
            said = now;
            let (n, us) = (shared.copies.swap(0, Ordering::Relaxed), shared.copy_us.swap(0, Ordering::Relaxed));
            if let Some(mean) = us.checked_div(n) {
                shared.last_copy_us.store(mean, Ordering::Relaxed);
            }
            let ring_now = ring.tally();
            let stats = SecondStats {
                elapsed,
                presents: ring_now.0 - prev_ring.0,
                shown: ring_now.1 - prev_ring.1,
                work_us: shared.work_us.swap(0, Ordering::Relaxed),
                copy_us: us,
                copies: n,
                wait_us: shared.wait_us.swap(0, Ordering::Relaxed),
                pool_full: shared.pool_full.swap(0, Ordering::Relaxed),
                edited: EDITED.swap(0, Ordering::Relaxed),
            };
            prev_ring = ring_now;
            let copy_ms = shared.last_copy_us.load(Ordering::Relaxed) as f64 / 1000.0;
            if second.failed().is_none() {
                // The sink's Status line: what the viewer got, or why nobody is getting anything -- never a claim
                // that the second GPU shows frames when no consumer receives them.
                let line = match second.sink_session() {
                    Some(session) => {
                        let g = session.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        if g.ready() {
                            viewer_line(&stats)
                        } else {
                            not_showing_line(g.reason().as_deref().unwrap_or("no viewer yet"))
                        }
                    }
                    None => showing_line(&second.name, &stats),
                };
                second.publish(&line);
                if ring_now.1 >= logged + 3600 {
                    logged = ring_now.1;
                    crate::log!("[present2] {}", totals_line(&second.name, ring_now.1, ring_now.2, copy_ms));
                }
            }
        }
        // SAFETY: take queries only Ready slots under the ring lock; claim cannot reset those fences meanwhile.
        let tw = Instant::now();
        let mut upload_enabled = matches!(verdict(shared.status()), Verdict::Shown | Verdict::Suboptimal)
            && second.sink_session().is_none_or(|session| session.lock().unwrap_or_else(std::sync::PoisonError::into_inner).ready());
        if uploader.is_some() && upload_enabled {
            if let Some(pool) = &side.sink {
                match pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner).has_available() {
                    Ok(available) => upload_enabled = available,
                    Err(why) => {
                        shared.fail(second, format!("the sink's pool did not hand out an image ({why})"));
                        ring.close();
                        break;
                    }
                }
            }
        }
        if let Some(worker) = &uploader {
            worker.enable(upload_enabled);
        }
        let mut loaded = None;
        let frame = if let Some(worker) = uploader.as_ref().filter(|_| upload_enabled) {
            match worker.take() {
                Ok(Some(frame)) => {
                    loaded = Some(frame);
                    frame.frame
                }
                Ok(None) => {
                    if ring.lock().closed {
                        break;
                    }
                    continue;
                }
                Err(e) => {
                    shared.fail(second, format!("uploading the next frame failed ({e:?})"));
                    ring.close();
                    break;
                }
            }
        } else {
            match ring.take(Duration::from_millis(100), |k| unsafe { game.get_fence_status(sources[k].1) }) {
                Ok(Take::Closed) => break,
                Ok(Take::Idle) => {
                    let waited = ring.wait_copies(|slots| {
                        let fences: Vec<_> = slots.iter().map(|&k| sources[k].1).collect();
                        let deadline = Instant::now() + crate::FENCE_WAIT_TIMEOUT;
                        loop {
                            if ring.lock().closed {
                                return Ok(());
                            }
                            let left = deadline.saturating_duration_since(Instant::now());
                            if left.is_zero() {
                                return Err(vk::Result::TIMEOUT);
                            }
                            // Vulkan has no cancellable fence wait. Sleep in bounded waits, waking on the FIRST copy,
                            // with at most 10 ms to notice close. wait_copies reserves these slots against fence reset;
                            // no ring lock is held across the GPU wait and the game can submit into the other slots.
                            // SAFETY: the reserved slots' live fences cannot be reset until this closure returns.
                            match unsafe { game.wait_for_fences(&fences, false, left.min(Duration::from_millis(10)).as_nanos() as u64) } {
                                Err(vk::Result::TIMEOUT) => {}
                                result => return result,
                            }
                        }
                    });
                    if let Err(e) = crate::note_fence_wait(game.handle(), waited, "present2 copy") {
                        shared.fail(second, format!("the game's GPU did not finish copying a frame out ({e:?})"));
                        ring.close();
                        break;
                    }
                    // Time without a finished frame to take: the take's own wait and the fence wait above.
                    shared.wait_us.fetch_add(tw.elapsed().as_micros() as u64, Ordering::Relaxed);
                    continue;
                }
                Ok(Take::Frame(f)) => {
                    shared.wait_us.fetch_add(tw.elapsed().as_micros() as u64, Ordering::Relaxed);
                    f
                }
                Err(e) => {
                    let _ = crate::note_fence_wait(game.handle(), Err(e), "present2 copy");
                    shared.fail(second, format!("the game's GPU did not finish copying a frame out ({e:?})"));
                    ring.close();
                    break;
                }
            }
        };
        // The local buffer is returned on every early exit too. It has no graphics reader yet.
        let mut credit = UploadCredit { worker: uploader.as_ref(), loaded, consumed: false, completed: false, reader: side.fence };
        let k = frame.slot;
        // A swapchain the surface has left takes no more frames: the game recreates it.
        if !matches!(verdict(shared.status()), Verdict::Shown | Verdict::Suboptimal) {
            ring.done(k, false);
            continue;
        }
        // No consumer, or one not READY: the frame is dropped before the upload and the model work, and the game
        // keeps its pace. Losing the consumer is not a GPU error, so the session simply reconnects.
        if let Some(session) = second.sink_session() {
            let ready = { session.lock().unwrap_or_else(std::sync::PoisonError::into_inner).ready() };
            if !ready {
                ring.done(k, false);
                session.lock().unwrap_or_else(std::sync::PoisonError::into_inner).drop_frame();
                continue;
            }
        }
        if uploader.is_some() && !upload_enabled {
            // The host stages belong exclusively to the DMA family once a worker exists. A
            // release racing the initial full-pool poll must never enter the serial upload.
            let available = side.sink.as_ref().map(|pool| pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner).has_available());
            match available {
                Some(Ok(true)) => ring.put_back(frame),
                Some(Err(why)) => {
                    ring.done(k, false);
                    shared.fail(second, format!("the sink's pool did not hand out an image ({why})"));
                }
                _ => {
                    shared.pool_full.fetch_add(1, Ordering::Relaxed);
                    ring.done(k, false);
                }
            }
            continue;
        }
        let (src, _) = sources[k];
        if let Some(Metadata(m)) = shared.hdr.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take() {
            // SAFETY: the real swapchain, this thread's.
            unsafe { second.shower.set_hdr_metadata(side.swapchain, &m) };
        }
        let t = Instant::now();
        // The pool's next image, polled (never waited on) and asked for BEFORE anything is copied: a full pool drops
        // this frame -- no copy, no upload, no model work -- and the next present is tried. A full pool is not an
        // error.
        let offered = match &side.sink {
            Some(pool) => match pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner).acquire() {
                Ok(Some(i)) => i,
                Ok(None) => {
                    shared.pool_full.fetch_add(1, Ordering::Relaxed);
                    ring.done(k, false);
                    continue;
                }
                Err(why) => {
                    ring.done(k, false);
                    shared.fail(second, format!("the sink's pool did not hand out an image ({why})"));
                    continue;
                }
            },
            None => usize::MAX,
        };
        // A slot both devices import is the same memory: nothing to copy.
        if credit.loaded.is_none() && src as *const u8 != side.stages[k].ptr.cast_const() {
            // SAFETY: both mappings are `bytes` long and distinct; the game's copy finished and nothing reads the
            // second device's buffer (its last upload was waited for).
            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, side.stages[k].ptr, bytes as usize) };
        }
        // SAFETY: the real swapchain and the presenter's own objects, on this thread only.
        // A sink image was already acquired from its pool above. A post-submit timeout
        // must retire this reader, including its fence/recording and quarantined upload credit.
        let acquired = std::cell::Cell::new(side.sink.is_some());
        let shown = unsafe {
            (|| -> Result<bool, vk::Result> {
                // A real swapchain's next image comes with the acquire's semaphore the upload waits on; the pool's
                // was polled above.
                let (index, suboptimal) = match side.sink.is_some() {
                    true => (offered as u32, false),
                    false => {
                        let (i, sub) = fns.acquire_next_image(side.swapchain, 1_000_000_000, side.acquired, vk::Fence::null())?;
                        acquired.set(true);
                        (i, sub)
                    }
                };
                let image = side.images[index as usize];
                d.reset_fences(&[side.fence])?;
                d.begin_command_buffer(side.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                // The pool's image comes back from the consumer in `GENERAL` through the pool's own barrier; a real
                // swapchain's is `UNDEFINED` after its acquire.
                let to_dst = match &side.sink {
                    Some(pool) => pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner).reacquire_barrier(index as usize),
                    None => layout_barrier(
                        image,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::TRANSFER_WRITE,
                    ),
                };
                let dst = match side.sink.is_some() {
                    true => vk::ImageLayout::GENERAL,
                    false => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                };
                d.cmd_pipeline_barrier(
                    side.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_dst],
                );
                let source = credit.loaded.map_or(side.stages[k].buffer, |loaded| loaded.buffer);
                d.cmd_copy_buffer_to_image(side.cmd, source, image, dst, &[whole(extent)]);
                let to_present = [layout_barrier(image, dst, vk::ImageLayout::PRESENT_SRC_KHR, vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::empty())];
                d.cmd_pipeline_barrier(
                    side.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_present,
                );
                d.end_command_buffer(side.cmd)?;
                let (mut waits, mut stages) = match side.sink.is_some() {
                    true => (Vec::<vk::Semaphore>::new(), Vec::<vk::PipelineStageFlags>::new()),
                    false => (vec![side.acquired], vec![vk::PipelineStageFlags::TRANSFER]),
                };
                if let Some(loaded) = credit.loaded {
                    waits.push(loaded.ready);
                    stages.push(vk::PipelineStageFlags::TRANSFER);
                }
                let cmds = [side.cmd];
                if second.fail_upload.load(Ordering::Acquire) {
                    return Err(vk::Result::ERROR_DEVICE_LOST);
                }
                let submit = [vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages).command_buffers(&cmds)];
                {
                    let _queue = second.upload.filter(|q| q.queue == second.queue).map(|q| q.lock.guard());
                    d.queue_submit(second.queue, &submit, side.fence)?;
                }
                credit.consumed = true;
                // The upload is the link's time: waited for here, so the slot is free for the game once this frame
                // is done and the present below needs no semaphore of the layer's.
                crate::note_fence_wait(d.handle(), d.wait_for_fences(&[side.fence], true, crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64), "present2 upload")?;
                if credit.loaded.is_none() {
                    shared.copy_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
                    shared.copies.fetch_add(1, Ordering::Relaxed);
                }
                credit.completed = true;
                d.reset_command_buffer(side.cmd, vk::CommandBufferResetFlags::empty())?;
                // The short VRAM-to-image read is complete. The DMA worker may use this buffer
                // again while the synchronous network call below runs on the other compute queue.
                credit.release();
                let (swapchains, indices) = ([side.swapchain], [index]);
                // The game's present number of this frame, where the second device has `VK_KHR_present_id`: a program
                // below the layer can then tell which game frame is on the screen.
                let mut id = vk::PresentIdKHR::default().present_ids(std::slice::from_ref(&frame.number));
                let mut info = vk::PresentInfoKHR::default().swapchains(&swapchains).image_indices(&indices);
                // The sink's delivery reads the number from the chain, so it is carried there even where the second
                // device has no `VK_KHR_present_id` (nothing of the chain reaches the driver in the sink's case).
                if second.present_id || side.sink.is_some() {
                    info = info.push_next(&mut id);
                }
                presents += 1;
                if crate::preupscale::offload_server::test_fail_at() == Some(presents) {
                    // The test's failure (`NEURAL_FORGE_OFFLOAD_TEST_FAIL`): the fall-back, seen in a game.
                    return Err(vk::Result::ERROR_UNKNOWN);
                }
                match second.shower.present(second.queue, &info, shared.steady.load(Ordering::Acquire)) {
                    vk::Result::SUCCESS => Ok(suboptimal),
                    vk::Result::SUBOPTIMAL_KHR => Ok(true),
                    e => Err(e),
                }
            })()
        };
        match shown {
            Ok(suboptimal) => {
                // From the upload to the present, without the waits above: the second GPU's share of the frame.
                shared.work_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
                ring.done(k, true);
                if suboptimal {
                    shared.note(vk::Result::SUBOPTIMAL_KHR);
                }
                // FRAME after the finish: the pool recorded the image's release and its ready signal, so the frame is
                // ready for the consumer with the value it carries. A session that is not READY dropped this frame
                // above, before the upload.
                if let (Some(pool), Some(session)) = (&side.sink, second.sink_session()) {
                    let info = pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner).last();
                    if let Some(info) = info {
                        session.lock().unwrap_or_else(std::sync::PoisonError::into_inner).frame(info);
                    }
                }
            }
            Err(e) => {
                ring.done(k, false);
                // An image handed out above that was not delivered: back to the pool as abandoned, so its memory is
                // not left held (and the retired pool can be reclaimed) when a frame fails after the acquire -- on
                // the upload, on the present, or on the delivery itself.
                if let (Some(pool), Some(i)) = (&side.sink, (offered != usize::MAX).then_some(offered)) {
                    if let Err(why) = pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner).abandon(i) {
                        crate::log!("[present2] the frame the sink did not take was left held: {why}");
                    }
                }
                match frame_verdict(e, acquired.get()) {
                    Verdict::Stale(r) => shared.note(r),
                    Verdict::Busy => {}
                    _ => {
                        shared.fail(second, format!("showing a frame failed ({e:?})"));
                        ring.close();
                        break;
                    }
                }
            }
        }
    }
    // Every exit joins the upload worker before interpreting its close. In particular,
    // take() may have observed close before the thread's final error publication, or
    // uploads may have been disabled and the presenter was taking directly from the ring.
    finish_upload(&mut uploader, shared, second);
    drop(uploader);
    let (shown, skipped) = ring.counts();
    crate::log!("[present2] the swapchain's presenter ended: {shown} frames shown, {skipped} skipped");
    side
}

fn finish_upload(uploader: &mut Option<upload::Worker>, shared: &Shared, second: &Second) {
    if let Some(e) = uploader.as_mut().and_then(upload::Worker::finish) {
        shared.fail(second, format!("uploading the next frame failed ({e:?})"));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Commands that name a swapchain and are newer than the layer framework (it hands out the next layer's pointer for
// them): wrapped through `vkGetDeviceProcAddr`, so the driver never sees a handle of the layer's. Found with
// vkd3d-proton, which asks `VK_EXT_present_timing` about every swapchain: NVIDIA's driver hung on the layer's handle.

type PfnSwapchainU32 = unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, u32) -> vk::Result;
type PfnSwapchainOut = unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, *mut std::ffi::c_void, *mut u64) -> vk::Result;
type PfnInfoOut = unsafe extern "system" fn(vk::Device, *const std::ffi::c_void, *mut std::ffi::c_void) -> vk::Result;
type PfnSwapchainInfo = unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, *const std::ffi::c_void) -> vk::Result;
type PfnRelease = unsafe extern "system" fn(vk::Device, *const vk::ReleaseSwapchainImagesInfoEXT) -> vk::Result;

/// The wrapped commands, by name: the index is the command's place in [`NEXT`]'s keys.
const NEWER: [&[u8]; 6] = [
    b"vkSetSwapchainPresentTimingQueueSizeEXT",
    b"vkGetSwapchainTimingPropertiesEXT",
    b"vkGetSwapchainTimeDomainPropertiesEXT",
    b"vkGetPastPresentationTimingEXT",
    b"vkWaitForPresent2KHR",
    b"vkReleaseSwapchainImagesKHR",
];

/// The next layer's pointer per device (its dispatch key) and command.
static NEXT: RwLock<Vec<(usize, usize, usize)>> = RwLock::new(Vec::new());

/// A device's dispatch key (what every handle of one device shares, whichever layer wrapped it).
unsafe fn dispatch_key(device: vk::Device) -> usize {
    // SAFETY: a dispatchable handle points at its dispatch table pointer.
    unsafe { *(device.as_raw() as *const usize) }
}

fn next_of(device: vk::Device, which: usize) -> Option<usize> {
    // SAFETY: the application's live device.
    let key = unsafe { dispatch_key(device) };
    NEXT.read().unwrap_or_else(std::sync::PoisonError::into_inner).iter().find(|(k, w, _)| *k == key && *w == which).map(|(_, _, f)| *f)
}

/// `vkGetDeviceProcAddr`'s result for `name`, wrapped when it is one of [`NEWER`] and a second GPU is asked for (`on`).
///
/// # Safety
/// `original` is the next layer's pointer for `name` on `device`.
pub(crate) unsafe fn intercept(device: vk::Device, name: &[u8], original: vk::PFN_vkVoidFunction, on: bool) -> vk::PFN_vkVoidFunction {
    let Some(next) = original else { return original };
    let Some(which) = NEWER.iter().position(|n| *n == name).filter(|_| on && device != vk::Device::null()) else { return original };
    let own: [usize; 6] = [
        set_timing_queue_size as PfnSwapchainU32 as usize,
        get_timing_properties as PfnSwapchainOut as usize,
        get_time_domains as PfnSwapchainOut as usize,
        get_past_timing as PfnInfoOut as usize,
        wait_for_present2 as PfnSwapchainInfo as usize,
        release_images as PfnRelease as usize,
    ];
    if next as usize == own[which] {
        return original;
    }
    // SAFETY: the application's live device.
    let key = unsafe { dispatch_key(device) };
    let mut all = NEXT.write().unwrap_or_else(std::sync::PoisonError::into_inner);
    all.retain(|(k, w, _)| !(*k == key && *w == which));
    all.push((key, which, next as usize));
    // SAFETY: the wrapper has the command's signature; the pointer is only called as that command.
    Some(unsafe { std::mem::transmute::<usize, unsafe extern "system" fn()>(own[which]) })
}

unsafe extern "system" fn set_timing_queue_size(device: vk::Device, swapchain: vk::SwapchainKHR, size: u32) -> vk::Result {
    if lookup(swapchain).is_some() {
        return vk::Result::SUCCESS;
    }
    match next_of(device, 0) {
        // SAFETY: the next layer's pointer for this command.
        Some(f) => unsafe { std::mem::transmute::<usize, PfnSwapchainU32>(f)(device, swapchain, size) },
        None => vk::Result::ERROR_EXTENSION_NOT_PRESENT,
    }
}

/// The layer's swapchain has no refresh cycle to report: not ready, as a swapchain that has not presented yet.
unsafe extern "system" fn get_timing_properties(device: vk::Device, swapchain: vk::SwapchainKHR, out: *mut std::ffi::c_void, counter: *mut u64) -> vk::Result {
    if lookup(swapchain).is_some() {
        return vk::Result::NOT_READY;
    }
    match next_of(device, 1) {
        // SAFETY: the next layer's pointer for this command.
        Some(f) => unsafe { std::mem::transmute::<usize, PfnSwapchainOut>(f)(device, swapchain, out, counter) },
        None => vk::Result::ERROR_EXTENSION_NOT_PRESENT,
    }
}

/// No time domains: `VkSwapchainTimeDomainPropertiesEXT::timeDomainCount` (after `sType` and `pNext`) is 0.
unsafe extern "system" fn get_time_domains(device: vk::Device, swapchain: vk::SwapchainKHR, out: *mut std::ffi::c_void, counter: *mut u64) -> vk::Result {
    if lookup(swapchain).is_some() {
        if !out.is_null() {
            // SAFETY: the application's struct: sType (4, padded to 8), pNext (8), then the count.
            unsafe { *out.cast::<u8>().add(16).cast::<u32>() = 0 };
        }
        return vk::Result::SUCCESS;
    }
    match next_of(device, 2) {
        // SAFETY: the next layer's pointer for this command.
        Some(f) => unsafe { std::mem::transmute::<usize, PfnSwapchainOut>(f)(device, swapchain, out, counter) },
        None => vk::Result::ERROR_EXTENSION_NOT_PRESENT,
    }
}

/// No past presentation timings: `VkPastPresentationTimingInfoEXT::swapchain` is at 24, and
/// `VkPastPresentationTimingPropertiesEXT::presentationTimingCount` at 32.
unsafe extern "system" fn get_past_timing(device: vk::Device, info: *const std::ffi::c_void, out: *mut std::ffi::c_void) -> vk::Result {
    // SAFETY: the application's struct: sType, pNext, flags (4, padded), then the swapchain.
    if !info.is_null() && lookup(unsafe { *info.cast::<u8>().add(24).cast::<vk::SwapchainKHR>() }).is_some() {
        if !out.is_null() {
            // SAFETY: the application's struct: sType, pNext, two counters, then the count.
            unsafe { *out.cast::<u8>().add(32).cast::<u32>() = 0 };
        }
        return vk::Result::SUCCESS;
    }
    match next_of(device, 3) {
        // SAFETY: the next layer's pointer for this command.
        Some(f) => unsafe { std::mem::transmute::<usize, PfnInfoOut>(f)(device, info, out) },
        None => vk::Result::ERROR_EXTENSION_NOT_PRESENT,
    }
}

/// A present of the layer's swapchain is handed over at once and never waited for.
unsafe extern "system" fn wait_for_present2(device: vk::Device, swapchain: vk::SwapchainKHR, info: *const std::ffi::c_void) -> vk::Result {
    if lookup(swapchain).is_some() {
        return vk::Result::SUCCESS;
    }
    match next_of(device, 4) {
        // SAFETY: the next layer's pointer for this command.
        Some(f) => unsafe { std::mem::transmute::<usize, PfnSwapchainInfo>(f)(device, swapchain, info) },
        None => vk::Result::ERROR_EXTENSION_NOT_PRESENT,
    }
}

/// `vkReleaseSwapchainImagesKHR` (the EXT command's promoted name, with the same struct).
unsafe extern "system" fn release_images(device: vk::Device, info: *const vk::ReleaseSwapchainImagesInfoEXT) -> vk::Result {
    // SAFETY: the application's valid struct.
    if let Some(v) = unsafe { info.as_ref() }.and_then(|i| lookup(i.swapchain).map(|v| (v, i))).map(|(v, i)| {
        if i.image_index_count > 0 && !i.p_image_indices.is_null() {
            // SAFETY: the application's array of that many indices.
            v.release(unsafe { std::slice::from_raw_parts(i.p_image_indices, i.image_index_count as usize) });
        }
    }) {
        let () = v;
        return vk::Result::SUCCESS;
    }
    match next_of(device, 5) {
        // SAFETY: the next layer's pointer for this command.
        Some(f) => unsafe { std::mem::transmute::<usize, PfnRelease>(f)(device, info) },
        None => vk::Result::ERROR_EXTENSION_NOT_PRESENT,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn review_dcd2d1e_window_wsi_and_transient_failures_allow_a_fresh_gpu2_swapchain() {
        let Some(rig) = Rig::new() else { return };
        for result in [
            vk::Result::ERROR_OUT_OF_DATE_KHR,
            vk::Result::ERROR_SURFACE_LOST_KHR,
            vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT,
            vk::Result::TIMEOUT,
            vk::Result::NOT_READY,
            vk::Result::ERROR_OUT_OF_HOST_MEMORY,
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            vk::Result::SUBOPTIMAL_KHR,
            vk::Result::SUCCESS,
        ] {
            let old = rig.create(&rig.info(vk::SwapchainKHR::null()), None).unwrap();
            // Only the callback result is injected; no Vulkan call sees this window handle.
            *old.window.lock().unwrap() = Some((vk::SwapchainKHR::null(), false));
            old.show_window(|_| if result == vk::Result::SUCCESS { Ok(true) } else { Err(WindowError::Vulkan(result)) });
            old.show_window(|_| panic!("one attempt per window"));
            old.take_window();
            let status = old.shared.status();
            let failed = rig.second.failed();
            let new = rig.create(&rig.info(Rig::handle(&old)), Some(&old));
            unsafe { destroy(Rig::handle(&old)) };
            let retried = new.is_ok();
            if let Ok(new) = new {
                assert_eq!(rig.frame(&new, 90), vk::Result::SUCCESS);
                rig.wait_for(&new, 1);
                unsafe { destroy(Rig::handle(&new)) };
            }
            assert!(failed.is_none(), "{result:?} must not latch GPU2_GIVEN_UP: {failed:?}");
            assert!(retried, "{result:?} allows a new second-GPU swapchain");
            assert_eq!(
                status,
                match result {
                    vk::Result::SUBOPTIMAL_KHR | vk::Result::SUCCESS => vk::Result::SUBOPTIMAL_KHR,
                    vk::Result::ERROR_SURFACE_LOST_KHR | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT => result,
                    _ => vk::Result::ERROR_OUT_OF_DATE_KHR,
                }
            );
        }
    }

    #[test]
    fn review_dcd2d1e_window_device_loss_and_missing_prerequisites_are_final_and_named() {
        for (error, reason) in [
            (WindowError::Vulkan(vk::Result::ERROR_DEVICE_LOST), "ERROR_DEVICE_LOST"),
            (WindowError::Unsupported("graphics or compute is required"), "graphics or compute is required"),
        ] {
            let Some(rig) = Rig::new() else { return };
            let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).unwrap();
            *v.window.lock().unwrap() = Some((vk::SwapchainKHR::null(), false));
            v.show_window(|_| Err(error));
            v.take_window();
            let failed = rig.second.failed();
            let status = v.shared.status();
            unsafe { destroy(Rig::handle(&v)) };
            assert!(failed.is_some_and(|why| why.contains(reason)), "the final reason names the failing prerequisite/result");
            assert_eq!(status, vk::Result::ERROR_OUT_OF_DATE_KHR);
        }
    }

    /// The second GPU's present says which game frame it shows: the number of the present the frame came from,
    /// increasing over the swapchain's presents, skipped ones included.
    #[test]
    fn the_second_gpu_s_present_carries_the_number_of_the_game_frame_it_shows() {
        let Some(rig) = Rig::new() else { return };
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        assert_eq!(rig.frame(&v, 10), vk::Result::SUCCESS);
        rig.wait_for(&v, 1);
        assert_eq!(rig.ids(), vec![1], "the game's first present");
        // While the presenter is held, the game presents four times more (numbers 2 to 5); some of those frames are
        // skipped, and the newest one shown last carries the number of the present it came from.
        let held = rig.hold.lock().unwrap();
        for shade in [20u8, 30, 40, 50] {
            assert_eq!(rig.frame(&v, shade), vk::Result::SUCCESS);
        }
        drop(held);
        rig.wait_for(&v, 5);
        let (ids, (shown, skipped)) = (rig.ids(), v.ring.counts());
        assert_eq!(shown + skipped, 5, "every present is accounted for");
        assert_eq!(ids.len() as u64, shown, "one id per present the second GPU made");
        assert!(ids.windows(2).all(|w| w[0] < w[1]), "the ids increase over the swapchain: {ids:?}");
        assert_eq!(*ids.last().unwrap(), 5, "the newest frame is the game's fifth present: {ids:?}");
        assert!(shown < 5, "frames skipped while the presenter was held took numbers too: {shown} shown, {ids:?}");
        assert_eq!(rig.shades().last(), Some(&50), "the last number is the newest frame's: {:?}", rig.shades());
        assert!(unsafe { destroy(Rig::handle(&v)) });
    }

    /// With `Second.present_id` false the layer chains no `VkPresentIdKHR` at all: the shower sees none.
    #[test]
    fn no_present_id_is_chained_when_the_second_has_no_present_id() {
        let Some(rig) = Rig::with(false, false) else { return };
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        assert_eq!(rig.frame(&v, 10), vk::Result::SUCCESS);
        rig.wait_for(&v, 1);
        assert!(rig.ids().is_empty(), "no VkPresentIdKHR is chained when Second.present_id is false: {:?}", rig.ids());
        assert_eq!(rig.shades().last(), Some(&10), "the frame is shown");
        assert!(unsafe { destroy(Rig::handle(&v)) });
    }

    /// One present of the game: its number, and the frame its copy goes into (skipped when no slot is free).
    fn present(ring: &Ring, idle: impl Fn(usize) -> bool) -> Option<(usize, u64)> {
        let number = ring.count();
        let k = ring.claim(idle)?;
        ring.filled(k, number);
        Some((k, number))
    }

    #[test]
    fn take_keeps_unfinished_copies_even_when_older_than_the_newest_finished_frame() {
        let ring = Ring::new(0);
        let slots: Vec<_> = (0..SLOTS).map(|_| ring.claim(|_| true).unwrap()).collect();
        for &k in &slots {
            ring.filled(k, ring.count());
        }
        let take = |finished: &[usize]| ring.take(Duration::ZERO, |k| Ok(finished.contains(&k))).unwrap();
        assert_eq!(take(&[]), Take::Idle);
        assert_eq!(ring.counts(), (0, 0));
        assert_eq!(take(&slots[1..3]), Take::Frame(Frame { slot: slots[2], seq: 3, number: 3 }));
        assert_eq!(ring.counts(), (0, 1), "only the finished older frame is skipped");
        assert_eq!(ring.lock().slots[slots[0]], SlotState::Ready(Frame { slot: slots[0], seq: 1, number: 1 }), "an unfinished older copy stays Ready");
        ring.done(slots[2], true);
        assert_eq!(take(&[slots[0]]), Take::Idle, "a finished frame older than the last one taken is never shown");
        assert_eq!(ring.counts(), (1, 2), "and it is skipped at once");
        assert_eq!(ring.lock().slots[slots[0]], SlotState::Free, "a finished frame left Ready would end every wait at once: a spin");
        let newer = ring.claim(|_| true).unwrap();
        ring.filled(newer, ring.count());
        assert_eq!(take(&[slots[0], newer]), Take::Frame(Frame { slot: newer, seq: 6, number: 6 }));
        ring.done(newer, true);
        ring.close();
        assert_eq!(ring.counts(), (2, 4), "the two unfinished frames are skipped by close()");
    }

    #[test]
    fn bridge_overlapping_fence_waits_reserve_ready_and_freed_slots_independently() {
        let ring = Ring::new(0);
        let k = ring.claim(|_| true).unwrap();
        let seq = ring.filled(k, 701);
        for _ in 1..SLOTS {
            ring.claim(|_| true).unwrap();
        }
        ring.wait_copies(|outer| {
            assert_eq!(outer, &[k]);
            ring.wait_copies(|inner| {
                assert_eq!(inner, &[k]);
                let Take::Frame(frame) = ring.take(Duration::ZERO, |_| Ok(true))? else { panic!("a completed source") };
                assert_eq!((frame.seq, frame.number), (seq, 701));
                ring.put_back(frame);
                assert!(ring.claim(|_| true).is_none(), "a returned Ready slot retains both wait reservations");
                Ok(())
            })?;
            let Take::Frame(frame) = ring.take(Duration::ZERO, |_| Ok(true))? else { panic!("the same source, returned for upload") };
            assert_eq!((frame.seq, frame.number), (seq, 701));
            ring.done(k, false);
            assert!(ring.claim(|_| true).is_none(), "the inner wait cannot unreserve the outer wait, even after the slot is freed");
            Ok(())
        })
        .unwrap();
        assert_eq!(ring.claim(|_| true), Some(k));
    }

    #[test]
    fn waiting_reserves_fences_but_leaves_the_ring_unlocked_and_releases_on_error_or_close() {
        for error in [vk::Result::TIMEOUT, vk::Result::ERROR_DEVICE_LOST] {
            let ring = Ring::new(0);
            for _ in 0..SLOTS {
                let k = ring.claim(|_| true).unwrap();
                ring.filled(k, ring.count());
            }
            assert_eq!(
                ring.wait_copies(|slots| {
                    assert_eq!(slots.len(), SLOTS);
                    assert!(ring.inner.try_lock().is_ok(), "no ring lock across a GPU wait");
                    assert_eq!(ring.claim(|_| true), None, "even a newly finished fence cannot be reset during wait-any");
                    Err(error)
                }),
                Err(error)
            );
            let k = ring.claim(|_| true).expect("wait reservations released after error");
            ring.filled(k, ring.count());
            ring.wait_copies(|_| {
                ring.close();
                Ok(())
            })
            .unwrap();
            assert_eq!(ring.take(Duration::ZERO, |_| panic!("closed fences must not be queried")), Ok(Take::Closed));
            assert_eq!(ring.counts().0 + ring.counts().1, SLOTS as u64 + 2);
        }
        let ring = Ring::new(0);
        let k = ring.claim(|_| true).unwrap();
        ring.close();
        ring.filled(k, ring.count());
        ring.close();
        assert_eq!(ring.counts(), (0, 1), "a submit racing close is counted exactly once");
    }

    /// Discrete events, in microseconds: CPU submits every game period, the GPU finishes its queued render/copy
    /// (ahead + 1) periods later. The presenter waits for the selected copy, then spends `cost` on upload/model/
    /// present. advance runs intervening game submits too; neither the real clock nor threads/sleeps are used.
    fn pacing(ahead: u64, cost: u64, capacity: usize, legacy: bool) -> (f64, u64) {
        const PERIOD: u64 = 10_000_000 / 556;
        const FRAMES: u64 = 6000;
        struct Clock {
            now: u64,
            next: u64,
            copied: [u64; SLOTS],
            ahead: u64,
        }
        impl Clock {
            fn advance(&mut self, ring: &Ring, until: u64) {
                while self.next < FRAMES && self.next * PERIOD <= until {
                    let submit = self.next * PERIOD;
                    if let Some(k) = ring.claim(|k| self.copied[k] <= submit) {
                        self.copied[k] = submit + (self.ahead + 1) * PERIOD;
                        ring.filled(k, ring.count());
                    }
                    self.next += 1;
                }
                self.now = until;
            }
        }
        let ring = Ring::new(0);
        // Restrict the production ring to measure whether three slots suffice, without a second ring algorithm.
        for _ in capacity..SLOTS {
            ring.claim(|_| true).unwrap();
        }
        let mut clock = Clock { now: 0, next: 0, copied: [0; SLOTS], ahead };
        clock.advance(&ring, 0);
        loop {
            // Passing true reproduces the old take exactly: newest submitted wins, including unfinished copies.
            match ring.take(Duration::ZERO, |k| Ok(legacy || clock.copied[k] <= clock.now)).unwrap() {
                Take::Frame(f) => {
                    let k = f.slot;
                    clock.advance(&ring, clock.now.max(clock.copied[k]) + cost);
                    ring.done(k, true);
                }
                Take::Idle => {
                    let mut waited = false;
                    ring.wait_copies(|slots| {
                        let first = slots.iter().map(|&k| clock.copied[k]).min().unwrap();
                        assert!(first > clock.now, "wait-any must sleep until a copy completes");
                        clock.advance(&ring, first);
                        waited = true;
                        Ok(())
                    })
                    .unwrap();
                    if !waited {
                        if clock.next == FRAMES {
                            break;
                        }
                        clock.advance(&ring, clock.next * PERIOD);
                    }
                }
                Take::Closed => unreachable!(),
            }
        }
        let (shown, skipped) = ring.counts();
        assert_eq!(shown + skipped, FRAMES, "every present is accounted for");
        (shown as f64 * 1e6 / clock.now as f64, skipped)
    }

    #[test]
    fn pacing_keeps_the_games_rate_with_up_to_three_cpu_frames_ahead() {
        for cost in [1000, 10_000] {
            for ahead in 0..=3 {
                let (rate, skipped) = pacing(ahead, cost, SLOTS, false);
                let (old, _) = pacing(ahead, cost, 3, true);
                let (three, _) = pacing(ahead, cost, 3, false);
                let (four, _) = pacing(ahead, cost, 4, false);
                println!(
                    "presenter {} ms, CPU ahead {ahead}: fixed {rate:.2} fps ({skipped} skipped), old {old:.2}, fixed/3 slots {three:.2}, fixed/4 slots {four:.2}",
                    cost / 1000
                );
                assert!((rate - 55.6).abs() < 0.1, "ahead {ahead}, cost {cost}: {rate} fps");
                assert_eq!(skipped, 0);
                if ahead > 0 {
                    assert!(old < 50.0, "the emulator must expose the old pacing bug");
                }
                if ahead == 3 {
                    assert!(three < 50.0 && four < 50.0, "five slots are needed to keep up with this queue depth");
                }
            }
        }
    }

    #[test]
    fn the_newest_frame_wins_and_the_rest_count_as_skipped() {
        let ring = Ring::new(0);
        assert_eq!(ring.take(Duration::ZERO, |_| Ok(true)).unwrap(), Take::Idle);
        // A ring of presents while the presenter is away: each has a slot.
        let slots: Vec<_> = (0..SLOTS).map(|_| ring.claim(|_| true).expect("a free slot")).collect();
        let seqs: Vec<u64> = slots.iter().map(|&k| ring.filled(k, ring.count())).collect();
        assert_eq!(seqs, (1..=SLOTS as u64).collect::<Vec<_>>());
        // The next replaces the oldest waiting frame.
        let k = ring.claim(|_| true).expect("the oldest waiting frame's slot");
        assert_eq!(k, slots[0]);
        assert_eq!(ring.filled(k, ring.count()), SLOTS as u64 + 1);
        assert_eq!(ring.counts(), (0, 1));
        // The presenter takes the newest; all older finished ones are dropped.
        assert_eq!(ring.take(Duration::ZERO, |_| Ok(true)).unwrap(), Take::Frame(Frame { slot: slots[0], seq: SLOTS as u64 + 1, number: SLOTS as u64 + 1 }));
        assert_eq!(ring.counts(), (0, SLOTS as u64));
        // While it shows that one, every other slot may be filled, then the oldest replaced.
        let waiting: Vec<_> = (1..SLOTS)
            .map(|_| {
                let k = ring.claim(|_| true).unwrap();
                assert_ne!(k, slots[0], "never the slot being shown");
                ring.filled(k, ring.count());
                k
            })
            .collect();
        let a = waiting[0];
        assert_eq!(ring.claim(|_| true), Some(a));
        ring.filled(a, ring.count());
        ring.done(slots[0], true);
        assert_eq!(ring.counts(), (1, SLOTS as u64 + 1));
        assert_eq!(ring.take(Duration::ZERO, |_| Ok(true)).unwrap(), Take::Frame(Frame { slot: a, seq: 2 * SLOTS as u64 + 1, number: 2 * SLOTS as u64 + 1 }));
        ring.done(a, false);
        assert_eq!(ring.counts(), (1, 2 * SLOTS as u64), "the older frames dropped, and the one that could not be shown");
    }

    #[test]
    fn the_game_s_present_number_goes_with_its_frame_and_not_another_s() {
        let ring = Ring::new(0);
        // The ring's first presents: number and slot go together.
        for number in 1..=SLOTS as u64 {
            assert_eq!(present(&ring, |_| true), Some((number as usize - 1, number)));
        }
        // The presenter shows the newest (number SLOTS); the older finished frames are dropped.
        assert_eq!(ring.take(Duration::ZERO, |_| Ok(true)).unwrap(), Take::Frame(Frame { slot: SLOTS - 1, seq: SLOTS as u64, number: SLOTS as u64 }));
        // The next present gets no slot (every copy is still running) and is skipped: it still has a number
        // (SLOTS + 1, read here), and the next frame's number is the one after it.
        assert_eq!(ring.count(), SLOTS as u64 + 1);
        assert_eq!(ring.claim(|_| false), None);
        assert_eq!(present(&ring, |k| k == 0), Some((0, SLOTS as u64 + 2)));
        // Out of order slot reuse: the frame taken is the one copied into slot 0 (number SLOTS + 2), not the one the
        // presenter shows from the last slot (number SLOTS); the number read back is the one stored with those pixels.
        assert_eq!(ring.take(Duration::ZERO, |k| Ok(k == 0)).unwrap(), Take::Frame(Frame { slot: 0, seq: SLOTS as u64 + 1, number: SLOTS as u64 + 2 }));
        ring.done(0, true);
        assert_eq!(ring.claim(|_| true), Some(0), "the slot just freed, while the last slot is still being shown");
        assert_eq!(ring.filled(0, ring.count()), SLOTS as u64 + 2);
        assert_eq!(ring.take(Duration::ZERO, |_| Ok(true)).unwrap(), Take::Frame(Frame { slot: 0, seq: SLOTS as u64 + 2, number: SLOTS as u64 + 3 }));
        // A ring that carries the presents of the swapchain it replaces starts where that one stopped.
        assert_eq!(Ring::new(10_626).count(), 10_627);
    }

    /// The newest frame's copy is still running while an older one finished: the older frame is shown, with the
    /// number that went with its own pixels (not the newest frame's), and the frames shown after it have higher
    /// numbers.
    #[test]
    fn the_number_carried_is_the_shown_frames_and_not_the_newest_frames() {
        let ring = Ring::new(0);
        // The game's first two presents: slot 0 (number 1) and the newest one, slot 1 (number 2).
        assert_eq!(present(&ring, |_| true), Some((0, 1)));
        assert_eq!(present(&ring, |_| true), Some((1, 2)));
        // Only slot 0's copy finished, so that older frame is the one shown.
        let shown = ring.take(Duration::ZERO, |k| Ok(k == 0)).unwrap();
        assert_eq!(shown, Take::Frame(Frame { slot: 0, seq: 1, number: 1 }), "the finished older frame is shown");
        let newest = ring
            .lock()
            .slots
            .iter()
            .filter_map(|s| match s {
                SlotState::Ready(f) => Some(*f),
                _ => None,
            })
            .max_by_key(|f| f.seq)
            .expect("the newest frame is still copying");
        assert_eq!(newest.number, 2, "the newest frame is the game's second present");
        assert_ne!(
            match shown {
                Take::Frame(f) => f.number,
                _ => unreachable!(),
            },
            newest.number,
            "the shown frame is not the newest one, so its number is not the newest one's"
        );
        // The next shown frames carry their own numbers, higher than the one just shown.
        ring.done(0, true);
        assert_eq!(ring.take(Duration::ZERO, |_| Ok(true)).unwrap(), Take::Frame(Frame { slot: 1, seq: 2, number: 2 }));
        ring.done(1, true);
        assert_eq!(present(&ring, |_| true), Some((0, 3)));
        assert_eq!(ring.take(Duration::ZERO, |_| Ok(true)).unwrap(), Take::Frame(Frame { slot: 0, seq: 3, number: 3 }));
    }

    #[test]
    fn a_slot_the_gpu_still_writes_is_never_given_and_the_frame_is_skipped() {
        let ring = Ring::new(0);
        for _ in 0..SLOTS {
            let k = ring.claim(|_| true).unwrap();
            ring.filled(k, ring.count());
        }
        // Every waiting frame's copy is still running: the present has no slot and its own frame is skipped.
        assert_eq!(ring.claim(|_| false), None);
        assert_eq!(ring.counts(), (0, 1));
        // Only slot 2's copy finished: it is the one replaced, though not the oldest.
        assert_eq!(ring.claim(|k| k == 2), Some(2));
        // A claimed slot whose copy could not be submitted is free again.
        ring.abandon(2);
        assert_eq!(ring.claim(|k| k == 2), Some(2));
        // Closed: nothing more is taken or given.
        ring.close();
        assert_eq!(ring.claim(|_| true), None);
        assert_eq!(ring.take(Duration::from_secs(5), |_| Ok(true)).unwrap(), Take::Closed);
    }

    #[test]
    fn a_waiting_presenter_wakes_for_a_frame_and_for_the_close() {
        let ring = Arc::new(Ring::new(0));
        let r = ring.clone();
        let t = std::thread::spawn(move || (r.take(Duration::from_secs(30), |_| Ok(true)).unwrap(), r.take(Duration::from_secs(30), |_| Ok(true)).unwrap()));
        let k = ring.claim(|_| true).unwrap();
        let frame = Frame { slot: k, seq: ring.filled(k, ring.count()), number: 1 };
        while ring.claim(|_| true).is_some_and(|j| {
            ring.abandon(j);
            ring.lock().slots[k] != SlotState::Showing
        }) {
            std::thread::yield_now();
        }
        ring.close();
        assert_eq!(t.join().unwrap(), (Take::Frame(frame), Take::Closed));
    }

    #[test]
    fn only_real_gpus_that_report_support_are_named() {
        use ash::vk::Handle;
        let (a, b, c) = (vk::PhysicalDevice::from_raw(1), vk::PhysicalDevice::from_raw(2), vk::PhysicalDevice::from_raw(3));
        let gpus = vec![(a, "RTX 5080".to_string()), (b, "RTX 4090".to_string()), (c, "RX 7600".to_string())];
        let named = can_present(&gpus, a, |_| 2, |p, f| (p == b && f == 1) || p == a);
        assert_eq!(named, ["RTX 4090"], "the second GPU itself and GPUs without support are left out");
        assert!(!crate::preupscale::offload::real_gpu(vk::PhysicalDeviceType::CPU), "llvmpipe is never kept");
        assert!(crate::preupscale::offload::real_gpu(vk::PhysicalDeviceType::DISCRETE_GPU));
        assert!(cannot_present("RTX 5080", &can_present(&gpus, a, |_| 1, |_, _| false)).contains("is the monitor plugged into it?"));
    }

    /// A window that changed its size makes the swapchain suboptimal, which a failure is never replaced by; a surface
    /// without a size and a minimised window do not.
    #[test]
    fn a_resized_window_is_said_to_the_game() {
        let size = |width, height| vk::Extent2D { width, height };
        let shared = Shared::new();
        for quiet in [size(u32::MAX, u32::MAX), size(1280, 720), size(0, 0), size(1280, 720)] {
            shared.note_window(quiet);
            assert_eq!(shared.status(), vk::Result::SUCCESS, "{quiet:?}");
        }
        shared.note_window(size(1920, 1080));
        assert_eq!(shared.status(), vk::Result::SUBOPTIMAL_KHR);
        shared.note(vk::Result::ERROR_OUT_OF_DATE_KHR);
        shared.note_window(size(800, 600));
        assert_eq!(shared.status(), vk::Result::ERROR_OUT_OF_DATE_KHR);
    }

    #[test]
    fn the_trials_refusal_never_hides_the_real_one() {
        let real = not_showing_line(&cannot_present("RTX 5080", &["RTX 4090".into()]));
        assert!(!trial_refusal_may_show(&real), "the desktop's GPU and its fix stay");
        assert!(trial_refusal_may_show(""));
        assert!(trial_refusal_may_show(&not_showing_line(TRIAL_REFUSAL)));
    }

    #[test]
    fn the_refusal_names_the_desktops_gpu_and_the_fix() {
        let gpu = "NVIDIA GeForce RTX 5080 [10de:2c02@0000:05:00.0], NVIDIA 620.70.06";
        let why = cannot_present(gpu, &["NVIDIA GeForce RTX 4090".into()]);
        assert!(why.starts_with("the desktop draws the game's window on NVIDIA GeForce RTX 4090, so NVIDIA GeForce RTX 5080"), "{why}");
        assert!(why.contains("the user guide's second GPU steps"), "{why}");
        assert!(!why.contains("KWIN_DRM_DEVICES") && !why.contains("log in again"), "no desktop setting is prescribed: {why}");
        let line = not_showing_line(&why);
        assert!(line.len() < neural_forge_protocol::REASON_BYTES && line.contains("RTX 4090, so"), "{line}");
        let none = cannot_present(gpu, &[]);
        assert!(none.contains("no other GPU") && none.contains("monitor"), "{none}");
        // Cut on a character's boundary.
        let wide = not_showing_line(&"é".repeat(200));
        assert!(wide.len() < neural_forge_protocol::REASON_BYTES);
    }

    #[test]
    fn an_acquire_gives_a_free_image_or_one_whose_copy_finished() {
        use ImageState::*;
        let images = [Acquired, Copying { slot: 0, seq: 5 }, Free, Copying { slot: 1, seq: 6 }];
        assert_eq!(pick_image(&images, 0, |_, _| false), Some(2));
        assert_eq!(pick_image(&images, 3, |_, _| false), Some(2), "round the end");
        assert_eq!(pick_image(&images, 0, |slot, _| slot == 0), Some(1));
        assert_eq!(pick_image(&images, 3, |slot, seq| slot == 1 && seq == 6), Some(3));
        assert_eq!(pick_image(&[Acquired, Copying { slot: 0, seq: 1 }], 0, |_, _| false), None, "the game waits for a copy");
        assert_eq!(pick_image(&[], 0, |_, _| true), None);
    }

    #[test]
    fn the_real_swapchains_results_reach_the_game_as_a_recreate_or_a_fall_back() {
        assert_eq!(verdict(vk::Result::SUCCESS), Verdict::Shown);
        assert_eq!(verdict(vk::Result::SUBOPTIMAL_KHR), Verdict::Suboptimal);
        assert_eq!(verdict(vk::Result::ERROR_OUT_OF_DATE_KHR), Verdict::Stale(vk::Result::ERROR_OUT_OF_DATE_KHR));
        assert_eq!(verdict(vk::Result::ERROR_SURFACE_LOST_KHR), Verdict::Stale(vk::Result::ERROR_SURFACE_LOST_KHR));
        assert_eq!(verdict(vk::Result::TIMEOUT), Verdict::Busy);
        assert_eq!(verdict(vk::Result::ERROR_DEVICE_LOST), Verdict::Failed);
        // Stale stays; suboptimal never hides it.
        let shared = Shared::new();
        shared.note(vk::Result::SUBOPTIMAL_KHR);
        assert_eq!(shared.status(), vk::Result::SUBOPTIMAL_KHR);
        shared.note(vk::Result::ERROR_OUT_OF_DATE_KHR);
        shared.note(vk::Result::SUBOPTIMAL_KHR);
        assert_eq!(shared.status(), vk::Result::ERROR_OUT_OF_DATE_KHR);
    }

    /// F4: a timeout is "busy, try the next frame" only from the acquire itself.
    #[test]
    fn a_timeout_after_the_acquire_is_a_failure_not_a_busy_swapchain() {
        for busy in [vk::Result::TIMEOUT, vk::Result::NOT_READY] {
            assert_eq!(frame_verdict(busy, false), Verdict::Busy);
            assert_eq!(frame_verdict(busy, true), Verdict::Failed);
        }
        assert_eq!(frame_verdict(vk::Result::ERROR_OUT_OF_DATE_KHR, true), Verdict::Stale(vk::Result::ERROR_OUT_OF_DATE_KHR));
        assert_eq!(frame_verdict(vk::Result::ERROR_DEVICE_LOST, false), Verdict::Failed);
    }

    /// F2: a real old swapchain has the window; the layer's own old one, or none, does not stop the mode.
    #[test]
    fn a_real_old_swapchain_refuses_the_mode_before_the_second_device_is_taken() {
        assert!(early_refusal(true, false).is_some_and(|why| why.contains("next game start")));
        assert_eq!(early_refusal(true, true), None);
        assert_eq!(early_refusal(false, false), None);
        assert!(not_showing_line(early_refusal(true, false).unwrap()).len() < neural_forge_protocol::REASON_BYTES);
    }

    #[test]
    fn the_status_lines_fit_the_channel() {
        let long = "NVIDIA GeForce RTX 5080 (10de:2c02) at 0000:05:00.0, driver 620.70.06, a very long description indeed";
        let line = showing_line(
            long,
            &SecondStats {
                elapsed: Duration::from_secs(1),
                presents: 4_000_000_000,
                shown: 1,
                work_us: u64::MAX,
                copy_us: u64::MAX,
                copies: 1,
                wait_us: u64::MAX,
                pool_full: u64::MAX,
                edited: 0,
            },
        );
        // The GPU name gives up the room the big numbers take, and the line still fits the channel uncut.
        assert!(line.starts_with("second GPU shows the frames: N"), "{line}");
        assert!(line.contains("game 4000000000 fps") && line.ends_with("the viewer is slow"), "{line}");
        assert!(line.len() < neural_forge_protocol::REASON_BYTES, "{}", line.len());
        assert_eq!(showing_line("X", &SecondStats::default()), "second GPU shows the frames: X; game 0 fps, shown 0 fps");
        let not = not_showing_line(&"why ".repeat(100));
        assert!(not.starts_with("second GPU does not show the frames: why") && not.len() < neural_forge_protocol::REASON_BYTES);
    }

    /// The rates the Status line reports over the last second, from given counters and duration (no sleeping): the
    /// issue's own example, the reason for each measured cause, none when the shown rate keeps up, and no nonsense
    /// in a second without frames.
    #[test]
    fn the_showing_line_gives_the_last_second_s_rates() {
        let base = SecondStats {
            elapsed: Duration::from_secs(1),
            presents: 55,
            shown: 26,
            work_us: 26 * 33_000,
            copy_us: 26 * 1_300,
            copies: 26,
            wait_us: 26 * 2_100,
            pool_full: 0,
            edited: 0,
        };
        assert_eq!(
            showing_line("RTX 5080", &base),
            "second GPU shows the frames: RTX 5080; game 55 fps, shown 26 fps, 33.0 ms a frame there, copy 1.3 ms, waiting 2.1 ms, the second GPU is the limit"
        );
        // The shown rate within four fifths of the game's: no cause is clear, nothing is added.
        let keeping_up = SecondStats { shown: 50, wait_us: 50 * 2_100, ..base };
        assert_eq!(
            showing_line("RTX 5080", &keeping_up),
            "second GPU shows the frames: RTX 5080; game 55 fps, shown 50 fps, 17.2 ms a frame there, copy 1.3 ms, waiting 2.1 ms"
        );
        // The presenter spent more time without a finished frame than working, and at least a tenth of the second.
        let starved = SecondStats { work_us: 500_000, wait_us: 600_000, ..base };
        assert!(showing_line("RTX 5080", &starved).ends_with("waiting for the game's GPU"));
        // Less than a tenth of the second is no cause, even where the work was shorter still.
        let short = SecondStats { work_us: 10_000, wait_us: 90_000, ..base };
        assert_eq!(short.reason(), None);
        // The sink's pool was full: the viewer is the limit, whatever the times say.
        let slow_viewer = SecondStats { pool_full: 3, ..starved };
        assert!(showing_line("RTX 5080", &slow_viewer).ends_with("the viewer is slow"));
        // Rates over less than a second: the counters are that second's, over its own duration.
        let half = SecondStats { elapsed: Duration::from_millis(500), presents: 28, shown: 13, ..SecondStats::default() };
        assert!(showing_line("X", &half).starts_with("second GPU shows the frames: X; game 56 fps, shown 26 fps"), "{}", showing_line("X", &half));
        // A second without frames: zeros, no NaN, no division by zero, and no per-frame figures.
        let empty = SecondStats { elapsed: Duration::from_secs(1), ..SecondStats::default() };
        let line = showing_line("X", &empty);
        assert_eq!(line, "second GPU shows the frames: X; game 0 fps, shown 0 fps");
        assert!(!line.contains("nan") && !line.contains("inf"), "{line}");
        // The totals for the log line, unchanged in style.
        assert_eq!(
            totals_line("RTX 5080", 98_765_432, 123_456_789 - 98_765_432, 123.4),
            "second GPU shows the frames: RTX 5080; 98765432 shown, 24691357 skipped (20%), copy 123.4 ms"
        );
    }

    #[test]
    fn the_viewer_line_gives_the_last_second_s_rates() {
        let base = SecondStats { elapsed: Duration::from_secs(1), presents: 55, shown: 50, ..SecondStats::default() };
        assert_eq!(viewer_line(&base), "sent to the viewer: game 55 fps, sent 50 fps, 0 with the model");
        assert_eq!(viewer_line(&SecondStats { edited: 50, ..base }), "sent to the viewer: game 55 fps, sent 50 fps, 50 with the model");
        assert_eq!(
            viewer_line(&SecondStats { shown: 26, pool_full: 29, ..base }),
            "sent to the viewer: game 55 fps, sent 26 fps, 0 with the model, the viewer is slow"
        );
        let none = viewer_line(&SecondStats::default());
        assert_eq!(none, "sent to the viewer: game 0 fps, sent 0 fps, 0 with the model");
        assert!(!none.contains("nan") && !none.contains("inf"), "{none}");
    }

    /// The commands newer than the framework answer for the layer's swapchain themselves and forward any other.
    #[test]
    fn the_newer_swapchain_commands_never_pass_the_layers_handle_on() {
        unsafe extern "system" fn next_timing(_: vk::Device, _: vk::SwapchainKHR, _: *mut std::ffi::c_void, _: *mut u64) -> vk::Result {
            vk::Result::ERROR_SURFACE_LOST_KHR
        }
        // A stand-in device handle: a pointer to its dispatch key.
        let key: usize = 0x1234;
        let device = vk::Device::from_raw(std::ptr::from_ref(&key) as u64);
        let next = unsafe { std::mem::transmute::<PfnSwapchainOut, unsafe extern "system" fn()>(next_timing) };
        unsafe {
            assert_eq!(intercept(device, b"vkGetSwapchainTimingPropertiesEXT", Some(next), false).map(|f| f as usize), Some(next as usize), "off: untouched");
            assert_eq!(intercept(device, b"vkQueueSubmit", Some(next), true).map(|f| f as usize), Some(next as usize), "another command");
            assert!(intercept(device, b"vkGetSwapchainTimingPropertiesEXT", None, true).is_none(), "an absent command stays absent");
            let wrapped = intercept(device, b"vkGetSwapchainTimingPropertiesEXT", Some(next), true).expect("wrapped");
            assert_ne!(wrapped as usize, next as usize);
            let wrapped = std::mem::transmute::<unsafe extern "system" fn(), PfnSwapchainOut>(wrapped);
            // Not the layer's: the next layer answers.
            let other = vk::SwapchainKHR::from_raw(0xdead);
            assert_eq!(wrapped(device, other, std::ptr::null_mut(), std::ptr::null_mut()), vk::Result::ERROR_SURFACE_LOST_KHR);
            // The struct offsets the answers are written at.
            let mut domains = [0xffff_ffffu32; 8];
            assert_eq!(
                get_time_domains(device, other, domains.as_mut_ptr().cast(), std::ptr::null_mut()),
                vk::Result::ERROR_EXTENSION_NOT_PRESENT,
                "never asked for"
            );
        }
    }

    #[test]
    fn only_formats_with_a_known_texel_are_carried() {
        assert_eq!(texel_bytes(vk::Format::B8G8R8A8_UNORM), Some(4));
        assert_eq!(texel_bytes(vk::Format::A2B10G10R10_UNORM_PACK32), Some(4));
        assert_eq!(texel_bytes(vk::Format::R16G16B16A16_SFLOAT), Some(8));
        assert_eq!(texel_bytes(vk::Format::R5G6B5_UNORM_PACK16), None);
    }

    // --- with two devices and a real swapchain (lavapipe's headless surface) ---

    /// The driver's swapchain and surface commands, counted where the sink's second device is asked for them.
    static DRIVER_CALLS: [AtomicUsize; 8] = [const { AtomicUsize::new(0) }; 8];

    /// The rig's loader `vkGetInstanceProcAddr` and instance, for the trampolines below (one rig at a time, with
    /// `--test-threads=1`). The loader's own function, not the `Entry`'s address: the rig is moved before these run.
    static GIPA: AtomicUsize = AtomicUsize::new(0);
    static INSTANCE: AtomicU64 = AtomicU64::new(0);

    /// The rig's loader `vkGetInstanceProcAddr`.
    fn rig_gipa() -> vk::PFN_vkGetInstanceProcAddr {
        // SAFETY: the word stored above is this loader's `vkGetInstanceProcAddr`.
        unsafe { std::mem::transmute(GIPA.load(Ordering::Acquire)) }
    }

    /// The driver's own `vkGetDeviceProcAddr`, and so the raw pointer of `name` on `device`.
    ///
    /// # Safety
    /// `name` is NUL-terminated and the rig's loader is live.
    unsafe fn raw_gdpa(device: vk::Device, name: *const std::ffi::c_char) -> *const std::ffi::c_void {
        let gipa = rig_gipa();
        // SAFETY: `vkGetDeviceProcAddr` is a core name the loader serves for as long as it lives.
        // SAFETY: the loader's pointer is the command's.
        // SAFETY: the loader's pointer is `vkGetDeviceProcAddr`'s.
        let resolve: vk::PFN_vkGetDeviceProcAddr = unsafe { std::mem::transmute(gipa(rig_instance(), c"vkGetDeviceProcAddr".as_ptr())) };
        unsafe { std::mem::transmute::<vk::PFN_vkVoidFunction, *const std::ffi::c_void>(resolve(device, name)) }
    }

    /// The rig's instance, for the loader's queries (the surface queries are instance-level, whatever physical
    /// device they name).
    fn rig_instance() -> vk::Instance {
        vk::Instance::from_raw(INSTANCE.load(Ordering::Acquire))
    }

    /// The loader's own `name` for `instance`, as a raw pointer.
    ///
    /// # Safety
    /// `name` is NUL-terminated and the rig's loader is live.
    unsafe fn raw_gipa(instance: vk::Instance, name: *const std::ffi::c_char) -> *const std::ffi::c_void {
        // SAFETY: the loader's pointer is the command's.
        unsafe { std::mem::transmute::<vk::PFN_vkVoidFunction, *const std::ffi::c_void>(rig_gipa()(instance, name)) }
    }

    // The counted commands: each counts one call and passes the whole call on to the driver's own.
    unsafe extern "system" fn counting_get_swapchain_images(
        device: vk::Device,
        swapchain: vk::SwapchainKHR,
        count: *mut u32,
        images: *mut vk::Image,
    ) -> vk::Result {
        DRIVER_CALLS[0].fetch_add(1, Ordering::Relaxed);
        type F = unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, *mut u32, *mut vk::Image) -> vk::Result;
        (unsafe { std::mem::transmute::<*const std::ffi::c_void, F>(raw_gdpa(device, c"vkGetSwapchainImagesKHR".as_ptr())) })(device, swapchain, count, images)
    }

    unsafe extern "system" fn counting_acquire(
        device: vk::Device,
        swapchain: vk::SwapchainKHR,
        timeout: u64,
        semaphore: vk::Semaphore,
        fence: vk::Fence,
        index: *mut u32,
    ) -> vk::Result {
        DRIVER_CALLS[1].fetch_add(1, Ordering::Relaxed);
        type F = unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, u64, vk::Semaphore, vk::Fence, *mut u32) -> vk::Result;
        (unsafe { std::mem::transmute::<*const std::ffi::c_void, F>(raw_gdpa(device, c"vkAcquireNextImageKHR".as_ptr())) })(
            device, swapchain, timeout, semaphore, fence, index,
        )
    }

    unsafe extern "system" fn counting_acquire2(device: vk::Device, info: *const vk::AcquireNextImageInfoKHR, fence: vk::Fence, index: *mut u32) -> vk::Result {
        DRIVER_CALLS[2].fetch_add(1, Ordering::Relaxed);
        type F = unsafe extern "system" fn(vk::Device, *const vk::AcquireNextImageInfoKHR, vk::Fence, *mut u32) -> vk::Result;
        (unsafe { std::mem::transmute::<*const std::ffi::c_void, F>(raw_gdpa(device, c"vkAcquireNextImage2KHR".as_ptr())) })(device, info, fence, index)
    }

    unsafe extern "system" fn counting_present(device: vk::Device, info: *const vk::PresentInfoKHR) -> vk::Result {
        DRIVER_CALLS[3].fetch_add(1, Ordering::Relaxed);
        type F = unsafe extern "system" fn(vk::Device, *const vk::PresentInfoKHR) -> vk::Result;
        (unsafe { std::mem::transmute::<*const std::ffi::c_void, F>(raw_gdpa(device, c"vkQueuePresentKHR".as_ptr())) })(device, info)
    }

    unsafe extern "system" fn counting_destroy_swapchain(device: vk::Device, swapchain: vk::SwapchainKHR, callbacks: *mut std::ffi::c_void) {
        DRIVER_CALLS[4].fetch_add(1, Ordering::Relaxed);
        type F = unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, *mut std::ffi::c_void);
        (unsafe { std::mem::transmute::<*const std::ffi::c_void, F>(raw_gdpa(device, c"vkDestroySwapchainKHR".as_ptr())) })(device, swapchain, callbacks)
    }

    unsafe extern "system" fn counting_surface_support(physical: vk::PhysicalDevice, family: u32, surface: vk::SurfaceKHR, supported: *mut i32) -> vk::Result {
        DRIVER_CALLS[5].fetch_add(1, Ordering::Relaxed);
        type F = unsafe extern "system" fn(vk::PhysicalDevice, u32, vk::SurfaceKHR, *mut i32) -> vk::Result;
        (unsafe { std::mem::transmute::<*const std::ffi::c_void, F>(raw_gipa(rig_instance(), c"vkGetPhysicalDeviceSurfaceSupportKHR".as_ptr())) })(
            physical, family, surface, supported,
        )
    }

    unsafe extern "system" fn counting_surface_caps(
        physical: vk::PhysicalDevice,
        surface: vk::SurfaceKHR,
        caps: *mut vk::SurfaceCapabilitiesKHR,
    ) -> vk::Result {
        DRIVER_CALLS[6].fetch_add(1, Ordering::Relaxed);
        type F = unsafe extern "system" fn(vk::PhysicalDevice, vk::SurfaceKHR, *mut vk::SurfaceCapabilitiesKHR) -> vk::Result;
        (unsafe { std::mem::transmute::<*const std::ffi::c_void, F>(raw_gipa(rig_instance(), c"vkGetPhysicalDeviceSurfaceCapabilitiesKHR".as_ptr())) })(
            physical, surface, caps,
        )
    }

    unsafe extern "system" fn counting_surface_formats(
        physical: vk::PhysicalDevice,
        surface: vk::SurfaceKHR,
        count: *mut u32,
        formats: *mut vk::SurfaceFormatKHR,
    ) -> vk::Result {
        DRIVER_CALLS[7].fetch_add(1, Ordering::Relaxed);
        type F = unsafe extern "system" fn(vk::PhysicalDevice, vk::SurfaceKHR, *mut u32, *mut vk::SurfaceFormatKHR) -> vk::Result;
        (unsafe { std::mem::transmute::<*const std::ffi::c_void, F>(raw_gipa(rig_instance(), c"vkGetPhysicalDeviceSurfaceFormatsKHR".as_ptr())) })(
            physical, surface, count, formats,
        )
    }

    /// The loader's device proc-address table for the rig's second device, with the swapchain commands counted.
    ///
    /// # Safety
    /// The rig's entry outlives every device made from it.
    fn counting_gdpa(entry: &ash::Entry) -> vk::PFN_vkGetDeviceProcAddr {
        // SAFETY: the loader's pointer, stored as a word so the rig's move cannot leave it dangling.
        let gipa = entry.static_fn().get_instance_proc_addr as usize;
        GIPA.store(gipa, Ordering::Release);
        unsafe extern "system" fn counting(device: vk::Device, name: *const std::ffi::c_char) -> vk::PFN_vkVoidFunction {
            // SAFETY: `name` is the loader's own NUL-terminated name for the duration of the call.
            let asked = unsafe { std::ffi::CStr::from_ptr(name) };
            let found = match asked.to_bytes() {
                b"vkGetSwapchainImagesKHR" => unsafe {
                    std::mem::transmute::<*const std::ffi::c_void, vk::PFN_vkVoidFunction>(counting_get_swapchain_images as *const std::ffi::c_void)
                },
                b"vkAcquireNextImageKHR" => unsafe {
                    std::mem::transmute::<*const std::ffi::c_void, vk::PFN_vkVoidFunction>(counting_acquire as *const std::ffi::c_void)
                },
                b"vkAcquireNextImage2KHR" => unsafe {
                    std::mem::transmute::<*const std::ffi::c_void, vk::PFN_vkVoidFunction>(counting_acquire2 as *const std::ffi::c_void)
                },
                b"vkQueuePresentKHR" => unsafe {
                    std::mem::transmute::<*const std::ffi::c_void, vk::PFN_vkVoidFunction>(counting_present as *const std::ffi::c_void)
                },
                b"vkDestroySwapchainKHR" => unsafe {
                    std::mem::transmute::<*const std::ffi::c_void, vk::PFN_vkVoidFunction>(counting_destroy_swapchain as *const std::ffi::c_void)
                },
                _ => unsafe { std::mem::transmute::<*const std::ffi::c_void, vk::PFN_vkVoidFunction>(raw_gdpa(device, name)) },
            };
            found
        }
        counting as vk::PFN_vkGetDeviceProcAddr
    }

    /// The loader's instance proc-address table, with the surface queries counted.
    ///
    /// # Safety
    /// The rig's entry outlives every instance query made through it.
    fn counting_gipa(entry: &ash::Entry) -> vk::PFN_vkGetInstanceProcAddr {
        // SAFETY: the loader's pointer, stored as a word so the rig's move cannot leave it dangling.
        let gipa = entry.static_fn().get_instance_proc_addr as usize;
        GIPA.store(gipa, Ordering::Release);
        unsafe extern "system" fn counting(instance: vk::Instance, name: *const std::ffi::c_char) -> vk::PFN_vkVoidFunction {
            // SAFETY: `name` is the loader's own NUL-terminated name for the duration of the call.
            match std::ffi::CStr::from_ptr(name).to_bytes() {
                b"vkGetPhysicalDeviceSurfaceSupportKHR" => unsafe {
                    std::mem::transmute::<*const std::ffi::c_void, vk::PFN_vkVoidFunction>(counting_surface_support as *const std::ffi::c_void)
                },
                b"vkGetPhysicalDeviceSurfaceCapabilitiesKHR" => unsafe {
                    std::mem::transmute::<*const std::ffi::c_void, vk::PFN_vkVoidFunction>(counting_surface_caps as *const std::ffi::c_void)
                },
                b"vkGetPhysicalDeviceSurfaceFormatsKHR" => unsafe {
                    std::mem::transmute::<*const std::ffi::c_void, vk::PFN_vkVoidFunction>(counting_surface_formats as *const std::ffi::c_void)
                },
                _ => unsafe { std::mem::transmute::<*const std::ffi::c_void, vk::PFN_vkVoidFunction>(raw_gipa(instance, name)) },
            }
        }
        counting as vk::PFN_vkGetInstanceProcAddr
    }

    /// The counted driver calls so far, in [`DRIVER_CALLS`] order.
    fn driver_counts() -> [usize; DRIVER_CALLS.len()] {
        std::array::from_fn(|i| DRIVER_CALLS[i].load(Ordering::Relaxed))
    }

    /// A plain present on the second device, which first reads the image's first texel (what arrived), can be held
    /// (a slow second GPU) and can fail.
    struct Plain {
        fns: ash::khr::swapchain::Device,
        device: ash::Device,
        stage: Stage,
        pool: vk::CommandPool,
        cmd: vk::CommandBuffer,
        seen: Arc<Mutex<Vec<[u8; 4]>>>,
        hold: Arc<Mutex<()>>,
        fail: Arc<AtomicBool>,
        timeout: Arc<AtomicBool>,
        metadata: Arc<AtomicUsize>,
        /// The `VK_KHR_present_id` of every present the presenter made (none where it chained no id).
        ids: Arc<Mutex<Vec<u64>>>,
        /// The second device has the `presentId` feature on: where it is off, the id is recorded and the structure
        /// taken out of the chain, so a driver without the feature never sees it.
        feature: bool,
    }

    // SAFETY: handles, and a mapped pointer into memory it owns, used by the presenter thread only.
    unsafe impl Send for Plain {}
    unsafe impl Sync for Plain {}

    impl Shower for Plain {
        unsafe fn create_swapchain(&self, info: &vk::SwapchainCreateInfoKHR) -> ash::prelude::VkResult<vk::SwapchainKHR> {
            let mut info = *info;
            info.image_usage |= vk::ImageUsageFlags::TRANSFER_SRC;
            unsafe { self.fns.create_swapchain(&info, None) }
        }

        unsafe fn present(&self, queue: vk::Queue, info: &vk::PresentInfoKHR, _steady: bool) -> vk::Result {
            let _held = self.hold.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if self.fail.load(Ordering::Acquire) {
                return vk::Result::ERROR_DEVICE_LOST;
            }
            if self.timeout.load(Ordering::Acquire) {
                return vk::Result::TIMEOUT;
            }
            unsafe {
                let (swapchain, index) = (*info.p_swapchains, *info.p_image_indices);
                let image = self.fns.get_swapchain_images(swapchain).unwrap()[index as usize];
                let d = &self.device;
                d.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                let (present, src) = (vk::ImageLayout::PRESENT_SRC_KHR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                let a = [layout_barrier(image, present, src, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_READ)];
                d.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &a,
                );
                d.cmd_copy_image_to_buffer(self.cmd, image, src, self.stage.buffer, &[whole(vk::Extent2D { width: 1, height: 1 })]);
                let b = [layout_barrier(image, src, present, vk::AccessFlags::TRANSFER_READ, vk::AccessFlags::empty())];
                d.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &b,
                );
                d.end_command_buffer(self.cmd).unwrap();
                let cmds = [self.cmd];
                d.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], vk::Fence::null()).unwrap();
                d.queue_wait_idle(queue).unwrap();
                let mut texel = [0u8; 4];
                std::ptr::copy_nonoverlapping(self.stage.ptr, texel.as_mut_ptr(), 4);
                self.seen.lock().unwrap().push(texel);
                let mut stripped = *info;
                let mut node = info.p_next as *mut vk::BaseOutStructure;
                let mut prev: *mut vk::BaseOutStructure = std::ptr::null_mut();
                while !node.is_null() {
                    if (*node).s_type == vk::StructureType::PRESENT_ID_KHR {
                        let id = &*node.cast::<vk::PresentIdKHR>();
                        self.ids.lock().unwrap().push(*id.p_present_ids);
                        if !self.feature {
                            // Unlink it, keeping every other structure of the chain.
                            let next = (*node).p_next;
                            if prev.is_null() {
                                stripped.p_next = next.cast::<std::ffi::c_void>();
                            } else {
                                (*prev).p_next = next;
                            }
                        }
                        break;
                    }
                    prev = node;
                    node = (*node).p_next;
                }
                match self.fns.queue_present(queue, &stripped) {
                    Ok(false) => vk::Result::SUCCESS,
                    Ok(true) => vk::Result::SUBOPTIMAL_KHR,
                    Err(e) => e,
                }
            }
        }

        unsafe fn create_pool(&self, _pool: &Arc<Mutex<crate::gpu2_sink::Pool>>, _handle: vk::SwapchainKHR, _info: &vk::SwapchainCreateInfoKHR) {}

        unsafe fn destroy_swapchain(&self, swapchain: vk::SwapchainKHR) {
            unsafe { self.fns.destroy_swapchain(swapchain, None) }
        }

        unsafe fn set_hdr_metadata(&self, _swapchain: vk::SwapchainKHR, _metadata: &vk::HdrMetadataEXT) {
            self.metadata.fetch_add(1, Ordering::Relaxed);
        }

        unsafe fn free_delivery_commands(&self, _device: &ash::Device) {}
    }

    /// The sink rig's shower, which notes with each delivered frame whether the layer's finished-frame path would work
    /// on it.
    struct Noting {
        queue: Option<crate::gpu2_copy::Queue>,
        inner: Box<dyn Shower>,
        steady: Arc<Mutex<Vec<bool>>>,
    }

    impl Shower for Noting {
        unsafe fn create_swapchain(&self, info: &vk::SwapchainCreateInfoKHR) -> ash::prelude::VkResult<vk::SwapchainKHR> {
            unsafe { self.inner.create_swapchain(info) }
        }

        unsafe fn create_pool(&self, pool: &Arc<Mutex<crate::gpu2_sink::Pool>>, handle: vk::SwapchainKHR, info: &vk::SwapchainCreateInfoKHR) {
            unsafe { self.inner.create_pool(pool, handle, info) }
        }

        unsafe fn present(&self, queue: vk::Queue, info: &vk::PresentInfoKHR, steady: bool) -> vk::Result {
            let _queue = self.queue.map(|q| q.lock.guard());
            let result = unsafe { self.inner.present(queue, info, steady) };
            self.steady.lock().unwrap().push(self.inner.engages(unsafe { *info.p_swapchains }));
            result
        }

        unsafe fn destroy_swapchain(&self, swapchain: vk::SwapchainKHR) {
            unsafe { self.inner.destroy_swapchain(swapchain) }
        }

        unsafe fn set_hdr_metadata(&self, swapchain: vk::SwapchainKHR, metadata: &vk::HdrMetadataEXT) {
            unsafe { self.inner.set_hdr_metadata(swapchain, metadata) }
        }

        unsafe fn free_delivery_commands(&self, device: &ash::Device) {
            unsafe { self.inner.free_delivery_commands(device) }
        }
    }

    pub(super) struct Rig {
        /// One rig's test at a time: they share statics. Given back after everything else of the rig.
        _turn: crate::gpu2_sink::Turn,
        _entry: ash::Entry,
        instance: ash::Instance,
        physical: vk::PhysicalDevice,
        game: ash::Device,
        queue: vk::Queue,
        pool: vk::CommandPool,
        cmd: vk::CommandBuffer,
        semaphores: [vk::Semaphore; 2],
        pub(super) second: Arc<Second>,
        surface: vk::SurfaceKHR,
        seen: Arc<Mutex<Vec<[u8; 4]>>>,
        ids: Arc<Mutex<Vec<u64>>>,
        /// Whether the model could work on each frame delivered to the sink ([`Noting`]).
        steady: Arc<Mutex<Vec<bool>>>,
        hold: Arc<Mutex<()>>,
        fail: Arc<AtomicBool>,
        timeout: Arc<AtomicBool>,
        metadata: Arc<AtomicUsize>,
        // The second device, its pool, the staging buffer the frames are copied into, its memory and its mapping.
        other: (ash::Device, vk::CommandPool, vk::Buffer, vk::DeviceMemory, *mut u8),
        import: bool,
        dma: Option<crate::gpu2_copy::Queue>,
    }

    const EXTENT: vk::Extent2D = vk::Extent2D { width: 64, height: 48 };

    impl Rig {
        /// `None` without a Vulkan device that has a headless surface and swapchains (lavapipe has both).
        fn new() -> Option<Self> {
            Self::with(false, true)
        }

        /// With `import`, both devices have `VK_EXT_external_memory_host` (`None` where it is not offered). With
        /// `present_id`, `Second.present_id`: the layer chains the present number, and the shower records it and
        /// takes the structure out of the chain where the driver's device has the feature off.
        fn with(import: bool, present_id: bool) -> Option<Self> {
            Self::build(import, present_id, false)
        }

        /// `windowless`: a null surface will do where the driver has no headless one (NVIDIA), for the sink, which
        /// presents to no window. A rig that cannot be made says SKIP: a test that did not run is not a pass.
        pub(super) fn build(import: bool, present_id: bool, windowless: bool) -> Option<Self> {
            Self::build_features(import, present_id, windowless, false, false)
        }

        fn build_features(import: bool, present_id: bool, windowless: bool, sink: bool, export: bool) -> Option<Self> {
            let mut missing_semaphore_fd = false;
            let rig = Self::try_build(import, present_id, windowless, sink, export, &mut missing_semaphore_fd);
            if missing_semaphore_fd {
                println!("SKIP: rig missing VK_KHR_external_semaphore_fd (cross-device semaphore export)");
                return None;
            }
            if rig.is_none() {
                println!("SKIP: no rig on this driver (a headless surface, swapchains, or the extension asked for is missing)");
                assert_ne!(neural_forge_protocol::env::var("NEURAL_FORGE_REQUIRE_VULKAN").as_deref(), Some("1"), "the required Vulkan rig could not start");
            }
            rig
        }

        fn try_build(import: bool, present_id: bool, windowless: bool, sink: bool, export: bool, missing_semaphore_fd: &mut bool) -> Option<Self> {
            fn checked<T, E: std::fmt::Debug>(result: Result<T, E>, step: &str) -> Option<T> {
                result.inspect_err(|e| println!("rig {step}: {e:?}")).ok()
            }
            let turn = crate::gpu2_sink::Turn::take();
            unsafe {
                let entry = checked(ash::Entry::load(), "load")?;
                let offered = checked(entry.enumerate_instance_extension_properties(None), "instance extensions")?;
                let has = |n: &std::ffi::CStr| offered.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
                // A sink needs no surface, including on a driver advertising an unsupported
                // headless route. Do not create/query one merely to test its buffer bridge.
                let headless = !windowless && has(ash::ext::headless_surface::NAME);
                if !has(ash::khr::surface::NAME) || !(headless || windowless) {
                    println!("rig instance lacks surface/headless support (windowless={windowless})");
                    return None;
                }
                let mut names = vec![ash::khr::surface::NAME.as_ptr()];
                if headless {
                    names.push(ash::ext::headless_surface::NAME.as_ptr());
                }
                let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
                let instance = checked(
                    entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&names), None),
                    "instance",
                )?;
                INSTANCE.store(instance.handle().as_raw(), Ordering::Release);
                let physicals = checked(instance.enumerate_physical_devices(), "physical devices")?;
                // Loader ordering can change between instances when both hardware and lavapipe
                // are visible. Card runs must exercise the card; an explicit lavapipe ICD still
                // exposes only its CPU device and takes the fallback below.
                let physical = *physicals
                    .iter()
                    .find(|&&p| instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU)
                    .or_else(|| physicals.first())?;
                let props = instance.get_physical_device_properties(physical);
                println!("rig GPU: {}", std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy());
                let surface = match headless {
                    true => ash::ext::headless_surface::Instance::new(&entry, &instance)
                        .create_headless_surface(&vk::HeadlessSurfaceCreateInfoEXT::default(), None)
                        .ok()?,
                    false => vk::SurfaceKHR::null(),
                };
                let fns = SurfaceFns::load(counting_gipa(&entry), instance.handle())?;
                if headless {
                    let mut supported = vk::FALSE;
                    let _ = (fns.support)(physical, 0, surface, &mut supported);
                    if supported == vk::FALSE {
                        return None;
                    }
                }
                if import
                    && !instance
                        .enumerate_device_extension_properties(physical)
                        .is_ok_and(|e| e.iter().any(|x| x.extension_name_as_c_str() == Ok(crate::EXTERNAL_MEMORY_HOST_EXTENSION)))
                {
                    return None;
                }
                // The second device enables the feature where the GPU has it; the shower takes the structure out of
                // the chain where it is off, so the driver never sees it without the feature on.
                let mut present_id_features = vk::PhysicalDevicePresentIdFeaturesKHR::default();
                let feature = crate::preupscale::offload::present_id_feature(&instance, physical, &mut present_id_features);
                // Local pools export image memory but use local timelines. Only an actual
                // cross-device consumer needs semaphore FDs. Windowless says nothing about either.
                let mut required = vec![ash::khr::swapchain::NAME];
                if sink {
                    required.push(ash::khr::external_memory_fd::NAME);
                }
                if export {
                    required.push(ash::khr::external_semaphore_fd::NAME);
                }
                let listed = checked(instance.enumerate_device_extension_properties(physical), "device extensions")?;
                let missing: Vec<_> = required.iter().copied().filter(|n| !crate::gpu2_sink::test_has_extension(&listed, n)).collect();
                if !missing.is_empty() {
                    *missing_semaphore_fd = missing == [ash::khr::external_semaphore_fd::NAME];
                    println!("rig missing extension: {missing:?}");
                    ash::khr::surface::Instance::new(&entry, &instance).destroy_surface(surface, None);
                    instance.destroy_instance(None);
                    return None;
                }
                let mut timelines = vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);
                let families = instance.get_physical_device_queue_family_properties(physical);
                let base = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&[1.0])];
                let transfer = crate::transfer_queues(&families, &base);
                let mut make = |id: bool| {
                    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&[1.0])];
                    let mut exts: Vec<_> = required.iter().map(|n| n.as_ptr()).collect();
                    if import {
                        exts.push(crate::EXTERNAL_MEMORY_HOST_EXTENSION.as_ptr());
                    }
                    if id {
                        exts.push(ash::khr::present_id::NAME.as_ptr());
                    }
                    let qs = transfer.as_ref().map_or(queues.as_slice(), |q| q.infos.as_slice());
                    let mut info = vk::DeviceCreateInfo::default().queue_create_infos(qs).enabled_extension_names(&exts);
                    if sink {
                        info = info.push_next(&mut timelines);
                    }
                    if id {
                        info = info.push_next(&mut present_id_features);
                    }
                    checked(instance.create_device(physical, &info, None), "device")
                };
                let (game, other) = (make(false)?, make(feature)?);
                let queue = game.get_device_queue(0, 0);
                let dma = transfer.as_ref().map(|q| crate::gpu2_copy::Queue {
                    family: q.family,
                    queue: game.get_device_queue(q.family, q.index),
                    lock: crate::shared_queue::SharedQueue::new(q.family, q.index),
                });
                let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(0).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
                let pool = game.create_command_pool(&pool_info, None).ok()?;
                let cmd = game.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).ok()?[0];
                let semaphores = [game.create_semaphore(&Default::default(), None).ok()?, game.create_semaphore(&Default::default(), None).ok()?];
                let other_pool = other.create_command_pool(&pool_info, None).ok()?;
                let other_cmd =
                    other.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(other_pool).command_buffer_count(1)).ok()?[0];
                let stage = Stage::new(&other, &instance, physical, 4, vk::BufferUsageFlags::TRANSFER_DST, true).ok()?;
                let (seen, hold, fail, timeout, metadata) = (Arc::default(), Arc::default(), Arc::default(), Arc::default(), Arc::default());
                let ids = Arc::default();
                let other_parts = (other.clone(), other_pool, stage.buffer, stage.memory, stage.ptr);
                let shower = Plain {
                    fns: ash::khr::swapchain::Device::new(&instance, &other),
                    device: other.clone(),
                    stage,
                    pool: other_pool,
                    cmd: other_cmd,
                    seen: Arc::clone(&seen),
                    hold: Arc::clone(&hold),
                    fail: Arc::clone(&fail),
                    timeout: Arc::clone(&timeout),
                    metadata: Arc::clone(&metadata),
                    ids: Arc::clone(&ids),
                    feature,
                };
                let _ = shower.pool;
                let other_queue = other.get_device_queue(0, 0);
                let second = Arc::new(Second::new(
                    other,
                    instance.clone(),
                    physical,
                    other_queue,
                    0,
                    fns,
                    Box::new(shower),
                    "the test's second device".into(),
                    import,
                    present_id,
                    false,
                    None,
                ));
                Some(Self {
                    _turn: turn,
                    _entry: entry,
                    instance,
                    physical,
                    game,
                    queue,
                    pool,
                    cmd,
                    semaphores,
                    second,
                    surface,
                    seen,
                    ids,
                    steady: Arc::default(),
                    hold,
                    fail,
                    timeout,
                    metadata,
                    other: other_parts,
                    import,
                    dma,
                })
            }
        }

        fn info(&self, old: vk::SwapchainKHR) -> vk::SwapchainCreateInfoKHR<'static> {
            vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface)
                .min_image_count(4)
                .image_format(vk::Format::B8G8R8A8_UNORM)
                .image_color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR)
                .image_extent(EXTENT)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST)
                .pre_transform(vk::SurfaceTransformFlagsKHR::IDENTITY)
                .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                .present_mode(vk::PresentModeKHR::FIFO)
                .old_swapchain(old)
        }

        /// A [`Rig`] whose second GPU shows the frames through a finished-frame sink's pool: the second device has a
        /// record of its own (the finished-frame path, as on a game's device) and every swapchain command the driver
        /// is asked for through it is counted.
        fn with_sink() -> Option<Self> {
            Self::with_sink_at("/nowhere/nf-sink-rig.sock")
        }

        /// [`Rig::with_sink`], with the session's consumer path: a test can listen there and drive the session like
        /// a real consumer.
        fn with_sink_at(path: &'static str) -> Option<Self> {
            Self::with_sink_options(path, false)
        }

        fn with_sink_options(path: &'static str, upload: bool) -> Option<Self> {
            Self::build_sink(path, upload, true)
        }

        /// Buffer-only sink tests need no surface; the one-frame window test needs a real headless surface.
        fn build_sink(path: &'static str, upload: bool, windowless: bool) -> Option<Self> {
            Self::build_sink_export(path, upload, windowless, false)
        }

        fn build_sink_export(path: &'static str, upload: bool, windowless: bool, export: bool) -> Option<Self> {
            unsafe {
                let mut rig = Self::build_features(false, false, windowless, true, export)?;
                let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&[1.0])];
                let exts = [ash::khr::swapchain::NAME.as_ptr()];
                let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&exts);
                // SAFETY: the rig's device is live and its entry and instance outlive the record.
                let record = crate::device::NeuralForgeDeviceInfo::new(
                    Some(Arc::new(rig.instance.clone())),
                    crate::device::SurfaceQueries { caps: None, formats: None },
                    rig.physical,
                    Arc::new(rig.other.0.clone()),
                    counting_gdpa(&rig._entry),
                    &info,
                    false,
                );
                // The channel's header, so a test reads the Status line the presenter publishes.
                let channel = neural_forge_protocol::ShmHeader::default();
                channel.init_defaults();
                let channel: &'static neural_forge_protocol::ShmHeader = Box::leak(Box::new(channel));
                let upload = upload.then(|| crate::gpu2_copy::Queue {
                    family: 0,
                    queue: rig.other.0.get_device_queue(0, 0),
                    lock: crate::shared_queue::SharedQueue::new(0, 0),
                });
                let mut second = Second::new(
                    rig.other.0.clone(),
                    rig.instance.clone(),
                    rig.physical,
                    rig.other.0.get_device_queue(0, 0),
                    0,
                    rig.second.surface,
                    Box::new(Noting { queue: upload, inner: record.into_shower(), steady: Arc::clone(&rig.steady) }),
                    rig.second.name.clone(),
                    false,
                    false,
                    true,
                    Some(channel),
                );
                // Local consumers use local timelines even on a card capable of exporting.
                second.sink_no_export = !export;
                second.upload = upload;
                // The rig's sink has a path (the session needs one) and no consumer.
                crate::gpu2_sink::set_sink_path(Some(path));
                let second = Arc::new(second);
                rig.second = second;
                Some(rig)
            }
        }

        /// The rig's sink session, made READY: the rig has no consumer, and the frames go to the pool as they do
        /// with one that never reads.
        fn ready_sink(rig: &Rig) {
            let session = rig.second.sink_session().expect("the rig's second has a session");
            let mut g = session.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            g.force_ready();
        }

        /// The pool of the rig's one sink target (the tests run one at a time, with `--test-threads=1`).
        fn sink(&self) -> Arc<Mutex<crate::gpu2_sink::Pool>> {
            let all = POOLS.read().unwrap_or_else(std::sync::PoisonError::into_inner);
            assert_eq!(all.len(), 1, "the rig registered one pool");
            let (handle, pool) = all[0].clone();
            assert!(is_pool(handle), "the layer's handle has the pool's bit: {handle:?}");
            pool
        }

        /// The consumer of the sink: it releases the pool's images up to `value` on its released timeline.
        fn release(&self, pool: &Arc<Mutex<crate::gpu2_sink::Pool>>, value: u64) {
            let released = pool.lock().unwrap().released();
            let signals = [released];
            let values = [value];
            let mut signal = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&values);
            let submit = [vk::SubmitInfo::default().signal_semaphores(&signals).push_next(&mut signal)];
            // SAFETY: the timeline is live on this device, and this test is the consumer.
            unsafe { self.other.0.queue_submit(self.second.queue, &submit, vk::Fence::null()) }.unwrap();
            // SAFETY: as above.
            unsafe { self.other.0.queue_wait_idle(self.second.queue) }.unwrap();
        }

        /// The first texel of one of the pool's images, after the frame it holds was delivered.
        fn texel(&self, pool: &Arc<Mutex<crate::gpu2_sink::Pool>>, index: usize) -> [u8; 4] {
            let (d, cp, buffer, _, ptr) = &self.other;
            let image = pool.lock().unwrap().images()[index];
            // SAFETY: `cmd` comes from `cp` of a device live for the call.
            let cmds = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(*cp).command_buffer_count(1)) }.unwrap();
            let cmd = cmds[0];
            unsafe {
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                // The consumer's half of `Pool::finish`'s handover (the same layouts and families), the read, and the
                // image back as that release left it: a frame may be read twice, and the pool may take it back.
                let (present, general) = (vk::ImageLayout::PRESENT_SRC_KHR, vk::ImageLayout::GENERAL);
                let (family, external) = (self.second.family, vk::QUEUE_FAMILY_EXTERNAL);
                let all = vk::PipelineStageFlags::ALL_COMMANDS;
                let acquire = layout_barrier(image, present, general, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_READ)
                    .src_queue_family_index(external)
                    .dst_queue_family_index(family);
                d.cmd_pipeline_barrier(cmd, all, all, vk::DependencyFlags::empty(), &[], &[], &[acquire]);
                d.cmd_copy_image_to_buffer(cmd, image, general, *buffer, &[whole(vk::Extent2D { width: 1, height: 1 })]);
                let back = layout_barrier(image, general, present, vk::AccessFlags::empty(), vk::AccessFlags::empty());
                d.cmd_pipeline_barrier(cmd, all, all, vk::DependencyFlags::empty(), &[], &[], &[back]);
                let release = layout_barrier(image, present, general, vk::AccessFlags::empty(), vk::AccessFlags::empty())
                    .src_queue_family_index(family)
                    .dst_queue_family_index(external);
                d.cmd_pipeline_barrier(cmd, all, all, vk::DependencyFlags::empty(), &[], &[], &[release]);
                d.end_command_buffer(cmd).unwrap();
                let cmds = [cmd];
                d.queue_submit(self.second.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], vk::Fence::null()).unwrap();
                d.queue_wait_idle(self.second.queue).unwrap();
                let mut texel = [0u8; 4];
                std::ptr::copy_nonoverlapping(*ptr, texel.as_mut_ptr(), 4);
                d.free_command_buffers(*cp, &cmds);
                texel
            }
        }

        fn create(&self, info: &vk::SwapchainCreateInfoKHR, old: Option<&Arc<Virtual>>) -> Result<Arc<Virtual>, String> {
            self.create_copy(info, old, None)
        }

        fn create_copy(
            &self,
            info: &vk::SwapchainCreateInfoKHR,
            old: Option<&Arc<Virtual>>,
            copy: Option<crate::gpu2_copy::Queue>,
        ) -> Result<Arc<Virtual>, String> {
            let game = GameDevice {
                device: &self.game,
                instance: &self.instance,
                physical: self.physical,
                // The test's one queue, used by one thread: the game's and the layer's own.
                signal: Signal { queue: self.queue, lock: crate::shared_queue::SharedQueue::new(0, 0) },
                copy,
                import: self.import,
            };
            unsafe { Virtual::create(&game, &self.second, info, old) }.map(|h| lookup(h).expect("registered"))
        }

        /// A real, unregistered swapchain whose presenter has not started: deterministic driver-fault tests.
        fn unstarted(&self, overrides: &[(&std::ffi::CStr, *const std::ffi::c_void)]) -> Virtual {
            unsafe {
                let game = ash::Device::load_with(
                    |name| overrides.iter().find(|(n, _)| *n == name).map_or_else(|| raw_gdpa(self.game.handle(), name.as_ptr()), |(_, f)| *f),
                    self.game.handle(),
                );
                let info = self.info(vk::SwapchainKHR::null());
                let (sc, images, _) = self.second.create_swapchain(&info, vk::SwapchainKHR::null()).unwrap();
                let gd = GameDevice {
                    device: &game,
                    instance: &self.instance,
                    physical: self.physical,
                    signal: Signal { queue: self.queue, lock: crate::shared_queue::SharedQueue::new(0, 0) },
                    copy: None,
                    import: self.import,
                };
                Virtual::build(&gd, &self.second, &info, u64::from(EXTENT.width * EXTENT.height * 4), sc, images, 0).unwrap()
            }
        }

        fn handle(v: &Arc<Virtual>) -> vk::SwapchainKHR {
            vk::SwapchainKHR::from_raw(Arc::as_ptr(v) as u64)
        }

        /// The game's frame: acquire, clear the image to `shade`, present. Returns the present's result.
        fn frame(&self, v: &Virtual, shade: u8) -> vk::Result {
            self.frame_on(v, shade, Some(0))
        }

        /// [`Self::frame`], presented as on a queue of `family` (as the layer knows it).
        fn frame_on(&self, v: &Virtual, shade: u8, family: Option<u32>) -> vk::Result {
            self.frame_with(v, shade, |index, waits| unsafe { v.present(self.queue, family, index, waits, vk::Fence::null()) })
        }

        fn frame_with(&self, v: &Virtual, shade: u8, present: impl FnOnce(u32, &[vk::Semaphore]) -> vk::Result) -> vk::Result {
            self.frame_using(v, shade, present, true)
        }

        fn frame_using(&self, v: &Virtual, shade: u8, present: impl FnOnce(u32, &[vk::Semaphore]) -> vk::Result, wait: bool) -> vk::Result {
            unsafe {
                let d = &self.game;
                let index = match v.acquire(5_000_000_000, self.semaphores[0], vk::Fence::null()) {
                    Ok(i) => i,
                    Err(e) => return e,
                };
                let image = v.images()[index as usize];
                d.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                let dst = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
                let a = [layout_barrier(image, vk::ImageLayout::UNDEFINED, dst, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE)];
                d.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &a,
                );
                let colour = vk::ClearColorValue { float32: [f32::from(shade) / 255.0, 0.0, 0.0, 1.0] };
                d.cmd_clear_color_image(self.cmd, image, dst, &colour, &[color_range()]);
                let b = [layout_barrier(image, dst, vk::ImageLayout::PRESENT_SRC_KHR, vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::empty())];
                d.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &b,
                );
                d.end_command_buffer(self.cmd).unwrap();
                let (waits, stages, cmds, signals) = ([self.semaphores[0]], [vk::PipelineStageFlags::TRANSFER], [self.cmd], [self.semaphores[1]]);
                let submit =
                    [vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages).command_buffers(&cmds).signal_semaphores(&signals)];
                d.queue_submit(self.queue, &submit, vk::Fence::null()).unwrap();
                let r = present(index, &[self.semaphores[1]]);
                // The test's one command buffer is recorded again for the next frame. The gated
                // card proof instead uses a bounded marker fence, so a regression cannot hang here.
                if wait {
                    d.queue_wait_idle(self.queue).unwrap();
                }
                r
            }
        }

        fn wait_for(&self, v: &Virtual, frames: u64) {
            let t = Instant::now();
            while {
                let (shown, skipped) = v.ring.counts();
                shown + skipped < frames
            } {
                assert!(t.elapsed() < Duration::from_secs(20), "the presenter did not account for {frames} frames: {:?}", v.ring.counts());
                std::thread::sleep(Duration::from_millis(2));
            }
        }

        fn wait_notified(&self, v: &Virtual, frames: u64) {
            self.wait_for(v, frames);
            // Accounting precedes the session's FRAME notification. Forced disconnect/READY
            // transitions in tests must wait until that iteration has entirely finished.
            let t = Instant::now();
            let pass = v.shared.passes.load(Ordering::Acquire);
            while !v.ring.lock().closed && v.shared.passes.load(Ordering::Acquire) == pass {
                assert!(t.elapsed() < Duration::from_secs(20), "the presenter did not finish its frame notification");
                std::thread::sleep(Duration::from_millis(2));
            }
        }

        /// Why the presenter stopped, once it says so: it counts the frame (`wait_for`) a moment before.
        fn stopped(&self) -> String {
            let t = Instant::now();
            loop {
                if let Some(why) = self.second.failed() {
                    return why;
                }
                assert!(t.elapsed() < Duration::from_secs(20), "the presenter did not stop");
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        /// The present ids the presenter's presents carried, in order.
        fn ids(&self) -> Vec<u64> {
            self.ids.lock().unwrap().clone()
        }

        /// The shades shown so far (the red channel of each shown frame's first texel; BGRA).
        fn shades(&self) -> Vec<u8> {
            self.seen.lock().unwrap().iter().map(|t| t[2]).collect()
        }
    }

    impl Drop for Rig {
        fn drop(&mut self) {
            unsafe {
                let _ = self.game.device_wait_idle();
                for s in self.semaphores {
                    self.game.destroy_semaphore(s, None);
                }
                self.game.destroy_command_pool(self.pool, None);
                self.game.destroy_device(None);
                let (other, pool, buffer, memory, _) = &self.other;
                let _ = other.device_wait_idle();
                other.destroy_command_pool(*pool, None);
                other.destroy_buffer(*buffer, None);
                other.free_memory(*memory, None);
                other.destroy_device(None);
                ash::khr::surface::Instance::new(&self._entry, &self.instance).destroy_surface(self.surface, None);
                self.instance.destroy_instance(None);
            }
        }
    }

    #[test]
    fn every_frame_reaches_the_second_devices_swapchain_unchanged_when_it_keeps_up() {
        let Some(rig) = Rig::new() else { return };
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        assert!(v.images().len() >= 4);
        v.set_hdr_metadata(&vk::HdrMetadataEXT::default());
        for n in 0..8u64 {
            assert_eq!(rig.frame(&v, 10 + 20 * n as u8), vk::Result::SUCCESS);
            rig.wait_for(&v, n + 1);
        }
        assert_eq!(rig.shades(), (0..8).map(|n| 10 + 20 * n).collect::<Vec<u8>>());
        assert_eq!(v.ring.counts(), (8, 0));
        assert_eq!(v.shared_slots(), 0, "without host-memory import on both devices each slot is copied once");
        assert_eq!(rig.metadata.load(Ordering::Relaxed), 1, "the game's HDR metadata reached the real swapchain once");
        assert!(rig.second.failed().is_none());
        assert!(unsafe { destroy(Rig::handle(&v)) });
        assert!(lookup(Rig::handle(&v)).is_none());
        assert!(!rig.second.busy.load(Ordering::Acquire));
    }

    /// Where both devices import host memory, every slot is the same pages on both and the frames arrive the same,
    /// with nothing copied by the CPU.
    #[test]
    fn frames_cross_through_host_memory_both_devices_import() {
        let Some(rig) = Rig::with(true, true) else { return };
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        assert_eq!(v.shared_slots(), SLOTS);
        for n in 0..9u64 {
            assert_eq!(rig.frame(&v, 10 + 20 * n as u8), vk::Result::SUCCESS);
            rig.wait_for(&v, n + 1);
        }
        assert_eq!(rig.shades(), (0..9).map(|n| 10 + 20 * n).collect::<Vec<u8>>());
        assert!(unsafe { destroy(Rig::handle(&v)) });
        // Another swapchain gets and frees its own pages.
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("another");
        assert_eq!(v.shared_slots(), SLOTS);
        assert!(unsafe { destroy(Rig::handle(&v)) });
    }

    #[test]
    fn a_slow_second_device_skips_frames_and_never_holds_the_game() {
        let Some(rig) = Rig::new() else { return };
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        let held = rig.hold.lock().unwrap();
        let t = Instant::now();
        for n in 0..12u8 {
            assert_eq!(rig.frame(&v, 10 + 20 * n), vk::Result::SUCCESS, "frame {n}");
        }
        let took = t.elapsed();
        drop(held);
        rig.wait_for(&v, 12);
        let (shown, skipped) = v.ring.counts();
        let shades = rig.shades();
        assert_eq!(shown as usize, shades.len());
        assert!(shown <= 3 && skipped >= 9, "{shown} shown, {skipped} skipped in {took:?}");
        assert_eq!(*shades.last().unwrap(), 10 + 20 * 11, "the newest frame is the one shown last: {shades:?}");
        assert!(shades.windows(2).all(|w| w[0] < w[1]), "never an older frame after a newer one: {shades:?}");
        assert!(unsafe { destroy(Rig::handle(&v)) });
    }

    #[test]
    fn a_recreated_swapchain_replaces_the_real_one_and_the_old_one_is_out_of_date() {
        let Some(rig) = Rig::new() else { return };
        let old = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        assert_eq!(rig.frame(&old, 50), vk::Result::SUCCESS);
        rig.wait_for(&old, 1);
        let mut info = rig.info(Rig::handle(&old));
        info.image_extent = vk::Extent2D { width: 96, height: 64 };
        let new = rig.create(&info, Some(&old)).expect("the replacement");
        // The old one takes no more frames; what the game still holds of it can be released and destroyed.
        assert_eq!(old.acquire(0, vk::Semaphore::null(), vk::Fence::null()), Err(vk::Result::ERROR_OUT_OF_DATE_KHR));
        assert!(unsafe { destroy(Rig::handle(&old)) });
        assert_eq!(new.extent.width, 96);
        assert_eq!(rig.frame(&new, 90), vk::Result::SUCCESS);
        rig.wait_for(&new, 1);
        assert_eq!(rig.shades(), vec![50, 90]);
        // A second swapchain beside a live one is refused (one presenter has the second device's queue).
        let beside = rig.create(&rig.info(vk::SwapchainKHR::null()), None);
        assert!(beside.is_err_and(|why| why.contains("already shows")));
        assert!(unsafe { destroy(Rig::handle(&new)) });
    }

    #[test]
    fn a_failure_on_the_second_device_asks_the_game_for_a_new_swapchain_of_its_own() {
        let Some(rig) = Rig::new() else { return };
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        assert_eq!(rig.frame(&v, 30), vk::Result::SUCCESS);
        rig.wait_for(&v, 1);
        rig.fail.store(true, Ordering::Release);
        assert_eq!(rig.frame(&v, 60), vk::Result::SUCCESS, "handed over before the failure is known");
        rig.wait_for(&v, 2);
        assert!(rig.second.failed().is_some_and(|why| why.contains("ERROR_DEVICE_LOST")));
        assert_eq!(v.shared.status(), vk::Result::ERROR_OUT_OF_DATE_KHR);
        // The game's next acquire is told to recreate; a present of an image it still holds too, its waits consumed.
        assert_eq!(v.acquire(0, vk::Semaphore::null(), vk::Fence::null()), Err(vk::Result::ERROR_OUT_OF_DATE_KHR));
        assert_eq!(rig.shades(), vec![30], "nothing was shown after the failure");
        // The recreate is refused, and leaves the surface free: a swapchain of the game's own device is made on it.
        let again = rig.create(&rig.info(Rig::handle(&v)), Some(&v));
        assert!(again.is_err_and(|why| why.contains("given up earlier")));
        assert!(!rig.second.busy.load(Ordering::Acquire));
        let fns = ash::khr::swapchain::Device::new(&rig.instance, &rig.game);
        let own = unsafe { fns.create_swapchain(&rig.info(vk::SwapchainKHR::null()), None) }.expect("the game's own swapchain on the freed surface");
        unsafe { fns.destroy_swapchain(own, None) };
        assert!(unsafe { destroy(Rig::handle(&v)) });
    }

    /// F1: after the first swapchain is refused, the second device's side shows nothing and is taken out of the
    /// registry, so what was lent for it (the offload device) goes back and can be taken again; a side that shows a
    /// swapchain stays.
    #[test]
    fn a_refused_first_swapchain_gives_the_second_device_back() {
        let Some(rig) = Rig::new() else { return };
        static HOSTS: Hosts<&'static str> = Hosts::new();
        let game = rig.game.handle();
        let second = HOSTS.get_or_make(game, || Ok((rig.second.clone(), "the lent device"))).unwrap();
        assert!(HOSTS.hosts(rig.second.device.handle()));
        let mut info = rig.info(vk::SwapchainKHR::null());
        info.image_format = vk::Format::R5G6B5_UNORM_PACK16;
        assert!(rig.create(&info, None).is_err());
        let (back, lent) = HOSTS.take_if_idle(game).expect("idle after the refusal: given back");
        assert!(Arc::ptr_eq(&back, &second));
        assert_eq!(lent, "the lent device");
        assert!(!HOSTS.hosts(rig.second.device.handle()) && HOSTS.take(game).is_none());
        // While a swapchain is shown, the side is not idle and stays.
        HOSTS.get_or_make(game, || Ok((rig.second.clone(), "again"))).unwrap();
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        assert!(HOSTS.take_if_idle(game).is_none());
        assert!(unsafe { destroy(Rig::handle(&v)) });
        assert_eq!(HOSTS.take_if_idle(game).map(|(_, lent)| lent), Some("again"));
    }

    /// F3: making a side may ask the registry (the teardown of a half-made record of the second device does): it
    /// does not run under the registry's lock. With the lock held this test never returns.
    #[test]
    fn a_side_is_made_with_the_registry_unlocked() {
        let Some(rig) = Rig::new() else { return };
        static HOSTS: Hosts<u32> = Hosts::new();
        let game = rig.game.handle();
        let other = rig.second.device.handle();
        // A failed make that looks itself up leaves nothing behind.
        let failed = HOSTS.get_or_make(game, || {
            assert!(!HOSTS.hosts(other));
            assert!(HOSTS.take(game).is_none());
            Err("the present queue could not be taken".into())
        });
        assert_eq!(failed.err().as_deref(), Some("the present queue could not be taken"));
        assert!(!HOSTS.hosts(other));
        // One that succeeds is there afterwards, and the next call returns it without making another.
        let made = HOSTS.get_or_make(game, || {
            assert!(!HOSTS.hosts(other));
            Ok((rig.second.clone(), 1))
        });
        assert!(made.is_ok() && HOSTS.hosts(other));
        let again = HOSTS.get_or_make(game, || panic!("there is one")).unwrap();
        assert!(Arc::ptr_eq(&again, &rig.second));
        assert_eq!(HOSTS.take(game).map(|(_, kept)| kept), Some(1));
    }

    /// F4 in a run: a timeout from the present of an acquired image is a failure (the game gets its own swapchain),
    /// not a busy swapchain that is tried again with the image still acquired.
    #[test]
    fn a_timeout_showing_an_acquired_image_falls_back() {
        let Some(rig) = Rig::new() else { return };
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        rig.timeout.store(true, Ordering::Release);
        assert_eq!(rig.frame(&v, 30), vk::Result::SUCCESS);
        rig.wait_for(&v, 1);
        assert!(rig.second.failed().is_some_and(|why| why.contains("TIMEOUT")), "{:?}", rig.second.failed());
        assert_eq!(v.acquire(0, vk::Semaphore::null(), vk::Fence::null()), Err(vk::Result::ERROR_OUT_OF_DATE_KHR));
        assert!(unsafe { destroy(Rig::handle(&v)) });
    }

    /// F5: a present on a queue whose frames cannot be copied out (its family unknown, or another than the first
    /// present's) asks the game for its own swapchain instead of returning success with a frozen picture.
    #[test]
    fn a_present_that_cannot_be_copied_out_falls_back() {
        let Some(rig) = Rig::new() else { return };
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        assert_eq!(rig.frame_on(&v, 30, None), vk::Result::ERROR_OUT_OF_DATE_KHR, "the queue's family is unknown");
        assert!(rig.second.failed().is_some_and(|why| why.contains("cannot be copied out")));
        assert_eq!(v.acquire(0, vk::Semaphore::null(), vk::Fence::null()), Err(vk::Result::ERROR_OUT_OF_DATE_KHR));
        assert!(unsafe { destroy(Rig::handle(&v)) });
        // Another family than the first present's.
        let Some(rig) = Rig::new() else { return };
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        assert_eq!(rig.frame(&v, 30), vk::Result::SUCCESS);
        rig.wait_for(&v, 1);
        assert_eq!(rig.frame_on(&v, 60, Some(7)), vk::Result::ERROR_OUT_OF_DATE_KHR);
        assert!(rig.second.failed().is_some());
        assert_eq!(rig.shades(), vec![30]);
        assert!(unsafe { destroy(Rig::handle(&v)) });
    }

    /// F7: a swapchain that replaces one already released has the second device like any other: a second one
    /// beside it is refused.
    #[test]
    fn a_swapchain_replacing_a_released_one_holds_the_second_device() {
        let Some(rig) = Rig::new() else { return };
        let old = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        old.release_second();
        assert!(!rig.second.busy.load(Ordering::Acquire));
        let new = rig.create(&rig.info(Rig::handle(&old)), Some(&old)).expect("the replacement");
        assert!(rig.second.busy.load(Ordering::Acquire));
        assert!(rig.create(&rig.info(vk::SwapchainKHR::null()), None).is_err_and(|why| why.contains("already shows")));
        assert_eq!(rig.frame(&new, 40), vk::Result::SUCCESS);
        rig.wait_for(&new, 1);
        assert_eq!(rig.shades(), vec![40]);
        assert!(unsafe { destroy(Rig::handle(&old)) } && unsafe { destroy(Rig::handle(&new)) });
    }

    #[test]
    fn a_swapchain_the_second_device_cannot_show_is_refused_with_nothing_left_behind() {
        let Some(rig) = Rig::new() else { return };
        let mut info = rig.info(vk::SwapchainKHR::null());
        info.image_format = vk::Format::R5G6B5_UNORM_PACK16;
        assert!(rig.create(&info, None).is_err_and(|why| why.contains("format")));
        let mut info = rig.info(vk::SwapchainKHR::null());
        info.image_color_space = vk::ColorSpaceKHR::HDR10_ST2084_EXT;
        info.image_format = vk::Format::A2B10G10R10_UNORM_PACK32;
        assert!(rig.create(&info, None).is_err_and(|why| why.contains("does not offer")));
        assert!(!rig.second.busy.load(Ordering::Acquire));
        // And the next one that can be shown is.
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        assert!(unsafe { destroy(Rig::handle(&v)) });
    }

    // --- the finished-frame sink as the second target ---

    /// Every frame the game presents reaches the pool's own image, carrying the game's present number, and the
    /// sequence rises by one per frame. The driver of the second device is never asked for a swapchain or a surface.
    #[test]
    fn the_sink_takes_every_frame_with_its_own_number_and_a_sequence_rising_by_one() {
        let Some(rig) = Rig::with_sink() else { return };
        let before = driver_counts();
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        Rig::ready_sink(&rig);
        let pool = rig.sink();
        for n in 0..6u64 {
            let shade = 10 + 20 * n as u8;
            assert_eq!(rig.frame(&v, shade), vk::Result::SUCCESS, "frame {n}");
            rig.wait_for(&v, n + 1);
            let info = pool.lock().unwrap().last().expect("the pool took the frame");
            assert_eq!(info.source_present, n + 1, "the frame carries the game's present number of its own present");
            assert_eq!(info.sequence, n + 1, "the sequence rises by one per frame");
            assert_eq!(rig.texel(&pool, info.index as usize)[2], shade, "the frame's pixels are the game's");
            // The consumer takes the frame: its image is free for the next one.
            rig.release(&pool, info.sequence);
        }
        assert_eq!(v.ring.counts(), (6, 0), "nothing dropped, nothing held back");
        assert_eq!(pool.lock().unwrap().last().map(|f| f.sequence), Some(6));
        assert_eq!(rig.second.failed(), None, "a full pool would not be an error, and none filled here");
        assert_eq!(driver_counts(), before, "the driver's swapchain and surface commands were never called");
        assert!(unsafe { destroy(Rig::handle(&v)) });
        assert!(pool.lock().unwrap().reclaim(true).is_ok(), "every image was released, so the pool is given back");
    }

    /// No consumer and no READY: the frame is dropped before the upload and the model work, the game keeps its pace,
    /// and the pool's image is never offered.
    #[test]
    fn a_frame_with_no_ready_consumer_is_dropped_before_the_upload() {
        let Some(rig) = Rig::with_sink() else { return };
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        let pool = rig.sink();
        // No `Rig::ready_sink`: the session waits for a consumer that is not there.
        for n in 0..3u64 {
            assert_eq!(rig.frame(&v, 10 + 20 * n as u8), vk::Result::SUCCESS, "frame {n}");
            rig.wait_for(&v, n + 1);
        }
        assert_eq!(v.ring.counts(), (0, 3), "every frame was dropped before the upload");
        assert!(pool.lock().unwrap().last().is_none(), "the pool never took a frame");
        assert_eq!(rig.second.failed(), None, "a consumer that is not there is not a GPU error");
        assert!(unsafe { destroy(Rig::handle(&v)) });
        assert!(pool.lock().unwrap().reclaim(true).is_ok(), "nothing was offered, so the pool is given back");
    }

    #[test]
    fn bridge_copy_buffers_keep_image_layouts_on_the_game_family() {
        let Some(rig) = Rig::with_sink() else { return };
        // Lavapipe has a single family; use the same real queue to exercise the fenced
        // two-submit path there. The ignored card test proves the distinct-family case.
        let copy = crate::gpu2_copy::Queue { family: 0, queue: rig.queue, lock: crate::shared_queue::SharedQueue::new(0, 0) };
        let mut old = None;
        for generation in 0..3 {
            let mut info = rig.info(old.as_ref().map_or(vk::SwapchainKHR::null(), Rig::handle));
            info.image_extent.width += generation * 16;
            let v = rig.create_copy(&info, old.as_ref(), Some(copy)).unwrap();
            if let Some(old) = old.take() {
                assert!(unsafe { destroy(Rig::handle(&old)) });
            }
            Rig::ready_sink(&rig);
            assert_eq!(rig.frame(&v, 45 + generation as u8), vk::Result::SUCCESS);
            rig.wait_for(&v, 1);
            let pool = rig.sink();
            let frame = pool.lock().unwrap().last().unwrap();
            assert_eq!(frame.source_present, u64::from(generation) + 1);
            assert_eq!(rig.texel(&pool, frame.index as usize)[2], 45 + generation as u8);
            assert!(v.lock().copy.is_some());
            old = Some(v);
        }
        assert!(unsafe { destroy(Rig::handle(&old.unwrap())) });
        rig.second.shutdown();
    }

    #[test]
    fn bridge_lookahead_survives_resize_disconnect_and_failed_delivery() {
        let Some(rig) = Rig::with_sink_options("/nowhere/nf-upload-rig.sock", true) else { return };
        let mut old = None;
        for generation in 0..3 {
            let mut info = rig.info(old.as_ref().map_or(vk::SwapchainKHR::null(), Rig::handle));
            info.image_extent.width += 16 * generation;
            let v = rig.create(&info, old.as_ref()).unwrap();
            if let Some(old) = old.take() {
                assert!(unsafe { destroy(Rig::handle(&old)) });
            }
            rig.second.sink_session().unwrap().lock().unwrap().force_closed();
            assert_eq!(rig.frame(&v, 15), vk::Result::SUCCESS);
            rig.wait_notified(&v, 1);
            assert_eq!(v.ring.counts(), (0, 1), "no upload/delivery before READY");
            Rig::ready_sink(&rig);
            assert_eq!(rig.frame(&v, 85), vk::Result::SUCCESS);
            rig.wait_notified(&v, 2);
            let pool = rig.sink();
            let frame = pool.lock().unwrap().last().unwrap();
            assert_eq!(frame.source_present, u64::from(generation) * 4 + 2);
            assert_eq!(rig.texel(&pool, frame.index as usize)[2], 85);
            rig.second.sink_session().unwrap().lock().unwrap().force_closed();
            assert_eq!(rig.frame(&v, 95), vk::Result::SUCCESS);
            rig.wait_notified(&v, 3);
            Rig::ready_sink(&rig);
            assert_eq!(rig.frame(&v, 105), vk::Result::SUCCESS);
            rig.wait_notified(&v, 4);
            let last = pool.lock().unwrap().last().unwrap();
            assert_eq!(last.source_present, u64::from(generation) * 4 + 4);
            assert_eq!(rig.texel(&pool, last.index as usize)[2], 105);
            old = Some(v);
        }
        let v = old.unwrap();
        rig.second.fail_upload.store(true, Ordering::Release);
        assert_eq!(rig.frame(&v, 150), vk::Result::SUCCESS);
        rig.wait_notified(&v, 5);
        assert!(rig.stopped().contains("showing a frame failed"));
        assert!(unsafe { destroy(Rig::handle(&v)) });
        rig.second.shutdown();
    }

    #[test]
    fn bridge_failed_dma_submit_keeps_only_the_successful_source_fence() {
        thread_local! {
            static FNS: std::cell::RefCell<Option<ash::DeviceFnV1_0>> = const { std::cell::RefCell::new(None) };
            static FAILED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
            static DRAINS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
            static WAITED: std::cell::RefCell<Vec<vk::Fence>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        unsafe extern "system" fn submit(q: vk::Queue, n: u32, infos: *const vk::SubmitInfo, fence: vk::Fence) -> vk::Result {
            if n > 0 {
                let info = unsafe { &*infos };
                if info.command_buffer_count > 0 && info.signal_semaphore_count == 0 && info.wait_semaphore_count == 1 && !FAILED.replace(true) {
                    return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
                }
                if info.command_buffer_count == 0 && info.wait_semaphore_count > 0 {
                    DRAINS.set(DRAINS.get() + 1);
                }
            }
            unsafe { FNS.with_borrow(|f| f.as_ref().unwrap().queue_submit)(q, n, infos, fence) }
        }
        unsafe extern "system" fn wait(d: vk::Device, n: u32, fences: *const vk::Fence, all: vk::Bool32, timeout: u64) -> vk::Result {
            WAITED.with_borrow_mut(|v| v.extend_from_slice(unsafe { std::slice::from_raw_parts(fences, n as usize) }));
            unsafe { FNS.with_borrow(|f| f.as_ref().unwrap().wait_for_fences)(d, n, fences, all, timeout) }
        }
        let Some(rig) = Rig::with_sink() else { return };
        FNS.set(Some(rig.game.fp_v1_0().clone()));
        FAILED.set(false);
        DRAINS.set(0);
        WAITED.with_borrow_mut(Vec::clear);
        let mut v = rig.unstarted(&[(c"vkQueueSubmit", submit as *const () as _), (c"vkWaitForFences", wait as *const () as _)]);
        v.copy_queue = Some(crate::gpu2_copy::Queue { family: 0, queue: rig.queue, lock: crate::shared_queue::SharedQueue::new(0, 0) });
        let maintenance = unsafe { rig.game.create_fence(&Default::default(), None) }.unwrap();
        assert_eq!(rig.frame_with(&v, 57, |i, waits| unsafe { v.present(rig.queue, Some(0), i, waits, maintenance) }), vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        assert!(FAILED.get());
        assert_eq!(DRAINS.get(), 0, "source submit already consumed the game's waits");
        let inner = v.lock();
        assert!(inner.slot_seq.iter().all(|&seq| seq == 0), "failed host DMA owns no fence");
        let copy = inner.copy.as_ref().unwrap();
        let source = copy.slots.iter().find(|slot| slot.submitted).unwrap().source;
        assert!(unsafe { rig.game.get_fence_status(source) }.unwrap());
        assert!(unsafe { rig.game.get_fence_status(maintenance) }.unwrap());
        drop(inner);
        v.release_second();
        unsafe {
            v.free_game();
            rig.game.destroy_fence(maintenance, None);
        }
        assert_eq!(WAITED.with_borrow(Clone::clone), vec![source], "teardown never waits the reset but unsubmitted host fence");
        rig.second.shutdown();
    }

    #[test]
    fn bridge_reuse_waits_for_the_source_fence_too() {
        thread_local! {
            static FNS: std::cell::RefCell<Option<ash::DeviceFnV1_0>> = const { std::cell::RefCell::new(None) };
            static SOURCE: std::cell::Cell<vk::Fence> = const { std::cell::Cell::new(vk::Fence::null()) };
        }
        unsafe extern "system" fn status(d: vk::Device, fence: vk::Fence) -> vk::Result {
            if fence == SOURCE.get() {
                return vk::Result::NOT_READY;
            }
            unsafe { FNS.with_borrow(|f| f.as_ref().unwrap().get_fence_status)(d, fence) }
        }
        let Some(rig) = Rig::with_sink() else { return };
        FNS.set(Some(rig.game.fp_v1_0().clone()));
        let mut v = rig.unstarted(&[(c"vkGetFenceStatus", status as *const () as _)]);
        v.copy_queue = Some(crate::gpu2_copy::Queue { family: 0, queue: rig.queue, lock: crate::shared_queue::SharedQueue::new(0, 0) });
        assert_eq!(rig.frame(&v, 57), vk::Result::SUCCESS);
        let (k, seq, source) = {
            let inner = v.lock();
            let k = inner.slot_seq.iter().position(|&s| s != 0).unwrap();
            (k, inner.slot_seq[k], inner.copy.as_ref().unwrap().slots[k].source)
        };
        assert!(v.fence_done(k), "transfer completed");
        v.ring.done(k, true);
        for _ in 1..SLOTS {
            v.ring.claim(|slot| slot != k).unwrap();
        }
        // Simulate the permitted host observation: transfer done, source fence not yet signaled.
        SOURCE.set(source);
        assert_eq!(rig.frame(&v, 68), vk::Result::SUCCESS);
        let after = v.lock().slot_seq[k];
        SOURCE.set(vk::Fence::null());
        v.release_second();
        unsafe {
            v.free_game();
        }
        rig.second.shutdown();
        assert_eq!(after, seq, "a pending source fence prevents slot reuse even after transfer completion");
    }

    #[test]
    fn bridge_game_resources_are_destroyed_after_device_loss() {
        thread_local! {
            static FNS: std::cell::RefCell<Option<ash::DeviceFnV1_0>> = const { std::cell::RefCell::new(None) };
            static POOLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        }
        unsafe extern "system" fn wait(_: vk::Device, _: u32, _: *const vk::Fence, _: vk::Bool32, _: u64) -> vk::Result {
            vk::Result::ERROR_DEVICE_LOST
        }
        unsafe extern "system" fn pool(d: vk::Device, p: vk::CommandPool, a: *const vk::AllocationCallbacks) {
            POOLS.set(POOLS.get() + 1);
            unsafe { FNS.with_borrow(|f| f.as_ref().unwrap().destroy_command_pool)(d, p, a) };
        }
        let Some(rig) = Rig::with_sink() else { return };
        FNS.set(Some(rig.game.fp_v1_0().clone()));
        let mut v = rig.unstarted(&[(c"vkWaitForFences", wait as *const () as _), (c"vkDestroyCommandPool", pool as *const () as _)]);
        v.copy_queue = Some(crate::gpu2_copy::Queue { family: 0, queue: rig.queue, lock: crate::shared_queue::SharedQueue::new(0, 0) });
        assert_eq!(rig.frame(&v, 57), vk::Result::SUCCESS);
        // The real submissions are idle; only the teardown's result is injected.
        v.release_second();
        POOLS.set(0);
        // This injected result must not latch unrelated tests' process-wide loss state.
        crate::note_secondary_device(rig.game.handle(), true);
        unsafe {
            v.free_game();
        }
        crate::note_secondary_device(rig.game.handle(), false);
        let freed = POOLS.get();
        if freed == 0 {
            // Clean up a deliberately failed regression without repeating the injected loss.
            v.game = rig.game.clone();
            unsafe {
                v.free_game();
            }
        }
        rig.second.shutdown();
        assert_eq!(freed, 2, "both the source and DMA command pools are freed on device loss");
    }

    #[test]
    fn bridge_sink_upload_timeout_stops_before_reusing_the_reader() {
        static FNS: Mutex<Option<ash::DeviceFnV1_0>> = Mutex::new(None);
        static TARGET: AtomicU64 = AtomicU64::new(0);
        static INJECTED: AtomicBool = AtomicBool::new(false);
        static RESULT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
        unsafe extern "system" fn submit(q: vk::Queue, n: u32, infos: *const vk::SubmitInfo, fence: vk::Fence) -> vk::Result {
            if n > 0 {
                let info = unsafe { &*infos };
                if info.command_buffer_count > 0 && info.signal_semaphore_count == 0 {
                    TARGET.store(fence.as_raw(), Ordering::Release);
                }
            }
            let f = FNS.lock().unwrap().as_ref().unwrap().queue_submit;
            unsafe { f(q, n, infos, fence) }
        }
        unsafe extern "system" fn wait(d: vk::Device, n: u32, fences: *const vk::Fence, all: vk::Bool32, timeout: u64) -> vk::Result {
            let f = FNS.lock().unwrap().as_ref().unwrap().wait_for_fences;
            let result = unsafe { f(d, n, fences, all, timeout) };
            if result == vk::Result::SUCCESS
                && n == 1
                && unsafe { (*fences).as_raw() } == TARGET.load(Ordering::Acquire)
                && !INJECTED.swap(true, Ordering::AcqRel)
            {
                return vk::Result::from_raw(RESULT.load(Ordering::Acquire));
            }
            result
        }
        for error in [vk::Result::TIMEOUT, vk::Result::NOT_READY] {
            let Some(mut rig) = Rig::with_sink_options("/nowhere/nf-timeout.sock", true) else { return };
            *FNS.lock().unwrap() = Some(rig.second.device.fp_v1_0().clone());
            TARGET.store(0, Ordering::Release);
            INJECTED.store(false, Ordering::Release);
            RESULT.store(error.as_raw(), Ordering::Release);
            unsafe {
                let overrides = [(c"vkQueueSubmit", submit as *const () as *const std::ffi::c_void), (c"vkWaitForFences", wait as *const () as _)];
                let device = ash::Device::load_with(
                    |name| overrides.iter().find(|(n, _)| *n == name).map_or_else(|| raw_gdpa(rig.other.0.handle(), name.as_ptr()), |(_, f)| *f),
                    rig.other.0.handle(),
                );
                Arc::get_mut(&mut rig.second).unwrap().device = device;
            }
            let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).unwrap();
            Rig::ready_sink(&rig);
            assert_eq!(rig.frame(&v, 57), vk::Result::SUCCESS);
            rig.wait_for(&v, 1);
            // Closing here also bounds the old implementation, which would keep presenting.
            v.ring.close();
            v.release_second();
            let failed = rig.second.failed();
            assert!(unsafe { destroy(Rig::handle(&v)) });
            rig.second.shutdown();
            assert!(INJECTED.load(Ordering::Acquire), "post-submit fault exercised");
            assert!(failed.is_some_and(|s| s.contains("showing a frame failed")), "post-submit {error:?} must retire the presenter");
        }
    }

    /// A blocked DMA engine cannot block the game's graphics queue. Both fences and real
    /// image bytes are checked; run explicitly on a card with a transfer-only family.
    #[test]
    #[ignore = "requires a card with a private transfer-only queue"]
    fn bridge_dma_does_not_hold_the_game_queue_and_preserves_waits() {
        struct Gate<'a> {
            rig: &'a Rig,
            v: &'a Arc<Virtual>,
            queue: crate::gpu2_copy::Queue,
            semaphore: vk::Semaphore,
            released: bool,
        }
        impl Gate<'_> {
            fn release(&mut self) {
                if !self.released {
                    unsafe { self.rig.game.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(self.semaphore).value(1)) }.unwrap();
                    self.released = true;
                }
            }
        }
        impl Drop for Gate<'_> {
            fn drop(&mut self) {
                unsafe {
                    if !self.released {
                        let _ = self.rig.game.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(self.semaphore).value(1));
                    }
                    {
                        let _lock = self.queue.lock.guard();
                        let _ = self.rig.game.queue_wait_idle(self.queue.queue);
                    }
                    let _ = destroy(Rig::handle(self.v));
                    self.rig.second.shutdown();
                    self.rig.game.destroy_semaphore(self.semaphore, None);
                }
            }
        }
        let rig = Rig::with_sink().expect("a Vulkan sink rig");
        let queue = rig.dma.expect("a spare transfer-only queue");
        let v = rig.create_copy(&rig.info(vk::SwapchainKHR::null()), None, Some(queue)).unwrap();
        Rig::ready_sink(&rig);
        unsafe {
            let mut timeline = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let semaphore = rig.game.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut timeline), None).unwrap();
            let mut gate = Gate { rig: &rig, v: &v, queue, semaphore, released: false };
            let mut values = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&[1]);
            let waits = [semaphore];
            let stages = [vk::PipelineStageFlags::TRANSFER];
            rig.game
                .queue_submit(
                    queue.queue,
                    &[vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages).push_next(&mut values)],
                    vk::Fence::null(),
                )
                .unwrap();
            let result = rig.frame_using(&v, 73, |i, waits| v.present(rig.queue, Some(0), i, waits, vk::Fence::null()), false);
            let marker = rig.game.create_fence(&Default::default(), None).unwrap();
            let progressed = rig
                .game
                .queue_submit(rig.queue, &[], marker)
                .and_then(|()| rig.game.wait_for_fences(&[marker], true, crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64));
            let observed = {
                let inner = v.lock();
                inner.copy.as_ref().and_then(|copy| {
                    inner
                        .slot_seq
                        .iter()
                        .position(|&seq| seq != 0)
                        .map(|k| (rig.game.get_fence_status(copy.slots[k].source).unwrap(), rig.game.get_fence_status(v.stages[k].fence).unwrap()))
                })
            };
            // Unblock and destroy before asserting, including on a regression: never leave a
            // queued wait behind for Rig::drop's device wait, or leak a viewer generation.
            gate.release();
            rig.wait_for(&v, 1);
            rig.game.wait_for_fences(&[marker], true, crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64).unwrap();
            rig.game.destroy_fence(marker, None);
            let pool = rig.sink();
            let frame = pool.lock().unwrap().last();
            let output = frame.map(|f| (f.source_present, rig.texel(&pool, f.index as usize)[2]));
            drop(gate);
            assert_eq!(result, vk::Result::SUCCESS);
            assert!(progressed.is_ok(), "graphics work behind present finished while DMA was gated");
            assert_eq!(observed, Some((true, false)), "source finished, host write still gated on the other family");
            assert_eq!(output, Some((1, 73)), "pixels and the present's binary wait/source identity survived");
        }
    }

    /// The DMA lookahead keeps working while the consumer of frame N is busy. This runs
    /// real uploads even on a one-queue lavapipe device, with per-call queue synchronization.
    #[test]
    fn bridge_upload_replaces_the_candidate_during_network_work() {
        let mut rig = Rig::build(false, false, true).expect("a Vulkan rig");
        let q = crate::gpu2_copy::Queue { family: 0, queue: rig.second.queue, lock: crate::shared_queue::SharedQueue::new(0, 0) };
        Arc::get_mut(&mut rig.second).unwrap().upload = Some(q);
        let bytes = 4096;
        let ring = Arc::new(Ring::new(0));
        let shared = Arc::new(Shared::new());
        let mut stages = Vec::new();
        let mut sources = Vec::new();
        unsafe {
            for k in 0..SLOTS {
                let stage = Stage::new(&rig.other.0, &rig.instance, rig.physical, bytes, vk::BufferUsageFlags::TRANSFER_SRC, false).unwrap();
                std::ptr::write_bytes(stage.ptr, 30 + k as u8, bytes as usize);
                let fence = rig.game.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).unwrap();
                sources.push((stage.ptr as usize, fence));
                stages.push(stage);
            }
            let worker = upload::Worker::new(&rig.second, &ring, &shared, &sources, &stages, bytes, &rig.game, vk::CommandBuffer::null()).unwrap().unwrap();
            worker.enable(true);
            let fill = |number| {
                let k = ring.claim(|_| true).unwrap();
                ring.filled(k, number);
                k
            };
            let first_slot = fill(101);
            let first = loop {
                if let Some(frame) = worker.take().unwrap() {
                    break frame;
                }
            };
            assert_eq!((first.frame.slot, first.frame.number), (first_slot, 101));
            // Frame N is retained, just as while the network works on it. Two successive
            // source frames must both upload; the candidate replaces 102 with 103.
            fill(102);
            worker.wait_candidate(102);
            let newest_slot = fill(103);
            worker.wait_candidate(103);
            let next = worker.take().unwrap().unwrap();
            assert_eq!((next.frame.slot, next.frame.number), (newest_slot, 103));
            assert_eq!(ring.tally().2, 1, "only the replaced frame was skipped");
            let dst = Stage::new(&rig.other.0, &rig.instance, rig.physical, bytes, vk::BufferUsageFlags::TRANSFER_DST, true).unwrap();
            let cmds =
                rig.other.0.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(rig.other.1).command_buffer_count(1)).unwrap();
            let cmd = cmds[0];
            rig.other.0.begin_command_buffer(cmd, &Default::default()).unwrap();
            rig.other.0.cmd_copy_buffer(cmd, next.buffer, dst.buffer, &[vk::BufferCopy::default().size(bytes)]);
            rig.other.0.end_command_buffer(cmd).unwrap();
            let waits = [first.ready, next.ready];
            let masks = [vk::PipelineStageFlags::TRANSFER; 2];
            {
                let _guard = q.lock.guard();
                rig.other
                    .0
                    .queue_submit(
                        q.queue,
                        &[vk::SubmitInfo::default().command_buffers(&cmds).wait_semaphores(&waits).wait_dst_stage_mask(&masks)],
                        vk::Fence::null(),
                    )
                    .unwrap();
                rig.other.0.queue_wait_idle(q.queue).unwrap();
            }
            assert_eq!(*dst.ptr, 30 + newest_slot as u8, "pixels and source_present stayed together");
            rig.other.0.free_command_buffers(rig.other.1, &cmds);
            dst.destroy(&rig.other.0);
            worker.release(first.id, true);
            worker.release(next.id, true);
            ring.done(first.frame.slot, true);
            ring.done(next.frame.slot, true);
            ring.close();
            drop(worker);
            for (stage, (_, fence)) in stages.iter().zip(&sources) {
                stage.destroy(&rig.other.0);
                rig.game.destroy_fence(*fence, None);
            }
        }
    }

    /// The whole chain with a real viewer process (`cargo xtask finished-frame-probe --sink`): 4K frames, a resize, a
    /// viewer killed and started again. It needs a GPU that exports timelines and the built xtask, so it is run by hand:
    /// `NEURAL_FORGE_TEST_VIEWER=<xtask> cargo test -p neural-forge-layer --lib -- --ignored --nocapture a_viewer_process`.
    #[test]
    #[ignore = "needs NEURAL_FORGE_TEST_VIEWER and a GPU that exports timeline semaphores"]
    fn a_viewer_process_gets_the_frames_across_a_resize_and_a_restart() {
        use std::os::unix::fs::PermissionsExt;
        struct Viewer(std::process::Child);
        impl Drop for Viewer {
            fn drop(&mut self) {
                if !matches!(self.0.try_wait(), Ok(Some(_))) {
                    let _ = self.0.kill();
                }
                let _ = self.0.wait();
            }
        }
        struct Cleanup {
            second: Arc<Second>,
            handles: Vec<vk::SwapchainKHR>,
            dir: std::path::PathBuf,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                for &handle in self.handles.iter().rev() {
                    unsafe {
                        destroy(handle);
                    }
                }
                self.second.shutdown();
                let _ = std::fs::remove_dir_all(&self.dir);
            }
        }
        let viewer = std::env::var("NEURAL_FORGE_TEST_VIEWER").expect("NEURAL_FORGE_TEST_VIEWER names the xtask binary");
        let dir = std::env::temp_dir().join(format!("nf-viewer-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let path: &'static str = Box::leak(dir.join("viewer.sock").to_str().unwrap().to_string().into_boxed_str());
        let start = |extra: &[&str]| {
            let png = dir.join("png");
            Viewer(
                std::process::Command::new(&viewer)
                    .args(["finished-frame-probe", "--sink", path, "--save", png.to_str().unwrap()])
                    .args(extra)
                    .spawn()
                    .expect("the viewer starts"),
            )
        };
        let Some(mut rig) = Rig::build_sink_export(path, false, true, true) else {
            std::fs::remove_dir_all(&dir).unwrap();
            return;
        };
        if let Some(copy) = rig.dma {
            Arc::get_mut(&mut rig.second).unwrap().upload = Some(crate::gpu2_copy::Queue {
                family: copy.family,
                queue: unsafe { rig.other.0.get_device_queue(copy.family, copy.lock.index) },
                lock: crate::shared_queue::SharedQueue::new(copy.family, copy.lock.index),
            });
        }
        let mut cleanup = Cleanup { second: rig.second.clone(), handles: Vec::new(), dir: dir.clone() };
        let mut info = rig.info(vk::SwapchainKHR::null());
        info.image_extent = vk::Extent2D { width: 3840, height: 2160 };
        let first = rig.create_copy(&info, None, rig.dma).expect("a 4K swapchain");
        cleanup.handles.push(Rig::handle(&first));
        let delivered = || rig.second.sink_session().unwrap().lock().unwrap().counts().0;
        let mut n = 0u64;
        // Frames at about 60 fps until the viewer has `more` more of them.
        let mut play = |v: &Arc<Virtual>, more: u64| {
            let (goal, t) = (delivered() + more, Instant::now());
            while delivered() < goal {
                assert!(t.elapsed() < Duration::from_secs(30), "the viewer got {} of {goal} frames: {:?}", delivered(), rig.second.failed());
                assert_eq!(rig.frame(v, (n % 200) as u8 + 20), vk::Result::SUCCESS);
                n += 1;
                std::thread::sleep(Duration::from_millis(16));
            }
            println!("{more} frames in {:.1} s", t.elapsed().as_secs_f64());
        };
        // As GTA V starts: the swapchain is made again while the viewer is still setting up the first one.
        let mut one = start(&["--stall-ms", "130"]);
        let session = rig.second.sink_session().unwrap();
        let t = Instant::now();
        while session.lock().unwrap().session() == 0 {
            assert!(t.elapsed() < Duration::from_secs(20), "the viewer never connected");
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(120));
        info.old_swapchain = Rig::handle(&first);
        let remade = rig.create_copy(&info, Some(&first), rig.dma).expect("the remade swapchain");
        cleanup.handles.push(Rig::handle(&remade));
        assert!(unsafe { destroy(Rig::handle(&first)) });
        let first = remade;
        play(&first, 180);
        info.image_extent = vk::Extent2D { width: 2560, height: 1440 };
        info.old_swapchain = Rig::handle(&first);
        let second = rig.create_copy(&info, Some(&first), rig.dma).expect("the resized swapchain");
        cleanup.handles.push(Rig::handle(&second));
        assert!(unsafe { destroy(Rig::handle(&first)) });
        play(&second, 120);
        one.0.kill().unwrap();
        one.0.wait().unwrap();
        println!("the first viewer was killed");
        let mut two = start(&["--frames", "60"]);
        let t = Instant::now();
        let code = loop {
            if let Some(code) = two.0.try_wait().unwrap() {
                break code;
            }
            // Delivery may advance while the old connection is closing. A global delivery
            // count is not the new viewer's receipt count: keep producing until that viewer
            // itself confirms 60 receives by exiting successfully.
            assert!(t.elapsed() < Duration::from_secs(30), "the second viewer did not receive 60 frames");
            assert_eq!(rig.frame(&second, (n % 200) as u8 + 20), vk::Result::SUCCESS);
            n += 1;
            std::thread::sleep(Duration::from_millis(16));
        };
        assert!(code.success(), "the second viewer: {code}");
        assert_eq!(rig.second.failed(), None, "no viewer's end is a GPU error");
        assert!(unsafe { destroy(Rig::handle(&second)) });
        rig.second.shutdown();
    }

    /// With a viewer, the game's window is asked for its size and the game is told when it changed; the frames go on.
    #[test]
    fn a_window_resized_under_a_viewer_makes_the_game_s_presents_suboptimal() {
        static WIDTH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1280);
        unsafe extern "system" fn caps(_: vk::PhysicalDevice, _: vk::SurfaceKHR, out: *mut vk::SurfaceCapabilitiesKHR) -> vk::Result {
            unsafe { (*out).current_extent = vk::Extent2D { width: WIDTH.load(Ordering::Relaxed), height: 720 } };
            vk::Result::SUCCESS
        }
        let Some(rig) = Rig::with_sink() else { return };
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        let check = || {
            v.shared.window.lock().unwrap().asked = None;
            unsafe { v.check_window(caps, rig.physical) };
        };
        check();
        assert_eq!(rig.frame(&v, 10), vk::Result::SUCCESS);
        WIDTH.store(1920, Ordering::Relaxed);
        unsafe { v.check_window(caps, rig.physical) };
        assert_eq!(rig.frame(&v, 10), vk::Result::SUCCESS, "asked twice a second, not at every present");
        check();
        assert_eq!(rig.frame(&v, 10), vk::Result::SUBOPTIMAL_KHR);
        assert_eq!(rig.frame(&v, 10), vk::Result::SUBOPTIMAL_KHR, "until the game makes another swapchain");
        let pool = rig.sink();
        assert!(unsafe { destroy(Rig::handle(&v)) });
        assert!(pool.lock().unwrap().reclaim(true).is_ok(), "nothing was offered, so the pool is given back");
    }

    /// The model may work on the viewer's frames as soon as the game renders steadily, whatever the viewer does: one
    /// that takes every frame, one that pauses for 130 ms every second, one that is closed and started again. Timed
    /// where the frames are delivered, the second never let the model start (its gaps looked like a loading game)
    /// and the third made it wait for another five seconds.
    #[test]
    fn a_viewer_that_pauses_or_restarts_does_not_keep_the_model_from_a_steady_game() {
        const FRAME_MS: u64 = 16;
        let steady_from = 5000 / FRAME_MS + 2;
        for viewer in ["steady", "pausing", "restarted"] {
            let Some(rig) = Rig::with_sink() else { return };
            let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
            Rig::ready_sink(&rig);
            let pool = rig.sink();
            let t0 = Instant::now();
            let (mut late, mut delivered) = (0, 0);
            let (pending, released) = (std::cell::Cell::new(0u64), std::cell::Cell::new(0u64));
            for n in 0..steady_from + 130 {
                *v.shared.now.lock().unwrap() = Some(t0 + Duration::from_millis(n * FRAME_MS));
                match (viewer, n) {
                    ("restarted", 200) => rig.second.sink_session().unwrap().lock().unwrap().force_closed(),
                    ("restarted", 220) => Rig::ready_sink(&rig),
                    _ => {}
                }
                assert_eq!(rig.frame(&v, 50), vk::Result::SUCCESS, "{viewer}: frame {n}");
                rig.wait_for(&v, n + 1);
                let told = std::mem::take(&mut *rig.steady.lock().unwrap());
                delivered += told.len();
                if n >= steady_from {
                    late += told.len();
                    assert!(told.iter().all(|&s| s), "{viewer}: the game was steady for five seconds at frame {n}, and the model was kept off");
                } else if n * FRAME_MS < 5000 {
                    assert!(!told.iter().any(|&s| s), "{viewer}: the model started at frame {n}, before the game was steady");
                }
                // The pausing viewer keeps its images for 8 frames of every 60: the pool is full for the last five or more.
                if viewer != "pausing" || n % 60 >= 8 {
                    if let Some(info) = pool.lock().unwrap().last() {
                        pending.set(info.sequence);
                    }
                    if pending.get() > released.get() {
                        rig.release(&pool, pending.get());
                        released.set(pending.get());
                    }
                }
            }
            assert!(late > 60, "{viewer}: {late} frames delivered once the game was steady");
            let all = (steady_from + 130) as usize;
            assert!(if viewer == "steady" { delivered == all } else { delivered < all }, "{viewer}: {delivered} of {all} frames delivered");
            assert_eq!(rig.second.failed(), None);
            assert!(unsafe { destroy(Rig::handle(&v)) });
            // The pool is given back once the viewer released everything.
            let last = pool.lock().unwrap().last().map_or(0, |i| i.sequence);
            if last > released.get() {
                rig.release(&pool, last);
            }
            assert!(pool.lock().unwrap().reclaim(true).is_ok(), "{viewer}: every image was released");
        }
    }

    /// The three images are held by the consumer: the frames that find the pool full are dropped without an upload and
    /// without holding the game, and the ones after the consumer's release go through.
    #[test]
    fn a_full_pool_drops_frames_and_carries_on_when_the_consumer_releases_them() {
        for upload in [false, true] {
            let Some(rig) = Rig::with_sink_options("/nowhere/nf-full-upload-rig.sock", upload) else { return };
            let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
            Rig::ready_sink(&rig);
            let pool = rig.sink();
            let t = Instant::now();
            for n in 0..6u64 {
                assert_eq!(pool.lock().unwrap().has_available().unwrap(), n < 3, "availability is non-reserving");
                assert_eq!(rig.frame(&v, 10 + 20 * n as u8), vk::Result::SUCCESS, "frame {n}");
                rig.wait_for(&v, n + 1);
            }
            let took = t.elapsed();
            let (shown, skipped) = v.ring.counts();
            assert_eq!((shown, skipped), (3, 3), "the three held images took frames 1 to 3; the rest were dropped: {shown} shown, {skipped} skipped");
            assert!(took < Duration::from_secs(10), "a full pool must not be waited on: {took:?}");
            assert_eq!(rig.second.failed(), None, "a full pool is not an error");
            rig.release(&pool, 3);
            assert!(pool.lock().unwrap().has_available().unwrap());
            assert_eq!(rig.frame(&v, 200), vk::Result::SUCCESS);
            rig.wait_for(&v, 7);
            let (shown, skipped) = v.ring.counts();
            assert_eq!((shown, skipped), (4, 3), "the frames carry on once the consumer released: {shown} shown, {skipped} skipped");
            let info = pool.lock().unwrap().last().expect("the pool took the frame");
            assert_eq!(info.sequence, 4, "the sequence went on where it was");
            assert_eq!(rig.texel(&pool, info.index as usize)[2], 200);
            rig.release(&pool, 4);
            assert!(unsafe { destroy(Rig::handle(&v)) });
            assert!(pool.lock().unwrap().reclaim(true).is_ok(), "every image was released, so the pool is given back");
        }
    }

    /// An injected failure where the pool hands out an image, where the frame is uploaded and where it is delivered:
    /// the presenter stops with a plain reason in each, and the pool can be given back.
    #[test]
    fn a_failure_in_the_acquire_upload_or_delivery_stops_the_presenter_and_lets_the_pool_go() {
        // The acquire: the pool's read of the released timeline fails, so no image is ever offered.
        let Some(rig) = Rig::with_sink() else { return };
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        Rig::ready_sink(&rig);
        let pool = rig.sink();
        pool.lock().unwrap().set_fail_step(Some(4));
        assert_eq!(rig.frame(&v, 10), vk::Result::SUCCESS);
        rig.wait_for(&v, 1);
        assert!(rig.stopped().contains("the sink's pool did not hand out an image"));
        pool.lock().unwrap().set_fail_step(None);
        assert!(unsafe { destroy(Rig::handle(&v)) });
        assert!(pool.lock().unwrap().reclaim(true).is_ok(), "nothing was offered, so the retired pool is given back");
        drop(v);

        // The upload: the frame's submit fails, so the image is held and never delivered.
        let Some(rig) = Rig::with_sink() else { return };
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        Rig::ready_sink(&rig);
        let pool = rig.sink();
        rig.second.fail_upload.store(true, Ordering::Release);
        assert_eq!(rig.frame(&v, 10), vk::Result::SUCCESS);
        rig.wait_for(&v, 1);
        assert!(rig.stopped().contains("showing a frame failed"));
        assert!(pool.lock().unwrap().last().is_none(), "no frame was delivered");
        assert!(unsafe { destroy(Rig::handle(&v)) });
        // The frame that never finished gave its image back where it failed, so nothing holds the pool.
        assert!(pool.lock().unwrap().reclaim(true).is_ok(), "the failed frame's image was given back, so the pool is freed");
        drop(v);

        // The delivery: the pool's own submit of the finished frame fails.
        let Some(rig) = Rig::with_sink() else { return };
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        Rig::ready_sink(&rig);
        let pool = rig.sink();
        pool.lock().unwrap().set_fail_step(Some(3));
        assert_eq!(rig.frame(&v, 10), vk::Result::SUCCESS);
        rig.wait_for(&v, 1);
        assert!(rig.stopped().contains("showing a frame failed"));
        assert!(pool.lock().unwrap().last().is_none(), "nothing was submitted, so the sequence never rose");
        assert!(unsafe { destroy(Rig::handle(&v)) });
        // The failed delivery gave the image back too, so the retired pool is free.
        assert!(pool.lock().unwrap().reclaim(true).is_ok(), "the delivered-then-failed frame's image was given back");
    }

    /// The session owns the live pool, and the presenter adopts it: the first consumer dies holding the pool, the
    /// session retires that generation and makes a fresh one for the next consumer, and the game's handle stands
    /// for the new pool from then on -- the new consumer's frames carry the game's pixels.
    #[test]
    fn a_new_consumer_after_the_first_dies_gets_frames_with_the_game_s_pixels() {
        use neural_forge_protocol::finished_frame::{accept_consumer, header, listen_consumer, recv, send, Hello, Packet};
        use std::os::unix::fs::PermissionsExt;
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("nf-present-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let path: &'static str = Box::leak(dir.join("consumer.sock").to_str().unwrap().to_string().into_boxed_str());
        let listener = listen_consumer(path).expect("the consumer listens");
        let Some(rig) = Rig::with_sink_at(path) else { return };
        let v = rig.create(&rig.info(vk::SwapchainKHR::null()), None).expect("the swapchain");
        // The Status line's reading of the session, so the assertions watch what the presenter publishes.
        let line = || rig.second.header.expect("the rig carries the channel's header").second_gpu_present_line().to_string();
        // Before any viewer arrives, the line says so and never claims the second GPU shows the frames. The Status
        // line is published as frames are shown, so each turn shows one.
        let mut shown = 0;
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            if line().starts_with("second GPU does not show the frames: ") {
                break;
            }
            assert!(Instant::now() < deadline, "the Status line never said the frames are not shown: {}", line());
            shown += 1;
            assert_eq!(rig.frame(&v, 10), vk::Result::SUCCESS, "the frame before the viewer");
            rig.wait_for(&v, shown);
        }
        let (device_uuid, driver_uuid) = unsafe { crate::gpu2_sink::uuids(&rig.instance, rig.physical) };
        let hello = || {
            Packet::Hello(Hello {
                h: header("HELLO", 0, 0),
                device_uuid: device_uuid.clone(),
                driver_uuid: driver_uuid.clone(),
                formats: vec![126, 44, 37],
                color_spaces: vec![0],
            })
        };
        let recv_within = |socket: &std::os::fd::OwnedFd, what: &str| {
            let deadline = Instant::now() + Duration::from_secs(20);
            loop {
                match recv(socket) {
                    Ok(pair) => return pair,
                    Err(_) => {
                        assert!(Instant::now() < deadline, "the consumer never saw {what}");
                        std::thread::sleep(Duration::from_millis(2));
                    }
                }
            }
        };
        let accept_within = |listener: &std::os::fd::OwnedFd| {
            let deadline = Instant::now() + Duration::from_secs(20);
            loop {
                match accept_consumer(listener) {
                    Ok(socket) => return socket,
                    Err(_) => {
                        assert!(Instant::now() < deadline, "the session never reached the consumer");
                        std::thread::sleep(Duration::from_millis(2));
                    }
                }
            }
        };
        // READY, where the session waits for it (a GPU that exports timelines).
        let ready = |socket: &std::os::fd::OwnedFd| {
            let session = rig.second.sink_session().expect("the rig's session");
            let (exported, ids) = {
                let s = session.lock().unwrap();
                (s.exported, (s.session(), s.generation()))
            };
            if exported {
                send(socket, &Packet::Ready(neural_forge_protocol::finished_frame::Ready { h: header("READY", ids.0, ids.1) }), &[]).unwrap();
            }
            let deadline = Instant::now() + Duration::from_secs(20);
            while !session.lock().unwrap().ready() {
                assert!(Instant::now() < deadline, "the session never got READY");
                std::thread::sleep(Duration::from_millis(2));
            }
        };
        // The first consumer: it greets itself, reads the setup, and takes two frames.
        let socket = accept_within(&listener);
        send(&socket, &hello(), &[]).unwrap();
        let mut held = Vec::new();
        for _ in 0..5 {
            let (_, fds) = recv_within(&socket, "a setup packet");
            held.extend(fds);
        }
        assert_eq!(held.len(), 5, "the three images and the two timelines are the first consumer's");
        ready(&socket);
        let first = rig.sink();
        let generation = rig.second.sink_session().expect("the rig's session").lock().unwrap().generation();
        for n in 0..2u64 {
            let shade = 10 + 40 * n as u8;
            assert_eq!(rig.frame(&v, shade), vk::Result::SUCCESS, "frame {n}");
            rig.wait_for(&v, n + 1);
            let (_, _) = recv_within(&socket, "the frame");
            let info = first.lock().unwrap().last().expect("the pool took the frame");
            assert_eq!(rig.texel(&first, info.index as usize)[2], shade, "the first consumer's pixels");
            rig.release(&first, info.sequence);
        }
        // With frames sent, the Status line counts them; it is published as frames are shown, so show more.
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            if line().starts_with("sent to the viewer: ") {
                break;
            }
            assert!(Instant::now() < deadline, "the Status line never counted the sent frames: {}", line());
            shown += 1;
            assert_eq!(rig.frame(&v, 30), vk::Result::SUCCESS, "the frame after the viewer connected");
            rig.wait_for(&v, shown);
        }
        // The consumer dies: its generation is retired with its offered images, and the session makes a fresh pool
        // for the next one. The game's handle must stand for that fresh pool from then on.
        drop(socket);
        drop(held);
        drop(listener);
        let listener = listen_consumer(path).expect("the consumer listens again");
        let socket = accept_within(&listener);
        send(&socket, &hello(), &[]).unwrap();
        let mut held = Vec::new();
        for _ in 0..5 {
            let (_, fds) = recv_within(&socket, "the new generation's setup packet");
            held.extend(fds);
        }
        assert_eq!(held.len(), 5, "the new generation's descriptors are the second consumer's");
        ready(&socket);
        let second = rig.second.sink_session().expect("the rig's session").lock().unwrap().pool().expect("the session has a live pool");
        assert!(!Arc::ptr_eq(&first, &second), "the new consumer is served by a fresh generation");
        assert!(rig.second.sink_session().expect("the rig's session").lock().unwrap().generation() > generation, "the generation rose");
        // The presenter adopted the session's live pool: the registry entry behind the game's handle is it.
        assert!(Arc::ptr_eq(&rig.sink(), &second), "the game's handle stands for the session's live pool");
        for n in 0..2u64 {
            let shade = 200 + 20 * n as u8;
            assert_eq!(rig.frame(&v, shade), vk::Result::SUCCESS, "frame after the reconnect");
            rig.wait_for(&v, 3 + n);
            let (_, _) = recv_within(&socket, "the frame after the reconnect");
            let info = second.lock().unwrap().last().expect("the fresh pool took the frame");
            assert_eq!(rig.texel(&second, info.index as usize)[2], shade, "the second consumer's pixels");
            rig.release(&second, info.sequence);
        }
        assert_eq!(rig.second.failed(), None, "the reconnect is not an error");
        assert!(unsafe { destroy(Rig::handle(&v)) });
        assert!(second.lock().unwrap().reclaim(true).is_ok(), "every image was released, so the fresh pool is given back");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The pool's budget is the sink's own ([`crate::gpu2_sink::BUDGET`]), not the texel count: a driver that aligns
    /// image memory reports more than `w * h * 4` per image, and the texel budget would refuse every real pool of
    /// such an extent (lavapipe does: 100x100 BGRA needs 44800 bytes where the texels are 40000).
    #[test]
    fn the_pool_budget_takes_the_drivers_aligned_image_not_just_the_texels() {
        let Some(rig) = Rig::with_sink_at("/nowhere/nf-sink-budget.sock") else { return };
        let info = rig.info(vk::SwapchainKHR::null()).image_extent(vk::Extent2D { width: 100, height: 100 });
        let v = rig.create(&info, None).expect("the swapchain takes the aligned images");
        let pool = rig.sink();
        assert_eq!(pool.lock().unwrap().extent().width, 100, "the pool is of the swapchain's extent");
        let allocated = pool.lock().unwrap().total_allocated();
        let texels = 3 * 100 * 100 * 4;
        assert!(allocated > texels, "the driver's images are bigger than the texels: {allocated} > {texels}");
        assert!(unsafe { destroy(Rig::handle(&v)) });
        assert!(pool.lock().unwrap().reclaim(true).is_ok(), "nothing was offered, so the pool is given back");
    }

    /// Fail each fallible driver call of a reused copy slot. The present waits must still be consumed, the
    /// maintenance fence must signal, and teardown must never wait on a reset fence with no submission.
    #[test]
    fn a_failed_reused_copy_drains_the_game_waits_and_has_no_pending_fence() {
        thread_local! {
            static FAIL: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
            static DRAINS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
            static FNS: std::cell::RefCell<Option<ash::DeviceFnV1_0>> = const { std::cell::RefCell::new(None) };
        }
        fn fails(k: u8) -> bool {
            FAIL.with(|f| {
                if f.get() == k {
                    f.set(0);
                    true
                } else {
                    false
                }
            })
        }
        unsafe extern "system" fn begin(cmd: vk::CommandBuffer, info: *const vk::CommandBufferBeginInfo) -> vk::Result {
            if fails(1) {
                return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
            }
            unsafe { FNS.with_borrow(|f| f.as_ref().unwrap().begin_command_buffer)(cmd, info) }
        }
        unsafe extern "system" fn end(cmd: vk::CommandBuffer) -> vk::Result {
            if fails(2) {
                return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
            }
            unsafe { FNS.with_borrow(|f| f.as_ref().unwrap().end_command_buffer)(cmd) }
        }
        unsafe extern "system" fn reset(d: vk::Device, n: u32, fences: *const vk::Fence) -> vk::Result {
            if fails(3) {
                return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
            }
            unsafe { FNS.with_borrow(|f| f.as_ref().unwrap().reset_fences)(d, n, fences) }
        }
        unsafe extern "system" fn submit(q: vk::Queue, n: u32, infos: *const vk::SubmitInfo, fence: vk::Fence) -> vk::Result {
            if n > 0 {
                let info = unsafe { &*infos };
                if info.command_buffer_count > 0 && fails(4) {
                    return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
                }
                if info.command_buffer_count == 0 && info.wait_semaphore_count > 0 {
                    DRAINS.with(|n| n.set(n.get() + 1));
                }
            }
            unsafe { FNS.with_borrow(|f| f.as_ref().unwrap().queue_submit)(q, n, infos, fence) }
        }
        let Some(rig) = Rig::new() else { return };
        FNS.set(Some(rig.game.fp_v1_0().clone()));
        for step in 1..=4 {
            let v = rig.unstarted(&[
                (c"vkBeginCommandBuffer", begin as *const () as _),
                (c"vkEndCommandBuffer", end as *const () as _),
                (c"vkResetFences", reset as *const () as _),
                (c"vkQueueSubmit", submit as *const () as _),
            ]);
            assert_eq!(rig.frame(&v, 50), vk::Result::SUCCESS);
            let slot = v.lock().slot_seq.iter().position(|&s| s != 0).unwrap();
            v.ring.done(slot, true);
            let fence = unsafe { rig.game.create_fence(&Default::default(), None) }.unwrap();
            let before = DRAINS.get();
            FAIL.set(step);
            assert_eq!(rig.frame_with(&v, 60, |i, waits| unsafe { v.present(rig.queue, Some(0), i, waits, fence) }), vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
            assert_eq!(FAIL.get(), 0, "the driver fault at step {step} was exercised");
            assert_eq!(v.lock().slot_seq[slot], 0, "step {step}: no submitted copy owns the fence");
            assert_eq!(DRAINS.get(), before + 1, "step {step}: the failed present consumed its waits");
            assert!(unsafe { rig.game.get_fence_status(fence) }.unwrap(), "the maintenance fence signals after the waits");
            assert_eq!(v.acquire(0, vk::Semaphore::null(), vk::Fence::null()), Err(vk::Result::ERROR_OUT_OF_DATE_KHR));
            // The game can signal that same binary semaphore again. The next stale present consumes it too.
            unsafe {
                rig.game.queue_submit(rig.queue, &[vk::SubmitInfo::default().signal_semaphores(&[rig.semaphores[1]])], vk::Fence::null()).unwrap();
                assert_eq!(v.present(rig.queue, Some(0), 0, &[rig.semaphores[1]], vk::Fence::null()), vk::Result::ERROR_OUT_OF_DATE_KHR);
                rig.game.queue_wait_idle(rig.queue).unwrap();
                rig.game.destroy_fence(fence, None);
            }
            assert_eq!(DRAINS.get(), before + 2, "the next present consumes the game's next signal");
            v.release_second();
            unsafe { v.free_game() };
        }
    }

    /// Suspend a real-fence wait at a deterministic rendezvous. Present/release/retire must get `inner`, a completed
    /// reserved fence must not be reset, and teardown must wait for the acquire's resource lease.
    #[test]
    fn acquire_wait_leaves_state_unlocked_reserves_fences_and_keeps_resources_alive() {
        struct Gate {
            state: Mutex<(bool, bool)>,
            wake: Condvar,
        }
        struct OpenOnDrop(Arc<Gate>);
        impl Drop for OpenOnDrop {
            fn drop(&mut self) {
                self.0.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).1 = true;
                self.0.wake.notify_all();
            }
        }
        static GATE: Mutex<Option<Arc<Gate>>> = Mutex::new(None);
        unsafe extern "system" fn wait(_: vk::Device, _: u32, _: *const vk::Fence, _: vk::Bool32, timeout: u64) -> vk::Result {
            let gate = GATE.lock().unwrap().as_ref().unwrap().clone();
            let mut state = gate.state.lock().unwrap();
            state.0 = true;
            gate.wake.notify_all();
            while !state.1 {
                state = gate.wake.wait(state).unwrap();
            }
            // A simulated timeout, with the actual fences left live for the other host operations.
            if timeout <= 10_000_000 {
                vk::Result::TIMEOUT
            } else {
                vk::Result::ERROR_UNKNOWN
            }
        }
        let Some(rig) = Rig::new() else { return };
        let v = rig.unstarted(&[(c"vkWaitForFences", wait as *const () as _)]);
        assert_eq!(rig.frame(&v, 50), vk::Result::SUCCESS);
        let (slot, seq) = v.lock().slot_seq.iter().copied().enumerate().find(|(_, seq)| *seq != 0).unwrap();
        v.ring.done(slot, true);
        unsafe { rig.game.reset_fences(&[v.stages[slot].fence]) }.unwrap();
        {
            let mut inner = v.lock();
            inner.images.fill(ImageState::Copying { slot, seq });
        }
        let gate = Arc::new(Gate { state: Mutex::new((false, false)), wake: Condvar::new() });
        *GATE.lock().unwrap() = Some(gate.clone());
        let mut unlocked = false;
        std::thread::scope(|scope| {
            let acquired = scope.spawn(|| v.acquire(u64::MAX, vk::Semaphore::null(), vk::Fence::null()));
            let _open_on_panic = OpenOnDrop(gate.clone());
            let mut state = gate.state.lock().unwrap();
            while !state.0 {
                let (next, timeout) = gate.wake.wait_timeout(state, Duration::from_secs(10)).unwrap();
                state = next;
                assert!(!timeout.timed_out(), "the acquire never reached its fence wait");
            }
            drop(state);
            // Signal the reserved copy fence while acquire is inside the wait. A present must still not reset it.
            unsafe { rig.game.queue_submit(rig.queue, &[], v.stages[slot].fence) }.unwrap();
            unsafe { rig.game.queue_wait_idle(rig.queue) }.unwrap();
            if let Ok(inner) = v.inner.try_lock() {
                unlocked = true;
                assert!(inner.acquire_waits[slot] > 0);
                drop(inner);
                assert!(v.game_use.try_write().is_err(), "the acquire holds a resource lease");
                // Every other slot is held by a slow presenter; the reserved one is the only idle candidate.
                v.ring.lock().slots.fill(SlotState::Showing);
                v.ring.lock().slots[slot] = SlotState::Free;
                assert_eq!(unsafe { v.present(rig.queue, Some(0), 0, &[], vk::Fence::null()) }, vk::Result::SUCCESS);
                assert_eq!(v.lock().slot_seq[slot], seq, "present skipped the reserved fence even after it signalled");
                v.release(&[1]);
                assert_eq!(v.lock().images[1], ImageState::Free);
                v.release_second();
                assert!(v.lock().retired);
            }
            let mut state = gate.state.lock().unwrap();
            state.1 = true;
            gate.wake.notify_all();
            drop(state);
            let result = acquired.join().unwrap();
            if unlocked {
                assert_eq!(result, Err(vk::Result::ERROR_OUT_OF_DATE_KHR), "retirement is rechecked after the wait");
            }
        });
        *GATE.lock().unwrap() = None;
        // Restore the real entry for teardown (the injected wait is only the acquire rendezvous).
        let mut v = v;
        v.game = rig.game.clone();
        v.release_second();
        unsafe { v.free_game() };
        assert!(unlocked, "present, release and retire could not take the state lock during acquire's wait");
    }

    /// Run the actual one-frame path with real images and work; only driver results are injected. A successful
    /// underlying wait makes cleanup of the fault-injected stalled resources safe at the fixture's teardown.
    #[test]
    fn review_dcd2d1e_window_driver_results_and_pending_resources_use_the_real_path() {
        thread_local! {
            static FAULT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
            static WAITS: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
            static FREED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        }
        unsafe extern "system" fn acquire(
            d: vk::Device,
            sc: vk::SwapchainKHR,
            timeout: u64,
            sem: vk::Semaphore,
            fence: vk::Fence,
            index: *mut u32,
        ) -> vk::Result {
            if FAULT.get() == 3 {
                return vk::Result::ERROR_OUT_OF_DATE_KHR;
            }
            let f: vk::PFN_vkAcquireNextImageKHR = unsafe { std::mem::transmute(raw_gdpa(d, c"vkAcquireNextImageKHR".as_ptr())) };
            let r = unsafe { f(d, sc, timeout, sem, fence, index) };
            if r == vk::Result::SUCCESS && FAULT.get() == 1 {
                vk::Result::SUBOPTIMAL_KHR
            } else {
                r
            }
        }
        unsafe extern "system" fn present(q: vk::Queue, info: *const vk::PresentInfoKHR<'_>) -> vk::Result {
            let d = DEVICE.load(Ordering::Acquire);
            let f: vk::PFN_vkQueuePresentKHR = unsafe { std::mem::transmute(raw_gdpa(vk::Device::from_raw(d), c"vkQueuePresentKHR".as_ptr())) };
            let r = unsafe { f(q, info) };
            if r == vk::Result::SUCCESS && FAULT.get() == 2 {
                vk::Result::SUBOPTIMAL_KHR
            } else {
                r
            }
        }
        unsafe extern "system" fn gdpa(d: vk::Device, name: *const std::ffi::c_char) -> vk::PFN_vkVoidFunction {
            let p = match unsafe { std::ffi::CStr::from_ptr(name) }.to_bytes() {
                b"vkAcquireNextImageKHR" => acquire as *const (),
                b"vkQueuePresentKHR" => present as *const (),
                _ => return unsafe { std::mem::transmute::<*const std::ffi::c_void, vk::PFN_vkVoidFunction>(raw_gdpa(d, name)) },
            };
            Some(unsafe { std::mem::transmute::<*const (), unsafe extern "system" fn()>(p) })
        }
        unsafe extern "system" fn wait(d: vk::Device, n: u32, fences: *const vk::Fence, all: vk::Bool32, timeout: u64) -> vk::Result {
            let f: vk::PFN_vkWaitForFences = unsafe { std::mem::transmute(raw_gdpa(d, c"vkWaitForFences".as_ptr())) };
            let r = unsafe { f(d, n, fences, all, timeout) };
            WAITS.set(WAITS.get() + 1);
            if r == vk::Result::SUCCESS && ((FAULT.get() == 4 && WAITS.get() == 1) || (FAULT.get() == 5 && WAITS.get() == 2)) {
                vk::Result::TIMEOUT
            } else if r == vk::Result::SUCCESS && FAULT.get() == 6 {
                vk::Result::ERROR_DEVICE_LOST
            } else {
                r
            }
        }
        unsafe extern "system" fn fence(d: vk::Device, fence: vk::Fence, a: *const vk::AllocationCallbacks<'_>) {
            FREED.set(FREED.get() + 1);
            let f: vk::PFN_vkDestroyFence = unsafe { std::mem::transmute(raw_gdpa(d, c"vkDestroyFence".as_ptr())) };
            unsafe { f(d, fence, a) };
        }
        unsafe extern "system" fn pool(d: vk::Device, pool: vk::CommandPool, a: *const vk::AllocationCallbacks<'_>) {
            FREED.set(FREED.get() + 1);
            let f: vk::PFN_vkDestroyCommandPool = unsafe { std::mem::transmute(raw_gdpa(d, c"vkDestroyCommandPool".as_ptr())) };
            unsafe { f(d, pool, a) };
        }
        let Some(rig) = Rig::new() else { return };
        let instance = unsafe {
            ash::Instance::load_with(
                |name| {
                    if name == c"vkGetDeviceProcAddr" {
                        gdpa as *const () as _
                    } else {
                        rig_gipa()(rig.instance.handle(), name.as_ptr()).map_or(std::ptr::null(), |f| f as *const () as _)
                    }
                },
                rig.instance.handle(),
            )
        };
        let device = unsafe {
            ash::Device::load_with(
                |name| match name.to_bytes() {
                    b"vkWaitForFences" => wait as *const () as _,
                    b"vkDestroyFence" => fence as *const () as _,
                    b"vkDestroyCommandPool" => pool as *const () as _,
                    _ => raw_gdpa(rig.game.handle(), name.as_ptr()),
                },
                rig.game.handle(),
            )
        };
        // The present trampoline needs the game device, not the rig's other device.
        static DEVICE: AtomicU64 = AtomicU64::new(0);
        DEVICE.store(rig.game.handle().as_raw(), Ordering::Release);
        crate::note_native(rig.game.handle(), crate::preupscale::native::Setup::for_test(&rig._entry, &instance, rig.physical, 0));
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&[1.0])];
        let record = crate::device::NeuralForgeDeviceInfo::new(
            Some(Arc::new(instance.clone())),
            crate::device::SurfaceQueries { caps: None, formats: None },
            rig.physical,
            Arc::new(device.clone()),
            counting_gdpa(&rig._entry),
            &vk::DeviceCreateInfo::default().queue_create_infos(&queues),
            false,
        );
        let mut observed = Vec::new();
        let mut old_window = vk::SwapchainKHR::null();
        for fault in 0..=6 {
            FAULT.set(fault);
            WAITS.set(0);
            FREED.set(0);
            let window = unsafe { record.gpu2_window(&rig.info(old_window), old_window) }.unwrap();
            unsafe { crate::device::gpu2_destroy_window(&device, &instance, old_window) };
            FREED.set(0);
            let result = unsafe { record.gpu2_show_window(window, rig.surface, rig.queue, 0) };
            observed.push((fault, format!("{result:?}"), FREED.get()));
            unsafe { rig.game.queue_wait_idle(rig.queue) }.unwrap();
            old_window = window;
        }
        unsafe {
            crate::device::gpu2_destroy_window(&device, &instance, old_window);
            crate::device::destroy_private_resources(device.handle());
        };
        assert_eq!(
            observed,
            vec![
                (0, "Ok(false)".into(), 3),
                (1, "Ok(true)".into(), 3),
                (2, "Ok(true)".into(), 3),
                (3, "Err(Vulkan(ERROR_OUT_OF_DATE_KHR))".into(), 1),
                (4, "Err(Vulkan(TIMEOUT))".into(), 0),
                (5, "Err(Vulkan(TIMEOUT))".into(), 0),
                (6, "Err(Vulkan(ERROR_DEVICE_LOST))".into(), 0)
            ]
        );
    }

    /// Only the graphics/present family supports the game's surface (the NVIDIA topology); the acquire-signalling
    /// queue's compute family does not. Creation must still succeed, and the first game present must prime exactly
    /// one window frame, including after recreation. Real lavapipe images, clears and presents run under validation.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_game_window_uses_the_first_game_present_not_the_compute_signal_queue() {
        use vulkan_layer::{DeviceHooks, LayerResult};
        unsafe extern "system" fn support(physical: vk::PhysicalDevice, family: u32, surface: vk::SurfaceKHR, supported: *mut vk::Bool32) -> vk::Result {
            if family != 0 {
                unsafe { *supported = vk::FALSE };
                return vk::Result::SUCCESS;
            }
            unsafe { counting_surface_support(physical, family, surface, supported.cast()) }
        }
        unsafe extern "system" fn gipa(instance: vk::Instance, name: *const std::ffi::c_char) -> vk::PFN_vkVoidFunction {
            if unsafe { std::ffi::CStr::from_ptr(name) } == c"vkGetPhysicalDeviceSurfaceSupportKHR" {
                Some(unsafe { std::mem::transmute::<vk::PFN_vkGetPhysicalDeviceSurfaceSupportKHR, unsafe extern "system" fn()>(support) })
            } else {
                unsafe { rig_gipa()(instance, name) }
            }
        }
        let Some(rig) = Rig::build_sink("/nowhere/nf-window-rig.sock", false, false) else { return };
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&[1.0])];
        let exts = [ash::khr::swapchain::NAME.as_ptr()];
        let create = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&exts);
        let mut setup = crate::preupscale::native::Setup::for_test(&rig._entry, &rig.instance, rig.physical, 0);
        setup.gipa = gipa;
        crate::note_native(rig.game.handle(), setup);
        let mut record = crate::device::NeuralForgeDeviceInfo::new(
            Some(Arc::new(rig.instance.clone())),
            crate::device::SurfaceQueries { caps: None, formats: None },
            rig.physical,
            Arc::new(rig.game.clone()),
            counting_gdpa(&rig._entry),
            &create,
            false,
        );
        // The handle is real, but its family is deliberately marked as the non-presenting compute family.
        // No command may use it for the window (no invalid family ever reaches the driver).
        record.set_gpu2_signal(Signal { queue: rig.queue, lock: crate::shared_queue::SharedQueue::new(2, 0) });
        let _ = record.get_device_queue(0, 0);
        let mut prev: Option<Arc<Virtual>> = None;
        for _ in 0..3 {
            let old = prev.as_ref().map_or(vk::SwapchainKHR::null(), Rig::handle);
            let v = rig.create(&rig.info(old), prev.as_ref()).unwrap();
            let old_window = prev.as_ref().map_or(vk::SwapchainKHR::null(), |v| v.take_window());
            let before = driver_counts()[5];
            let window = match unsafe { record.gpu2_window(&rig.info(old_window), old_window) } {
                Ok(window) => window,
                Err(why) => {
                    assert!(unsafe { destroy(Rig::handle(&v)) });
                    if let Some(prev) = prev.take() {
                        assert!(unsafe { destroy(Rig::handle(&prev)) });
                    }
                    rig.second.shutdown();
                    panic!("creation must not need the compute family to present: {why}");
                }
            };
            assert_eq!(driver_counts()[5], before, "no surface support query until the game's present");
            unsafe { v.set_window(window) };
            if old_window != vk::SwapchainKHR::null() {
                unsafe { ash::khr::swapchain::Device::new(&rig.instance, &rig.game).destroy_swapchain(old_window, None) };
            }
            for _ in 0..2 {
                assert_eq!(
                    rig.frame_with(&v, 50, |i, waits| {
                        let handles = [Rig::handle(&v)];
                        let indices = [i];
                        match record
                            .queue_present_khr(rig.queue, &vk::PresentInfoKHR::default().swapchains(&handles).image_indices(&indices).wait_semaphores(waits))
                        {
                            LayerResult::Handled(Ok(())) => vk::Result::SUCCESS,
                            _ => panic!("the virtual present was not handled successfully"),
                        }
                    }),
                    vk::Result::SUCCESS
                );
                assert!(v.window.lock().unwrap().unwrap().1, "the present hook primed the window");
            }
            assert_eq!(driver_counts()[5], before + 1, "only the first present shows the window");
            assert!(v.second.failed().is_none());
            unsafe { rig.game.queue_wait_idle(rig.queue) }.unwrap();
            if let Some(prev) = prev.take() {
                assert!(unsafe { destroy(Rig::handle(&prev)) });
            }
            prev = Some(v);
        }
        assert!(unsafe { destroy(Rig::handle(&prev.unwrap())) });
        rig.second.shutdown();
    }
}
