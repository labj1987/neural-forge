//! The model before DLSS Ray Reconstruction (`NEURAL_FORGE_PRE_RR=1`, issue #63): opt-in, experimental, off by
//! default (docs/PRE_UPSCALER_DESIGN.md, "Before Ray Reconstruction (opt-in)"). The mode's logic is here, apart from
//! the hold so it can be tested without a GPU, with its GPU apply ([`Gpu`], `shaders/preupscale_rr_gain.comp`); the
//! tracker holds Ray Reconstruction's evaluate when the switch is on (`Tracker::refresh`), and the hold's write-back
//! multiplies the gain onto RR's colour input in place of the network's answer (`hdr::HdrPass::record_decode`).
//!
//! By default nothing is held before Ray Reconstruction (NGX's feature 13): its colour input is the noisy ray-traced
//! light, and an edit made on it the way Super Resolution's input is edited flickers (each frame the network answers
//! different noise, and RR accumulates a different edit every frame) and then ghosts. The mode answers that in four
//! parts. Gain history is adapted with permission from SpatialHub Neural v0.5.29, commit 784c28d,
//! shaders/nr_blend.comp (gainNow, gainBefore and main) and nr_post.comp (guidedGain):
//! https://github.com/labj1987/neural-forge/issues/63#issuecomment-7682832344
//!
//! 1. **Ray Reconstruction's motion vectors** ([`motion_vectors`]): the record's, as NGX was given them; where the
//!    record names none, the first image in the launch's parameter order that has the colour input's size, is
//!    `R16G16B16A16_SFLOAT`, is not the colour input and is not a render target (RR's other guides, normals,
//!    roughness and specular albedo, share that format and size but are drawn by the game as render targets later in
//!    the parameter list). Their units are Super Resolution's: render pixels, x and y in the first two channels, so
//!    the hold's reprojection is the same ([`reproject`]). The pick is logged once ([`pick_line`]).
//! 2. **Its own gain history** ([`Histories`]): one slot, RR's alone, reprojected with its vectors. It starts again
//!    on a size or identification change, reset or scene cut ([`frame_keep`], also checked on the GPU).
//! 3. **A luminance gain** ([`current_gain`]): the sum of this frame's linear-light answers over the sum of the
//!    proxies the network actually saw, in a 5x5 neighbourhood, clamped to [`GAIN_MIN`]..[`GAIN_MAX`]. The encoded
//!    proxy and answer are linearized alike; full HDR colour is only multiplied by the resulting gain.
//! 4. **Against ghosting** ([`blend`]): the previous gain is clamped to the current gain plus/minus 2.5 standard
//!    errors of the 25 ratios (each clamped to 0.25..4), with a floor of 2% of the current gain. Keep 90% of that
//!    bounded gain with vectors, 60% without. No previous frame's light is divided by this frame's noise.
//!
//! With the switch off the hold follows today's rule (Super Resolution only, [`holds_before`]); with it on, Ray
//! Reconstruction is held unless the network is asked onto a second GPU ([`holds`]), and without Ray Reconstruction
//! nothing changes. The native hold binds the native pass's motion field and state ([`Gpu::bind_pass`], from
//! `native::NativePass::gain_buffers`) and gives each frame's history decision ([`Gpu::set_frame`], from
//! `native::NativePass::gain_frame`); a failed build of the apply is a miss (RR's input as it was).

// [`frame_gains`] (with [`reproject`]) is the GPU apply's CPU reference, called by the tests only.
#![allow(dead_code)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::LazyLock;

use ash::vk;

/// The switch: `1` turns the mode on; unset, empty or `0` leave it off. Read once, logged once.
pub(crate) const ENV: &str = "NEURAL_FORGE_PRE_RR";

/// How much of the previous (reprojected) gain a pixel keeps per frame with motion vectors.
pub(crate) const KEEP: f32 = 0.90;
const GAIN_CLIP: f32 = 2.5;
const GAIN_FLOOR: f32 = 0.02;
/// The most an in-place history (no motion vectors) keeps per frame: less, so a moving camera does not trail.
pub(crate) const KEEP_IN_PLACE: f32 = 0.60;
/// The gain's bounds.
pub(crate) const GAIN_MIN: f32 = 0.5;
pub(crate) const GAIN_MAX: f32 = 2.0;
/// A proxy neighbourhood darker than this gets no gain (1): the ratio there is noise.
pub(crate) const DARK: f32 = 1.0e-4;

/// [`ENV`]'s value: `Ok(true)` for `1`, `Ok(false)` for unset, empty or `0`, else the value.
pub(crate) fn parse(raw: Option<&str>) -> Result<bool, String> {
    match raw.map(str::trim) {
        None | Some("" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(other.to_string()),
    }
}

#[cfg(test)]
thread_local! {
    /// A test's own switch (each test runs on its own thread): `None` reads [`ENV`].
    static TEST_SWITCH: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Sets this test thread's switch ([`switch`]).
#[cfg(test)]
pub(crate) fn set_test_switch(on: bool) {
    TEST_SWITCH.with(|s| s.set(Some(on)));
}

/// This process's switch ([`parse`]); off when the value is not `0` or `1`. Logged once when set.
pub(crate) fn switch() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_SWITCH.with(std::cell::Cell::get) {
        return on;
    }
    static SWITCH: LazyLock<bool> = LazyLock::new(|| match parse(neural_forge_protocol::env::var(ENV).as_deref()) {
        Ok(true) => {
            crate::log!("[preupscale] {ENV}=1: the model before Ray Reconstruction (experimental) where Ray Reconstruction runs");
            true
        }
        Ok(false) => false,
        Err(other) => {
            crate::log!("[preupscale] {ENV}={other:?} is not 0 or 1; the model before Ray Reconstruction stays off");
            false
        }
    });
    *SWITCH
}

/// Whether an evaluate is held before the upscaler: Super Resolution's always (the shipped rule), Ray
/// Reconstruction's only with the `switch` on.
pub(crate) fn holds_before(switch: bool, rr: bool) -> bool {
    !rr || switch
}

#[cfg(test)]
thread_local! {
    /// A test's own "the network is asked onto a second GPU" (`None`: the process's).
    static TEST_OFFLOAD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Sets this test thread's offload state ([`holds`]).
#[cfg(test)]
pub(crate) fn set_test_offload(on: bool) {
    TEST_OFFLOAD.with(|s| s.set(Some(on)));
}

/// Whether the network is asked onto a second GPU (`NEURAL_FORGE_OFFLOAD_GPU`): a hold before Ray Reconstruction there
/// would write nothing (its frame's answer comes a frame late, through the edit cache), so the mode stands aside.
fn offloaded() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_OFFLOAD.with(std::cell::Cell::get) {
        return on;
    }
    #[cfg(target_arch = "x86_64")]
    return super::offload_pre::wanted();
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Whether an evaluate of Ray Reconstruction (`rr`) or Super Resolution is held before the upscaler in this process:
/// [`holds_before`] with the [`switch`], which counts as off while the network is asked onto a second GPU (said once:
/// Ray Reconstruction then takes the path after it, as without the switch).
pub(crate) fn holds(rr: bool) -> bool {
    let switch = switch();
    if switch && rr && offloaded() {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            crate::log!("[preupscale] {ENV}=1 needs the network on the game's GPU: with NEURAL_FORGE_OFFLOAD_GPU the model runs after Ray Reconstruction");
        }
        return holds_before(false, rr);
    }
    holds_before(switch, rr)
}

/// One image a launch of Ray Reconstruction's evaluate names, in the launch's parameter order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Candidate {
    pub image: vk::Image,
    pub format: vk::Format,
    pub extent: (u32, u32),
    pub usage: vk::ImageUsageFlags,
}

impl Candidate {
    /// A render target: the game draws into it (colour attachment), which RR's motion vectors in Cyberpunk 2077
    /// never are; its normals, roughness and albedo guides are.
    fn render_target(&self) -> bool {
        self.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
    }
}

/// Where the motion vectors came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MvecSource {
    /// NGX's record (`DLSS.Input.MotionVectors` as the game gave it).
    Record,
    /// The launch's parameters, at this index of the named images.
    Launch(usize),
}

/// Ray Reconstruction's motion vectors: the record's (`record_mvec`) when it names one; else the first of `named` (the
/// launch's images in parameter order) that has the colour input's `size`, is RGBA16F, is not the `colour` input and
/// is not a render target. `None` when neither gives one: the mode then keeps an in-place history ([`KEEP_IN_PLACE`]).
pub(crate) fn motion_vectors(record_mvec: vk::Image, colour: vk::Image, size: (u32, u32), named: &[Candidate]) -> Option<(vk::Image, MvecSource)> {
    if record_mvec != vk::Image::null() {
        return Some((record_mvec, MvecSource::Record));
    }
    named
        .iter()
        .position(|c| c.image != colour && c.extent == size && c.format == vk::Format::R16G16B16A16_SFLOAT && !c.render_target())
        .map(|i| (named[i].image, MvecSource::Launch(i)))
}

/// The line logging the motion vectors picked, once per process (`None` after the first).
pub(crate) fn pick_line(picked: Option<(vk::Image, MvecSource)>) -> Option<String> {
    static SAID: AtomicBool = AtomicBool::new(false);
    if SAID.swap(true, Ordering::Relaxed) {
        return None;
    }
    Some(pick_text(picked))
}

fn pick_text(picked: Option<(vk::Image, MvecSource)>) -> String {
    use ash::vk::Handle;
    match picked {
        Some((image, MvecSource::Record)) => {
            format!("[preupscale] before Ray Reconstruction: motion vectors {:#x}, as NGX was given them", image.as_raw())
        }
        Some((image, MvecSource::Launch(i))) => format!(
            "[preupscale] before Ray Reconstruction: NGX names no motion vectors; using {:#x}, the first render-size RGBA16F image of the launch that is not the colour input or a render target (image {} of its parameters)",
            image.as_raw(),
            i + 1
        ),
        None => "[preupscale] before Ray Reconstruction: no motion vectors found; the history stays in place and keeps less".to_string(),
    }
}

/// The Ray Reconstruction slot's state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Slot {
    pub extent: (u32, u32),
    /// Frames since the last reset (0: this frame has no history).
    pub frames: u32,
    /// The identification of DLSS's inputs the history was made under (`Target::identification`).
    pub identification: u64,
}

/// The apply's history slot (Ray Reconstruction's only: Super Resolution's holds keep theirs in the native pass).
#[derive(Debug, Default)]
pub(crate) struct Histories {
    rr: Option<Slot>,
}

impl Histories {
    /// The slot this frame at `extent`, for `identification`, with `reset` (a game reset, a scene cut, a gap): its
    /// `frames` 0 when it has no history this frame (also on a new size or identification). Advances the slot.
    pub(crate) fn frame(&mut self, extent: (u32, u32), identification: u64, reset: bool) -> Slot {
        let now = match self.rr {
            Some(s) if s.extent == extent && s.identification == identification && !reset => s,
            _ => Slot { extent, frames: 0, identification },
        };
        self.rr = Some(Slot { frames: now.frames.saturating_add(1), ..now });
        now
    }

    /// The slot, if any.
    pub(crate) fn get(&self) -> Option<Slot> {
        self.rr
    }
}

/// A grid of single values (linear-light luminance), rows of `width`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Grid<'a> {
    pub width: u32,
    pub height: u32,
    pub values: &'a [f32],
}

impl Grid<'_> {
    fn at(&self, x: i64, y: i64) -> f32 {
        let x = x.clamp(0, i64::from(self.width) - 1) as usize;
        let y = y.clamp(0, i64::from(self.height) - 1) as usize;
        self.values[y * self.width as usize + x]
    }

    /// The old answer-history recipe's 3x3 statistics, retained only for the regression comparison.
    #[cfg(test)]
    fn neighbourhood(&self, x: u32, y: u32) -> (f32, f32, f32) {
        let (mut lo, mut hi, mut sum) = (f32::INFINITY, f32::NEG_INFINITY, 0.0);
        for dy in -1..=1 {
            for dx in -1..=1 {
                let v = self.at(i64::from(x) + dx, i64::from(y) + dy);
                lo = lo.min(v);
                hi = hi.max(v);
                sum += v;
            }
        }
        (lo, hi, sum / 9.0)
    }
}

/// Rec. 709 luminance of linear RGB.
pub(crate) fn luminance(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

/// How much of the history a pixel keeps: none without one, [`KEEP`] with motion vectors, [`KEEP_IN_PLACE`] without.
pub(crate) fn keep(has_history: bool, has_vectors: bool) -> f32 {
    match (has_history, has_vectors) {
        (false, _) => 0.0,
        (true, true) => KEEP,
        (true, false) => KEEP_IN_PLACE,
    }
}

/// Keep the previous gain only within this frame's uncertainty (SpatialHub Neural v0.5.29).
pub(crate) fn blend(current: f32, history: Option<f32>, error: f32, keep: f32) -> f32 {
    let reach = (GAIN_CLIP * error).max(GAIN_FLOOR * current);
    match history.filter(|h| h.is_finite() && *h > 0.0) {
        Some(h) => h.clamp(current - reach, current + reach) * keep + current * (1.0 - keep),
        None => current,
    }
}

/// Ratio of sums and standard error of the 25 bounded ratios, edge repeated, in linear proxy light.
/// The dark-pixel threshold stays on the mean, as before.
pub(crate) fn current_gain(answers: Grid<'_>, proxy: Grid<'_>, x: u32, y: u32) -> (f32, f32, bool) {
    let (mut a_sum, mut p_sum, mut sum, mut squares) = (0.0, 0.0, 0.0, 0.0);
    for dy in -2..=2 {
        for dx in -2..=2 {
            let a = answers.at(i64::from(x) + dx, i64::from(y) + dy);
            let p = proxy.at(i64::from(x) + dx, i64::from(y) + dy);
            a_sum += a;
            p_sum += p;
            let ratio = (a / p.max(DARK)).clamp(0.25, 4.0);
            sum += ratio;
            squares += ratio * ratio;
        }
    }
    let valid = a_sum.is_finite() && p_sum.is_finite() && p_sum / 25.0 > DARK;
    let mean = sum / 25.0;
    let error = ((squares / 25.0 - mean * mean).max(0.0) / 25.0).sqrt();
    (gain(a_sum / 25.0, p_sum / 25.0), error, valid)
}

/// The gain for a pixel: the smoothed `answer` over the `proxy` (both neighbourhood means), in
/// [`GAIN_MIN`]..[`GAIN_MAX`]; 1 where the proxy is dark or either is not a number.
pub(crate) fn gain(answer: f32, proxy: f32) -> f32 {
    if !(answer.is_finite() && proxy.is_finite()) || proxy <= DARK {
        return 1.0;
    }
    (answer / proxy).clamp(GAIN_MIN, GAIN_MAX)
}

/// Where a texel's centre was in the previous frame: (`x`, `y`) plus its motion vector `mv` times `mv_scale` (the
/// record's `MV.Scale`), plus the jitter's change (the grid is the colour input's: the network runs at its size).
pub(crate) fn reproject(x: u32, y: u32, mv: (f32, f32), mv_scale: (f32, f32), jitter_change: (f32, f32)) -> (f32, f32) {
    (x as f32 + 0.5 + mv.0 * mv_scale.0 + jitter_change.0, y as f32 + 0.5 + mv.1 * mv_scale.1 + jitter_change.1)
}

/// The inputs of one frame's gains on the network's grid.
pub(crate) struct FrameInputs<'a> {
    /// The network's answers' luminance.
    pub answers: Grid<'a>,
    /// The luminance of the proxy the network answered.
    pub proxy: Grid<'a>,
    /// The previous frame's kept gains, when the slot has a history ([`Histories::frame`]).
    pub history: Option<&'a [f32]>,
    /// Per grid texel, the motion vector in render pixels (`None`: no vectors, the history stays in place).
    pub mvec: Option<&'a [(f32, f32)]>,
    pub mv_scale: (f32, f32),
    pub jitter_change: (f32, f32),
}

/// One frame of the mode on the network's grid, on the CPU: the gain per texel and the gains the slot keeps
/// for the next frame. The GPU's apply follows the same steps.
pub(crate) fn frame_gains(f: &FrameInputs) -> (Vec<f32>, Vec<f32>) {
    let (w, h) = (f.answers.width, f.answers.height);
    let n = (w * h) as usize;
    let k = keep(f.history.is_some(), f.mvec.is_some());
    let (mut gains, mut kept) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for y in 0..h {
        for x in 0..w {
            let at = (y * w + x) as usize;
            let (now, error, valid) = current_gain(f.answers, f.proxy, x, y);
            let previous = f.history.and_then(|hist| {
                let (px, py) = match f.mvec {
                    Some(mv) => reproject(x, y, mv[at], f.mv_scale, f.jitter_change),
                    None => (x as f32 + 0.5, y as f32 + 0.5),
                };
                // A vector that is not a number has no previous position (the shader's rule).
                if !(px.is_finite() && py.is_finite()) {
                    return None;
                }
                let (ix, iy) = (px.floor() as i64, py.floor() as i64);
                (ix >= 0 && iy >= 0 && ix < i64::from(w) && iy < i64::from(h)).then(|| hist[iy as usize * w as usize + ix as usize])
            });
            let g = if valid { blend(now, previous, error, k) } else { 1.0 };
            gains.push(g);
            kept.push(g);
        }
    }
    (gains, kept)
}

/// `shaders/preupscale_rr_gain.comp`.
const GAIN_SPV: &[u8] = include_bytes!("../../shaders/preupscale_rr_gain.spv");

/// `shaders/preupscale_rr_gain_old.comp`: the fused apply (one stage 0 that linearises both images per tap), which the
/// bit-for-bit tests build the apply from and compare against the luminance stage's split.
#[cfg(test)]
const OLD_GAIN_SPV: &[u8] = include_bytes!("../../shaders/preupscale_rr_gain_old.spv");

/// The gain shader's push constants: the decode's ([`super::hdr::HdrPush`]) and then its own (append only, here and in
/// the shader's `Params`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GainPush {
    pub hdr: super::hdr::HdrPush,
    /// 0: the gains and the next history; 1: the apply.
    pub stage: u32,
    /// 0: read history A, write B; 1: the other way.
    pub flip: u32,
    /// How much of the history is kept ([`keep`]; 0: none).
    pub keep: f32,
    pub unused: u32,
    /// The motion field's units in pixels, and the jitter's change ([`GainFrame`]).
    pub mv_scale: [f32; 2],
    pub jitter_change: [f32; 2],
    /// 0: no vectors (the history stays in place); 1: f32 pairs; 2: packed half2.
    pub motion: u32,
    /// 1: the native state's `cut` word drops the history.
    pub cut_check: u32,
}

/// What the hold decided for the apply's history this frame (`native::NativePass::gain_frame`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct GainFrame {
    /// The history starts again: a game reset, a scene cut seen on the host, a gap (the network's own reasons to drop
    /// its history, whether or not the frame has motion vectors).
    pub reset: bool,
    /// The frame has motion vectors (copied by the capture): the history is reprojected with them, else kept in place.
    pub vectors: bool,
    /// The motion field's units in pixels (`MV.Scale`), and the jitter's change (previous - current, pixels).
    pub mv_scale: [f32; 2],
    pub jitter_change: [f32; 2],
}

/// The native pass's buffers the apply reads (`native::NativePass::gain_buffers`), for [`Gpu::bind_pass`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GainBuffers {
    /// `native::NativePass::id`: which pass they belong to (a rebuilt pass has a new one).
    pub pass: u64,
    /// The motion field the frame shaders read, at the colour input's extent.
    pub motion: vk::Buffer,
    /// It holds packed half2 (the edit cache off), else f32 pairs.
    pub half: bool,
    /// The native state buffer (its `cut` word, the scene-cut detector's verdict for the frame).
    pub state: vk::Buffer,
}

/// How much of the slot's history a frame keeps: the slot moves on a frame ([`Histories::frame`], which starts it
/// again on a new size or `identification` and on `frame.reset`), then [`keep`] with or without vectors.
pub(crate) fn frame_keep(histories: &mut Histories, extent: (u32, u32), identification: u64, frame: GainFrame) -> f32 {
    let slot = histories.frame(extent, identification, frame.reset);
    keep(slot.frames > 0, frame.vectors)
}

/// The GPU apply of a hold before Ray Reconstruction, for one extent (the HDR pass's): the gain pipeline, its set (the
/// Ray Reconstruction slot's two history buffers, the gain buffer and the luminance buffer stage 2 writes; the decode's
/// set is bound beside it) and the slot's [`Histories`]. Separate from everything the Super Resolution holds keep:
/// nothing here is read by them.
pub(crate) struct Gpu {
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    pub(crate) set: vk::DescriptorSet,
    pub(crate) history: [Option<super::hdr::DeviceBuffer>; 2],
    pub(crate) gain: Option<super::hdr::DeviceBuffer>,
    /// Two f32 per pixel (the answer's and the encoded proxy's linear-light luminances), written by stage 2 and read
    /// by stage 0's 5x5; made, sized and freed with the histories.
    luma: Option<super::hdr::DeviceBuffer>,
    /// The pipeline's SPIR-V ([`GAIN_SPV`], or the fused [`OLD_GAIN_SPV`] in the bit-for-bit tests).
    spv: &'static [u8],
    extent: (u32, u32),
    /// Which history buffer the next frame reads ([`GainPush::flip`]).
    flip: std::cell::Cell<u32>,
    histories: std::cell::RefCell<Histories>,
    /// The frame's history decision for the next [`Self::record`] ([`Self::set_frame`]).
    frame: std::cell::Cell<GainFrame>,
    /// The native pass bindings 3 and 4 point at ([`Self::bind_pass`]), and whether its motion field is packed halves;
    /// `None`: the apply's own gain buffer (nothing read through them).
    bound: std::cell::Cell<Option<(u64, bool)>>,
}

impl Gpu {
    /// For an extent of `width` x `height`, beside the decode's set layout `hdr_set_layout`. `None` on any failure.
    ///
    /// # Safety
    /// `device` is live; `hdr_set_layout` is the HDR pass's.
    pub(crate) unsafe fn build(
        device: &ash::Device,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        hdr_set_layout: vk::DescriptorSetLayout,
        width: u32,
        height: u32,
    ) -> Option<Self> {
        unsafe { Self::build_with(GAIN_SPV, device, instance, physical_device, hdr_set_layout, width, height) }
    }

    /// As [`Self::build`], with the pipeline from the fused shader ([`OLD_GAIN_SPV`]) the bit-for-bit tests compare
    /// against; it runs the same [`Self::record`] (its stage 2 dispatch is the fused stage 0 to that shader).
    ///
    /// # Safety
    /// As [`Self::build`].
    #[cfg(test)]
    pub(crate) unsafe fn build_old(
        device: &ash::Device,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        hdr_set_layout: vk::DescriptorSetLayout,
        width: u32,
        height: u32,
    ) -> Option<Self> {
        unsafe { Self::build_with(OLD_GAIN_SPV, device, instance, physical_device, hdr_set_layout, width, height) }
    }

    unsafe fn build_with(
        spv: &'static [u8],
        device: &ash::Device,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        hdr_set_layout: vk::DescriptorSetLayout,
        width: u32,
        height: u32,
    ) -> Option<Self> {
        let mut g = Self {
            set_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            history: [None, None],
            gain: None,
            luma: None,
            spv,
            extent: (width, height),
            flip: std::cell::Cell::new(0),
            histories: std::cell::RefCell::new(Histories::default()),
            frame: std::cell::Cell::new(GainFrame::default()),
            bound: std::cell::Cell::new(None),
        };
        // SAFETY: valid create infos; on a failure everything made so far is destroyed (null handles are ignored).
        let built = unsafe { g.build_parts(device, instance, physical_device, hdr_set_layout) };
        if built.is_none() {
            // SAFETY: nothing of it was submitted.
            unsafe { g.destroy(device) };
            return None;
        }
        Some(g)
    }

    /// # Safety
    /// As [`Self::build`].
    unsafe fn build_parts(
        &mut self,
        device: &ash::Device,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        hdr_set_layout: vk::DescriptorSetLayout,
    ) -> Option<()> {
        let binding = |n: u32| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(n)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let bindings = [binding(0), binding(1), binding(2), binding(3), binding(4), binding(5)];
        let bytes = u64::from(self.extent.0) * u64::from(self.extent.1) * 4;
        // SAFETY: forwarded.
        unsafe {
            self.set_layout = device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).ok()?;
            let layouts = [hdr_set_layout, self.set_layout];
            let push = vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<GainPush>() as u32);
            self.pipeline_layout = device
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(std::slice::from_ref(&push)), None)
                .ok()?;
            self.pipeline = super::hdr::compute_pipeline(device, self.pipeline_layout, self.spv)?;
            let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 6 }];
            self.pool = device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).ok()?;
            self.set = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pool).set_layouts(std::slice::from_ref(&self.set_layout)),
                )
                .ok()?
                .first()
                .copied()?;
            // One at a time: each is owned by `self` as soon as it exists (destroyed on a later failure).
            self.history[0] = Some(super::hdr::DeviceBuffer::new(device, instance, physical_device, bytes)?);
            self.history[1] = Some(super::hdr::DeviceBuffer::new(device, instance, physical_device, bytes)?);
            self.gain = Some(super::hdr::DeviceBuffer::new(device, instance, physical_device, bytes)?);
            self.luma = Some(super::hdr::DeviceBuffer::new(device, instance, physical_device, bytes * 2)?);
            let buffer = |b: &Option<super::hdr::DeviceBuffer>| b.as_ref().map_or(vk::Buffer::null(), |b| b.buffer);
            // Bindings 3 and 4 point at the gain buffer until [`Self::bind_pass`] binds the native pass's (never read
            // before: the motion mode and the cut check are 0 without them).
            let infos = [&self.history[0], &self.history[1], &self.gain, &self.gain, &self.gain, &self.luma]
                .map(|b| [vk::DescriptorBufferInfo { buffer: buffer(b), offset: 0, range: vk::WHOLE_SIZE }]);
            let writes: Vec<vk::WriteDescriptorSet> = infos
                .iter()
                .zip(0u32..)
                .map(|(info, n)| {
                    vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(n).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(info)
                })
                .collect();
            device.update_descriptor_sets(&writes, &[]);
        }
        Some(())
    }

    /// Points bindings 3 and 4 at `buffers` (the native pass this hold runs with) unless they already point at that
    /// pass's; `false` when they must change but the set may still be in use by holds recorded inside DLSS's buffers
    /// ([`super::may_rewrite`]: the hold then records nothing). A rebuilt native pass has a new id, so the set never
    /// keeps pointing at a destroyed pass's buffers once a hold of the new one comes.
    ///
    /// # Safety
    /// `device` is live; the buffers are live.
    pub(crate) unsafe fn bind_pass(&self, device: &ash::Device, buffers: GainBuffers) -> bool {
        if self.bound.get() == Some((buffers.pass, buffers.half)) {
            return true;
        }
        if !super::may_rewrite("the apply before Ray Reconstruction's motion field") {
            return false;
        }
        let info = |buffer| [vk::DescriptorBufferInfo { buffer, offset: 0, range: vk::WHOLE_SIZE }];
        let (mv, st) = (info(buffers.motion), info(buffers.state));
        let write =
            |n: u32, i| vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(n).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(i);
        // SAFETY: forwarded; nothing recorded with the set may still run (`may_rewrite`, or the split hold's wait).
        unsafe { device.update_descriptor_sets(&[write(3, &mv), write(4, &st)], &[]) };
        self.bound.set(Some((buffers.pass, buffers.half)));
        true
    }

    /// The frame's history decision for the next [`Self::record`].
    pub(crate) fn set_frame(&self, frame: GainFrame) {
        self.frame.set(frame);
    }

    /// Records the apply in place of the decode, after the answer's copy into the HDR pass's answer image: the two
    /// luminances per pixel over the extent, a barrier, the gains and the next history over the extent, a barrier, the
    /// gain multiplied onto the colour input. `hdr_set` is the
    /// HDR pass's set (bound as set 0), `push` its push constants for this hold. The caller closes with a
    /// `COMPUTE_SHADER/SHADER_WRITE` barrier as after the decode.
    ///
    /// # Safety
    /// `cmd` is recording; the HDR pass's set holds this hold's colour view, encoded picture and answer.
    pub(crate) unsafe fn record(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        hdr_set: vk::DescriptorSet,
        push: super::hdr::HdrPush,
        identification: u64,
    ) {
        let flip = self.flip.get();
        let bound = self.bound.get();
        // Vectors are read only through a bound native pass.
        // Taken: a hold that gave no decision (`set_frame`) has no vectors and no reset, never a stale one.
        let given = self.frame.take();
        let f = GainFrame { vectors: given.vectors && bound.is_some(), ..given };
        let keep = frame_keep(&mut self.histories.borrow_mut(), self.extent, identification, f);
        let mode = match bound {
            Some((_, half)) if f.vectors => {
                if half {
                    2
                } else {
                    1
                }
            }
            _ => 0,
        };
        let between = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        let groups = (self.extent.0.div_ceil(8), self.extent.1.div_ceil(8));
        // SAFETY: forwarded; the pipeline, layout and sets are live.
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline_layout, 0, &[hdr_set, self.set], &[]);
            for stage in [2u32, 0u32, 1u32] {
                let p = GainPush {
                    hdr: push,
                    stage,
                    flip,
                    keep,
                    unused: 0,
                    mv_scale: f.mv_scale,
                    jitter_change: f.jitter_change,
                    motion: mode,
                    cut_check: u32::from(bound.is_some()),
                };
                // SAFETY: `GainPush` is `repr(C)`, plain data; read as bytes for its own size.
                let bytes = std::slice::from_raw_parts(std::ptr::from_ref(&p).cast::<u8>(), std::mem::size_of::<GainPush>());
                device.cmd_push_constants(cmd, self.pipeline_layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
                if stage != 2 {
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[between],
                        &[],
                        &[],
                    );
                }
                device.cmd_dispatch(cmd, groups.0, groups.1, 1);
            }
        }
        self.flip.set(1 - flip);
    }

    /// # Safety
    /// Nothing submitted may still use it.
    pub(crate) unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: forwarded; destroying the pool frees the set; null handles are ignored.
        unsafe {
            for b in self.history.iter().chain(std::iter::once(&self.gain)).chain(std::iter::once(&self.luma)).flatten() {
                b.destroy(device);
            }
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// The Status tab's suffix for a hold whose network ran, when the hold was before Ray Reconstruction (`pre_rr`).
pub(crate) fn status_suffix(pre_rr: bool) -> &'static str {
    if pre_rr {
        "; before Ray Reconstruction (experimental, NEURAL_FORGE_PRE_RR=1: a brightness gain on its input)"
    } else {
        ""
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn image(raw: u64) -> vk::Image {
        vk::Image::from_raw(raw)
    }

    #[test]
    fn the_switch_reads_one_and_zero_only() {
        assert_eq!(parse(None), Ok(false));
        assert_eq!(parse(Some("")), Ok(false));
        assert_eq!(parse(Some("0")), Ok(false));
        assert_eq!(parse(Some(" 1 ")), Ok(true));
        assert_eq!(parse(Some("yes")), Err("yes".to_string()));
    }

    #[test]
    fn switch_off_leaves_the_shipped_rule_unchanged() {
        // Off: Super Resolution held, Ray Reconstruction never, and the mode never acts.
        assert!(holds_before(false, false));
        assert!(!holds_before(false, true));
    }

    #[test]
    fn switch_on_without_ray_reconstruction_does_nothing() {
        // On without RR: the same decisions as off for Super Resolution, and the mode does not act.
        assert_eq!(holds_before(true, false), holds_before(false, false));
        // On with RR: RR's evaluate is held.
        assert!(holds_before(true, true));
    }

    #[test]
    fn the_record_s_motion_vectors_win() {
        let named = [Candidate { image: image(7), format: vk::Format::R16G16B16A16_SFLOAT, extent: (64, 32), usage: vk::ImageUsageFlags::STORAGE }];
        assert_eq!(motion_vectors(image(3), image(1), (64, 32), &named), Some((image(3), MvecSource::Record)));
    }

    #[test]
    fn without_a_record_the_first_render_size_rgba16f_that_is_not_colour_or_a_render_target_is_picked() {
        let rgba16f = vk::Format::R16G16B16A16_SFLOAT;
        let c = |raw, format, extent, usage| Candidate { image: image(raw), format, extent, usage };
        let storage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
        let target = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED;
        let named = [
            c(1, rgba16f, (64, 32), storage),                // the colour input
            c(2, rgba16f, (128, 64), storage),               // output size
            c(3, vk::Format::R32_SFLOAT, (64, 32), storage), // depth
            c(4, rgba16f, (64, 32), target),                 // a guide the game draws (normals)
            c(5, rgba16f, (64, 32), storage),                // the motion vectors
            c(6, rgba16f, (64, 32), storage),                // a later guide of the same shape
        ];
        assert_eq!(motion_vectors(vk::Image::null(), image(1), (64, 32), &named), Some((image(5), MvecSource::Launch(4))));
        assert_eq!(motion_vectors(vk::Image::null(), image(1), (64, 32), &named[..4]), None);
        assert!(pick_text(Some((image(5), MvecSource::Launch(4)))).contains("0x5"));
        // Logged once per process.
        assert!(pick_line(None).is_some() && pick_line(None).is_none());
    }

    #[test]
    fn a_slot_resets_on_size_identification_and_reset() {
        let mut h = Histories::default();
        assert_eq!(h.frame((960, 540), 1, false), Slot { extent: (960, 540), frames: 0, identification: 1 });
        assert_eq!(h.frame((960, 540), 1, false), Slot { extent: (960, 540), frames: 1, identification: 1 });
        assert_eq!(h.frame((1188, 891), 1, false).frames, 0, "a new size");
        assert_eq!(h.frame((1188, 891), 2, false).frames, 0, "a new identification");
        assert_eq!(h.frame((1188, 891), 2, true).frames, 0, "a reset or cut");
        assert_eq!(h.frame((1188, 891), 2, false).frames, 1);
    }

    #[test]
    fn the_kept_gain_is_clamped_to_this_frames_uncertainty() {
        assert!((blend(1.0, Some(2.0), 0.04, KEEP) - 1.09).abs() < 1e-6);
        assert!((blend(1.0, Some(0.5), 0.04, KEEP) - 0.91).abs() < 1e-6);
        assert!((blend(1.0, Some(2.0), 0.0, KEEP) - 1.018).abs() < 1e-6, "2% floor");
        for h in [None, Some(f32::NAN), Some(f32::INFINITY), Some(0.0), Some(-1.0)] {
            assert_eq!(blend(1.0, h, 0.1, KEEP), 1.0);
        }
    }

    #[test]
    fn the_current_gain_uses_a_ratio_of_sums_and_the_standard_error_of_25_ratios() {
        let proxy = [1.0; 25];
        let mut answers = [1.0; 25];
        answers[12] = 2.0;
        let grid = |values| Grid { width: 5, height: 5, values };
        let (g, error, valid) = current_gain(grid(&answers), grid(&proxy), 2, 2);
        assert!(valid);
        assert!((g - 1.04).abs() < 1e-6);
        assert!((error - (0.96f32 / 625.0).sqrt()).abs() < 1e-6);
        let (g, _, valid) = current_gain(grid(&answers), grid(&[0.0; 25]), 2, 2);
        assert_eq!(g, 1.0);
        assert!(!valid);
        // Different proxy weights distinguish a ratio of sums from a mean of ratios; uncertainty caps each at 4.
        let mut proxy = [1.0; 25];
        proxy[12] = 0.01;
        let (g, error, valid) = current_gain(grid(&[1.0; 25]), grid(&proxy), 2, 2);
        assert!(valid);
        assert!((g - 25.0 / 24.01).abs() < 1e-6);
        assert!((error - (0.3456f32 / 25.0).sqrt()).abs() < 1e-6);
    }

    #[test]
    fn an_in_place_history_keeps_less() {
        assert_eq!(keep(false, true), 0.0);
        assert_eq!(keep(true, true), KEEP);
        assert_eq!(keep(true, false), KEEP_IN_PLACE);
    }

    #[test]
    fn the_gain_stays_within_half_and_double() {
        assert_eq!(gain(1.0, 1.0), 1.0);
        assert_eq!(gain(10.0, 1.0), GAIN_MAX);
        assert_eq!(gain(0.01, 1.0), GAIN_MIN);
        assert!((gain(1.5, 1.0) - 1.5).abs() < 1e-6);
        assert_eq!(gain(1.0, 0.0), 1.0, "a dark proxy gets no gain");
        assert_eq!(gain(f32::NAN, 1.0), 1.0);
        assert_eq!(gain(f32::INFINITY, 1.0), 1.0);
        for a in [0.0, 1e-3, 0.3, 1.0, 3.0, 1e6] {
            for p in [1e-3, 0.3, 1.0, 3.0] {
                let g = gain(a, p);
                assert!((GAIN_MIN..=GAIN_MAX).contains(&g), "{a} / {p} gave {g}");
            }
        }
        assert!((luminance([1.0, 1.0, 1.0]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_frame_follows_the_motion_vectors_into_its_own_history() {
        // A 4x1 grid whose answers equal the proxy: gain 1 everywhere on the first frame.
        let proxy = [0.5f32; 4];
        let answers = [0.5f32; 4];
        let inputs = |history, mvec| FrameInputs {
            answers: Grid { width: 4, height: 1, values: &answers },
            proxy: Grid { width: 4, height: 1, values: &proxy },
            history,
            mvec,
            mv_scale: (1.0, 1.0),
            jitter_change: (0.0, 0.0),
        };
        let (gains, kept) = frame_gains(&inputs(None, None));
        assert_eq!(gains, vec![1.0; 4]);
        assert_eq!(kept, vec![1.0; 4]);
        // Texel 2 reads texel 1's gain, bounded by the 2% floor around this frame's gain of 1.
        let history = [1.0, 1.2, 1.0, 1.0];
        let mv = [(0.0, 0.0), (0.0, 0.0), (-1.0, 0.0), (0.0, 0.0)];
        let (gains, kept) = frame_gains(&inputs(Some(&history), Some(&mv)));
        assert!((kept[2] - 1.018).abs() < 1e-6, "the previous gain is clamped before blending");
        assert_eq!(kept[1], kept[2], "both read texel 1");
        assert_eq!(kept[3], 1.0);
        assert!(gains.iter().all(|g| (GAIN_MIN..=GAIN_MAX).contains(g)));
    }

    #[test]
    fn the_history_smooths_a_flickering_answer() {
        // Per-pixel noise that flips every frame (a checkerboard of 0.4 and 0.6 that inverts) on a steady proxy: the
        // gain at the centre swings less from frame to frame with the history than without it.
        let proxy = [0.5f32; 9];
        let swing = |with_history: bool| {
            let (mut history, mut last, mut worst): (Option<Vec<f32>>, Option<f32>, f32) = (None, None, 0.0);
            for frame in 0..12 {
                let answers: Vec<f32> = (0..9).map(|i| if (i + frame) % 2 == 0 { 0.4 } else { 0.6 }).collect();
                let f = FrameInputs {
                    answers: Grid { width: 3, height: 3, values: &answers },
                    proxy: Grid { width: 3, height: 3, values: &proxy },
                    history: history.as_deref(),
                    mvec: None,
                    mv_scale: (1.0, 1.0),
                    jitter_change: (0.0, 0.0),
                };
                let (gains, kept) = frame_gains(&f);
                // Past the first frames, once the history has settled.
                if let Some(l) = last.filter(|_| frame > 4) {
                    worst = worst.max((gains[4] - l).abs());
                }
                last = Some(gains[4]);
                history = with_history.then_some(kept);
            }
            worst
        };
        let (without, with) = (swing(false), swing(true));
        assert!(without > 0.01, "{without}");
        assert!(with < without * 0.5, "{with} vs {without}");
    }

    /// The previous recipe, kept verbatim in the regression rig: 3x3 mean answer history, 85% with vectors,
    /// 60% without, clamped to this frame's answer range, divided by this frame's proxy mean.
    fn old_frame_gains(f: &FrameInputs) -> (Vec<f32>, Vec<f32>) {
        let (w, h) = (f.answers.width, f.answers.height);
        let (mut gains, mut kept) = (Vec::new(), Vec::new());
        for y in 0..h {
            for x in 0..w {
                let at = (y * w + x) as usize;
                let (lo, hi, mean) = f.answers.neighbourhood(x, y);
                let before = f.history.and_then(|history| {
                    let (px, py) = f.mvec.map_or((x as f32 + 0.5, y as f32 + 0.5), |mv| reproject(x, y, mv[at], f.mv_scale, f.jitter_change));
                    let (ix, iy) = (px.floor() as i64, py.floor() as i64);
                    (px.is_finite() && py.is_finite() && ix >= 0 && iy >= 0 && ix < i64::from(w) && iy < i64::from(h))
                        .then(|| history[(iy * i64::from(w) + ix) as usize])
                });
                let k = if f.mvec.is_some() { 0.85 } else { KEEP_IN_PLACE };
                let smoothed = before.filter(|v| v.is_finite()).map_or(mean, |v| v.clamp(lo, hi) * k + mean * (1.0 - k));
                gains.push(gain(smoothed, f.proxy.neighbourhood(x, y).2));
                kept.push(smoothed);
            }
        }
        (gains, kept)
    }

    /// A moving disc over still ground, 8 pixels/frame, fresh 1-sample multiplicative light noise, a known edit.
    /// The paired scene has the same noise but no disc. Trail is mean absolute log2 gain difference in the band
    /// just uncovered (outside the current 5x5 footprint); change is mean absolute log2 gain delta on still ground.
    /// Noise draw follows the reference project's tests/hold_test.cpp (v0.5.29), so no random dependency is needed.
    #[test]
    fn moving_noisy_disc_keeps_gain_without_dragging_old_light_with_correct_wrong_or_no_vectors() {
        const W: u32 = 192;
        const H: u32 = 48;
        let disc = |x: u32, y: u32, f: u32, margin: f32| {
            let cx = 32.0 + (f % 16) as f32 * 8.0;
            (x as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - 24.0).powi(2) < (12.0 + margin).powi(2)
        };
        let noise = |x: u32, y: u32, frame: u32| {
            let mut hash = x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663) ^ frame.wrapping_mul(83492791);
            let mut n = 0.0;
            for _ in 0..3 {
                hash ^= hash >> 16;
                hash = hash.wrapping_mul(0x7feb352d);
                hash ^= hash >> 15;
                hash = hash.wrapping_mul(0x846ca68b);
                hash ^= hash >> 16;
                n += (hash & 0xffffff) as f32 / 16777216.0 - 0.5;
            }
            (1.2 * n).exp()
        };
        for mode in ["correct", "wrong", "none"] {
            let mut measured = Vec::new();
            for old in [true, false] {
                let (mut hist, mut control_hist) = (None, None);
                let mut last: Option<Vec<f32>> = None;
                let (mut trail, mut change, mut trails, mut changes) = (0.0f64, 0.0f64, 0u64, 0u64);
                for f in 0..64 {
                    let (mut proxy, mut answers, mut control, mut control_answers, mut mv) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
                    for y in 0..H {
                        for x in 0..W {
                            let on_disc = disc(x, y, f, 0.0);
                            let n = noise(x, y, f);
                            let ground = 0.12 * n;
                            let light = if on_disc { 0.4 * n } else { ground };
                            // The answer carries this exact noise draw; only the known network gain changes.
                            let ground_gain = 1.3 + 0.08 * (n - 1.0);
                            proxy.push(light);
                            answers.push(light * if on_disc { 0.65 } else { ground_gain });
                            control.push(ground);
                            control_answers.push(ground * ground_gain);
                            mv.push(if mode == "wrong" {
                                (8.0, 0.0)
                            } else if on_disc {
                                (-8.0, 0.0)
                            } else {
                                (0.0, 0.0)
                            });
                        }
                    }
                    let grid = |values| Grid { width: W, height: H, values };
                    // Without the disc, correct vectors are zero everywhere: no phantom moving foreground.
                    let control_mv = vec![if mode == "wrong" { (8.0, 0.0) } else { (0.0, 0.0) }; (W * H) as usize];
                    let frame = |answers, proxy, history| FrameInputs {
                        answers: grid(answers),
                        proxy: grid(proxy),
                        history,
                        mvec: (mode != "none").then_some(mv.as_slice()),
                        mv_scale: (1.0, 1.0),
                        jitter_change: (0.0, 0.0),
                    };
                    let run = if old { old_frame_gains } else { frame_gains };
                    let (gains, kept) = run(&frame(&answers, &proxy, hist.as_deref()));
                    let control_frame =
                        FrameInputs { mvec: (mode != "none").then_some(control_mv.as_slice()), ..frame(&control_answers, &control, control_hist.as_deref()) };
                    let (control_gains, control_kept) = run(&control_frame);
                    if f >= 16 && f % 16 >= 3 {
                        for y in 3..H - 3 {
                            for x in 3..W - 3 {
                                let at = (y * W + x) as usize;
                                if disc(x, y, f - 1, 0.0) && !disc(x, y, f, 3.0) {
                                    trail += f64::from((gains[at] / control_gains[at]).log2().abs());
                                    trails += 1;
                                }
                                if !(8..H - 8).contains(&y) {
                                    change += f64::from((gains[at] / last.as_ref().unwrap()[at]).log2().abs());
                                    changes += 1;
                                }
                            }
                        }
                    }
                    assert!(gains.iter().all(|v| v.is_finite() && (GAIN_MIN..=GAIN_MAX).contains(v)));
                    last = Some(gains);
                    hist = Some(kept);
                    control_hist = Some(control_kept);
                }
                assert!(trails > 0 && changes > 0);
                measured.push((trail / trails as f64, change / changes as f64));
            }
            let (old, new) = (measured[0], measured[1]);
            eprintln!("pre-RR moving disc ({mode} vectors): old trail {:.6}, change {:.6}; new trail {:.6}, change {:.6} stops", old.0, old.1, new.0, new.1);
            assert!(new.0 < 0.05 && old.0 > 0.05, "{mode}: trail {measured:?}");
            assert!(new.1 < 0.05 && old.1 > 0.05, "{mode}: change {measured:?}");
        }
    }

    /// The shader's `linear_light` (and its `srgb_eotf`), step for step: the LINEAR flag clamps to 0..1, else the
    /// sRGB EOTF with a NaN channel read as 0.
    fn shader_linear_light(code: [f32; 3], linear: bool) -> [f32; 3] {
        if linear {
            [code[0].clamp(0.0, 1.0), code[1].clamp(0.0, 1.0), code[2].clamp(0.0, 1.0)]
        } else {
            let eotf = |s: f32| {
                let s = if s.is_nan() { 0.0 } else { s.clamp(0.0, 1.0) };
                if s <= 0.04045 {
                    s / 12.92
                } else {
                    ((s + 0.055) / 1.055).powf(2.4)
                }
            };
            [eotf(code[0]), eotf(code[1]), eotf(code[2])]
        }
    }

    /// The fused stage 0 the luminance split replaced (`preupscale_rr_gain_old.comp`): linearises both images per tap,
    /// in the shader's addition order, then the same tail as [`current_gain`] and [`frame_gains`]' blend.
    fn fused_frame_gains(answers: &[[f32; 3]], proxy: &[[f32; 3]], w: u32, h: u32, history: Option<&[f32]>, keep: f32, linear: bool) -> (Vec<f32>, Vec<f32>) {
        let at = |values: &[[f32; 3]], x: i64, y: i64| {
            let (x, y) = (x.clamp(0, i64::from(w) - 1) as usize, y.clamp(0, i64::from(h) - 1) as usize);
            values[y * w as usize + x]
        };
        let (mut gains, mut kept) = (Vec::new(), Vec::new());
        for y in 0..h {
            for x in 0..w {
                let (mut a_sum, mut p_sum, mut sum, mut squares) = (0.0, 0.0, 0.0, 0.0);
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        let a = luminance(shader_linear_light(at(answers, i64::from(x) + dx, i64::from(y) + dy), linear));
                        let p = luminance(shader_linear_light(at(proxy, i64::from(x) + dx, i64::from(y) + dy), linear));
                        a_sum += a;
                        p_sum += p;
                        let ratio = (a / p.max(DARK)).clamp(0.25, 4.0);
                        sum += ratio;
                        squares += ratio * ratio;
                    }
                }
                let valid = a_sum.is_finite() && p_sum.is_finite() && p_sum / 25.0 > DARK;
                let mean = sum / 25.0;
                let error = ((squares / 25.0 - mean * mean).max(0.0) / 25.0).sqrt();
                let now = gain(a_sum / 25.0, p_sum / 25.0);
                let previous = history.map(|history| history[(y * w + x) as usize]);
                let g = if valid { blend(now, previous, error, keep) } else { 1.0 };
                gains.push(g);
                kept.push(g);
            }
        }
        (gains, kept)
    }

    /// The luminance stage's split writes bit for bit what the fused stage 0 wrote: each pixel's two luminances once
    /// (stored as f32, exact), the same additions in the same order. Random frames with NaN, infinities, dark areas,
    /// edges and a history, in both transfers.
    #[test]
    fn the_luminance_split_is_bit_for_bit_the_fused_stage_on_the_cpu() {
        let (w, h) = (23u32, 11u32);
        let n = (w * h) as usize;
        let mut seed = 0x2545F491u32;
        let mut draw = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let pool = [0.0f32, -0.25, 1.0e-5, 0.004, 0.04045, 0.1, 0.35, 0.5, 1.0, 3.0, 64.0, 60000.0, f32::NAN, f32::INFINITY];
        let mut pick = || pool[(draw() % pool.len() as u32) as usize];
        for linear in [false, true] {
            let answer_rgb: Vec<[f32; 3]> = (0..n).map(|_| [pick(), pick(), pick()]).collect();
            let proxy_rgb: Vec<[f32; 3]> = (0..n).map(|_| [pick(), pick(), pick()]).collect();
            let history: Vec<f32> = (0..n).map(|_| pick()).collect();
            // The split's stage 2: each pixel's pair once, then the reference's 5x5 over the pairs.
            let luma = |values: &[[f32; 3]]| -> Vec<f32> { values.iter().map(|c| luminance(shader_linear_light(*c, linear))).collect() };
            let (answers, proxies) = (luma(&answer_rgb), luma(&proxy_rgb));
            let split = frame_gains(&FrameInputs {
                answers: Grid { width: w, height: h, values: &answers },
                proxy: Grid { width: w, height: h, values: &proxies },
                history: Some(&history),
                mvec: None,
                mv_scale: (1.0, 1.0),
                jitter_change: (0.0, 0.0),
            });
            let fused = fused_frame_gains(&answer_rgb, &proxy_rgb, w, h, Some(&history), KEEP_IN_PLACE, linear);
            assert_eq!(split.0.len(), fused.0.len());
            for (a, b) in split.0.iter().zip(&fused.0) {
                assert_eq!(a.to_bits(), b.to_bits(), "gain at transfer {}", if linear { "linear" } else { "sRGB" });
            }
            for (a, b) in split.1.iter().zip(&fused.1) {
                assert_eq!(a.to_bits(), b.to_bits(), "kept history");
            }
        }
    }

    /// The apply's slot starts again where the network's frame kept no history (a game reset, a scene cut the host saw,
    /// a gap) and on a new identification; it keeps `KEEP` with vectors and `KEEP_IN_PLACE` without.
    #[test]
    fn the_ray_reconstruction_slot_restarts_on_a_reset_or_a_cut() {
        let mut h = Histories::default();
        let f = |reset, vectors| GainFrame { reset, vectors, ..GainFrame::default() };
        let size = (64, 32);
        assert_eq!(frame_keep(&mut h, size, 1, f(false, true)), 0.0, "first frame: no history");
        assert_eq!(frame_keep(&mut h, size, 1, f(false, true)), KEEP);
        assert_eq!(frame_keep(&mut h, size, 1, f(true, true)), 0.0, "a reset or cut: the slot starts again");
        assert_eq!(h.get().map(|s| s.frames), Some(1));
        assert_eq!(frame_keep(&mut h, size, 1, f(false, false)), KEEP_IN_PLACE, "no vectors: in place");
        assert_eq!(frame_keep(&mut h, size, 1, f(true, false)), 0.0, "in place, a reset still starts it again");
        assert_eq!(frame_keep(&mut h, size, 2, f(false, true)), 0.0, "a new identification");
    }

    #[test]
    fn reprojection_is_the_hold_s_rule() {
        // prev = x + 0.5 + mv * scale + jitter change.
        assert_eq!(reproject(10, 4, (2.0, -1.0), (1.0, 1.0), (0.0, 0.0)), (12.5, 3.5));
        assert_eq!(reproject(10, 4, (2.0, -2.0), (0.5, 0.5), (0.0, 0.0)), (11.5, 3.5));
        assert_eq!(reproject(0, 0, (0.0, 0.0), (1.0, 1.0), (0.25, -0.25)), (0.75, 0.25));
        // A vector that is not a number drops the history at that texel (the shader's rule), not texel 0's.
        let answers = [0.5f32; 4];
        let history = [0.9f32, 0.5, 0.5, 0.5];
        let mv = [(0.0, 0.0), (f32::NAN, 0.0), (0.0, 0.0), (0.0, 0.0)];
        let f = FrameInputs {
            answers: Grid { width: 4, height: 1, values: &answers },
            proxy: Grid { width: 4, height: 1, values: &answers },
            history: Some(&history),
            mvec: Some(&mv),
            mv_scale: (1.0, 1.0),
            jitter_change: (0.0, 0.0),
        };
        assert_eq!(frame_gains(&f).1[1], 1.0, "no history: this frame's gain");
    }
}
