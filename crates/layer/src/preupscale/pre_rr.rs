//! The model before DLSS Ray Reconstruction (`NEURAL_FORGE_PRE_RR=1`, issue #63): opt-in, experimental, off by
//! default (docs/PRE_UPSCALER_DESIGN.md, "Before Ray Reconstruction (opt-in)"). The mode's logic is here, apart from
//! the hold so it can be tested without a GPU, with its GPU apply ([`Gpu`], `shaders/preupscale_rr_gain.comp`); the
//! tracker holds Ray Reconstruction's evaluate when the switch is on (`Tracker::refresh`), and the hold's write-back
//! multiplies the gain onto RR's colour input in place of the network's answer (`hdr::HdrPass::record_decode`).
//!
//! By default nothing is held before Ray Reconstruction (NGX's feature 13): its colour input is the noisy ray-traced
//! light, and an edit made on it the way Super Resolution's input is edited flickers (each frame the network answers
//! different noise, and RR accumulates a different edit every frame) and then ghosts. The mode answers that in four
//! parts, after the reporter's write-up in #63 (the idea; no code was taken):
//!
//! 1. **Ray Reconstruction's motion vectors** ([`motion_vectors`]): the record's, as NGX was given them; where the
//!    record names none, the first image in the launch's parameter order that has the colour input's size, is
//!    `R16G16B16A16_SFLOAT`, is not the colour input and is not a render target (RR's other guides, normals,
//!    roughness and specular albedo, share that format and size but are drawn by the game as render targets later in
//!    the parameter list). Their units are Super Resolution's: render pixels, x and y in the first two channels, so
//!    the hold's reprojection is the same ([`reproject`]). The pick is logged once ([`pick_line`]).
//! 2. **Its own history** ([`Histories`]): one slot, Ray Reconstruction's alone (Super Resolution's holds keep theirs in
//!    the native pass), reprojected with those vectors and keeping [`KEEP`] of the previous answer each frame. The slot
//!    starts again on a change of size, a new identification and a reset or scene cut ([`frame_keep`]; on the GPU also
//!    the scene-cut detector's verdict for the frame).
//! 3. **A luminance gain, not detail** ([`gain`]): the network's answer over the proxy it answered, each the mean of
//!    the pixel's 3x3 neighbourhood of the network's grid, the answer smoothed through the history, clamped to
//!    [`GAIN_MIN`]..[`GAIN_MAX`] and multiplied onto RR's colour input before RR runs ([`Gpu::record`]). RR keeps seeing its
//!    own noise on light that changes slowly; fine detail added there would be denoised away by RR anyway.
//! 4. **Against ghosting** ([`blend`]): the kept history is clamped to the minimum and maximum of this frame's answers
//!    in the pixel's 3x3 (a TAA-style neighbourhood clamp), and without motion vectors an in-place history keeps at
//!    most [`KEEP_IN_PLACE`].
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

/// How much of the previous (reprojected) answer a pixel keeps per frame with motion vectors.
pub(crate) const KEEP: f32 = 0.85;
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

/// A grid of single values (luminance), rows of `width`.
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

    /// The minimum, maximum and mean of the 3x3 around (`x`, `y`), the edge repeated outside the grid.
    pub(crate) fn neighbourhood(&self, x: u32, y: u32) -> (f32, f32, f32) {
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

/// This frame's smoothed answer: `current` blended toward the `history` (clamped first to this frame's answers'
/// neighbourhood, `lo`..`hi`), keeping `keep` of it. A history that is not a number is not kept.
pub(crate) fn blend(current: f32, history: Option<f32>, (lo, hi): (f32, f32), keep: f32) -> f32 {
    match history.filter(|h| h.is_finite()) {
        Some(h) => h.clamp(lo, hi) * keep + current * (1.0 - keep),
        None => current,
    }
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
    /// The previous frame's smoothed answers, when the slot has a history ([`Histories::frame`]).
    pub history: Option<&'a [f32]>,
    /// Per grid texel, the motion vector in render pixels (`None`: no vectors, the history stays in place).
    pub mvec: Option<&'a [(f32, f32)]>,
    pub mv_scale: (f32, f32),
    pub jitter_change: (f32, f32),
}

/// One frame of the mode on the network's grid, on the CPU: the gain per texel and the smoothed answers the slot keeps
/// for the next frame. The GPU's apply follows the same steps.
pub(crate) fn frame_gains(f: &FrameInputs) -> (Vec<f32>, Vec<f32>) {
    let (w, h) = (f.answers.width, f.answers.height);
    let n = (w * h) as usize;
    let k = keep(f.history.is_some(), f.mvec.is_some());
    let (mut gains, mut kept) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for y in 0..h {
        for x in 0..w {
            let at = (y * w + x) as usize;
            let (lo, hi, mean) = f.answers.neighbourhood(x, y);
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
            let smoothed = blend(mean, previous, (lo, hi), k);
            let (_, _, proxy) = f.proxy.neighbourhood(x, y);
            gains.push(gain(smoothed, proxy));
            kept.push(smoothed);
        }
    }
    (gains, kept)
}

/// `shaders/preupscale_rr_gain.comp`.
const GAIN_SPV: &[u8] = include_bytes!("../../shaders/preupscale_rr_gain.spv");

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
/// Ray Reconstruction slot's two history buffers and the gain buffer; the decode's set is bound beside it) and the
/// slot's [`Histories`]. Separate from everything the Super Resolution holds keep: nothing here is read by them.
pub(crate) struct Gpu {
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    history: [Option<super::hdr::DeviceBuffer>; 2],
    gain: Option<super::hdr::DeviceBuffer>,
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
        let mut g = Self {
            set_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            history: [None, None],
            gain: None,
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
        let bindings = [binding(0), binding(1), binding(2), binding(3), binding(4)];
        let bytes = u64::from(self.extent.0) * u64::from(self.extent.1) * 4;
        // SAFETY: forwarded.
        unsafe {
            self.set_layout = device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).ok()?;
            let layouts = [hdr_set_layout, self.set_layout];
            let push = vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<GainPush>() as u32);
            self.pipeline_layout = device
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(std::slice::from_ref(&push)), None)
                .ok()?;
            self.pipeline = super::hdr::compute_pipeline(device, self.pipeline_layout, GAIN_SPV)?;
            let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 5 }];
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
            let buffer = |b: &Option<super::hdr::DeviceBuffer>| b.as_ref().map_or(vk::Buffer::null(), |b| b.buffer);
            // Bindings 3 and 4 point at the gain buffer until [`Self::bind_pass`] binds the native pass's (never read
            // before: the motion mode and the cut check are 0 without them).
            let infos = [&self.history[0], &self.history[1], &self.gain, &self.gain, &self.gain]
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

    /// Records the apply in place of the decode, after the answer's copy into the HDR pass's answer image: the gains
    /// and the next history over the extent, a barrier, the gain multiplied onto the colour input. `hdr_set` is the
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
            for stage in 0..2u32 {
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
                if stage == 1 {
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
            for b in self.history.iter().chain(std::iter::once(&self.gain)).flatten() {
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
    fn the_kept_history_is_clamped_to_this_frame_s_neighbourhood() {
        #[rustfmt::skip]
        let values = [
            0.2, 0.3, 0.4,
            0.3, 0.5, 0.6,
            0.2, 0.4, 0.8,
        ];
        let grid = Grid { width: 3, height: 3, values: &values };
        let (lo, hi, mean) = grid.neighbourhood(1, 1);
        assert_eq!((lo, hi), (0.2, 0.8));
        assert!((mean - 3.7 / 9.0).abs() < 1e-6);
        // At the corner the edge repeats: (0, 0)'s 3x3 is 0.2 x4, 0.3 x4, 0.5.
        assert_eq!(grid.neighbourhood(0, 0).0, 0.2);
        assert_eq!(grid.neighbourhood(0, 0).1, 0.5);
        // A history brighter than every answer around the pixel is pulled down to their maximum before it is kept.
        assert!((blend(0.5, Some(5.0), (lo, hi), KEEP) - (0.8 * KEEP + 0.5 * (1.0 - KEEP))).abs() < 1e-6);
        assert!((blend(0.5, Some(0.0), (lo, hi), KEEP) - (0.2 * KEEP + 0.5 * (1.0 - KEEP))).abs() < 1e-6);
        assert_eq!(blend(0.5, None, (lo, hi), KEEP), 0.5);
        assert_eq!(blend(0.5, Some(f32::NAN), (lo, hi), KEEP), 0.5);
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
        assert_eq!(kept, vec![0.5; 4]);
        // A history of 0.6 at texel 1 only, reached from texel 2 by a vector of -1: texel 2 keeps it (clamped to its
        // neighbourhood, all 0.5 here, so the clamp alone already removes the ghost).
        let history = [0.5, 0.6, 0.5, 0.5];
        let mv = [(0.0, 0.0), (0.0, 0.0), (-1.0, 0.0), (0.0, 0.0)];
        let (gains, kept) = frame_gains(&inputs(Some(&history), Some(&mv)));
        assert_eq!(kept[2], 0.5, "the ghost is clamped away");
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
        assert!(without > 0.03, "{without}");
        assert!(with < without * 0.5, "{with} vs {without}");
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
        assert_eq!(frame_gains(&f).1[1], 0.5, "no history: this frame's mean");
    }
}
