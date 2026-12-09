//! The model before DLSS Ray Reconstruction (`NEURAL_FORGE_PRE_RR=1`, issue #63): opt-in, experimental, off by
//! default. This is the mode's logic, kept apart from the hold so it can be tested without a GPU; the hold before Ray
//! Reconstruction and the GPU side of the apply are not wired yet (docs/PRE_UPSCALER_DESIGN.md, "Before Ray
//! Reconstruction (opt-in)"), so nothing here changes a frame today.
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
//! 2. **Its own history** ([`Histories`]): a slot per feature, so Ray Reconstruction's never shares Super Resolution's
//!    even at the same render size, reprojected with those vectors and keeping [`KEEP`] of the previous answer each
//!    frame. A slot starts again on a change of size, a recreated swapchain and a scene cut ([`Reset`]).
//! 3. **A luminance gain, not detail** ([`gain`]): the network's answer over the proxy it answered, each the mean of
//!    the pixel's 3x3 neighbourhood of the network's grid, the answer smoothed through the history, clamped to
//!    [`GAIN_MIN`]..[`GAIN_MAX`] and multiplied onto RR's colour input before RR runs ([`apply`]). RR keeps seeing its
//!    own noise on light that changes slowly; fine detail added there would be denoised away by RR anyway.
//! 4. **Against ghosting** ([`blend`]): the kept history is clamped to the minimum and maximum of this frame's answers
//!    in the pixel's 3x3 (a TAA-style neighbourhood clamp), and without motion vectors an in-place history keeps at
//!    most [`KEEP_IN_PLACE`].
//!
//! With the switch off the hold follows today's rule (Super Resolution only, [`holds_before`]); with it on and no Ray
//! Reconstruction running the mode does nothing ([`active`]).

// Nothing outside this module calls into it until the hold before Ray Reconstruction is wired (see above).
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

/// This process's switch ([`parse`]); off when the value is not `0` or `1`. Logged once when set.
pub(crate) fn switch() -> bool {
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

/// Whether the mode acts on a frame: the `switch` on and Ray Reconstruction running (`rr`). Off, or on without Ray
/// Reconstruction, every frame takes the path it takes without the switch.
pub(crate) fn active(switch: bool, rr: bool) -> bool {
    switch && rr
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

/// The feature a history belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Feature {
    SuperResolution,
    RayReconstruction,
}

impl Feature {
    pub(crate) fn of(rr: bool) -> Self {
        if rr {
            Self::RayReconstruction
        } else {
            Self::SuperResolution
        }
    }
}

/// What a history is kept for: the feature and the network grid's size. Two keys of different features never name
/// the same slot, whatever their sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct HistoryKey {
    pub feature: Feature,
    pub extent: (u32, u32),
}

/// Why a history starts again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reset {
    /// A new slot or a new size.
    Size,
    /// The swapchain was recreated.
    Swapchain,
    /// The scene-cut detector saw a cut.
    Cut,
}

/// One slot's state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Slot {
    pub extent: (u32, u32),
    /// Frames since the last reset (0: this frame has no history).
    pub frames: u32,
    /// The swapchain generation the history was made under.
    pub swapchain: u64,
}

/// The holds' histories, one slot per feature.
#[derive(Debug, Default)]
pub(crate) struct Histories {
    sr: Option<Slot>,
    rr: Option<Slot>,
}

impl Histories {
    fn slot(&mut self, feature: Feature) -> &mut Option<Slot> {
        match feature {
            Feature::SuperResolution => &mut self.sr,
            Feature::RayReconstruction => &mut self.rr,
        }
    }

    /// The slot for `key` this frame, given the current `swapchain` generation and whether a scene `cut` was seen:
    /// the slot (its `frames` 0 when it has no history this frame) and why it was reset, if it was. Advances the slot.
    pub(crate) fn frame(&mut self, key: HistoryKey, swapchain: u64, cut: bool) -> (Slot, Option<Reset>) {
        let slot = self.slot(key.feature);
        let reset = match slot {
            None => Some(Reset::Size),
            Some(s) if s.extent != key.extent => Some(Reset::Size),
            Some(s) if s.swapchain != swapchain => Some(Reset::Swapchain),
            Some(_) if cut => Some(Reset::Cut),
            Some(_) => None,
        };
        let now = match (*slot, reset) {
            (Some(s), None) => s,
            _ => Slot { extent: key.extent, frames: 0, swapchain },
        };
        *slot = Some(Slot { frames: now.frames.saturating_add(1), ..now });
        (now, reset)
    }

    /// The slot kept for `feature`, if any.
    pub(crate) fn get(&self, feature: Feature) -> Option<Slot> {
        match feature {
            Feature::SuperResolution => self.sr,
            Feature::RayReconstruction => self.rr,
        }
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

/// RR's colour input with the gain applied (alpha untouched).
pub(crate) fn apply(rgba: [f32; 4], gain: f32) -> [f32; 4] {
    [rgba[0] * gain, rgba[1] * gain, rgba[2] * gain, rgba[3]]
}

/// Where a grid texel's centre was in the previous frame: (`x`, `y`) plus its motion vector `mv` (render pixels, times
/// `mv_scale`, the record's `MV.Scale`), plus the jitter's change, converted to the grid by `grid_per_render` (the
/// grid's size over the render size).
pub(crate) fn reproject(x: u32, y: u32, mv: (f32, f32), mv_scale: (f32, f32), jitter_change: (f32, f32), grid_per_render: (f32, f32)) -> (f32, f32) {
    (x as f32 + 0.5 + (mv.0 * mv_scale.0 + jitter_change.0) * grid_per_render.0, y as f32 + 0.5 + (mv.1 * mv_scale.1 + jitter_change.1) * grid_per_render.1)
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
    pub grid_per_render: (f32, f32),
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
                    Some(mv) => reproject(x, y, mv[at], f.mv_scale, f.jitter_change, f.grid_per_render),
                    None => (x as f32 + 0.5, y as f32 + 0.5),
                };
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
        assert!(!active(false, false) && !active(false, true));
    }

    #[test]
    fn switch_on_without_ray_reconstruction_does_nothing() {
        // On without RR: the same decisions as off for Super Resolution, and the mode does not act.
        assert_eq!(holds_before(true, false), holds_before(false, false));
        assert!(!active(true, false));
        // On with RR: RR's evaluate is held and the mode acts.
        assert!(holds_before(true, true) && active(true, true));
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
    fn ray_reconstruction_and_super_resolution_never_share_a_history_slot() {
        let mut h = Histories::default();
        let size = (960, 540);
        let sr = HistoryKey { feature: Feature::SuperResolution, extent: size };
        let rr = HistoryKey { feature: Feature::of(true), extent: size };
        assert_ne!(sr, rr, "equal sizes, distinct keys");
        assert_eq!(h.frame(sr, 1, false), (Slot { extent: size, frames: 0, swapchain: 1 }, Some(Reset::Size)));
        assert_eq!(h.frame(sr, 1, false).0.frames, 1);
        // RR's first frame at the same size starts its own slot: SR's history is not taken.
        assert_eq!(h.frame(rr, 1, false), (Slot { extent: size, frames: 0, swapchain: 1 }, Some(Reset::Size)));
        // And SR's slot was not touched by it.
        assert_eq!(h.get(Feature::SuperResolution).map(|s| s.frames), Some(2));
        assert_eq!(h.frame(rr, 1, false).0.frames, 1);
    }

    #[test]
    fn a_slot_resets_on_size_swapchain_and_cut() {
        let mut h = Histories::default();
        let k = |extent| HistoryKey { feature: Feature::RayReconstruction, extent };
        h.frame(k((960, 540)), 1, false);
        assert_eq!(h.frame(k((960, 540)), 1, false), (Slot { extent: (960, 540), frames: 1, swapchain: 1 }, None));
        assert_eq!(h.frame(k((1188, 891)), 1, false).1, Some(Reset::Size));
        assert_eq!(h.frame(k((1188, 891)), 2, false).1, Some(Reset::Swapchain));
        assert_eq!(h.frame(k((1188, 891)), 2, true).1, Some(Reset::Cut));
        let (slot, reset) = h.frame(k((1188, 891)), 2, false);
        assert_eq!((slot.frames, reset), (1, None));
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
        assert_eq!(apply([0.5, 1.0, 2.0, 0.25], 2.0), [1.0, 2.0, 4.0, 0.25]);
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
            grid_per_render: (1.0, 1.0),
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
                    grid_per_render: (1.0, 1.0),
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

    #[test]
    fn reprojection_is_the_hold_s_rule() {
        // prev = x + 0.5 + (mv * scale + jitter change) * grid / render.
        assert_eq!(reproject(10, 4, (2.0, -1.0), (1.0, 1.0), (0.0, 0.0), (1.0, 1.0)), (12.5, 3.5));
        assert_eq!(reproject(10, 4, (2.0, -2.0), (1.0, 1.0), (0.0, 0.0), (0.5, 0.5)), (11.5, 3.5));
        assert_eq!(reproject(0, 0, (0.0, 0.0), (1.0, 1.0), (0.25, -0.25), (1.0, 1.0)), (0.75, 0.25));
    }
}
