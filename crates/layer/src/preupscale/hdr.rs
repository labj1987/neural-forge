//! The pre-upscaler path's HDR encode and its inverse, on the GPU (docs/PRE_UPSCALER_DESIGN.md,
//! "E1b: the HDR encode" and "Implementation (layer)").
//!
//! The model treats its input as a display-referred [0, 1] picture whatever it is told (E1b), so
//! DLSS's scene-linear colour input is encoded before it is sent (`shaders/preupscale_encode.comp`:
//! the game's exposure multiplied in, divided by the paper white, the per-channel shoulder, sRGB)
//! and the answer is decoded on the way back (`shaders/preupscale_decode.comp`: the exact inverse,
//! keeping the original value where the encoded input was clamped at the shoulder's top).
//!
//! One [`HdrPass`] per [`super::Resources`] (one extent): two compute pipelines over one descriptor
//! set (the colour input's view, the padded encoded and answer images, the exposure buffer), built
//! on first use in a mode that needs it. Every failure is fail-open: the caller forwards the frame
//! untouched.
//!
//! When the game gives DLSS no readable exposure image (Resident Evil Requiem), the exposure value
//! is measured from the colour input on the GPU instead ([`AutoExposure`],
//! `shaders/preupscale_exposure.comp`): a histogram of log2 luma, the trimmed log-average, `e = key /
//! 2^mean`, adapted over frames. It is written into the same exposure buffer the game's texel is
//! copied into, so the encode and the decode of a hold read the very same value.

use ash::vk;

use super::HostBuffer;

const ENCODE_SPV: &[u8] = include_bytes!("../../shaders/preupscale_encode.spv");
const DECODE_SPV: &[u8] = include_bytes!("../../shaders/preupscale_decode.spv");
const EXPOSURE_SPV: &[u8] = include_bytes!("../../shaders/preupscale_exposure.spv");

/// The auto-exposure's key: the exposed luma (before the paper white) the frame's trimmed
/// log-average luma is mapped to, `e = AUTO_KEY / 2^mean_log2`. Calibrated on GTA V's own exposure
/// (docs/PRE_UPSCALER_DESIGN.md, "Auto-exposure when the game gives DLSS none"): the game put the
/// scene's median luma at 0.756 (Grove Street) and 0.474 (Vinewood) exposed; for log-normal luma
/// the log-average is the median, and the geometric middle sqrt(0.756 * 0.474) = 0.599 keeps both
/// within -21% / +27% of the game's own e.
pub(crate) const AUTO_KEY: f32 = 0.6;

/// The auto-exposure's adaptation per frame, in log2 space: 5% of the way to the target, so a
/// change settles in about 20 real frames (0.3 s at 60 fps) and no single frame makes it flicker.
pub(crate) const AUTO_RATE: f32 = 0.05;

/// The auto-exposure histogram: bins over log2 luma in [`AUTO_LOG2_LO`], [`AUTO_LOG2_HI`].
/// These are the shader's own constants, restated for the CPU reference (which alone uses them
/// besides the bin count).
pub(crate) const AUTO_BINS: usize = 256;
#[cfg(test)]
pub(crate) const AUTO_LOG2_LO: f32 = -24.0;
#[cfg(test)]
pub(crate) const AUTO_LOG2_HI: f32 = 16.0;
/// The share of samples dropped at each end before the log-average (sun, speculars, near-black).
#[cfg(test)]
pub(crate) const AUTO_TRIM: f32 = 0.01;
/// The adapted log2 e is kept in this range: a normal half (2^-14 is the smallest; a subnormal one
/// may be flushed to 0, which [`exposure_ok`] refuses), and [`exposure_ok`].
#[cfg(test)]
pub(crate) const AUTO_MIN_LOG2_E: f32 = -14.0;
#[cfg(test)]
pub(crate) const AUTO_MAX_LOG2_E: f32 = 15.0;

/// Bytes of the auto-exposure histogram (a count and a fraction sum per bin).
const HISTOGRAM_BYTES: u64 = 2 * AUTO_BINS as u64 * 4;
/// Bytes of the auto-exposure state ([`AutoState`], the shader's `State`).
const STATE_BYTES: u64 = 32;
/// The histogram pass's pixels per workgroup in each direction (16x16 invocations, 2x2 samples
/// each, every other pixel).
const AUTO_TILE: u32 = 64;

/// The push constants of `preupscale_exposure.comp` (its `Params` block, field for field).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ExposurePush {
    /// The colour input's extent (`uvec2 size`).
    pub width: u32,
    pub height: u32,
    /// `float key`: [`AUTO_KEY`].
    pub key: f32,
    /// `float rate`: [`AUTO_RATE`].
    pub rate: f32,
    /// `uint pass`: 0 the histogram, 1 the resolve.
    pub pass: u32,
    /// `uint relative`: [`AutoUse`] as a number: 0 the measured e is the one used, 1 it is kept within
    /// [`LIFT_LO`]..[`LIFT_HI`] of the game's in the exposure buffer, 2 only the state is written, 3 the measured e
    /// is used with the game's kept beside it.
    pub relative: u32,
}

/// What the auto-exposure's resolve does with the e it measured ([`ExposurePush::relative`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AutoUse {
    /// The encode uses it: the game gives no exposure, or it is not trusted.
    Measured,
    /// The encode uses it kept within [`LIFT_LO`]..[`LIFT_HI`] of the game's (the Model brightness setting's Auto).
    Lift,
    /// The encode uses the game's; the measurement is only read back, for the check whether the colour input
    /// is already exposed (`Session::check_exposure`).
    Observe,
    /// The encode uses it, unbounded, for a colour input the game already exposed; the game's (copied in as for
    /// [`Self::Lift`]) is kept in the exposure buffer's high half, for the check whether it still is
    /// (`Session::check_exposure`).
    Beside,
}

impl AutoUse {
    fn word(self) -> u32 {
        match self {
            Self::Measured => 0,
            Self::Lift => 1,
            Self::Observe => 2,
            Self::Beside => 3,
        }
    }
}

/// With the Model brightness setting's Auto where the game gives an exposure, the measured e is kept within
/// this factor of the game's: down to half of it, up to 16 times it. Crimson Desert's daytime picture needs 13x
/// to reach the brightness the network was tuned on; a night scene would take 255x and the network would see
/// day, its noise amplified (2026-10-22: the scene-cut detector then cut about once a second).
pub(crate) const LIFT_LO: f32 = 0.5;
pub(crate) const LIFT_HI: f32 = 16.0;

/// The exposure buffer's first word as the encode reads it (the low half) and the game's own exposure: the
/// high half where the auto-exposure lifted the game's (relative), else the same value. A high half of 0x0000 is
/// "no game value"; the shader writes a game exposure of 0 as -0 (0x8000), read here as -0: unusable, as 0 is.
pub(crate) fn exposure_word(bytes: [u8; 4]) -> (f32, f32) {
    let used = super::f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
    let game = u16::from_le_bytes([bytes[2], bytes[3]]);
    (used, if game == 0 { used } else { super::f16_to_f32(game) })
}

/// What the auto-exposure resolve left in its state buffer (read after the capture's fence).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AutoState {
    /// The adapted exposure, log2 (the encode's `e` is its `exp2` rounded to a half).
    pub log2_e: f32,
    pub valid: bool,
    /// This frame's target, log2.
    pub target_log2_e: f32,
    /// This frame's trimmed mean log2 luma.
    pub mean_log2: f32,
    /// The samples that went into the histogram (finite, not black).
    pub samples: u32,
}

impl AutoState {
    /// The state from its five words as the resolve writes them.
    pub(crate) fn from_words(raw: [u32; 5]) -> Self {
        AutoState {
            log2_e: f32::from_bits(raw[0]),
            valid: raw[1] != 0,
            target_log2_e: f32::from_bits(raw[2]),
            mean_log2: f32::from_bits(raw[3]),
            samples: raw[4],
        }
    }
}

/// The CPU reference of `preupscale_exposure.comp` on a tightly packed RGBA16F frame (`texels`,
/// `width` x `height`), in the shader's f32 arithmetic: the samples (even x and y), the histogram,
/// the trimmed log-average, the target and the adaptation from `previous` (the state's log2 e when
/// it is valid). Returns the state the resolve writes.
#[cfg(test)]
pub(crate) fn auto_exposure_reference(texels: &[u8], width: u32, height: u32, previous: Option<f32>) -> AutoState {
    let mut count = [0u32; AUTO_BINS];
    let mut frac = [0u32; AUTO_BINS];
    let half = |x: u32, y: u32, c: usize| {
        let at = (y as usize * width as usize + x as usize) * 8 + c * 2;
        super::f16_to_f32(u16::from_le_bytes([texels[at], texels[at + 1]]))
    };
    for y in (0..height).step_by(2) {
        for x in (0..width).step_by(2) {
            let rgb = [half(x, y, 0), half(x, y, 1), half(x, y, 2)];
            if rgb.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let [r, g, b] = rgb.map(|v| v.max(0.0));
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            if luma < AUTO_LOG2_LO.exp2() {
                continue;
            }
            let t = ((luma.log2() - AUTO_LOG2_LO) * (AUTO_BINS as f32 / (AUTO_LOG2_HI - AUTO_LOG2_LO))).clamp(0.0, AUTO_BINS as f32 - 1e-3);
            let bin = (t as usize).min(AUTO_BINS - 1);
            count[bin] += 1;
            frac[bin] += (((t - bin as f32) * 256.0) as u32).min(255);
        }
    }
    let total: u32 = count.iter().sum();
    let (log2_e, target, mean) = if total == 0 {
        let l = previous.unwrap_or(0.0);
        (l, l, 0.0)
    } else {
        let n = total as f32;
        let (lo, hi) = (AUTO_TRIM * n, n - AUTO_TRIM * n);
        let (mut cum, mut weight, mut sum) = (0f32, 0f32, 0f32);
        for (i, (&c, &f)) in count.iter().zip(&frac).enumerate() {
            if c == 0 {
                continue;
            }
            let c = c as f32;
            let (a, b) = (cum.max(lo), (cum + c).min(hi));
            if b > a {
                let pos = i as f32 + (f as f32 / c + 0.5) / 256.0;
                weight += b - a;
                sum += (b - a) * pos;
            }
            cum += c;
        }
        let mean = AUTO_LOG2_LO + (sum / weight) * ((AUTO_LOG2_HI - AUTO_LOG2_LO) / AUTO_BINS as f32);
        let target = AUTO_KEY.log2() - mean;
        (previous.map_or(target, |p| p + AUTO_RATE * (target - p)), target, mean)
    };
    // Nothing measured after a reset leaves the state invalid (the shader's resolve).
    let valid = previous.is_some() || total != 0;
    AutoState { log2_e: log2_e.clamp(AUTO_MIN_LOG2_E, AUTO_MAX_LOG2_E), valid, target_log2_e: target, mean_log2: mean, samples: total }
}

/// The variable that overrides the paper white (exposed units mapped to 1.0 before the shoulder).
pub(crate) const PAPER_WHITE_ENV: &str = "NEURAL_FORGE_PREUPSCALE_PAPER_WHITE";

/// E1b's paper white: the exposed median lands at 0.16-0.25 and under 1% of pixels clamp.
pub(crate) const DEFAULT_PAPER_WHITE: f32 = 3.0;

/// [`HdrPush::flags`] bit: keep the original scene value of a channel whose encoded input was at
/// the shoulder's top (>= 0.999), where the inverse cannot bring it back.
pub(crate) const KEEP_CLAMPED: u32 = 1;

/// The variable that turns the decode's highlight protection off (`off`): [`KEEP_CLAMPED`] cleared, so the
/// shoulder's inverse (or the ACES transfer's ratio) applies everywhere. A testing aid.
pub(crate) const HIGHLIGHTS_ENV: &str = "NEURAL_FORGE_PREUPSCALE_HIGHLIGHTS";

/// [`KEEP_CLAMPED`] unless [`HIGHLIGHTS_ENV`] is `off`, read once.
pub(crate) fn highlight_flags() -> u32 {
    static FLAGS: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| match neural_forge_protocol::env::var(HIGHLIGHTS_ENV).as_deref().map(str::trim) {
        Some("off") => {
            crate::log!("[preupscale] {HIGHLIGHTS_ENV}=off: the decode keeps no highlights (no clamped rule, fade or recovery)");
            0
        }
        None | Some("" | "on") => KEEP_CLAMPED,
        Some(other) => {
            crate::log!("[preupscale] {HIGHLIGHTS_ENV}={other:?} is not on or off; keeping highlights");
            KEEP_CLAMPED
        }
    });
    *FLAGS
}

/// [`HdrPush::flags`] bit: the encode leaves out the sRGB OETF (and the decode its inverse), so the network sees
/// linear values in [0, 1] (`NEURAL_FORGE_PREUPSCALE_TRANSFER=linear`, [`transfer_flags`]).
pub(crate) const LINEAR: u32 = 2;

/// [`HdrPush::flags`] bit: RTX Remix's transfer (`NEURAL_FORGE_PREUPSCALE_TRANSFER=aces`, [`transfer_flags`]):
/// the encode is the Narkowicz ACES fit ([`aces`]) of the exposed value, then sRGB; the decode scales the
/// answer by the original pixel's own ratio `x / ACES(x)` instead of inverting the curve, and fades into
/// the original where the pixel was both very bright and on the curve's shoulder (with [`KEEP_CLAMPED`]).
/// The [`LINEAR`] bit means nothing with it.
pub(crate) const ACES: u32 = 4;

/// The ACES transfer's exposure is `e * ACES_WHITE / paper white`: Remix's `x = hdr * exposure` at the
/// default paper white, scaled by the Model brightness setting (and [`PAPER_WHITE_ENV`]) as the shoulder's is.
#[cfg(test)]
pub(crate) const ACES_WHITE: f32 = DEFAULT_PAPER_WHITE;

/// The variable that chooses the encode's transfer: `srgb` (the default), `linear` or `aces`.
pub(crate) const TRANSFER_ENV: &str = "NEURAL_FORGE_PREUPSCALE_TRANSFER";

/// The [`HdrPush::flags`] bits a [`TRANSFER_ENV`] value asks for, or `None` for one that is none of them.
pub(crate) fn parse_transfer(value: Option<&str>) -> Option<u32> {
    match value.map(str::trim) {
        None | Some("" | "srgb") => Some(0),
        Some("linear") => Some(LINEAR),
        Some("aces") => Some(ACES),
        Some(_) => None,
    }
}

/// The [`HdrPush::flags`] bits [`TRANSFER_ENV`] asks for, read once.
pub(crate) fn transfer_flags() -> u32 {
    static FLAGS: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        let value = neural_forge_protocol::env::var(TRANSFER_ENV);
        match parse_transfer(value.as_deref()) {
            Some(LINEAR) => {
                crate::log!("[preupscale] {TRANSFER_ENV}=linear: the network sees linear values (no sRGB curve)");
                LINEAR
            }
            Some(ACES) => {
                crate::log!("[preupscale] {TRANSFER_ENV}=aces: RTX Remix's transfer (ACES fit, ratio decode, highlight recovery)");
                ACES
            }
            Some(flags) => flags,
            None => {
                crate::log!("[preupscale] {TRANSFER_ENV}={:?} is not srgb, linear or aces; using srgb", value.unwrap_or_default());
                0
            }
        }
    });
    *FLAGS
}

/// The ACES transfer's CPU reference, in the shaders' f32 arithmetic (`preupscale_encode.comp`'s
/// `aces_encode`, `preupscale_decode.comp`'s and `preupscale_cache_capture.comp`'s `aces_decode`).
///
/// Ported from RTX Remix (NVIDIA, MIT; https://github.com/NVIDIAGameWorks/dxvk-remix, commit bbd74a1):
/// `tonemapping_fast_tonemapping.comp.slang` (the encode), `tonemapping_inverse_tonemapping.comp.slang`
/// (the ratio decode and the highlight recovery) and `tonemapping.slangh` (`ACESFilmApproximation`); see
/// ATTRIBUTION.md.
#[cfg(test)]
pub(crate) mod aces {
    /// The largest finite half: what the colour input stores at most.
    const HALF_MAX: f32 = 65504.0;
    /// The highlight recovery's gates (Remix's `highlightRecoveryThresholds` defaults): the exposed
    /// peak channel from 1 to 8, and the encoded peak channel from 0.75 to 0.99.
    pub(crate) const PRESERVE: (f32, f32) = (1.0, 8.0);
    pub(crate) const SHOULDER: (f32, f32) = (0.75, 0.99);

    /// Narkowicz's ACES fit (Remix's `ACESFilmApproximation`), saturated.
    pub(crate) fn curve(x: f32) -> f32 {
        ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
    }

    pub(crate) fn srgb_oetf(c: f32) -> f32 {
        let c = c.clamp(0.0, 1.0);
        if c <= 0.0031308 {
            12.92 * c
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    }

    pub(crate) fn srgb_eotf(s: f32) -> f32 {
        let s = if s.is_nan() { 0.0 } else { s.clamp(0.0, 1.0) };
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    }

    /// Remix's `sanitizeRadiance`: NaN and infinities 0, else within [0, 65504].
    pub(crate) fn sanitized(v: f32) -> f32 {
        if v.is_finite() {
            v.clamp(0.0, HALF_MAX)
        } else {
            0.0
        }
    }

    fn smoothstep(lo: f32, hi: f32, v: f32) -> f32 {
        let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    /// One channel, scene-linear -> model domain: sRGB(ACES(sanitized(scene) * exposure)); 0 with an
    /// unusable exposure (`exposure` 0).
    pub(crate) fn encode(scene: f32, exposure: f32) -> f32 {
        srgb_oetf(if exposure > 0.0 { curve(sanitized(scene) * exposure) } else { 0.0 })
    }

    /// How much of the original the highlight recovery keeps for a pixel whose exposed value is `x`:
    /// very bright (`PRESERVE`) times on the curve's shoulder once encoded (`SHOULDER`).
    pub(crate) fn recovery(x: [f32; 3]) -> f32 {
        let peak = x[0].max(x[1]).max(x[2]);
        let encoded = x.map(|v| srgb_oetf(curve(v)));
        let shoulder = encoded[0].max(encoded[1]).max(encoded[2]);
        smoothstep(PRESERVE.0, PRESERVE.1, peak) * smoothstep(SHOULDER.0, SHOULDER.1, shoulder)
    }

    /// The write-back of one pixel: the answer (model domain) scaled by the original's ratio `x / ACES(x)`
    /// per channel and divided by the exposure, faded into the original by [`recovery`] when `recover`
    /// is set, within [0, 65504]. An answer or original that is not finite, or a result that is not,
    /// gives the original back.
    pub(crate) fn decode(original: [f32; 3], answer: [f32; 3], exposure: f32, recover: bool) -> [f32; 3] {
        if !original.iter().chain(&answer).all(|v| v.is_finite()) {
            return original;
        }
        let hdr = original.map(sanitized);
        let x = hdr.map(|v| v * exposure);
        let ratio = x.map(|v| v / curve(v).max(1e-6));
        if !ratio.iter().all(|r| r.is_finite() && *r >= 0.0) {
            return hdr;
        }
        let mut out = [0.0; 3];
        for c in 0..3 {
            out[c] = srgb_eotf(answer[c]) * ratio[c] / exposure;
        }
        if recover {
            let m = recovery(x);
            for c in 0..3 {
                out[c] += (hdr[c] - out[c]) * m;
            }
        }
        if out.iter().all(|v| v.is_finite()) {
            out.map(|v| v.clamp(0.0, HALF_MAX))
        } else {
            original
        }
    }
}

/// The encoded peak from which the decode fades the model's result into the original pixel, up to
/// [`CLAMPED`] (`preupscale_decode.comp`): the shoulder's 0.9, sRGB-encoded.
#[cfg(test)]
pub(crate) const FADE_SRGB: f32 = 0.954;

/// The encoded value at and above which a channel counts as clamped (the decode keeps it).
#[cfg(test)]
pub(crate) const CLAMPED: f32 = 0.999;

/// Bytes of the exposure buffer (one R16_SFLOAT texel at offset 0, the rest padding).
const EXPOSURE_BYTES: u64 = 16;

/// The shaders' `local_size`.
const GROUP: u32 = 8;

/// The push constants of both `preupscale_encode.comp` and `preupscale_decode.comp`: their
/// `Params` blocks match this field for field (append only, in all three places).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct HdrPush {
    /// The colour input's extent (`uvec2 size`).
    pub width: u32,
    pub height: u32,
    /// The proxy's padded extent (`uvec2 padded`).
    pub padded_width: u32,
    pub padded_height: u32,
    /// `float paper_white`.
    pub paper_white: f32,
    /// `uint flags`: [`KEEP_CLAMPED`].
    pub flags: u32,
}

/// `value` as a paper white: a finite number above 0 (up to 1000). `None` (unset or empty) is the
/// default; anything else unusable is an error.
pub(crate) fn parse_paper_white(value: Option<&str>) -> Result<f32, String> {
    match value.map(str::trim) {
        None | Some("") => Ok(DEFAULT_PAPER_WHITE),
        Some(v) => match v.parse::<f32>() {
            Ok(w) if w.is_finite() && w > 0.0 && w <= 1000.0 => Ok(w),
            _ => Err(v.to_string()),
        },
    }
}

/// The paper white for this process ([`PAPER_WHITE_ENV`], default [`DEFAULT_PAPER_WHITE`]).
/// Cached; an unusable value is logged once and the default used.
pub(crate) fn paper_white() -> f32 {
    static WHITE: std::sync::LazyLock<f32> =
        std::sync::LazyLock::new(|| match parse_paper_white(neural_forge_protocol::env::var(PAPER_WHITE_ENV).as_deref()) {
            Ok(w) => {
                crate::log!("[preupscale] HDR encode: paper white {w} (exposure multiplied in, shoulder above 0.75, sRGB)");
                w
            }
            Err(other) => {
                crate::log!("[preupscale] {PAPER_WHITE_ENV}={other:?} is not a positive number; using {DEFAULT_PAPER_WHITE}");
                DEFAULT_PAPER_WHITE
            }
        });
    *WHITE
}

/// Whether an exposure value can be divided by: finite and clearly positive (the shaders' own
/// `exposure_ok`).
pub(crate) fn exposure_ok(e: f32) -> bool {
    e > EXPOSURE_MIN && e < 65504.0
}

/// The smallest exposure the shaders take (`exposure_ok` in every shader that reads one): at or below it the
/// encode writes 0 and nothing is edited.
pub(crate) const EXPOSURE_MIN: f32 = 1e-6;

/// A device-local RGBA16F storage image of the layer's own, with its view.
pub(super) struct OwnImage {
    pub(super) image: vk::Image,
    memory: vk::DeviceMemory,
    pub(super) view: vk::ImageView,
}

impl OwnImage {
    /// # Safety
    /// `device` is live.
    pub(super) unsafe fn new(
        device: &ash::Device,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        width: u32,
        height: u32,
        usage: vk::ImageUsageFlags,
    ) -> Option<Self> {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R16G16B16A16_SFLOAT)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::STORAGE | usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid create info.
        let image = unsafe { device.create_image(&info, None) }.ok()?;
        // SAFETY: just created.
        let reqs = unsafe { device.get_image_memory_requirements(image) };
        // SAFETY: plain property query.
        let props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pick = |want: vk::MemoryPropertyFlags| {
            (0..props.memory_type_count).find(|&i| reqs.memory_type_bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(want))
        };
        let memory = pick(vk::MemoryPropertyFlags::DEVICE_LOCAL).or_else(|| pick(vk::MemoryPropertyFlags::empty())).and_then(|index| {
            let alloc = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(index);
            // SAFETY: valid allocation info.
            unsafe { device.allocate_memory(&alloc, None) }.ok()
        });
        let Some(memory) = memory else {
            // SAFETY: nothing bound or submitted.
            unsafe { device.destroy_image(image, None) };
            return None;
        };
        // SAFETY: sized for each other by construction.
        let view = unsafe { device.bind_image_memory(image, memory, 0) }.ok().and_then(|()| {
            // SAFETY: `image` is bound and live.
            unsafe { colour_view(device, image) }
        });
        let Some(view) = view else {
            // SAFETY: nothing submitted uses either.
            unsafe {
                device.destroy_image(image, None);
                device.free_memory(memory, None);
            }
            return None;
        };
        Some(Self { image, memory, view })
    }

    /// # Safety
    /// Nothing submitted may still use it.
    pub(super) unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: forwarded.
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

#[cfg(test)]
thread_local! {
    /// [`DeviceBuffer`]s made and not destroyed on this thread.
    static LIVE_DEVICE_BUFFERS: std::cell::Cell<isize> = const { std::cell::Cell::new(0) };
    /// Makes [`AutoExposure::build`] fail at its state buffer, after the histogram's.
    static FAIL_AUTO_STATE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A device-local storage buffer of the layer's own (the auto-exposure histogram: it takes
/// atomics from every workgroup, which must not cross the bus to host memory).
pub(crate) struct DeviceBuffer {
    pub(super) buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

impl DeviceBuffer {
    /// # Safety
    /// `device` is live.
    pub(super) unsafe fn new(device: &ash::Device, instance: &ash::Instance, physical_device: vk::PhysicalDevice, bytes: u64) -> Option<Self> {
        let info = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid create info.
        let buffer = unsafe { device.create_buffer(&info, None) }.ok()?;
        // SAFETY: just created.
        let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
        // SAFETY: plain property query.
        let props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pick = |want: vk::MemoryPropertyFlags| {
            (0..props.memory_type_count).find(|&i| reqs.memory_type_bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(want))
        };
        let memory = pick(vk::MemoryPropertyFlags::DEVICE_LOCAL).or_else(|| pick(vk::MemoryPropertyFlags::empty())).and_then(|index| {
            let alloc = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(index);
            // SAFETY: valid allocation info.
            unsafe { device.allocate_memory(&alloc, None) }.ok()
        });
        let Some(memory) = memory else {
            // SAFETY: nothing bound or submitted.
            unsafe { device.destroy_buffer(buffer, None) };
            return None;
        };
        // SAFETY: sized for each other by construction.
        if unsafe { device.bind_buffer_memory(buffer, memory, 0) }.is_err() {
            // SAFETY: nothing submitted uses either.
            unsafe {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
            }
            return None;
        }
        #[cfg(test)]
        LIVE_DEVICE_BUFFERS.with(|n| n.set(n.get() + 1));
        Some(Self { buffer, memory })
    }

    /// # Safety
    /// Nothing submitted may still use it.
    pub(super) unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: forwarded.
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
        #[cfg(test)]
        LIVE_DEVICE_BUFFERS.with(|n| n.set(n.get() - 1));
    }
}

/// The auto-exposure pass (`preupscale_exposure.comp`): its pipeline and descriptor set (the colour
/// input's view, the histogram, the adaptation state, the pass's exposure buffer), built on the first
/// hold that has no readable exposure image.
struct AutoExposure {
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    histogram: DeviceBuffer,
    /// [`AutoState`]'s bytes; host-visible so the CPU resets it and reads it for the log.
    state: HostBuffer,
    /// The identification ([`super::Target::identification`]) the state adapted for.
    identification: Option<u64>,
}

impl AutoExposure {
    /// # Safety
    /// `device` is live; `exposure` is the pass's exposure buffer.
    unsafe fn build(device: &ash::Device, instance: &ash::Instance, physical_device: vk::PhysicalDevice, exposure: vk::Buffer) -> Option<Self> {
        let binding = |n: u32, ty: vk::DescriptorType| {
            vk::DescriptorSetLayoutBinding::default().binding(n).descriptor_type(ty).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let bindings = [
            binding(0, vk::DescriptorType::STORAGE_IMAGE),
            binding(1, vk::DescriptorType::STORAGE_BUFFER),
            binding(2, vk::DescriptorType::STORAGE_BUFFER),
            binding(3, vk::DescriptorType::STORAGE_BUFFER),
        ];
        let mut set_layout = vk::DescriptorSetLayout::null();
        let mut pipeline_layout = vk::PipelineLayout::null();
        let mut pipeline = vk::Pipeline::null();
        let mut pool = vk::DescriptorPool::null();
        let mut histogram = None;
        let mut state = None;
        // SAFETY: valid create infos; every handle made here is destroyed below on failure.
        let built = unsafe {
            (|| -> Option<vk::DescriptorSet> {
                set_layout = device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).ok()?;
                let push =
                    vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<ExposurePush>() as u32);
                pipeline_layout = device
                    .create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default()
                            .set_layouts(std::slice::from_ref(&set_layout))
                            .push_constant_ranges(std::slice::from_ref(&push)),
                        None,
                    )
                    .ok()?;
                pipeline = compute_pipeline(device, pipeline_layout, EXPOSURE_SPV)?;
                let sizes = [
                    vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 1 },
                    vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 3 },
                ];
                pool = device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).ok()?;
                let set = device
                    .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(std::slice::from_ref(&set_layout)))
                    .ok()?
                    .first()
                    .copied()?;
                histogram = Some(DeviceBuffer::new(device, instance, physical_device, HISTOGRAM_BYTES)?);
                #[cfg(test)]
                if FAIL_AUTO_STATE.with(std::cell::Cell::get) {
                    return None;
                }
                // TRANSFER: inside DLSS's buffer the hold resets it and copies it out for the host itself.
                let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
                state = Some(super::own_host_buffer_with(device, instance, physical_device, STATE_BYTES, usage)?);
                Some(set)
            })()
        };
        let (set, histogram, state) = match (built, histogram, state) {
            (Some(set), Some(histogram), Some(state)) => (set, histogram, state),
            // Whichever buffer was made before the failure is destroyed with the rest.
            (_, histogram, state) => {
                // SAFETY: nothing here was submitted; null handles are ignored.
                unsafe {
                    if let Some(h) = histogram {
                        h.destroy(device);
                    }
                    if let Some(s) = state {
                        s.destroy(device);
                    }
                    device.destroy_descriptor_pool(pool, None);
                    device.destroy_pipeline(pipeline, None);
                    device.destroy_pipeline_layout(pipeline_layout, None);
                    device.destroy_descriptor_set_layout(set_layout, None);
                }
                return None;
            }
        };
        // SAFETY: the mapping covers STATE_BYTES; all zero is "not valid".
        unsafe { std::ptr::write_bytes(state.ptr, 0, STATE_BYTES as usize) };
        let info = |buffer: vk::Buffer, range: u64| [vk::DescriptorBufferInfo { buffer, offset: 0, range }];
        let (h, s, e) = (info(histogram.buffer, HISTOGRAM_BYTES), info(state.buffer, STATE_BYTES), info(exposure, EXPOSURE_BYTES));
        fn write(set: vk::DescriptorSet, n: u32, b: &[vk::DescriptorBufferInfo; 1]) -> vk::WriteDescriptorSet<'_> {
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(n).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(b)
        }
        // SAFETY: the set is not in use; every buffer is live.
        unsafe { device.update_descriptor_sets(&[write(set, 1, &h), write(set, 2, &s), write(set, 3, &e)], &[]) };
        Some(Self { set_layout, pipeline_layout, pipeline, pool, set, histogram, state, identification: None })
    }

    /// The state the last resolve wrote (call after the capture's fence).
    fn state(&self) -> AutoState {
        // SAFETY: the mapping covers STATE_BYTES and is host-coherent; the capture's fence was
        // waited on and its closing barrier made the shader's writes available to the host.
        let raw = unsafe { std::ptr::read_volatile(self.state.ptr.cast::<[u32; 5]>()) };
        AutoState::from_words(raw)
    }

    /// # Safety
    /// `cmd` is recording; binding 0 holds a live view of the colour input.
    unsafe fn record(&self, device: &ash::Device, cmd: vk::CommandBuffer, width: u32, height: u32, using: AutoUse) {
        let filled = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        let counted = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        let push = |pass: u32| ExposurePush { width, height, key: AUTO_KEY, rate: AUTO_RATE, pass, relative: using.word() };
        let bytes = |p: &ExposurePush| {
            // SAFETY: `ExposurePush` is `repr(C)`, plain data; read as bytes for its own size.
            unsafe { std::slice::from_raw_parts(std::ptr::from_ref(p).cast::<u8>(), std::mem::size_of::<ExposurePush>()) }.to_vec()
        };
        // SAFETY: forwarded; every handle is the pass's own and live.
        unsafe {
            device.cmd_fill_buffer(cmd, self.histogram.buffer, 0, HISTOGRAM_BYTES, 0);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[filled],
                &[],
                &[],
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline_layout, 0, std::slice::from_ref(&self.set), &[]);
            device.cmd_push_constants(cmd, self.pipeline_layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes(&push(0)));
            device.cmd_dispatch(cmd, width.div_ceil(AUTO_TILE), height.div_ceil(AUTO_TILE), 1);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[counted],
                &[],
                &[],
            );
            device.cmd_push_constants(cmd, self.pipeline_layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes(&push(1)));
            device.cmd_dispatch(cmd, 1, 1, 1);
        }
    }

    /// # Safety
    /// Nothing submitted may still use it.
    unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: forwarded; destroying the pool frees the set.
        unsafe {
            self.histogram.destroy(device);
            self.state.destroy(device);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// A plain 2D RGBA16F view of `image`'s first mip and layer.
///
/// # Safety
/// `image` is a live, plain 2D RGBA16F image of `device`.
unsafe fn colour_view(device: &ash::Device, image: vk::Image) -> Option<vk::ImageView> {
    let info = vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(vk::Format::R16G16B16A16_SFLOAT).subresource_range(
        vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 },
    );
    // SAFETY: forwarded.
    unsafe { device.create_image_view(&info, None) }.ok()
}

/// The next [`HdrPass::id`].
static NEXT_PASS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// The encode and decode pipelines and what they work on, for one extent.
pub(crate) struct HdrPass {
    width: u32,
    height: u32,
    padded_width: u32,
    padded_height: u32,
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    encode: vk::Pipeline,
    decode: vk::Pipeline,
    pool: vk::DescriptorPool,
    pub(crate) set: vk::DescriptorSet,
    /// What the capture sent (padded): copied to the proxy region, read by the decode.
    encoded: OwnImage,
    /// The answer, copied in from the answer region (padded).
    answer: OwnImage,
    /// The exposure texel, copied in by the capture; host-visible so the CPU checks it.
    exposure: HostBuffer,
    /// The view of the colour input bound at the last [`Self::bind_colour`]. Re-created every hold
    /// (after the previous hold's work drained), so a destroyed and re-created image with a reused
    /// handle is never reached through a stale view.
    colour_view: Option<vk::ImageView>,
    /// The image `colour_view` views.
    colour_image: Option<vk::Image>,
    /// Which image that is when [`Self::bind_colour_once`] bound it (the hold inside DLSS's buffer: its
    /// staging image's `inline::Staging::id`): the staging images are built again for another extent, and a
    /// destroyed image's handle comes back for the next one made.
    colour_made: Option<u64>,
    /// How many views [`Self::bind_colour`] made: what tells this hold's view from the last one's when their
    /// handles are equal (a destroyed view's handle comes back for the next one made, which may view another
    /// image under a reused handle too, as at GTA V Enhanced's loading screens).
    colour_bindings: u64,
    /// Which pass this is ([`Self::id`]).
    id: u64,
    /// The auto-exposure, built on the first hold without a readable exposure image.
    auto: Option<AutoExposure>,
    /// The transfer's [`HdrPush::flags`] bits ([`transfer_flags`]).
    transfer: u32,
    /// The apply before Ray Reconstruction (`NEURAL_FORGE_PRE_RR=1`), built on the first such hold
    /// ([`Self::ensure_pre_rr`]); `None` otherwise, and the decode runs.
    pub(crate) pre_rr: Option<super::pre_rr::Gpu>,
}

// SAFETY: plain handles and the layer's own mapped allocation, only used behind the device's
// `State` mutex (as `Resources`).
unsafe impl Send for HdrPass {}

impl HdrPass {
    /// `None` on any failure (the caller then forwards frames untouched).
    ///
    /// # Safety
    /// `device` is live.
    pub(crate) unsafe fn build(device: &ash::Device, instance: &ash::Instance, physical_device: vk::PhysicalDevice, width: u32, height: u32) -> Option<Self> {
        let (padded_width, padded_height) = super::padded(width, height);
        let binding = |n: u32, ty: vk::DescriptorType| {
            vk::DescriptorSetLayoutBinding::default().binding(n).descriptor_type(ty).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let bindings = [
            binding(0, vk::DescriptorType::STORAGE_IMAGE),
            binding(1, vk::DescriptorType::STORAGE_IMAGE),
            binding(2, vk::DescriptorType::STORAGE_BUFFER),
            binding(3, vk::DescriptorType::STORAGE_IMAGE),
        ];
        // Built piece by piece; `Partial` destroys whatever exists on an early return.
        let mut p = Partial::default_for(device);
        // SAFETY: valid create infos throughout; every handle created here is owned by `p` until
        // the end, where it moves into the result.
        unsafe {
            p.set_layout = device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).ok()?;
            let push = vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<HdrPush>() as u32);
            p.pipeline_layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&p.set_layout)).push_constant_ranges(std::slice::from_ref(&push)),
                    None,
                )
                .ok()?;
            p.encode = compute_pipeline(device, p.pipeline_layout, ENCODE_SPV)?;
            p.decode = compute_pipeline(device, p.pipeline_layout, DECODE_SPV)?;
            let sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 3 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 },
            ];
            p.pool = device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).ok()?;
            p.set = device
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(p.pool).set_layouts(std::slice::from_ref(&p.set_layout)))
                .ok()?
                .first()
                .copied()?;
            p.encoded = Some(OwnImage::new(
                device,
                instance,
                physical_device,
                padded_width,
                padded_height,
                vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
            )?);
            p.answer = Some(OwnImage::new(device, instance, physical_device, padded_width, padded_height, vk::ImageUsageFlags::TRANSFER_DST)?);
            p.exposure = Some(super::own_host_buffer_with(
                device,
                instance,
                physical_device,
                EXPOSURE_BYTES,
                vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::STORAGE_BUFFER,
            )?);
        }
        let (encoded, answer, exposure) = (p.encoded.take()?, p.answer.take()?, p.exposure.take()?);
        // SAFETY: the mapping covers EXPOSURE_BYTES; a defined starting value (0: "no exposure").
        unsafe { std::ptr::write_bytes(exposure.ptr, 0, EXPOSURE_BYTES as usize) };
        let image_info =
            |view: vk::ImageView| [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: vk::ImageLayout::GENERAL }];
        let (enc_info, ans_info) = (image_info(encoded.view), image_info(answer.view));
        let buf_info = [vk::DescriptorBufferInfo { buffer: exposure.buffer, offset: 0, range: EXPOSURE_BYTES }];
        let writes = [
            vk::WriteDescriptorSet::default().dst_set(p.set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&enc_info),
            vk::WriteDescriptorSet::default().dst_set(p.set).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buf_info),
            vk::WriteDescriptorSet::default().dst_set(p.set).dst_binding(3).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&ans_info),
        ];
        // SAFETY: the set is not in use; every view and buffer is live.
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        let pass = Self {
            width,
            height,
            padded_width,
            padded_height,
            set_layout: std::mem::take(&mut p.set_layout),
            pipeline_layout: std::mem::take(&mut p.pipeline_layout),
            encode: std::mem::take(&mut p.encode),
            decode: std::mem::take(&mut p.decode),
            pool: std::mem::take(&mut p.pool),
            set: p.set,
            encoded,
            answer,
            exposure,
            colour_view: None,
            colour_image: None,
            colour_made: None,
            colour_bindings: 0,
            id: NEXT_PASS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            auto: None,
            transfer: transfer_flags(),
            pre_rr: None,
        };
        Some(pass)
    }

    /// Encode and decode with the transfer `flags` ([`LINEAR`], [`ACES`]) instead of [`transfer_flags`]'s.
    #[cfg(test)]
    pub(crate) fn set_transfer(&mut self, flags: u32) {
        self.transfer = flags;
    }

    /// The encoded picture (the network's later passes copy the previous answer into it).
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn encoded_image(&self) -> vk::Image {
        self.encoded.image
    }

    /// The padded extent as one tightly packed buffer-image copy (the answer buffer's layout).
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn padded_region(&self) -> vk::BufferImageCopy {
        vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: self.padded_width,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
            image_offset: vk::Offset3D::default(),
            image_extent: vk::Extent3D { width: self.padded_width, height: self.padded_height, depth: 1 },
        }
    }

    /// The encoded picture's view (padded extent, `GENERAL` after the capture's opening barrier).
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn encoded_view(&self) -> vk::ImageView {
        self.encoded.view
    }

    /// The colour input's view bound at the last [`Self::bind_colour`].
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn colour_view(&self) -> Option<vk::ImageView> {
        self.colour_view
    }

    /// Which view [`Self::bind_colour`] made [`Self::colour_view`] as (a count, one more for every view made,
    /// whatever its handle).
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn colour_binding(&self) -> u64 {
        self.colour_bindings
    }

    /// Which pass this is: a number no other pass of the process has, so what binds the pass's images and
    /// buffers tells it from a pass destroyed before it, whose handles the driver may give this one.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The answer image's view (padded extent, `GENERAL` after the write-back's opening barrier).
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn answer_view(&self) -> vk::ImageView {
        self.answer.view
    }

    /// The exposure buffer (the capture copies the texel to offset 0).
    pub(crate) fn exposure_buffer(&self) -> vk::Buffer {
        self.exposure.buffer
    }

    /// The exposure value the last capture read (call after its fence).
    pub(crate) fn exposure_value(&self) -> f32 {
        self.exposure_values().0
    }

    /// The exposure value the last capture used and the game's own ([`exposure_word`]; call after its fence).
    pub(crate) fn exposure_values(&self) -> (f32, f32) {
        // SAFETY: the mapping covers EXPOSURE_BYTES and is host-coherent; the capture's fence was
        // waited on and its closing barrier made the transfer write available to the host.
        exposure_word(unsafe { std::ptr::read_volatile(self.exposure.ptr.cast::<[u8; 4]>()) })
    }

    /// The composite's exposure-jump word (the buffer's second; `native::apply_exposure_jump`), once the hold that
    /// wrote it was waited for.
    pub(crate) fn exposure_jump_word(&self) -> u32 {
        // SAFETY: as `exposure_values`; the word is inside EXPOSURE_BYTES, and the native pass's last barrier made
        // the composite's write available to the host.
        u32::from_le_bytes(unsafe { std::ptr::read_volatile(self.exposure.ptr.add(4).cast::<[u8; 4]>()) })
    }

    /// Writes the exposure buffer's bytes as another device's capture left them (`super::offload_server`).
    pub(crate) fn set_exposure_bytes(&self, bytes: &[u8]) {
        let n = bytes.len().min(EXPOSURE_BYTES as usize);
        // SAFETY: the mapping covers EXPOSURE_BYTES; nothing of the pass is pending (the caller's frames are waited for).
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.exposure.ptr, n) };
    }

    /// Clears the exposure buffer to 0 (so a capture that did not read the exposure image leaves
    /// "unusable" behind, never the previous frame's value).
    pub(crate) fn clear_exposure(&self) {
        // SAFETY: as above; nothing pending uses the buffer (called after the hold's `wait_idle`).
        unsafe { std::ptr::write_bytes(self.exposure.ptr, 0, EXPOSURE_BYTES as usize) };
    }

    /// Builds the auto-exposure pass if it is not built yet (binding the current colour view, if
    /// any). `false` when it cannot be built.
    ///
    /// # Safety
    /// `device` is live; nothing submitted may still use the pass (the hold's `wait_idle` passed).
    pub(crate) unsafe fn ensure_auto(&mut self, device: &ash::Device, instance: &ash::Instance, physical_device: vk::PhysicalDevice) -> bool {
        if self.auto.is_none() {
            // SAFETY: forwarded.
            self.auto = unsafe { AutoExposure::build(device, instance, physical_device, self.exposure.buffer) };
            if let (Some(auto), Some(view)) = (&self.auto, self.colour_view) {
                // SAFETY: the new set is not in use; the view is live.
                unsafe { bind_view(device, auto.set, view) };
            }
        }
        self.auto.is_some()
    }

    /// Builds the apply before Ray Reconstruction ([`super::pre_rr::Gpu`]) if it is not built; `false` when it cannot
    /// be built (the hold's write-back then decodes as without the mode).
    ///
    /// # Safety
    /// `device` is live.
    pub(crate) unsafe fn ensure_pre_rr(&mut self, device: &ash::Device, instance: &ash::Instance, physical_device: vk::PhysicalDevice) -> bool {
        if self.pre_rr.is_none() {
            // SAFETY: forwarded; the set layout is this pass's.
            self.pre_rr = unsafe { super::pre_rr::Gpu::build(device, instance, physical_device, self.set_layout, self.width, self.height) };
        }
        self.pre_rr.is_some()
    }

    /// The apply before Ray Reconstruction, once [`Self::ensure_pre_rr`] built it.
    pub(crate) fn pre_rr_gpu(&self) -> Option<&super::pre_rr::Gpu> {
        self.pre_rr.as_ref()
    }

    /// Whether the auto-exposure's adaptation starts afresh for `identification` (a new colour input), noting
    /// that it does: the hold inside DLSS's buffer clears its state there ([`Self::auto_state_buffer`]).
    pub(crate) fn auto_reset_due(&mut self, identification: u64) -> bool {
        match self.auto.as_mut().filter(|a| a.identification != Some(identification)) {
            Some(auto) => {
                auto.identification = Some(identification);
                true
            }
            None => false,
        }
    }

    /// The auto-exposure's state buffer and its size, once built.
    pub(crate) fn auto_state_buffer(&self) -> Option<(vk::Buffer, u64)> {
        self.auto.as_ref().map(|a| (a.state.buffer, STATE_BYTES))
    }

    /// Bytes of the exposure buffer the encode reads.
    pub(crate) const EXPOSURE_BYTES: u64 = EXPOSURE_BYTES;

    /// Points binding 0 at a view of `colour` once (the hold inside DLSS's buffer: its staging image, which
    /// the layer owns and keeps until another extent's replace it), `made` saying which image it is
    /// (`inline::Staging::id`): `true` when it is, or already was. Equal handles alone do not say the view is
    /// of the same image: the destroyed images' handles come back for the next ones made.
    ///
    /// # Safety
    /// As [`Self::bind_colour`], unless `colour` is the image already bound under the same `made`.
    pub(crate) unsafe fn bind_colour_once(&mut self, device: &ash::Device, colour: vk::Image, made: u64) -> bool {
        if self.colour_image == Some(colour) && self.colour_made == Some(made) && self.colour_view.is_some() {
            return true;
        }
        if !super::may_rewrite("the HDR pass's descriptor set") {
            return false;
        }
        // SAFETY: forwarded.
        let bound = unsafe { self.bind_colour(device, colour) };
        if bound {
            self.colour_made = Some(made);
        }
        bound
    }

    /// Starts the auto-exposure's adaptation afresh when `identification` differs from the one it
    /// adapted for (a new colour input: the first frame takes its target directly).
    pub(crate) fn auto_for(&mut self, identification: u64) {
        if let Some(auto) = self.auto.as_mut().filter(|a| a.identification != Some(identification)) {
            // SAFETY: the mapping covers STATE_BYTES; nothing pending uses it (after `wait_idle`).
            unsafe { std::ptr::write_bytes(auto.state.ptr, 0, STATE_BYTES as usize) };
            auto.identification = Some(identification);
        }
    }

    /// What the last auto-exposure resolve wrote (call after the capture's fence).
    pub(crate) fn auto_state(&self) -> Option<AutoState> {
        self.auto.as_ref().map(AutoExposure::state)
    }

    /// Records the auto-exposure (histogram, then resolve into the exposure buffer) for the colour
    /// input; [`Self::record_encode`]'s opening barrier makes its write visible to the encode. With
    /// [`AutoUse::Lift`], [`AutoUse::Observe`] or [`AutoUse::Beside`] the game's texel was copied into the exposure
    /// buffer before (the fill barrier at the start makes it visible): the e written is kept within
    /// [`LIFT_LO`]..[`LIFT_HI`] of it, the buffer is left as it is, or the e written is the measured one with the
    /// game's beside it.
    /// Returns `false` (nothing recorded) when the pass is not built.
    ///
    /// # Safety
    /// `cmd` is recording; [`Self::bind_colour`] was called for this hold.
    pub(crate) unsafe fn record_auto_exposure(&self, device: &ash::Device, cmd: vk::CommandBuffer, region: (u32, u32), using: AutoUse) -> bool {
        let Some(auto) = &self.auto else { return false };
        // Only `region` (DLSS's rectangle at the corner, or the whole extent) is measured: the rest is the rectangle's
        // edge replicated, which would weigh its border in the histogram.
        let (width, height) = (region.0.clamp(1, self.width), region.1.clamp(1, self.height));
        // SAFETY: forwarded.
        unsafe { auto.record(device, cmd, width, height, using) };
        true
    }

    /// Whether the auto-exposure pass is built.
    pub(crate) fn auto_built(&self) -> bool {
        self.auto.is_some()
    }

    /// Points binding 0 at a fresh view of `colour`, destroying the previous one.
    ///
    /// # Safety
    /// Nothing submitted may still use the set or the previous view (the hold's `wait_idle` passed);
    /// `colour` is a live plain 2D RGBA16F storage image of `device`.
    pub(crate) unsafe fn bind_colour(&mut self, device: &ash::Device, colour: vk::Image) -> bool {
        self.colour_made = None;
        if let Some(old) = self.colour_view.take() {
            // SAFETY: nothing pending uses it (contract).
            unsafe { device.destroy_image_view(old, None) };
        }
        // SAFETY: forwarded.
        let Some(view) = (unsafe { colour_view(device, colour) }) else {
            return false;
        };
        self.colour_view = Some(view);
        self.colour_image = Some(colour);
        self.colour_bindings += 1;
        // SAFETY: the sets are not in use (contract).
        unsafe {
            bind_view(device, self.set, view);
            if let Some(auto) = &self.auto {
                bind_view(device, auto.set, view);
            }
        }
        true
    }

    pub(crate) fn push(&self, paper_white: f32) -> HdrPush {
        HdrPush {
            width: self.width,
            height: self.height,
            padded_width: self.padded_width,
            padded_height: self.padded_height,
            paper_white,
            flags: highlight_flags() | self.transfer,
        }
    }

    /// A barrier taking the encoded image from anything (its contents are rewritten) to `GENERAL`
    /// for the encode's writes. For the capture's opening barrier.
    pub(crate) fn encoded_to_general(&self) -> vk::ImageMemoryBarrier<'static> {
        to_general(self.encoded.image, vk::AccessFlags::SHADER_WRITE)
    }

    /// The same for the answer image and the write-back's copy into it.
    pub(crate) fn answer_to_general(&self) -> vk::ImageMemoryBarrier<'static> {
        to_general(self.answer.image, vk::AccessFlags::TRANSFER_WRITE)
    }

    /// Records, after the capture's exposure copy (or the auto-exposure's resolve): the exposure
    /// write made visible to the shader, the encode dispatch over the padded extent, and, given a
    /// `proxy`, the copy of the encoded image into it (tightly packed at the padded size). The caller's
    /// closing barrier covers the transfer, or without one the encode's writes.
    ///
    /// # Safety
    /// `cmd` is recording, the encoded image is in `GENERAL` (the caller's opening barrier),
    /// [`Self::bind_colour`] was called for this hold, and `proxy` holds the padded frame.
    pub(crate) unsafe fn record_encode(&self, device: &ash::Device, cmd: vk::CommandBuffer, proxy: Option<vk::Buffer>, paper_white: f32) {
        let exposure_in = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ);
        let encoded_out = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        let region = vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: self.padded_width,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
            image_offset: vk::Offset3D::default(),
            image_extent: vk::Extent3D { width: self.padded_width, height: self.padded_height, depth: 1 },
        };
        // SAFETY: forwarded; every handle is live.
        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[exposure_in],
                &[],
                &[],
            );
            self.dispatch(device, cmd, self.encode, paper_white, self.padded_width, self.padded_height);
            if let Some(proxy) = proxy {
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[encoded_out],
                    &[],
                    &[],
                );
                device.cmd_copy_image_to_buffer(cmd, self.encoded.image, vk::ImageLayout::GENERAL, proxy, &[region]);
            }
        }
    }

    /// Records, after the write-back's opening barrier: the copy of `source` (the padded answer,
    /// tightly packed) into the answer image, made visible to the shader, and the decode dispatch
    /// over the real extent, which writes the colour input in place. The caller closes with a
    /// `COMPUTE_SHADER/SHADER_WRITE -> ALL_COMMANDS` barrier. `before` is recorded between the
    /// answer's copy (made visible to compute shaders) and the decode: the edit cache's capture, which
    /// reads the colour input before the decode overwrites it (`before` ends with the barrier that
    /// orders the two).
    ///
    /// # Safety
    /// `cmd` is recording, the answer image is in `GENERAL` (the caller's opening barrier), the
    /// encoded image still holds this hold's capture, [`Self::bind_colour`] was called for it.
    ///
    /// `pre_rr`: a hold before Ray Reconstruction (`NEURAL_FORGE_PRE_RR=1`), with its identification: where
    /// [`Self::ensure_pre_rr`] built the apply, the gain ([`super::pre_rr::Gpu::record`]) is recorded in place of the
    /// decode. `None` (every other hold) records exactly what it recorded before the mode existed.
    pub(crate) unsafe fn record_decode(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        source: vk::Buffer,
        paper_white: f32,
        before: Option<&dyn Fn(vk::CommandBuffer)>,
        pre_rr: Option<u64>,
    ) {
        // SAFETY: forwarded; every handle is live.
        unsafe {
            self.record_answer_in(device, cmd, source, 0);
            if let Some(before) = before {
                before(cmd);
            }
            match (pre_rr, self.pre_rr.as_ref()) {
                (Some(identification), Some(gain)) => gain.record(device, cmd, self.set, self.push(paper_white), identification),
                _ => self.dispatch(device, cmd, self.decode, paper_white, self.width, self.height),
            }
        }
    }

    /// Records the answer's copy from `source` at `offset` (the answer buffer's layout) into its image, ordered
    /// before the compute passes that read it.
    ///
    /// # Safety
    /// `cmd` is recording; the answer image is in `GENERAL` ([`Self::answer_to_general`]).
    pub(crate) unsafe fn record_answer_in(&self, device: &ash::Device, cmd: vk::CommandBuffer, source: vk::Buffer, offset: u64) {
        let region = vk::BufferImageCopy { buffer_offset: offset, ..self.padded_region() };
        let answer_in = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ);
        // SAFETY: forwarded; every handle is live.
        unsafe {
            device.cmd_copy_buffer_to_image(cmd, source, self.answer.image, vk::ImageLayout::GENERAL, &[region]);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[answer_in],
                &[],
                &[],
            );
        }
    }

    /// # Safety
    /// `cmd` is recording.
    unsafe fn dispatch(&self, device: &ash::Device, cmd: vk::CommandBuffer, pipeline: vk::Pipeline, paper_white: f32, width: u32, height: u32) {
        let push = self.push(paper_white);
        // SAFETY: `HdrPush` is `repr(C)`, plain data; read as bytes for its own size.
        let bytes = unsafe { std::slice::from_raw_parts(std::ptr::from_ref(&push).cast::<u8>(), std::mem::size_of::<HdrPush>()) };
        // SAFETY: forwarded; the set and pipeline are this pass's own.
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline_layout, 0, std::slice::from_ref(&self.set), &[]);
            device.cmd_push_constants(cmd, self.pipeline_layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
            device.cmd_dispatch(cmd, width.div_ceil(GROUP), height.div_ceil(GROUP), 1);
        }
    }

    /// # Safety
    /// Nothing submitted may still use the pass (its owner's fences were waited on, or the device
    /// is idle).
    pub(crate) unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: forwarded; destroying the pool frees the set.
        unsafe {
            if let Some(view) = self.colour_view {
                device.destroy_image_view(view, None);
            }
            if let Some(auto) = &self.auto {
                auto.destroy(device);
            }
            if let Some(gain) = &self.pre_rr {
                gain.destroy(device);
            }
            self.encoded.destroy(device);
            self.answer.destroy(device);
            self.exposure.destroy(device);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_pipeline(self.encode, None);
            device.destroy_pipeline(self.decode, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// Points `set`'s binding 0 (a storage image in `GENERAL`) at `view`.
///
/// # Safety
/// `set` is not in use; `view` is live.
unsafe fn bind_view(device: &ash::Device, set: vk::DescriptorSet, view: vk::ImageView) {
    let info = [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: vk::ImageLayout::GENERAL }];
    let write = vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&info);
    // SAFETY: forwarded.
    unsafe { device.update_descriptor_sets(std::slice::from_ref(&write), &[]) };
}

fn to_general(image: vk::Image, dst: vk::AccessFlags) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .src_access_mask(vk::AccessFlags::empty())
        .dst_access_mask(dst)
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

/// A compute pipeline from embedded SPIR-V (`cargo xtask check-shaders` ties it to its source).
///
/// # Safety
/// `device` is live; `layout` matches the shader's interface.
pub(super) unsafe fn compute_pipeline(device: &ash::Device, layout: vk::PipelineLayout, spv: &[u8]) -> Option<vk::Pipeline> {
    // SAFETY: forwarded.
    unsafe { compute_pipeline_with(device, layout, spv, None) }
}

/// [`compute_pipeline`] with specialization constants.
///
/// # Safety
/// As [`compute_pipeline`]; `spec` matches the shader's constants.
pub(super) unsafe fn compute_pipeline_with(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    spv: &[u8],
    spec: Option<&vk::SpecializationInfo>,
) -> Option<vk::Pipeline> {
    let code = ash::util::read_spv(&mut std::io::Cursor::new(spv)).ok()?;
    // SAFETY: valid SPIR-V, compiled by `glslangValidator -V` and checked by spirv-val.
    let module = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }.ok()?;
    let entry = c"main";
    let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(entry);
    if let Some(spec) = spec {
        stage.p_specialization_info = std::ptr::from_ref(spec);
    }
    let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    // SAFETY: `module` and `layout` outlive the call.
    let pipeline = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), std::slice::from_ref(&info), None) };
    // SAFETY: only needed for creation, which returned.
    unsafe { device.destroy_shader_module(module, None) };
    pipeline.ok().and_then(|p| p.first().copied())
}

/// [`HdrPass::build`]'s handles so far; destroys them unless moved out.
struct Partial<'a> {
    device: &'a ash::Device,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    encode: vk::Pipeline,
    decode: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    encoded: Option<OwnImage>,
    answer: Option<OwnImage>,
    exposure: Option<HostBuffer>,
}

impl<'a> Partial<'a> {
    fn default_for(device: &'a ash::Device) -> Self {
        Self {
            device,
            set_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            encode: vk::Pipeline::null(),
            decode: vk::Pipeline::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            encoded: None,
            answer: None,
            exposure: None,
        }
    }
}

impl Drop for Partial<'_> {
    fn drop(&mut self) {
        let d = self.device;
        // SAFETY: nothing here was ever submitted; null handles are ignored by the destroy calls.
        unsafe {
            if let Some(i) = self.encoded.take() {
                i.destroy(d);
            }
            if let Some(i) = self.answer.take() {
                i.destroy(d);
            }
            if let Some(b) = self.exposure.take() {
                b.destroy(d);
            }
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_pipeline(self.encode, None);
            d.destroy_pipeline(self.decode, None);
            d.destroy_pipeline_layout(self.pipeline_layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_push_constants_match_the_shaders_params_block() {
        // uvec2 size, uvec2 padded, float paper_white, uint flags: 24 bytes, std430-packed.
        assert_eq!(std::mem::size_of::<HdrPush>(), 24);
        assert_eq!(std::mem::offset_of!(HdrPush, padded_width), 8);
        assert_eq!(std::mem::offset_of!(HdrPush, paper_white), 16);
        assert_eq!(std::mem::offset_of!(HdrPush, flags), 20);
        // preupscale_exposure.comp: uvec2 size, float key, float rate, uint pass, uint relative: 24 bytes.
        assert_eq!(std::mem::size_of::<ExposurePush>(), 24);
        assert_eq!(std::mem::offset_of!(ExposurePush, key), 8);
        assert_eq!(std::mem::offset_of!(ExposurePush, rate), 12);
        assert_eq!(std::mem::offset_of!(ExposurePush, pass), 16);
        assert_eq!(std::mem::offset_of!(ExposurePush, relative), 20);
        for spv in [ENCODE_SPV, DECODE_SPV, EXPOSURE_SPV] {
            assert!(spv.len() > 20 && spv.len().is_multiple_of(4), "embedded SPIR-V");
        }
    }

    /// A build that fails after its histogram buffer was made destroys that buffer too.
    #[test]
    fn a_failed_auto_exposure_build_leaves_no_buffer_behind() {
        let Some((_entry, instance, physical_device, device, _queue, _family)) = crate::composition::gpu::test_device() else {
            eprintln!("no Vulkan device; skipping");
            return;
        };
        // SAFETY: the device is live; nothing is submitted.
        unsafe {
            let exposure = DeviceBuffer::new(&device, &instance, physical_device, EXPOSURE_BYTES).expect("the exposure buffer");
            let before = LIVE_DEVICE_BUFFERS.with(std::cell::Cell::get);
            FAIL_AUTO_STATE.with(|f| f.set(true));
            let built = AutoExposure::build(&device, &instance, physical_device, exposure.buffer);
            FAIL_AUTO_STATE.with(|f| f.set(false));
            assert!(built.is_none(), "the state buffer's failure fails the build");
            assert_eq!(LIVE_DEVICE_BUFFERS.with(std::cell::Cell::get), before, "the histogram buffer made before it is destroyed");
            let built = AutoExposure::build(&device, &instance, physical_device, exposure.buffer).expect("the build without the failure");
            built.destroy(&device);
            exposure.destroy(&device);
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    #[test]
    fn the_paper_white_parses_and_refuses_nonsense() {
        assert_eq!(parse_paper_white(None), Ok(3.0));
        assert_eq!(parse_paper_white(Some(" ")), Ok(3.0));
        assert_eq!(parse_paper_white(Some("2.5")), Ok(2.5));
        for bad in ["0", "-1", "nan", "inf", "white", "5000"] {
            assert!(parse_paper_white(Some(bad)).is_err(), "{bad}");
        }
        assert!(exposure_ok(0.128) && !exposure_ok(0.0) && !exposure_ok(f32::NAN) && !exposure_ok(f32::INFINITY) && !exposure_ok(-1.0));
    }

    #[test]
    fn the_transfer_parses_and_refuses_nonsense() {
        assert_eq!(parse_transfer(None), Some(0));
        assert_eq!(parse_transfer(Some(" ")), Some(0));
        assert_eq!(parse_transfer(Some("srgb")), Some(0));
        assert_eq!(parse_transfer(Some("linear")), Some(LINEAR));
        assert_eq!(parse_transfer(Some(" aces ")), Some(ACES));
        assert_eq!(parse_transfer(Some("ACES-remix")), None);
    }

    // ---- The ACES transfer (RTX Remix's), on the CPU reference. ----

    /// Pixels across the range the colour input holds: black, near-black, mid-tones, the shoulder, past the
    /// curve's saturation (x above 7.24), saturated colours and a sun.
    const ACES_PIXELS: [[f32; 3]; 10] = [
        [0.0, 0.0, 0.0],
        [0.002, 0.003, 0.004],
        [0.05, 0.1, 0.2],
        [0.3, 0.3, 0.3],
        [0.9, 0.5, 0.1],
        [2.0, 1.5, 1.0],
        [4.0, 0.2, 0.05],
        [0.1, 0.2, 6.0],
        [12.0, 10.0, 9.0],
        [1000.0, 800.0, 30000.0],
    ];

    fn rel_close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol * b.abs().max(a.abs()) + 1e-9
    }

    #[test]
    fn the_aces_encode_is_monotonic_and_stays_within_0_and_1() {
        for e in [0.05f32, 0.5, 1.0, 3.0] {
            let mut last = -1.0f32;
            for i in 0..4000 {
                let scene = 1e-4 * 1.005f32.powi(i);
                let y = aces::encode(scene, e);
                assert!((0.0..=1.0).contains(&y), "encode({scene}, {e}) = {y}");
                assert!(y >= last, "not monotonic at {scene} (e {e}): {last} then {y}");
                last = y;
            }
            assert!(aces::encode(1e6, e) > 0.99999, "the curve saturates");
        }
        // Remix's numbers: ACES(1) = 2.54 / 3.16, the curve meets 1 at x = 7.24.
        assert!(rel_close(aces::curve(1.0), 2.54 / 3.16, 1e-6));
        assert!(aces::curve(7.2) < 1.0 && aces::curve(7.3) == 1.0);
    }

    #[test]
    fn no_edit_is_identity_through_the_aces_ratio_decode() {
        for e in [0.05f32, 0.6, 1.0, 3.0] {
            for recover in [false, true] {
                for px in ACES_PIXELS {
                    let answer = px.map(|v| aces::encode(v, e));
                    let back = aces::decode(px, answer, e, recover);
                    for c in 0..3 {
                        // Below an ACES value of 1e-6 the ratio's floor takes over (x under 4.7e-6).
                        let tol = if px[c] * e < 5e-6 { 1.0 } else { 1e-4 };
                        assert!(rel_close(back[c], px[c], tol) || (px[c] * e < 5e-6 && back[c] <= px[c]), "{px:?} at e {e} (recover {recover}): {back:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_change_of_the_answer_on_the_shoulder_is_scaled_by_the_pixels_ratio_not_the_curves_inverse() {
        // An exposed 3.0 sits on the shoulder (ACES 0.954, encoded 0.980), below the recovery's full strength.
        let (e, px) = (1.0f32, [3.0f32, 3.0, 3.0]);
        let enc = aces::encode(px[0], e);
        let answer = [enc + 1.0 / 255.0; 3];
        let out = aces::decode(px, answer, e, false);
        // The result moves by the answer's own linear change, relatively: about 1%.
        let step = aces::srgb_eotf(answer[0]) / aces::srgb_eotf(enc);
        assert!(rel_close(out[0] / px[0], step, 1e-4), "{out:?}, the answer's step {step}");
        assert!(out[0] < px[0] * 1.015, "{out:?}");
        // The curve's inverse would have taken the same step more than ten times as far.
        let (mut lo, mut hi) = (0.0f32, 7.3f32);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if aces::curve(mid) < aces::srgb_eotf(answer[0]) {
                lo = mid
            } else {
                hi = mid
            }
        }
        assert!(lo > px[0] * 1.1, "the inverse lands at {lo}");
    }

    #[test]
    fn the_aces_decode_keeps_hue_where_the_answer_keeps_it() {
        // An answer that scales the linear values of every channel by one factor scales the result alike:
        // its channel ratios are the original's.
        for px in ACES_PIXELS.into_iter().filter(|p| p.iter().all(|v| *v > 0.01)) {
            let e = 0.6;
            let answer = px.map(|v| aces::srgb_oetf(aces::curve(v * e) * 0.9));
            let out = aces::decode(px, answer, e, false);
            for c in 0..3 {
                assert!(rel_close(out[c] / out[1], px[c] / px[1], 1e-3), "{px:?} -> {out:?}");
            }
        }
    }

    #[test]
    fn the_highlight_recovery_needs_both_gates_and_keeps_the_whole_original_at_full_strength() {
        // Very bright and on the shoulder: the whole original, whatever the answer, its hue included.
        let sun = [1000.0f32, 800.0, 30000.0];
        assert_eq!(aces::recovery(sun.map(|v| v * 0.6)), 1.0);
        assert_eq!(aces::decode(sun, [0.2, 0.9, 0.0], 0.6, true), sun);
        // A dim pixel is under both.
        assert_eq!(aces::recovery([0.5, 0.4, 0.3]), 0.0);
        // On the shoulder (encoded above 0.75) but under an exposed 1.0: the first gate keeps it at 0.
        let x = [0.95f32, 0.2, 0.1];
        assert!(aces::srgb_oetf(aces::curve(0.95)) > 0.75);
        assert_eq!(aces::recovery(x), 0.0);
        // In between, a blend: the result lies between the model's and the original.
        let px = [3.0f32, 2.0, 1.0];
        let m = aces::recovery(px);
        assert!(m > 0.0 && m < 1.0, "{m}");
        let answer = px.map(|v| aces::encode(v, 1.0) * 0.9);
        let (free, kept) = (aces::decode(px, answer, 1.0, false), aces::decode(px, answer, 1.0, true));
        for c in 0..3 {
            assert!(rel_close(kept[c], free[c] + (px[c] - free[c]) * m, 1e-5), "{kept:?} {free:?} {m}");
        }
    }

    #[test]
    fn the_aces_decode_gives_the_original_back_for_values_it_cannot_use() {
        let px = [0.4f32, 0.5, 0.6];
        let back = |v: [f32; 3]| v.map(f32::to_bits);
        assert_eq!(back(aces::decode(px, [f32::NAN, 0.5, 0.5], 1.0, true)), back(px), "a NaN answer");
        assert_eq!(back(aces::decode(px, [0.5, f32::INFINITY, 0.5], 1.0, true)), back(px), "an infinite answer");
        let odd = [f32::NAN, 0.5, f32::INFINITY];
        assert_eq!(back(aces::decode(odd, [0.5; 3], 1.0, true)), back(odd), "a pixel the game left NaN and infinite");
        // The encode reads NaN, an infinity and a negative as 0 (Remix's sanitizeRadiance).
        assert_eq!(aces::encode(f32::NAN, 1.0), 0.0);
        assert_eq!(aces::encode(-2.0, 1.0), 0.0);
        assert_eq!(aces::encode(f32::INFINITY, 1.0), 0.0);
        assert_eq!(aces::encode(5.0, 0.0), 0.0, "no exposure: 0");
        // A negative channel comes back as 0, as Remix's sanitised original.
        assert_eq!(aces::decode([-1.0, 0.5, 0.5], [0.0, 0.7, 0.7], 1.0, false)[0], 0.0);
    }
}
