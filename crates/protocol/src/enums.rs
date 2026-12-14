//! The header's `u32`-valued fields group into small closed sets of meanings. These
//! are deliberately plain `u32` constants, not `#[repr(u32)] enum`s: the values live in
//! shared memory written by another process (possibly a stale or foreign one), and
//! reinterpreting an arbitrary `u32` as a Rust enum via a transmute is immediate
//! undefined behavior the moment the bytes don't match a declared variant. Read the
//! raw `u32` and clamp/validate it at the call site instead.

/// Where the model runs relative to DLSS's upscaler (`ShmHeader::preupscale_state`), as the layer
/// publishes it.
pub mod preupscale_state {
    /// After the upscaler (no DLSS, no NVX, or switched off).
    pub const OFF: u32 = 0;
    /// Before-the-upscaler tracking is on, but no DLSS input has been held lately.
    pub const WAITING: u32 = 1;
    /// Holding DLSS's input: the model runs before the upscaler.
    pub const HOLDING: u32 = 2;
    /// Holding DLSS's output: the model runs after DLSS, before the HUD (the `upscaled` placement, or
    /// `auto` with Ray Reconstruction).
    pub const HOLDING_AFTER: u32 = 3;
    /// Holding both: some passes run before the upscaler and the rest after DLSS.
    pub const HOLDING_BOTH: u32 = 4;
    /// DLSS runs with its inputs identified, but no hold ran lately: every frame was refused, and
    /// `ShmHeader::preupscale_reason` says why (the last reason the split hold or the hold inside DLSS's
    /// buffer gave). The model runs after the upscaler meanwhile, as with [`WAITING`].
    pub const IDENTIFIED: u32 = 5;
    /// The game stopped calling DLSS altogether (no Super Resolution launch at all: a pause menu, a map, a loading
    /// screen) after holds ran the model before the upscaler or after DLSS: nothing runs it now (the
    /// after-the-upscaler path is kept off for up to 5 minutes after the last held frame), and it runs again on DLSS's
    /// next frame, with the network still loaded. Also a DLSS game before DLSS's first frame (its menus and loading
    /// screens, with no frame held yet: the after-the-upscaler path is kept off from the sign that it is a DLSS game,
    /// `pre_dlss_post_off` in the layer), so a game starts out `PAUSED` with no holds. While DLSS goes on launching with no frame held (DLAA, inputs not
    /// identified, every frame refused) the state is [`WAITING`] or [`IDENTIFIED`] instead, and the
    /// after-the-upscaler path takes over 30 s after the last held frame.
    pub const PAUSED: u32 = 6;
    /// DLSS runs but the game is not on a Neural Forge Proton (NGX's wrapper hands the layer no records, 4.0): the
    /// model stays off (the finished frame only where that placement is chosen).
    pub const NO_WRAPPER: u32 = 7;

    /// Whether the network runs in a hold in `state`: before the upscaler, after DLSS or both. The layer's
    /// `native_running` is set only for [`HOLDING`] (the GUI uses it for "after the upscaler"), so a reader that asks
    /// whether the network is running at all asks this.
    pub const fn network_runs(state: u32) -> bool {
        matches!(state, HOLDING | HOLDING_AFTER | HOLDING_BOTH)
    }
}

/// Which of the networks `extract-model` writes the layer runs (`ShmHeader::network`, the Network
/// row of the Setup tab). Each has its own directory under the model directory
/// (`$XDG_DATA_HOME/neural-forge/model/<name>`).
pub mod network {
    /// `WEIGHTS_HT`, the network every build of the DLL carries: the default.
    pub const FULL: u32 = 0;
    /// `WEIGHTS_CC_SMALL_FP8` (build 310.9.16 on): faster, with a subtler effect.
    pub const SMALL: u32 = 1;
    pub const COUNT: u32 = 2;

    /// The network's directory name under the model directory, and its name on the command line.
    /// A value out of range is the full network.
    pub fn name(network: u32) -> &'static str {
        if network == SMALL {
            "small"
        } else {
            "full"
        }
    }
}

/// Where the white point comes from: the slider, or the calibration grid measured off
/// the untouched copy of the frame.
pub mod white_point_source {
    pub const MANUAL: u32 = 0;
    pub const MEASURED: u32 = 1;
}

/// What the swapchain holds, and therefore what the encode has to do to it before it
/// reaches the model. Getting this wrong encodes an encoded frame a second time, which
/// looks washed out and banded — so the default decides it from the format rather than
/// guessing.
pub mod colour_mode {
    /// 8-bit: display-referred. 10-bit and float: linear HDR.
    pub const AUTO: u32 = 0;
    /// Force display-referred; the encode becomes a pass-through.
    pub const DISPLAY: u32 = 1;
    /// Force linear HDR; the encode scales by the white point and sRGB-encodes.
    pub const LINEAR_HDR: u32 = 2;
}

/// Which proxy the model is shown, and how its answer is brought back — the reversible
/// composition modes. Modes 2 and 4 are known to flash on bright lights, which is why 0
/// is the default rather than a taste.
pub mod reversible_mode {
    /// Soft knee + composition — byte-identical to the original shipped behavior.
    pub const KNEE: u32 = 0;
    /// Unclipped Neutwo proxy + composition.
    pub const NEUTWO: u32 = 1;
    /// Neutwo proxy + pure-inverse replace — the model's answer straight back, no composition.
    pub const NEUTWO_REPLACE: u32 = 2;
    /// Hybrid proxy + composition — identity midtones, unclipped highlights.
    pub const HYBRID: u32 = 3;
    /// Hybrid proxy + replace.
    pub const HYBRID_REPLACE: u32 = 4;
    pub const COUNT: u32 = 5;
}

/// What the model server (`native_post`, the after-the-upscaler path's) is doing: the layer's post
/// path asks it for answers only while it runs. "Stopped" is what a freshly initialised header holds.
pub mod server_state {
    pub const MODEL_FAILED: u32 = 3;
    pub const RUNNING: u32 = 4;
    pub const STOPPED: u32 = 5;
}

/// The HDR input path. `hdr_mode` is the user's choice; `hdr_detected`/`hdr_kind` are
/// the layer's reading of the swapchain; `hdr_active` is what the layer actually
/// encoded the frame as; `proxy_format` is what the proxy actually is. The float path is only taken while both agree it exists.
pub mod hdr_mode {
    /// HDR when the swapchain is HDR.
    pub const AUTO: u32 = 0;
    /// Always the SDR proxy, whatever the swapchain.
    pub const OFF: u32 = 1;
    /// Float16 proxy even for an SDR swapchain — an A/B tool, not a preference.
    pub const FORCE: u32 = 2;
}

pub mod hdr_kind {
    /// 8-bit swapchain: already tone mapped.
    pub const NONE: u32 = 0;
    /// `R16G16B16A16_SFLOAT`: linear light, open range.
    pub const LINEAR_FP16: u32 = 1;
    /// 10-bit with a PQ/BT.2020 colour space: ST 2084 code.
    pub const PQ10: u32 = 2;
}

/// What the crossing images actually are, published by the model server: the model decides,
/// and the layer encodes to match rather than to hope.
pub mod proxy_format {
    pub const UNKNOWN: u32 = 0;
    pub const RGBA8: u32 = 1;
    pub const RGBA16F: u32 = 2;
    pub const BGRA8: u32 = 3;
    /// A 10-bit HDR10 frame (ST 2084 code, BT.2020 primaries), `A2B10G10R10_UNORM_PACK32`: one 32-bit
    /// word a pixel, R in bits 0-9, G in 10-19, B in 20-29, alpha in 30-31. The model server converts it
    /// to an 8-bit SDR picture for the network and answers in [`RGBA8`] (docs/NATIVE_BACKEND.md, "HDR on
    /// the finished frame").
    pub const PQ10_RGB: u32 = 4;
    /// [`PQ10_RGB`] in `A2R10G10B10_UNORM_PACK32`'s order: B in bits 0-9, G in 10-19, R in 20-29.
    pub const PQ10_BGR: u32 = 5;
    /// A 10-bit SDR frame (sRGB-encoded BT.709, a 10-bit swapchain in `SRGB_NONLINEAR`),
    /// `A2B10G10R10_UNORM_PACK32`'s layout as [`PQ10_RGB`]. The model server shows the network its 8-bit
    /// picture (each code to 8 bits) and answers in [`RGBA8`]; the composition carries the change back onto
    /// the 10-bit frame in linear light.
    pub const SDR10_RGB: u32 = 6;
    /// [`SDR10_RGB`] in `A2R10G10B10_UNORM_PACK32`'s order: B in bits 0-9, G in 10-19, R in 20-29.
    pub const SDR10_BGR: u32 = 7;

    pub fn is_8bit(format: u32) -> bool {
        matches!(format, RGBA8 | BGRA8)
    }

    /// One of the 10-bit HDR10 formats ([`PQ10_RGB`], [`PQ10_BGR`]).
    pub fn is_pq10(format: u32) -> bool {
        matches!(format, PQ10_RGB | PQ10_BGR)
    }

    /// One of the 10-bit SDR formats ([`SDR10_RGB`], [`SDR10_BGR`]).
    pub fn is_sdr10(format: u32) -> bool {
        matches!(format, SDR10_RGB | SDR10_BGR)
    }

    /// A 10-bit frame the layer sends raw, one packed word a pixel: HDR10 or 10-bit SDR.
    pub fn is_ten_bit(format: u32) -> bool {
        is_pq10(format) || is_sdr10(format)
    }

    /// Blue in bits 0-9 of a 10-bit format's word (`A2R10G10B10_UNORM_PACK32`).
    pub fn is_ten_bit_b_low(format: u32) -> bool {
        matches!(format, PQ10_BGR | SDR10_BGR)
    }

    /// Bytes per pixel for a raw dump in this format -- shared by the layer (which
    /// writes the proxy region at this size) and the model server (which needs to know how
    /// many of the region's bytes are real for a given frame, not the full
    /// `MAX_FRAME`-sized reservation). Unknown formats are treated as the smaller,
    /// 8-bit encoding: a format this crate doesn't recognize should never have been
    /// written in the first place, and under-reading is safer than over-reading past
    /// what was actually captured.
    pub fn bytes_per_pixel(format: u32) -> usize {
        if format == RGBA16F {
            8
        } else {
            4
        }
    }
}

/// The bits of a pass's `overrides` setting (`pass<N>_overrides`): each names a Model-tab value the
/// pass takes from its own field instead. A pass with none follows the Model tab.
pub mod pass_override {
    pub const INTENSITY: u32 = 1;
    pub const LOCAL_TONE: u32 = 2;
    pub const LOCAL_STRUCTURE: u32 = 4;
    pub const SKIN_STRUCTURE: u32 = 8;
    pub const STYLE: u32 = 16;
    pub const AUTO_MASK: u32 = 32;
    /// The pass's own model resolution before the upscaler (`pass<N>_scale`) instead of
    /// `preupscale_scale`.
    pub const SCALE: u32 = 64;
    /// The colour of the edit (`ShmHeader::pass_colour`).
    pub const EDIT_SATURATION: u32 = 128;
    pub const EDIT_CONTRAST: u32 = 256;
    pub const EDIT_DETAIL: u32 = 512;
    /// The pass's own placement (`pass<N>_placement`, [`super::placement`]) instead of `placement`.
    pub const PLACEMENT: u32 = 1024;
    pub const ALL: u32 = 2047;
}

/// Where the network runs in the frame (`placement`, and a pass's own `pass<N>_placement`):
/// docs/NATIVE_BACKEND.md, "Where the model runs".
pub mod placement {
    /// Before the upscaler; after DLSS while Ray Reconstruction runs; at present where neither hook exists.
    pub const AUTO: u32 = 0;
    /// Before the upscaler (Ray Reconstruction's frames: at present).
    pub const BEFORE: u32 = 1;
    /// After DLSS's output, before the game's HUD, always.
    pub const UPSCALED: u32 = 2;
    /// At present, on the presented frame with its HUD, always.
    pub const PRESENT: u32 = 3;
    pub const COUNT: u32 = 4;
    /// The names `shmctl` and `config.ini` comments use, by value.
    pub const NAMES: [&str; 4] = ["auto", "before", "upscaled", "present"];

    /// The value `name` names (`NAMES`), or a number below [`COUNT`].
    pub fn parse(name: &str) -> Option<u32> {
        NAMES.iter().position(|n| *n == name).map(|i| i as u32).or_else(|| name.parse().ok().filter(|v| *v < COUNT))
    }
}

/// Where the HDR encode's exposure comes from before the upscaler (`preupscale_exposure`).
pub mod exposure_source {
    /// The game's exposure for DLSS where it gives a readable one, else measured from the frame.
    pub const GAME: u32 = 0;
    /// Measured from the frame always (the auto-exposure).
    pub const AUTO: u32 = 1;
    pub const COUNT: u32 = 2;
    /// The names `shmctl` and `config.ini` comments use, by value.
    pub const NAMES: [&str; 2] = ["game", "auto"];

    /// The value `name` names (`NAMES`), or a number below [`COUNT`].
    pub fn parse(name: &str) -> Option<u32> {
        NAMES.iter().position(|n| *n == name).map(|i| i as u32).or_else(|| name.parse().ok().filter(|v| *v < COUNT))
    }
}

/// Which settings group the current placement uses (`ShmHeader::settings_group`, #73; written when the layer plans a
/// frame's passes, before the model runs it): the Model tab's own
/// values where the model runs before the upscaler, the "After DLSS / finished frame" group's where it runs after
/// DLSS's output or on the finished frame (by Placement, by Auto, or by a fall-back).
pub mod settings_group {
    /// No placement planned yet (or the channel's session just started).
    pub const NONE: u32 = 0;
    /// Before the upscaler: the Model tab's Passes, Model resolution and image settings.
    pub const BEFORE: u32 = 1;
    /// After DLSS or on the finished frame: the After DLSS group's values where it sets its own.
    pub const AFTER: u32 = 2;
    /// Both: passes before the upscaler with the Model tab's values, later passes (placed after DLSS in the
    /// per-pass settings) with the After DLSS group's.
    pub const BOTH: u32 = 3;
}

/// How a HUD region (`hud_regions`) treats the edit inside it.
pub mod hud_mode {
    /// No edit inside the region (a feathered edge outside it).
    pub const KEEP: u32 = 0;
    /// The edit scaled by the region's strength inside it.
    pub const SOFTEN: u32 = 1;
}

/// The model resolution presets before the upscaler (`preupscale_scale`, `pass<N>_scale`): the network's
/// scale of DLSS's input size, by name. Full runs it at that size (the default); the others are DLSS's own
/// ratios, the network on a downscaled picture whose edit is brought back to full size.
pub mod model_scale {
    pub const PRESETS: [(&str, f32); 5] = [("Full", 1.0), ("Quality", 0.667), ("Balanced", 0.58), ("Performance", 0.5), ("Ultra Performance", 0.333)];
    /// The lowest scale a setting may hold.
    pub const MIN: f32 = 0.25;

    /// The preset `scale` is (within 0.001), as an index into [`PRESETS`].
    pub fn preset_of(scale: f32) -> Option<usize> {
        PRESETS.iter().position(|&(_, s)| (s - scale).abs() < 0.001)
    }
}
