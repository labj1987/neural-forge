# Attribution

**As of 2026-09-17, this project is no longer clean-room with respect to
[DLSS5VKLayer](https://github.com/bmitch87/DLSS5VKLayer) (bmitch87), AGPL-3.0.** Earlier
versions of Neural Forge deliberately avoided reading DLSS5VKLayer's own source (or
anything GPL/AGPL-licensed) specifically to keep this project MIT-licensed. That
boundary produced a worse result — months of re-deriving fixes from behavior and docs
alone, repeatedly landing on techniques upstream had already tried and rejected — for
no benefit anyone actually wanted, so it was dropped. DLSS5VKLayer's own `LICENSE`
file is AGPL-3.0, so once its source is read and adapted, AGPL-3.0 is a requirement of
that upstream license for the derived code, not merely a preference of this project.
This project's own license is therefore **AGPL-3.0-or-later** (see [LICENSE](LICENSE)
and [README.md](README.md#license)), and this file now records what is actually read,
adapted, or taken from DLSS5VKLayer's real source, not just its documented behavior.

## What's taken, and how

The Rust model and network source in `crates/model`, `crates/network` and
`crates/ptx` is reused from the accepted PengVIn port, commit
`33463871a163d6d53eb818ddc096ff6c3dc62b2e`. That port derives from this project's
`0ac89023` and OpenDLSS-NR by maan (`9d08f41`). OpenDLSS-NR's MIT copyright,
permission text and original notice remain with the graph and generators.
The NVX limit selection and split-512 PTX layouts also follow the accepted
PengVIn reference sources (29 December 2026), retaining the same numerical
MIT credit. `crates/network/UPSTREAM.md` records the adaptation;
[the driver notes](docs/NVK_DRIVER.md) record the validation scope.
The Rust native tensor shaders (`gemm_mlp.comp`, `ops.comp` and their GLSL
helpers) are copied unchanged from this project's OpenDLSS-NR tree. The native
counter edges and status decoder follow its graph and kernel host code, with
Rust owners for the game's device. These retain the same OpenDLSS-NR MIT credit.
The Rust device negotiation's two newer feature structures in
`crates/network/src/features.rs` follow Khronos Vulkan-Headers
`vulkan-sdk-1.4.370.0` (Copyright 2015-2026 The Khronos Group Inc.), using its MIT
option. Its layout passed the header comparison before the native toolchain was retired.
The generated device-chain size table queries the existing ash 0.38.0 types;
loader-private node layouts are reused from the layer framework.
Model preparation, frame adaptation and the native facade remain AGPL-3.0-or-later.
The application calls the Rust backend. The C++ sources and native toolchain are retired;
the comparison oracle remains outside this repository until release.

| Source | What's taken |
|---|---|
| [DLSS5VKLayer](https://github.com/bmitch87/DLSS5VKLayer) (bmitch87), AGPL-3.0 — specifically `layer_linux/src/composition.cpp`, `composition.h`, and `dlssnr/dlssnr.hlsl` read directly | **The composition strategy**: no temporal accumulator/held-answer carried forward and blended against newer frames. DLSS5VKLayer's own source comment (`dlssnr.hlsl`, in the resolve function) states this directly: a reprojected-history accumulator was built, measured as a dead end twice ("the model re-decides its detail with the framing, so an old answer does not belong to a new frame and reprojecting it only moves where the disagreement lands"), and removed — replaced with re-anchoring the composition to the model's cached answer against the *current* frame, fresh, every single present, with no motion-based suppression of the edit at all. Neural Forge's own `carry_delta`/motion-mask compositor (`compose.comp`, `crates/layer/src/composition/gpu.rs::record_temporal_delta_into_image`, added v0.1.49–v0.1.65) was independently arrived at and is architecturally the same kind of reprojection-with-suppression technique DLSS5VKLayer's own source documents trying and rejecting — this is why it kept ghosting/flickering no matter how the suppression threshold was tuned. Replaced per this finding; see `CHANGELOG.md` for the version this landed in. |
| DLSS5VKLayer, `layer_linux/src/dlssnr/dlssnr.hlsl` — **ported, not clean-room** | **The proxy encode**, in `crates/layer/src/composition/encode.rs` and `shaders/encode.comp`: the soft knee (luminance roll-off above 0.75 plus the peak-channel headroom pass), the unclipped `Neutwo` reversible proxy, and the hybrid curve, along with the white-point divide that precedes them. Upstream's `ATTRIBUTION.md` marks `dlssnr.hlsl` as GPL-3.0-tainted in their own tree (derived from OptiScaler-family forks); combining it here is what Neural Forge's AGPL-3.0-or-later relicense permits (AGPL-3.0 and GPL-3.0 are mutually compatible for combination). Kept in its own module precisely so `composition/color.rs`'s clean-room claim stays true — nothing in *that* file is read from `dlssnr.hlsl`. Taken because this project had no encode at all: the proxy handed to the model was a bit-identical copy of the frame, which degenerates the ratio transfer (`proxy == original` collapses its rescale target onto the frame) and shows the model blown highlights instead of gradation. Upstream's own reason for the knee is the same artifact class this project spent v0.1.49–v0.1.72 fighting: "the model is never shown a field of flat white whose blown pixels flip between frames — unstable input is unstable output". The peak-channel headroom pass is likewise taken with its measured justification intact (a saturated blue above 1.0 clears the luminance knee, gets one channel clipped, and arrives hue-rotated — upstream measured this as a green cast over the sky, denim and minimap **in GTA V specifically**). |
| DLSS5VKLayer, `dlssnr.hlsl` — **ported** | **The composition guard** in `compose.comp`'s additive path: the `1/512` ratio floor applied above *and* below, plus the asymmetric `lift` (brightening room shrinking to none as a pixel approaches black) and `drop` (darkening room shrinking to none as it approaches white). Replaced a symmetric, epsilon-gated bound that upstream's source names as the cause of "the boiling: patches of lighter colour crawling over otherwise still geometry, worst where the picture is darkest". |
| DLSS5VKLayer, same files | The overall two-leg structure (capture leg encodes a proxy and downloads it; a helper round trip happens in between; a compose leg uploads the answer and recomposes onto the swapchain image) and the general shape of the luminance-ratio transfer (`ratio = originalLuma / proxyLuma` below the proxy's level, a headroom-preserving inverse above it, blended via `lerp` with a saturated strength, hue corrected in OkLab) — Neural Forge already had an equivalent, independently-derived version of this exact ratio math (`composition::gpu::UpgradeToneMap`/the "classic" non-`carry_delta` dispatch path, built earlier from the RenoDX design below; removed in 3.4.0 with the synchronous dispatch that alone still reached it) that had simply never been wired into the live per-present hot path. Confirming DLSS5VKLayer's own resolve function uses the same shape of math is what justified routing the hot path through it instead of `carry_delta`, rather than porting new math wholesale. |
| [DLSS5VKLayer PR #22](https://github.com/bmitch87/DLSS5VKLayer/pull/22) (not yet merged upstream at the time this was read), commit `4aa730c0` ("Bound the fence waits, including the two in the game's present path") — description read, no code copied (the two codebases' fence/wait plumbing don't share enough shape to port directly) | **The idea**, applied at every `wait_for_fences` call this layer can reach synchronously from the game's own present thread (`crates/layer/src/capture.rs`, `crates/layer/src/composition/gpu.rs`): pass a generous, finite timeout (`crate::FENCE_WAIT_TIMEOUT`, 5s) instead of `u64::MAX`, and treat a timeout exactly like the ordinary Vulkan error each call site already knew how to fail open from. The commit's own reasoning is what this project adopted: a lost device already surfaces as `VK_ERROR_DEVICE_LOST`, so an infinite wait was never guarding against that — it was guarding against a driver stall that doesn't lose the device, where the call simply never returns and nothing gets logged. Read while investigating Neural Forge's own long-unexplained freeze during GTA V's loading screens (`docs/UPSTREAM_PARITY.md`, "Not done yet"); landed in v0.1.85. Extended (the helper described from here on was removed in 3.0.0) to the helper process's own `CreateFeature` setup wait (`crates/helper/src/ngx.rs::create_feature_at`) in v0.1.86, with its own recovery: a timeout there leaks the setup command pool/fence rather than free them, since a bounded wait's timeout (unlike the old unconditional wait) no longer guarantees nothing is still in flight. The helper's several `device_wait_idle` calls were deliberately left unbounded in v0.1.86 (and remain so in v0.1.87) — `device_wait_idle` has no timeout in the Vulkan API to begin with. `frame.rs`'s per-frame evaluate/transfer waits, also left unbounded in v0.1.86 for the same "load-bearing safety invariant" reason, were bounded in v0.1.87 once a way to preserve that invariant without a timeout swap alone was worked out: `FrameResources::stalled`, set on a genuine timeout, latches the whole instance so nothing touches its `cmd`/`fence` again and `main.rs`'s `retire_frame_resources` leaks it instead of destroying it on the next resize. |
| [DLSS5VKLayer PR #22](https://github.com/bmitch87/DLSS5VKLayer/pull/22), commit `0b41c98c` ("A frame trace that is still readable after it has been useful") — description read, no code copied (a lock-free ring buffer is not the implementation here; see below) | **The idea** of an always-on, per-process ring of recent pipeline-stage markers, dumped only when a stall is actually detected, so a real freeze is diagnosable from the log instead of guessed at: `crates/layer/src/breadcrumbs.rs` (v0.1.86). Upstream's own version (and this idea's ultimate source, credited in upstream's commit message) is a lock-free 64-entry ring with relaxed atomics, framed from LCPD15/DXL's `FreezeWatchdog.h`/`.cpp` (AGPL-3.0) — description only, no code taken from either LCPD15/DXL or DLSS5VKLayer. Neural Forge's implementation is a fresh, simpler one: a `Mutex`-guarded fixed array, not lock-free atomics, since this project's marker rate (once per pipeline-stage transition, not once per hardware event) doesn't need it. |
| [OpenDLSS-NR](https://github.com/maanHimself/OpenDLSS-NR) (maan), MIT, commit `9d08f41`: `docs/frame.md` read, no code or constants copied | **The reset rule** in `crates/protocol/src/history.rs` (1.0.1): the model's history counts only for the frame that directly follows it. OpenDLSS-NR's pipeline gives a first frame, a reset, or a pixel with no previous position a blend weight of zero, and keeps that "has history" decision separate from the motion value. NGX exposes only a whole-frame `DLSSNR.Reset`, so Neural Forge applies the same rule per frame: it resets on the first evaluate after a request went unevaluated or after a pause longer than 500 ms. The full comparison is in `docs/OPENDLSS_REVIEW.md`. The MIT text is OpenDLSS-NR's `LICENSE`, shipped in the AppImage's `THIRD_PARTY_LICENSES.txt`. |
| [OpenDLSS-NR](https://github.com/maanHimself/OpenDLSS-NR) (maan), MIT, commit `9d08f41`, transferred through the accepted PengVIn Rust port `33463871` | **The native network**: graph, scheduler, arenas, launch/frame owners and GLSL in `crates/network`; Rust PTX generators in `crates/ptx`. The original MIT texts/notices ship in the licence bundle. Committed SPIR-V and Rust-generated PTX are embedded into the layer; NVIDIA code and base weights are excluded. `crates/network/UPSTREAM.md` and the historical adaptation record identify the changes. |
| [vk-layer-for-rust](https://github.com/google/vk-layer-for-rust) (Google LLC), Apache-2.0, commit `102d87c`: **source taken in and developed here** (in `third_party/vk-layer-for-rust`; a git dependency at that commit until 3.8.6) | **The layer framework** (`crates/layer`'s `vulkan-layer`): the loader's layer interface, the dispatch tables and the hooks generated from the Vulkan registry, with its procedural macros and its generator. The changes made when it was taken in are listed in `third_party/vk-layer-for-rust/UPSTREAM.md`, and each changed file carries a "Modified for Neural Forge" note. Its `LICENSE` ships in the AppImage's `THIRD_PARTY_LICENSES.txt`. |
| [DLSSNR-AMD](https://github.com/mochizuki0323/DLSSNR-AMD) (mochizuki0323), MIT, `abefa733` (0.1.2-alpha-hotfix), accepted Rust port | **Activation memory** (`NfNative::shareActivations`, `Graph::trackLifetimes`): the network's activations placed in one block by the barrier intervals they are used in (NATIVE_BACKEND.md, "Activation memory"). |
| [OpenDLSS-NR](https://github.com/maanHimself/OpenDLSS-NR) (maan), MIT: its documentation of the proxy transform read, **design only, no code** | **The pre-upscaler path's HDR encode** (2.0; `crates/layer/src/preupscale/hdr.rs`, `shaders/preupscale_encode.comp` and `preupscale_decode.comp`): the scene divided by a paper white, the per-channel shoulder above 0.75 (`0.75 + 0.25 (1 - exp(-5.770780 (v - 0.75)))`) and sRGB before the model, as OpenDLSS-NR documents its proxy; the inverse on write-back, the exposure multiply and the paper white of 3 are this project's own, chosen by measurement on GTA V Enhanced (`docs/PRE_UPSCALER_DESIGN.md`, "E1b"). |
| [RTX Remix](https://github.com/NVIDIAGameWorks/dxvk-remix) (NVIDIA), MIT, commit `bbd74a1`: `src/dxvk/shaders/rtx/pass/tonemap/tonemapping_fast_tonemapping.comp.slang`, `tonemapping_inverse_tonemapping.comp.slang` and `tonemapping.slangh` (`ACESFilmApproximation`), and `src/dxvk/rtx_render/rtx_dlss_neural_rendering.h` read; **formulas ported** | **The ACES transfer before the upscaler** (`crates/layer/src/preupscale/hdr.rs`'s `ACES` and `aces`, `shaders/preupscale_encode.comp`, `preupscale_decode.comp` and `preupscale_cache_capture.comp`): the exposed value through Narkowicz's ACES fit (a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14, saturated, per channel) and sRGB before the model; the decode as the ratio inverse, the answer's linear value times the original pixel's `x / max(ACES(x), 1e-6)` divided by the exposure; the highlight recovery, `smoothstep(1, 8, peak exposed channel) * smoothstep(0.75, 0.99, peak encoded channel)` blending back to the original; and its sanitising of invalid values. The **Remix strength preset** (`crates/supervisor/src/presets.rs`) is Remix's defaults for its neural rendering (intensity 1, structure 0.7, tone 0.3, character structure 0.5). The exposure scale tied to the paper white and the brightness setting is this project's own. Remix's MIT notice is in the ported shaders' and module's comments. |
| [DLSS5oneclick-forlinux](https://github.com/Mhsbrian/DLSS5oneclick-forlinux) (Copyright (c) 2026 Faisal Bahashwan), MIT, commit `b0f16ff`: `src/diagnose.rs` read, **technique only, no code** | **How `doctor` reads logs** (`crates/supervisor/src/doctor.rs`, `crates/protocol/src/state_log.rs`): every finding is driven by the component's own log grammar matched exactly, the newest matching line is the verdict, and the tests feed lines that only contain a match as substring traps. The checks, the state log and its grammar are this project's own. Its MIT license permits this use; the notice: "Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction ... The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software." |
| [DLSS-5-Master](https://github.com/liongooder/DLSS-5-Master) (Copyright (c) 2026 Liongooder), MIT, commit `d3c3fd0`: `src/DLSS5Master/Core/Scanner.cs` (`AntiCheatOfFile`, `AntiCheatOfFolder`, `Scan`) and `tests/CoreTests/Program.cs` read, **adapted** | **Telling anti-cheat from the files and folders it leaves in a game's folder** (`crates/supervisor/src/anti_cheat.rs`): the file and folder name rules and the names they give, and the search that stops at an anti-cheat's own folder; the test names come from its tests. Rewritten here: a breadth-first search with its own depth and entry limits that does not follow symbolic links, and the warning text, the CLI's `--anti-cheat-ok`, the GUI's confirmation and the doctor's finding are this project's own. MIT notice below. |
| [Dagherbou/OptiScaler_DLSSNR](https://github.com/Dagherbou/OptiScaler_DLSSNR), GPL-3.0: **design only, no code** | **The idea of reading the game's exposure texture** to scale the HDR scene before the encode. Neural Forge reads DLSS's own 1x1 exposure input on the GPU at each hold (the image is found from DLSS's registered views, not from OptiScaler's code). |
| [Veyra-NRVideo](https://github.com/Likely7/Veyra-NRVideo) (Likely7), GPL-3.0, commit `8fa2d2fc`: `shaders/NrCorrection.hlsli` read (itself adapted from [SAOG0721/Magpie](https://github.com/SAOG0721/Magpie)'s experimental branch, `DLSSNRColorShader.h`), **idea only, no code** | **The protections in the colour of the edit** (3.10.0; `native_colour.comp`, `native_post_composite.comp`, `protectResult`): keeping the network's result close to its input in Oklab, for hue, near-grey chroma, shadows and highlights. The rules, thresholds and their place among the colour steps are this project's own; the Oklab matrices are Björn Ottosson's (below). Also **HDR10 on the finished frame** (3.10.0; `crate::hdr_present`, `native_post_hdr.comp`, `compose_hdr.comp`): `shaders/HdrColor.hlsli`'s `HdrProxy`/`HdrRestore` read, idea only: run the network on an SDR-mapped copy of the HDR frame and restore its change onto the untouched HDR frame. The mapping (reference white, the pre-upscaler shoulder, sRGB), the linear-light restore and its highlight rules are this project's own; ST 2084 (SMPTE) and the BT.2020/BT.709 matrices (ITU-R BT.2087) are public standards. |
| [FidelityFX CAS](https://github.com/GPUOpen-Effects/FidelityFX-CAS) (Copyright (c) 2017-2019 Advanced Micro Devices, Inc.), MIT, commit `9fabcc9`: `ffx-cas/ffx_cas.h` (1.20190610) read, **ported** | **Adaptive sharpening of the finished frame** (`crates/layer/shaders/present_sharpen.comp`, `cas()`, and its CPU reference in `crates/layer/src/sharpen/tests.rs`): `CasFilter`'s sharpen-only path with `CAS_BETTER_DIAGONALS` and `CAS_GO_SLOWER` (the soft minimum and maximum of the 3x3 neighbourhood, the amount `sqrt(saturate(min(mn, 2 - mx) / mx))`, the cross-shaped filter with the green channel's weight, normalised) and its "UNORM with linear conversion approximation" input (squared on load, square root on store). Changed here: the strength maps to the peak weight as `-s / lerp(8, 5, s)` so that 0 is no sharpening (CAS's `-1 / lerp(8, 5, sharpness)`), the frame is read and written as the swapchain's raw words, and the HUD regions move the result back toward the frame. Clarity, in the same shader, is this project's own (an idea from AMDLSS5, which carries no licence; nothing of it read beyond its description). AMD's MIT notice is in the shader and below. |
| [Lucide](https://lucide.dev) (Lucide Icons and Contributors), ISC: the icon set the GUI toolkit's `gpui-kit-assets` crate carries, **taken unchanged** through that crate | **The GUI's icons**: the tabs, buttons and status icons, compiled into the GUI with the toolkit, so they look the same under any desktop's icon theme. The ISC notice (the crate's `LICENSE-LUCIDE`) ships in the AppImage's `THIRD_PARTY_LICENSES.txt`. |
| [OptiScaler](https://github.com/cdozdil/OptiScaler), GPL-3.0: its pre-SR mod, **design only, no code** | **The inspiration for running the model before the upscaler** (on DLSS Super Resolution's render-resolution input rather than the upscaled frame). The mechanism here is different and this project's own: a Vulkan layer that recognises DLSS's input through `VK_NVX_image_view_handle` and holds the game's DLSS submit (`crates/layer/src/preupscale.rs`). |
| [DLSS5oneclick-forlinux](https://github.com/Mhsbrian/DLSS5oneclick-forlinux) (Faisal Bahashwan), MIT, commit `b0f16ff`: `src/platform/vdf.rs`, `src/platform/launch_options.rs` and `src/platform/steam.rs` read, **adapted** | **Steam discovery and the guarded launch-option edit** in `crates/supervisor/src/vdf.rs`, `launch_options.rs` and `steam.rs`: the VDF reader with byte spans and the one-value splice that never re-serialises the file (`vdf::set_string`: replace the value, insert a missing key, or a missing parent block holding it, before the closing brace), the merge/strip pair for launch options (split respecting quotes, game arguments without `%command%` moved behind one, strip removing exactly what merge adds), the Steam root list with Flatpak and Snap, the library and app-manifest reading with Steam's own tools filtered out, and `apply_with`'s sequence, here `steam::apply` (refuse while Steam runs, splice, re-parse and compare, `.orig` once and `.bak` per edit, replace; the app block created in the most recently modified account). Rewritten for this project: byte-based parsing with `[$CONDITION]`s, the verification as "the original tree plus exactly this change", layout and CRLF copied from the file, the atomic write keeping the file's mode, `steamwebhelper` in the running check, the accounts that have the game edited along with the one signed in last, the game's own executable written as the target (from Steam's `appinfo.vdf`, `crates/supervisor/src/appinfo.rs`, this project's own), and a typed outcome carrying the string to paste instead of an error. The MIT notice is below. |
| [DLSS5oneclick-forlinux](https://github.com/Mhsbrian/DLSS5oneclick-forlinux) (Faisal Bahashwan), MIT, commit `b0f16ff`: `src/report.rs` and `src/platform/steam.rs` read, **adapted** | **The diagnostic report's shape** (`crates/supervisor/src/report.rs`): one zip of the logs and settings plus a summary of the machine, written to the XDG desktop directory, else `~/Desktop`, else the home directory (never `/tmp`, which a reboot clears before the file is attached); each log kept as its last 4 MiB behind a line saying how much was left out; the game's Proton tool read from Steam's `config/config.vdf` `CompatToolMapping`, the app's own entry first and the global default (`"0"`) after. Written fresh here: the desktop directory is read from `user-dirs.dirs` rather than an environment variable, the log tail starts at a whole line, the zip writer is this project's own (no zip crate; `config.vdf` is read with the VDF reader adapted in the row above), and every member is redacted (home directory, user name and host name), which the original does not do. MIT notice below. |
| [optiscaler-dlss5](https://github.com/Skynizz/optiscaler-dlss5) (Skynizz), GPL-3.0, commit `6bfc438`: `OptiScaler/shaders/dlssnr/precompile/dlssnr_cache.hlsl` and `tools/dlssnr_cache/` (`nrcache_common.py`, `measure_reprojection.py`, `measure_ghosting.py`, `measure_pulse.py`, `flicker_lab.py`) read, **ported** | **The pre-upscaler edit cache** (the reference and replay tool `crates/cache-replay`, and the layer's shaders `crates/layer/shaders/preupscale_cache_*.comp` with `crates/layer/src/preupscale/cache.rs`, which mirror the tool step for step): the log2 edit and its clamp, nearest-surface motion, the depth-admitted history read, the colour check and fingerprint, the coverage-weighted pyramid with its same-surface fill and band split, and the replay metrics (`measure_pulse.py`'s regional light step and `flicker_lab.py`'s motion-compensated flicker among them). Where upstream's Python tools and its shader disagree, the shader is followed. Each file's header names its origin. |

## Ported functions (upstream parity work, from 0.3.1-1 / commit 117c953)

Each function ported or re-implemented from DLSS5VKLayer's source is listed here with the
upstream file it came from. Nothing listed here lands in
`crates/layer/src/composition/color.rs`, which remains the one clean-room file.
Rows naming `crates/helper` describe the Windows helper, removed in 3.0.0; they are kept as the
record of what it took.

| Function here | Upstream file / function |
|---|---|
| `crates/helper/src/ngx.rs::NgxTuning`, `set_create_tuning` | `core/ngx_snippet.cpp` `NgxTuning`, `NgxSetCreateTuning` (create-time-only tuning block) |
| `crates/helper/src/ngx.rs::maintain_feature` | `helper/main.cpp` `MaintainPasses` / `TuningFor` (compare by value, debounce by `rebuild_settle_ms`, destroy then recreate). Single-feature only until multipass lands. |
| `crates/helper/src/ngx.rs` per-evaluate `Sharpness` write, `PerfQualityValue = 3`, `NEURAL_FORGE_SKIP_NVAPI` handling | `core/ngx_snippet.cpp` `NgxSetSharpness`, `NgxCreatePass`, `NgxLoadAndInit` |
| `crates/helper/src/guard.rs`: DBG_PRINTEXCEPTION exclusion, guarded-hit cap (24), rip/fault/module-range logging (`register_module`, `describe`) | `core/guard.cpp` `GuardVeh`, `RegisterModuleRange`, `DescribeRange`. The setjmp side deliberately differs: upstream's unwinding `setjmp` form is not used here (`_setjmp(buf, NULL)`). |
| `crates/helper/src/ngx.rs`: 64x64 minimum feature size (`MIN_FEATURE_DIM`), rebuild on size change | `core/ngx_snippet.cpp` `kMinW`/`kMinH`; `helper/main.cpp` `EnsureNeural`. Upstream's re-run of `NgxLoadAndInit` on resize is not copied. |
| `crates/layer/shaders/compose.comp` mode 2 `hue_trust` | `layer_linux/src/dlssnr/dlssnr.hlsl` `hueTrust` / `kQuantFloor` |
| `crates/layer/src/capture.rs` synchronous present (capture, wait for this frame's answer, compose onto this frame) | `layer_linux/src/layer.cpp` `ProcessPresent`'s blocking round trip; the bounded wait, heartbeat liveness check and fail-open on a late answer are this project's |
| `crates/layer/shaders/compose.comp` compare views (side by side with letterbox and zoom, wipe, swap, divider) | `layer_linux/src/dlssnr/dlssnr.hlsl` `gCompareMode`/`gCompareSplit`/`gCompareZoom`/`gCompareSwap` |
| `crates/layer/shaders/compose.comp` mode 2 colour trust (`colour_trust`) and ratio smoothing (`ratio_smooth`) | `layer_linux/src/dlssnr/dlssnr.hlsl` `gColourTrust` (chroma-swing bound) and `gRatioSmooth` (`gainSmooth`/`gainSharp`); defaults 2 and 1 from `common/shm_protocol.h` |
| `crates/layer/shaders/compose.comp` transfer modes (`transfer`, `model_small`), `CubeScaleResidual`, `SoftKneeLuminance`; the small-proxy upload and enlargement in `composition/gpu.rs` | `layer_linux/src/dlssnr/dlssnr.hlsl` `gTransfer` 0/1/2, `CubeScaleResidual`, `SoftKnee`. Matched residual and its cube scaling are hhkbble's; native + edit is xenmods' DLSSNR-Cost-Scaler technique (MIT, no code copied), via upstream |
| `crates/layer/src/capture.rs` `meter_white` (tile peak luminance on a 64x64 grid, 90th percentile, lit-fraction acceptance) | `layer_linux/src/dlssnr/dlssnr.hlsl` mode 4 and `layer_linux/src/shaders/meter_reduce.comp`. Runs on the CPU over the synchronous present's captured frame, sampled 8x8 per tile every 8th frame, with smoothing upstream does not have |
| `crates/layer/shaders/compose.comp` debug views 4/5 (`debug_view`) and view 5's amplification (`debug_scale`) | `layer_linux/src/dlssnr/dlssnr.hlsl` `gDebugView == 4/5` (colour-trust engagement, pre-bound colour) and `gDebugScale`. Views 0-3 are this project's own (see `composition::apply`'s CPU reference), now also reachable through the GPU path for any game, including one that blits into its swapchain. `debug_scale_bits` was already a declared, initialised header field with no reader anywhere -- this is the first thing that reads it |
| `crates/layer/src/hotkey.rs` (`key_code_from_name`, the key-name table, evdev keyboard discovery/drain, XInput2 raw-key selection, backend order and `NEURAL_FORGE_HOTKEY_BACKEND`/`NEURAL_FORGE_TOGGLE_KEY` overrides) | `layer_linux/src/hotkey.cpp`, `hotkey.h` (`KeyCodeFromName`, `Hotkeys::OpenEvdev`/`RescanEvdev`/`OpenX11`/`PressedEvdev`/`PressedX11`) |
| `crates/layer/src/device.rs` device admission (now NVIDIA and RDNA 4/RADV); `crates/layer/src/lib.rs` `duplicate_copy`, `note_vk`/`device_lost` | `layer_linux/src/layer.cpp` device creation vendor check (~l.914), `DuplicateLayerCopy` (~l.619), `NoteVk` (~l.1375). Swapchain admission (`surface_usage.rs`) is deliberately not upstream's: it does not OR `TRANSFER_SRC|DST` unconditionally. |
| `crates/layer/shaders/compose.comp` mode 2 ghost guard (`ghost_guard`) | The idea of taking the relighting ratio from the neighbourhood instead of the pixel is `dlssnr.hlsl`'s `gRatioSmooth`/`gainSmooth` (five taps, off by default). The stale-answer motion weighting around it (5x5 stride-3 worst-mismatch mask against the proxy, soft-thresholded) and the wider neighbourhood are this project's own, designed against measured doubling of sign text in GTA V at 4K. |

## Credits carried with the ported material

- **OptiScaler / Dagherbou** (GPL-3.0): upstream assigns `dlssnr.hlsl`'s lineage to
  [OptiScaler](https://github.com/cdozdil/OptiScaler) and
  [Dagherbou/OptiScaler_DLSSNR](https://github.com/Dagherbou/OptiScaler_DLSSNR). The GPL-3.0
  text is `third_party/optiscaler/LICENSE`.
- **RenoDX / clshortfuse** (MIT): the composition design; the notice that must ship with any
  build is `third_party/optiscaler/RenoDX_ATTRIBUTION.txt`.
- **hhkbble**: the matched residual and its cube scaling (transfer mode 1), from a multi-pass
  pull request against the OptiScaler fork.
- **xenmods** ([DLSSNR-Cost-Scaler](https://github.com/xenmods/DLSSNR-Cost-Scaler), MIT): the
  native + edit technique (transfer mode 2). No code was copied.
- **maan** ([OpenDLSS-NR](https://github.com/maanHimself/OpenDLSS-NR), MIT): the network the layer
  runs (the Rust graph in `crates/network`, called by `crates/native`, with
  Rust PTX generators in `crates/ptx` and ported preprocess/composite shaders), and before that the history reset rule
  (`crates/protocol/src/history.rs`) and the pre-upscaler path's proxy encode and shoulder. The MIT
  text ships in the AppImage's `THIRD_PARTY_LICENSES.txt`, from `crates/network`.
- **OptiScaler and Dagherbou/OptiScaler_DLSSNR** (GPL-3.0): the pre-SR idea (running the model
  before the upscaler) and reading the game's exposure texture. Design only, no code.

`third_party/` and `LICENSE` ship inside the AppImage (`usr/share/doc/neural-forge/`), together
with `THIRD_PARTY_CRATES.md` (the statically linked Rust crates and their licences).

## What was previously taken clean-room (still accurate, unaffected by the above)

| Source | What's taken |
|---|---|
| [RenoDX](https://github.com/clshortfuse/renodx) (clshortfuse) — MIT | The color composition design: the two-branch luminance/headroom rule, the OkLab hue-correction step, and the reversible neutral-axis gamut compression. This is RenoDX's own DLSS 5 addon design, MIT-licensed, read and reimplemented directly from RenoDX's own public source. |
| Björn Ottosson ([bottosson.github.io/posts/oklab](https://bottosson.github.io/posts/oklab/)) | The OkLab conversion matrices, published as public reference constants. |
| Public domain / standard color science | sRGB transfer function, SMPTE ST.2084 (PQ) encode/decode, Hunt-Pointer-Estevez LMS conversion — textbook formulas, attributable to no one project. |
| Public domain / standard resampling literature | The Lanczos, Catmull-Rom, Mitchell-Netravali, and Kaiser-windowed-sinc kernels used for the supersampling downscale leg — implemented from their mathematical definitions. |

## What's still not taken

Since 0.1.80 the "native + edit" transfer mode is adopted (see the table above); its additive
rule and guard shape come from
[xenmods/DLSSNR-Cost-Scaler](https://github.com/xenmods/DLSSNR-Cost-Scaler), MIT, "no code is
copied", reached through DLSS5VKLayer's `dlssnr.hlsl`. The
NGX caller-identity spoof the 2.x helper carried (`crates/helper/src/spoof.rs`, removed in 3.0.0)
was an independent reimplementation of the same generic PE import-table-hook technique, not read
from DLSS5VKLayer's C++.

## License texts

This project's own code is AGPL-3.0-or-later — see [LICENSE](LICENSE). DLSS5VKLayer is
AGPL-3.0; adapting its composition strategy and confirming its transfer math directly
is why this project's license has to be AGPL-3.0 (upstream's own license requires it
for the derived code). RenoDX's MIT license applies to the design
this project's color composition math is independently derived from; xenmods'
DLSSNR-Cost-Scaler (MIT) is referenced above for provenance only, matching
DLSS5VKLayer's own attribution of it, and no code from it appears in this repository.
OpenDLSS-NR's source, taken into `crates/network` (the native backend, see above), is used and
changed under its MIT notice: its `LICENSE-MIT` and `NOTICE` ship with every build in
`THIRD_PARTY_LICENSES.txt`, and the same
license covers the documented design the history reset follows.

The Steam and report code adapted from DLSS5oneclick-forlinux (see above) is used under its MIT license:

```
MIT License

Copyright (c) 2026 Faisal Bahashwan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The adaptive sharpening ported from FidelityFX CAS (see above) is used under its MIT license:

```
Copyright (c) 2017-2019 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of
the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

The anti-cheat name rules adapted from DLSS-5-Master (see above) are used under its MIT license:

```
MIT License

Copyright (c) 2026 Liongooder

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Native host implementation

`crates/native` calls `crates/network` in Rust. Neither the C++ backend, volk nor
libstdc++ is linked by it. The host sources, headers and native-tool fetch are
retired. OpenDLSS-NR's MIT
notice, the notice for the transcribed Khronos declarations, and every linked
Rust crate's licence text ship as `usr/share/doc/neural-forge/THIRD_PARTY_LICENSES.txt`,
collected from the Rust sources at build time (`cargo xtask gen-third-party-crates --licences`).

glslang (BSD-3-Clause and others) rebuilds committed shader assets during development and is not part of any shipped binary.
SPIRV-Tools (Apache-2.0) and its matching SPIRV-Headers (MIT) validate those assets during development.
`cargo xtask fetch-spirv-tools` builds only the validator from checksum-pinned upstream sources;
neither dependency is linked into or shipped with Neural Forge.


`crates/amd-network` imports the accepted Rust RDNA 4 host, shaders, structural
tables and model preparation from the accepted RDNA 4 Rust reference. The original
MIT text stays in `LICENSE-MIT`; `UPSTREAM.md` identifies each transferred part.
The accepted frame owner and the original compute-blit shader provide the
finished-frame network and colour ingress on RADV's compute queues.
The shared Setup/CLI operation prepares its four packs from the user's own DLL
below Neural Forge's model directory. The layer selects this owner for RDNA 4/RADV
finished frames, with history reset every frame; manager card/game validation is
recorded separately from source integration in [the validation results](docs/MEASURED_RESULTS.md).


The NVX ownership border (`crates/network/src/launch.rs`) and setup compiler
integration (`crates/supervisor/src/nvk.rs`) adapt PengVIn commit
`33463871a163d6d53eb818ddc096ff6c3dc62b2e`, GPL-3.0-or-later, specifically
the Vulkan module owner and setup kernel compiler. Its licence and part-specific notice are
retained as `crates/network/LICENSE-GPL` and `NOTICE-PENGVIN` and included in
the generated application licence listing. The source-keyed kernel receipts
reuse the same reference's MIT native/kernels.rs. Normal builds embed PTX and
SPIR-V, while Setup or the first-start background worker on a binary-import device compiles cubins into
Neural Forge's data directory with the pinned compiler. No downloaded compiler
or NVIDIA DLL is shipped by the application. Driver/card proof remains separate
from source integration; see [the validation results](docs/MEASURED_RESULTS.md).
