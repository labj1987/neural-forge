# How Neural Forge works

This document follows a frame through Neural Forge 3.0, from the game's Vulkan calls to the picture
on screen. It covers the layer, the shared-memory channel, the two frame paths, the network the layer
runs, and what each stage costs. Every timing names the run it comes from.

Code paths are relative to the repository root. Measurements come from one machine (RTX 5070,
NVIDIA 615.71.09 or 615.78.08, GTA V Enhanced, DLSS Balanced, 2560x1440 unless noted, script mods
off); see [RUNNING_AND_MEASURING.md](RUNNING_AND_MEASURING.md) for how they were taken. Up to 2.0.10
the model ran in a separate Windows helper under Wine, through NVIDIA's NGX runtime; timings from that
time say so. How the network moved into the layer, and what it costs against NGX, is
[NATIVE_BACKEND.md](NATIVE_BACKEND.md).

## 1. The processes

```mermaid
flowchart LR
    subgraph game["Game process (Linux; Proton + vkd3d-proton for DX12 games)"]
        app["Game / vkd3d-proton / DXVK-NVAPI"]
        layer["Vulkan implicit layer<br/>libneural_forge_layer.so<br/>VK_LAYER_neuralforge_neural<br/>+ the network (crates/native)"]
        app --> layer --> driver["Vulkan driver: NVIDIA, NVK or RADV"]
    end
    model[("~/.local/share/neural-forge/model/full, model/small<br/>(extracted once from nvngx_dlssnr.dll)")]
    shm[("/tmp/neural-forge-$UID/shm.bin<br/>header + 4 frame regions")]
    gui["neural-forge (GUI)<br/>neural-forge-cli"]
    model --> layer
    layer <--> shm
    gui <--> shm
```

| Part | Crate | What it does |
|---|---|---|
| Vulkan layer, inside the game | `crates/layer` | Hooks device creation, command recording, `vkQueueSubmit` and `vkQueuePresentKHR`. Holds DLSS's input and runs the network on it before the upscaler; after the upscaler, captures frames, answers them with the network on a thread of its own (`preupscale/native_post.rs`) and composites the answer back. x86_64 only. |
| Network | `crates/native`, `crates/network` | Rust implementation of the OpenDLSS-NR graph and device owners, with GLSL and Rust-generated PTX kernels: loads the extracted weights, records the graph, runs it on the game's device. The native facade passed frozen-oracle comparison; see [the validation results](MEASURED_RESULTS.md) for game measurements. |
| GUI | `crates/gui` | Settings app (GPUI, through gpui-kit). Reads and writes live settings in shared memory, shows status, extracts the model. |
| CLI | `crates/cli` | `neural-forge-cli`: install, model extraction, `doctor`, profiles, and `shmctl` for live settings. |
| Supervisor | `crates/supervisor` | Library shared by GUI and CLI: paths, config, the channel's path, the model's extraction, installs the layer. |
| Protocol | `crates/protocol` | The shared-memory contract: header layout, regions, version, paths, saved settings, environment variable access. |
| Edit cache reference | `crates/cache-replay` | Developer tool, not shipped: the edit cache's reference (the algorithm its shaders mirror, 4.10) and `cache-replay`, its offline replay on a cache dump (4.9). The layer's tests compare the shaders with it. |

**One process.** NVIDIA ships the DLSS 5 Neural Rendering model only inside a Windows DLL
(`nvngx_dlssnr.dll`), and no Linux build of NGX's Feature 18 exists
([NATIVE_NGX_HELPER_DESIGN.md](NATIVE_NGX_HELPER_DESIGN.md)). Up to 2.0.10 the model therefore ran in
a Windows helper under Wine, with its own Vulkan device, and frames crossed through shared memory.
Since 3.0 the layer runs an open implementation of the same network (OpenDLSS-NR) on the weights
`extract-model` reads out of the DLL's resources. For the same input frame its answer is bit-exact
with NGX's ([NATIVE_BACKEND.md](NATIVE_BACKEND.md), 0.6). No NVIDIA code runs. `extract-model` writes each
network the DLL carries into its own directory (`model/full`, and `model/small` from build 310.9.16); the
`network` setting (v20) chooses which one the layer runs, the full one by default, and the layer switches
a running game over at its next hold (6, "Switching the network").

**Who loads the layer.** The layer is an implicit Vulkan layer. Its manifest
(`data/neural_forge_layer.json`) enables it only when `NEURAL_FORGE_ENABLE=1` is in the
environment, so only games with that launch option load it. Inside the game it admits NVIDIA and RDNA 4/RADV devices, and stays inert on
other devices, on a second copy of itself, and in excluded processes. With
`NEURAL_FORGE_TARGET_EXE` set (the supervisor writes the game's own executables whenever it switches
a game on: PHASE1.md, "Target ownership") only the processes it names are eligible, whatever their
name; without it, store launchers and their helpers (Ubisoft Connect, EA app, Battle.net, Epic, GOG
Galaxy, Riot, Rockstar), Wine's and Steam's own processes, crash reporters and gamescope never are
(`neural_forge_protocol::processes`). The first eligible process to present steadily takes a kernel
file lease on `shm.bin.owner`; others cannot attach. The lease follows presenting: a process that
has not presented for 10 s lets it go (and stops touching the channel, its model server included),
so a helper that claimed it cannot keep the game from claiming it.

## 2. Shared memory

One file, `/tmp/neural-forge-$UID/shm.bin`, mapped by the layer and the GUI (or CLI). It is under
`/tmp` because Steam's pressure-vessel container bind-mounts `/tmp` from the host. It carries the
live settings and status both ways, and the after-the-upscaler path's frames between the layer's
present hook and its model server thread. Layout (`crates/protocol/src/lib.rs`):

| Offset | Size | Content |
|---|---|---|
| 0 | 64 KiB (`HEADER_BYTES`) | `ShmHeader` (2128 bytes used) |
| 64 KiB | `MAX_FRAME` | slot 0 proxy: the frame the layer captured |
| + `MAX_FRAME` | `MAX_FRAME` | slot 0 answer: the model's output |
| + 2 `MAX_FRAME` | `MAX_FRAME` | slot 1 proxy |
| + 3 `MAX_FRAME` | `MAX_FRAME` | slot 1 answer |

`MAX_FRAME` is 7680 x 4320 x 8 bytes (an 8K frame at 8 bytes per pixel). The file is sparse; only
touched pages use memory. The before-the-upscaler path does not use the frame regions at all: its
frames never leave the GPU.

### The header

`ShmHeader` is `#[repr(C)]` and made only of `AtomicU32` fields (`crates/protocol/src/header.rs`).
Offsets are pinned by compile-time asserts; any change bumps `SHM_VERSION`. Groups:

- **Identity:** `magic` (`NFR1`), `version` (`SHM_VERSION`).
- **Handshake, slot 0:** `seq_req`, `seq_resp`, `width`, `height`, `proxy_format`, `seq_ok`,
  `answered_w`/`answered_h` (the size the model server answered, so an answer for another
  swapchain or an old size is refused), `seq_eval` (v11).
- **Handshake, slot 1 (v3):** `seq_req_b`, `seq_resp_b`, `width_b`, `height_b`, `proxy_format_b`.
- **Liveness:** `server_heartbeat`, `layer_heartbeat`, `quit`.
- **Change counters:** `control_seq` (any setting changed), `tuning_seq`: the settings' sequence
  lock. A preset, a profile, Reset or a saved setting is written as one unit
  (`ShmHeader::write_settings`: `tuning_seq` odd while the values change, even after), so no
  reader sees half of one; 0 means nothing has configured the header yet. The GUI and the CLI
  wait for a writer (`global_tuning`, `hud_settings`; one left odd for 50 ms has died, and the
  values are read as they stand). The game's threads never wait (`pass_tunings`, `mask_settings`,
  `placements`, `hud_settings_for_frame`): a read that finds no whole copy within about a
  millisecond uses the last whole one its process read of that header, the settings before the
  write (the defaults when it has none). Nor do they wait to write: the saved settings a layer applies
  to a fresh header (`persist::apply_saved`) and a capture's outcome (`capture::publish_without_waiting`,
  under `capture_result_seq`) are written at once when the section is free within about a millisecond,
  and otherwise by the process's writer thread (`deferred`), in the order they were handed to it; only
  that thread waits for a writer, and takes over one left odd for 50 ms.
- **Model settings:** `enabled`, `style`, `auto_mask`, intensity, local tone, local structure,
  skin structure, `model_interval` (v6), `passes` and `pass[10]` (v19), `network` (v20,
  `enums::network`: 0 the full network, 1 the small one), `preupscale_scale` and `pass_scale[10]` (v21:
  the model resolution before the upscaler, a scale of DLSS's input size, and each pass's own, used where
  its `overrides` has `pass_override::SCALE`; NATIVE_BACKEND.md, "Model resolution before the upscaler"), and the colour of the
  edit (v21 too: `edit_saturation`, `edit_contrast`, `edit_detail`, `edit_gamut_guard`, `edit_dither`,
  `edit_lut_strength`, `edit_lut_adapt`, `edit_lut_seq`, the reload counter for `config.ini`'s `edit_lut` file,
  and `pass_colour[10]`, each pass's own three scales; NATIVE_BACKEND.md, "The colour of the edit"), then
  where the model runs and the HUD at present (v21 too, appended at 2280): `placement` (2280,
  `enums::placement`: 0 auto, 1 before, 2 upscaled, 3 present), `pass_placement[10]` (2284, each pass's own,
  used where its `overrides` has `pass_override::PLACEMENT`, 1024), `hud_detect` (2324, default 1),
  `hud_region_count` (2328) and `hud_region[8]` (2332, 24 bytes each: f32 bits of x, y, w, h in 0-1 of the
  frame, `mode` (`enums::hud_mode`: 0 keep, 1 soften), f32 bits of the soften strength), then what the network
  sees before the upscaler (v22): `preupscale_brightness` (2524, f32 bits, 0.25-4, default 1) and
  `preupscale_exposure` (2528, `enums::exposure_source`: 0 game, 1 auto; NATIVE_BACKEND.md, "Brightness before
  the upscaler"), and the network's GPU milliseconds on its last hold (`preupscale_network_gpu_ms_bits`,
  2532, f32 bits, written by the layer for the Status tab's graph), then the protections of each pass's result
  against its input (v23, f32 bits, 0-1, default 0): `edit_hue_protection` (2536), `edit_neutral_protection`
  (2540), `edit_shadow_protection` (2544) and `edit_highlight_protection` (2548; NATIVE_BACKEND.md, "The colour of
  the edit"); then whose settings the header holds (v24): `settings_game` (2552: 0 all games, else the game's
  scope, `games::GameKey::scope`: its Steam app id, or 2^31 plus 31 bits of an FNV-1a hash of its executable's
  name), written with the settings in one unit, and `running_game` (2556, the scope of the game whose layer
  started the latest session on the channel, 0 before one has; 7.3), then the sharpening of the finished frame (f32 bits): `sharpen_cas` (2560, 0-1, default 0),
  `clarity_strength` (2564, 0-2, default 0), `clarity_radius` (2568, 2-64, default 16), `clarity_midtones` (2572,
  0-1, default 0.5) and `clarity_edges` (2576, 0-1, default 0.5; `crate::sharpen`, USER_GUIDE.md, "Sharpening");
  the header ends at 2580. `config.ini` holds the regions as text (`set_hud_regions=x,y,w,h[,keep|soften[,strength]];...`,
  `persist::HUD_REGIONS`), the one setting that is not a number. NATIVE_BACKEND.md, "Where the model runs"
  and "The HUD at present".
- **Composition settings (after-the-upscaler path):** transfer and colour strength, max ratio,
  transfer mode, white point fields, `working_scale`, compare and debug views, `reversible_mode`,
  `apply_model`, `hold_frame`, `ghost_guard` (v4), colour trust and ratio smoothing (v5).
  `composition_bypass` stays in the header (append-only) but nothing reads it.
- **Model server status:** `server_state`, `model_up`, frame counter, upload/eval/readback ms,
  `server_busy_us` (v10).
- **Layer status:** attached, frame counter, size, format, `layer_ms`, measured white, GPU
  capture/compose ms (v8), `layer_reason` (the native network's status line), `game_name`.
- **Captures (v18):** `capture_request` (`(id << 16) | frames`, written only through
  `neural_forge_protocol::capture::request`), `capture_next_id`, `capture_cancel`, and the
  sequence-locked capture result the layer publishes: request id, state (running, written, failed,
  cancelled), reason, pairs written and composed, the files' paths (5.7).
- **Pre-upscaler status (v9):** `preupscale_state` (`enums::preupscale_state`: off, waiting for DLSS
  input, holding before the upscaler, after DLSS or both, and DLSS identified but every frame refused),
  `preupscale_width`/`height`, `preupscale_hold_ms`, `preupscale_misses`, `native_running` (v13), and
  `preupscale_reason` (v25, 2580: why no hold ran while DLSS is identified, the last refusal of either hold;
  empty in every other state).
- **Device loss (v16):** `device_lost_at`.
- **Edit cache (v17):** `preupscale_dump_request` (cleared by `init_defaults` and when a game's layer
  starts a session on the channel, so a request left for an earlier game never fires on the next),
  `cache_refresh_holds`, `cache_cached_holds`, `cache_rejected`, `cache_gpu_ms_bits`.
- **HDR status:** `hdr_detected` (the swapchain's `enums::hdr_kind`) and `hdr_active` (`PQ10` while an
  HDR10 swapchain takes the HDR path on the finished frame), written by the layer at each present and read
  by the status's `swapchain_hdr` line.
- **Reserved, read by nothing:** `format`, `hdr_encode`, `hdr_mode`.

### The handshake (after the upscaler)

The layer writes the proxy bytes (or has the GPU write them into the imported region), stores
`width`, `height` and `proxy_format`, then bumps `seq_req`. The model server
(`preupscale::native_post::PostServer`, a thread in the game's process) sees `seq_req` change, runs
the network on the frame, writes the answer region, stores `answered_w/h`, `server_busy_us`, and
`seq_eval` if the network actually ran, then stores `seq_resp = seq_req`. The layer polls
`seq_resp`. If the network is not ready (loading, building for a new size, in use by the pre-upscaler
hold), the server copies the proxy into the answer region and does not update `seq_eval`: an
**echo**.

The GUI and CLI refuse a header of another `version` instead of re-initialising it, and say which
versions disagree. The layer applies the saved settings (`config.ini`) when it creates the header.
Every process that opens the channel classifies, sizes and initialises it under the file's own
`flock` (`mapping::with_init_lock`), and `init_defaults` stores the magic last, so two openers of a
new file never both initialise it and none reads a header still being written. Diagnostics (`doctor`,
the report, `shmctl status`) only look: `mapping::open_existing` maps an existing channel privately
and read-only in effect, and creates nothing. Only the runtime directory itself
(`/tmp/neural-forge-$UID`) is ever tightened to 0700; a custom channel path's directory must already
be private.

### Protocol versions

| Version | Change | Shipped in |
|---|---|---|
| 1 | First layout | 0.1.0 |
| 2 | BGRA8 kept apart from RGBA8, a layer-side motion region | 0.1.31 (2026-09-11) |
| 3 | Second independent request/response slot ([PROTOCOL_V3_DESIGN.md](PROTOCOL_V3_DESIGN.md)) | 0.1.59 |
| 4 | `ghost_guard` | 0.1.78 |
| 5 | Colour trust, ratio smoothing | 0.1.80 |
| 6 | `model_interval` | 0.1.83 |
| 7 | Layer-side motion region and its fields removed (motion moved into the helper) | 0.1.93 |
| 8 | Layer GPU timestamps | 1.1.0 |
| 9 | Pre-upscaler status fields | 2.0.0 |
| 10 | `helper_busy_us` | 2.0.0 |
| 11 | `seq_eval` (model answer vs echo) | 2.0.0 |
| 12 | `preset` and `sharpness` removed (the 310.8 model never reads them) | 3.0.0 |
| 13 | `native_running` (the layer runs the model itself) | 3.0.0 |
| 14 | `scaling_downscaler` removed (nothing read it) | 3.0.0 |
| 15 | The helper's fields removed (passes, motion, rebuild spacing, VRAM and feature counts, its reason string, the DMA-BUF exchange); `helper_*` renamed `server_*` | 3.0.0 |
| 16 | `device_lost_at` (Unix seconds of the session's `VK_ERROR_DEVICE_LOST`, 0 when none) | 3.2.0 |
| 17 | `preupscale_dump_request`; the edit cache's `cache_refresh_holds`, `cache_cached_holds`, `cache_rejected`, `cache_gpu_ms_bits` | 3.3.0 |
| 18 | `capture_request` carries a request id; `capture_next_id`, `capture_cancel` and the capture result (state, reason, counts, paths) appended | 3.4.0 |
| 19 | `passes` and `pass[10]` (each pass's overrides of the Model tab's values: `overrides` bits and their values) appended | 3.6.0 |
| 20 | `network` (which extracted network the layer runs) and the control mask's rules (`mask_sky`, `mask_sky_margin`, `mask_dark*`, `mask_motion*`) appended | 3.7.0 |
| 21 | `preupscale_scale` (the model resolution before the upscaler) and `pass_scale[10]` (each pass's own, with the new `SCALE` override bit) appended; then the colour of the edit (`edit_saturation`, `edit_contrast`, `edit_detail`, `edit_gamut_guard`, `edit_dither`, `edit_lut_strength`, `edit_lut_adapt`, `edit_lut_seq`) and `pass_colour[10]` (override bits `EDIT_SATURATION` 128, `EDIT_CONTRAST` 256, `EDIT_DETAIL` 512); then `placement`, `pass_placement[10]` (override bit `PLACEMENT` 1024), `hud_detect`, `hud_region_count` and `hud_region[8]` | 3.8.0 |
| 22 | `preupscale_brightness` and `preupscale_exposure` (what the network sees before the upscaler: its brightness and where the exposure comes from) and `preupscale_network_gpu_ms` (the network's GPU time on its last hold) appended | 3.8.10 |
| 23 | `edit_hue_protection`, `edit_neutral_protection`, `edit_shadow_protection` and `edit_highlight_protection` (the Oklab protections of each pass's result against its input) appended | 3.10.0 |
| 24 | `settings_game` (whose settings the header holds: all games or one game's) and `running_game` (the game whose layer holds the channel), then `sharpen_cas`, `clarity_strength`, `clarity_radius`, `clarity_midtones` and `clarity_edges` (the sharpening of the finished frame: FidelityFX CAS and Clarity) appended | 3.12.0 |
| 25 | `preupscale_reason` (why no hold ran while DLSS's input is identified; `preupscale_state` 5, `IDENTIFIED`) appended | 3.14.0 |
| 26 | `hdr_verdict` (what the game's swapchain gives the display: HDR10, SDR and why) appended | 4.0.0 |
| 27 | `ngx_records` and `ngx_matched` (the NGX wrapper ring's counters) appended | 4.0.0 |
| 28 | `second_gpu_present` (the second GPU shows the frame itself) and the layer's line about it appended | 4.7.0 |
| 29 | `frame_width` and `frame_height` (the presented frame's own size, beside `layer_width`/`layer_height`, the raster the model is shown) appended | 4.7.0 |
| 30 | The After DLSS / finished frame settings group (`after_passes`, `after_scale`, `after_overrides` and its values) and `settings_group` (which group the current placement uses) appended | 4.7.0 |
| 31 | Finished-frame GPU timestamp duration and worker thread CPU time appended (`server_gpu_ms`, `server_cpu_ms` in `shmctl status`) | development |

Sources: `SHM_VERSION`'s doc comment, CHANGELOG.md, git log. Versions 9-11 all landed during
the 2.0 work; 2.0.0 ships 11, 3.0.0 ships 15, 3.2.0 ships 16, 3.3.0 ships 17, 3.4.0 ships 18, 3.6.0 ships 19, 3.7.0 ships 20, 3.8.0 ships 21.

## 3. Which path a frame takes

```mermaid
flowchart TD
    start["Game submits work / presents"] --> mode{"NEURAL_FORGE_PREUPSCALE=off?"}
    mode -- yes --> none["No network loaded:<br/>frames presented untouched"]
    mode -- "no (default: model)" --> nvx{"Device has<br/>VK_NVX_image_view_handle?"}
    nvx -- no --> post
    nvx -- yes --> dlss{"NGX's record of a DLSS SR evaluate<br/>and a submit carries it?"}
    dlss -- "no (no DLSS, no Neural Forge Proton)" --> post
    dlss -- yes --> pre["Before the upscaler:<br/>hold the DLSS submit"]
    pre --> handback{"No frame held for 30 s<br/>while DLSS launches,<br/>or no DLSS for 5 min?"}
    handback -- yes --> post
```

The mode is read once per process from the environment (`preupscale::mode`). With `off` the native
backend is not created (`lib.rs`, `native`), so there is no model server and the after-the-upscaler path
presents every frame untouched (logged once, `[native] NEURAL_FORGE_PREUPSCALE=off`); the model on the
finished frame is the `present` placement, in model mode. With `off`, the
hooked-command list, the resolved entry points and every hot path are exactly 1.1.0's; tests
(`lib.rs::probe_command_tests`) and the smoke test's `off` pass guard that. A device without NVX
never gets the tracking either.

Once a device has held a DLSS submit, the after-the-upscaler compose stays off for that device until the
hand-back (`preupscale::hand_back_at`, 4.7): 30 s after the last held frame while DLSS's evaluates go on being
submitted (`preupscale::HAND_BACK`: inputs not identified, every frame refused), 5 minutes
after it while the game sends DLSS nothing at all (`PAUSE_HAND_BACK`). Loading screens and pause menus, where DLSS
does not run, are presented untouched instead of switching paths (see [LESSONS.md](LESSONS.md), "The stuck NGX
feature").

On a queue shared with the application, finished-frame capture, network submission and composition
stay on the GPU. The model worker publishes its answer after submission; completion and command-buffer
retirement remain on that worker. The present hook only polls older resource fences and skips a frame
when its slot is busy. It never waits for GPU completion. On the same queue, opening memory barriers
order the stages; different queues retain their binary semaphore dependencies. Resident NVIDIA frames
keep the normal proxy encode, scene-cut decisions, history and seeds. Timestamp query readback stays
off the shared present thread: even a query without `WAIT` can flush later work in a driver.

## 4. Before the upscaler (2.0)

`crates/layer/src/preupscale.rs`, `crates/layer/src/preupscale/hdr.rs`,
`crates/layer/shaders/preupscale_{encode,decode,exposure}.comp`. The full design record, with every
experiment, is [PRE_UPSCALER_DESIGN.md](PRE_UPSCALER_DESIGN.md).

### 4.1 What DLSS looks like from a Vulkan layer

Under Proton, a DX12 game's DLSS goes through vkd3d-proton and DXVK-NVAPI and reaches Vulkan as
CUDA kernels: `vkCmdCuLaunchKernelNVX`, on image views registered with
`vkGetImageViewHandleNVX` / `vkGetImageViewHandle64NVX` / `vkGetImageViewAddressNVX`. The probe
([PRE_UPSCALER_PROBE.md](PRE_UPSCALER_PROBE.md)) found, in GTA V Enhanced:

- DLSS's inputs are registered once and stay stable: colour (render size, `R16G16B16A16_SFLOAT`,
  storage, scene-linear HDR), depth (`D32_SFLOAT_S8_UINT`), motion vectors (`R16G16_SFLOAT`), and
  a 1x1 `R16_SFLOAT` exposure value.
- One DLSS evaluation per frame: 14 launches in one command buffer, in one submit on the
  present queue, about 5 submits before the present.
- In 9006 of 9006 launch-bearing command buffers, nothing touches the colour input before the
  first launch, and it is in `GENERAL` layout. So it is final when that submit starts, and the
  layer can work **at the submit**, without touching the game's command buffers.

### 4.2 Tracking (always on, in model mode, on NVX devices)

- `vkCreateImage` / `vkCreateImageView`: the layer records extent, format and usage.
- The NVX registration calls: the layer records every registered view and the handle or address
  it got back.
- `vkCreateCuFunctionNVX` / `vkDestroyCuFunctionNVX`: the layer records each kernel's name, for the probes' lines
  only.
- `vkCmdCuLaunchKernelNVX`: marks the command buffer as launch-bearing (also through
  `vkCmdExecuteCommands`). When the launch's parameters use CUDA's "extra" buffer form (vkd3d-proton's, and NGX's
  own in Vulkan games), the layer reads that parameter buffer (never writes it; at most 4 KiB) and notes which
  registered handles appear among its 8-byte words: that is how a buffer is matched to NGX's record of its evaluate
  (4.3).
- Image barriers on the watched images, committed in submission order, so the layer knows their
  layout at a submit. Watched are DLSS's inputs, every depth image at the depth's extent and every
  image of the colour input's extent and format (still while nothing is identified, so a game handing
  DLSS several images in turn has a layout for each). A new identification keeps what was recorded on
  an image watched before and after it, and drops the rest.

On a device with NVX but no DLSS, the per-command-buffer and per-submit hooks cost one atomic
read.

### 4.3 Identification: NGX's records

Everything about DLSS's evaluates comes from the records Neural Forge's NGX wrapper writes in a Neural Forge Proton
(`ngx_ring.rs`, [PROTON_NGX.md](PROTON_NGX.md)): which images are the colour input, depth, motion vectors, output and
exposure image, the camera jitter, the motion vectors' units (`MV.Scale`), the game's reset, and whether the feature is
Ray Reconstruction. Nothing is inferred from DLSS's kernels; until 4.0 it was (the rules are history in
PRE_UPSCALER_DESIGN.md and LESSONS.md).

- **Which buffer is an evaluate's.** The wrapper writes a record before NVIDIA's `EvaluateFeature` runs and an end
  record after it returns. A command buffer belongs to an evaluate when one of its launches names the evaluate's colour
  input between the two; its later launches up to the end are the evaluate's. A launch naming the colour input after
  the end (DLSS Frame Generation reading the frame) belongs to none, and a launch whose parameters cannot be read is
  matched to nothing.
- **The identification** (at every launch-bearing submit, `Tracker::refresh`): the newest Super Resolution evaluate
  whose colour input, depth and motion vectors are images of the device. A new colour shape, other motion vectors or
  another exposure image is a new identification; another colour image of the same shape (a game handing DLSS its
  input in one of several images) or another depth image is not, and each buffer is held with its own evaluate's
  images.
- **DLSS Ray Reconstruction** (NGX's feature 13) is never held before the upscaler: its input is the noisy ray-traced
  frame. While the newest evaluate is Ray Reconstruction's nothing is identified, and the model runs right after DLSS's
  output (the hold after DLSS, NATIVE_BACKEND.md, "Where the model runs") where the placement allows it, else the post
  path runs it after the upscaler.
- **DLSS's output** for the hold after DLSS: the record's output image, and as many writes of it as the last evaluate
  that ended had between its record and its end; the hold goes after that many.
- **Exposure input:** the record's `ExposureTexture`; without one the exposure is measured from the frame (4.6).
- With DLAA the model works on the full output-size frame every frame. The hold, encode and decode do not depend on the
  size.
- Without records (no wrapper, `NEURAL_FORGE_NGX_RING=off`) nothing is held before or after DLSS; as soon as CUDA
  launches run without a ring the log and the status say the game is not on the Neural Forge Proton.
- While any device of the process holds, the post-upscaler compose stays off on every device
  (`preupscale::post_off_by_any_device`), so a game whose DLSS runs on a device without the
  swapchain does not get the model twice; unless every pass is placed at present
  (`preupscale::post_serves`: the `present` placement, or Ray Reconstruction without a hold after
  DLSS), when the holds stand down and the post path serves.

The submit on which the inputs are (re)identified is not held: their layouts are not known yet.
The next one is.

### 4.4 Which submits are held (frame generation)

DLSS Frame Generation also runs as CUDA kernels, in two more command buffers per real frame on
another queue. Only a buffer carrying a Super Resolution evaluate (`LaunchRefs::sr`, 4.3) is held; every other
launch-bearing buffer (DLSS Frame Generation's, Ray Reconstruction's, launches no record names) is forwarded
untouched.

Before this rule, the layer held FG's submits too and ran the model three times per real frame,
twice on the wrong input: 22.4 real / 67.1 shown fps. After it: 53.0 / 159
(PRE_UPSCALER_DESIGN.md, "DLSS Frame Generation").

### 4.5 The hold, step by step

```mermaid
sequenceDiagram
    participant G as Game thread (vkd3d submit)
    participant L as Layer
    participant Q as Game's GPU queue
    G->>L: vkQueueSubmit (batch containing the DLSS buffer)
    L->>L: wait (bounded) for the previous hold's W fence
    L->>Q: head: game buffers before the DLSS buffer (wait semaphores)
    L->>Q: C: barrier, copy exposure, encode colour -> RGBA16F, copy motion vectors, scene-cut thumbnail
    L->>Q: N: preprocess, the network's recorded graph, composite (history, jitter)
    L->>Q: W: decode over the colour input, barrier
    L->>Q: tail: DLSS buffer onward (signal semaphores, fence)
    Q-->>G: DLSS upscales the enhanced frame
```

1. **Split the submit** (`plan`, `submit_around`). The call is re-issued through the next layer as:
   the batches before the DLSS batch, plus the DLSS batch's buffers before the DLSS buffer with the
   batch's wait semaphores; the layer's batches `C`, `N` and `W` (`C` carrying those wait semaphores
   when the DLSS buffer was first, stage masks widened to `ALL_COMMANDS`); then the DLSS buffer onward
   with the batch's signal semaphores, the later batches, and the application's fence. Nothing is
   injected into a game command buffer. The module comment of `preupscale.rs` has the
   dependency-chain argument; each of `C`, `N`, `W` opens with a barrier from
   `ALL_COMMANDS/MEMORY_WRITE` to what it reads.
2. **Capture and encode** (`C`): copy the exposure texel into a small buffer (or, with no readable
   exposure image, measure it from the colour input: the auto-exposure, 4.6); the encode compute
   shader reads the colour input through a storage view and writes the layer's padded `RGBA16F`
   image; DLSS's motion vectors are copied beside it for the history. An odd width or height is
   padded by repeating the last column or row. After the encode the scene-cut detector
   (`preupscale/scene_cut.rs`) takes a luma thumbnail of the encoded image (the mean of each 8x8 block)
   and compares it with the previous hold's; a mean absolute difference of 40 of 255 or more after a
   comparison under it marks the frame as a cut in the native pass's state buffer.
3. **The network** (`N`, `preupscale/native.rs`): `native_preprocess.comp` builds the network's input
   lanes from the encoded frame, the previous answer reprojected with the motion vectors and the
   camera jitter (NGX's record of the evaluate), and the Model tab's settings; the graph
   recorded for this extent runs the network; `native_composite.comp` applies the style operator and
   intensity and keeps the answer as the next frame's history. The history is reset after a frame
   that went to DLSS untouched, after 500 ms without a frame, on another extent, after a frame
   whose exposure was unusable, or on a scene cut (the frame `C` marked; read by both shaders on the
   same frame, for every pass; a cut on a cached hold resets the next network frame instead), when the
   exposure the encode used changed by more than a stop since the previous network frame (both shaders,
   the same frame), and when the game resets DLSS's history (the record's `Reset`).
4. **Write back and decode** (`W`): the decode shader inverts the encode and writes the colour input
   in place, cropping the padding, keeping the original pixel (all three channels, so no hue turns)
   where the encoded input's peak channel was clamped and keeping the original alpha; a closing
   barrier makes it visible to DLSS.
5. **Forward the tail.** DLSS runs on the enhanced input.

There is no CPU wait inside the hold: the only wait is the next hold's bounded wait for this hold's
`W` fence, which covers `C` and `N` too (same queue, submitted before it). When a submit after `C`
fails, an empty buffer is submitted with that fence instead, so the next hold still waits for what
went before it records those buffers again. One network frame is in flight at a time, and the
after-the-upscaler path does not take the network while that fence is unsignalled (nor the
pre-upscaler path while a timed-out after-the-upscaler frame's is). The native hold's encode stays in
the layer's image: nothing is copied into slot 0, the after-the-upscaler path's.

**Inside DLSS's command buffer** (`preupscale/inline.rs`). Some games record their frame and DLSS
in one command buffer (Crimson Desert), so there is no submit to split. There the layer records the
whole hold into DLSS's buffer as it is recorded, at the evaluate's first launch naming the colour input (or right
after the evaluate's last write of its output for the passes placed after DLSS): the colour input (and its motion vectors, exposure and
depth) copied to staging images, the same `C`/`N`/`W` as the split hold with the network's graph
recorded straight into the buffer, the staging image copied back, and the application's compute
state (pipeline, descriptor sets or descriptor-buffer offsets, push constants) bound again
(`preupscale/restore.rs`), since vkd3d-proton does not bind it again itself. A push for graphics stages
only that came after a kept push reaching those stages over the same bytes is replayed after it, so a
draw after DLSS reads the application's newer values. Nothing waits on the host
and nothing runs on another queue; DLSS continues on the enhanced input in the same buffer. Per-hold
data the split hold writes from the host is written in the buffer; a guard dispatch checks on the GPU
that the hold recorded before ran right before, and otherwise drops the history and the edit cache's
stored edit, so buffers recorded ahead, recorded again or never submitted cost a history, never a wrong
frame; nothing those holds use is rewritten or rebuilt while one may still run. The network's launches
there are separated by barriers instead of counter chaining (chaining faulted the GPU in Black Myth:
Wukong; NATIVE_BACKEND.md, Phase 4b). Nothing is recorded into a secondary command buffer, into a buffer
of a pool of another queue family than DLSS's graphics one (`vkCreateCommandPool` tells the family),
into one recorded for simultaneous use or whose compute state cannot be put back, or while the model is
switched off; a slot is free again (and its hold's timestamps and counters read) only once its buffer is
re-recorded, reset or freed or its pool reset or destroyed. PRE_UPSCALER_DESIGN.md, "The hold inside
DLSS's command buffer", has the details.

### 4.6 The HDR encode and decode

The model treats its input as a display-referred picture in [0, 1] and clamps its output there,
whatever NGX's `Hdr`/`SDR`/`AutoExposure` flags say (E1b found them to make no difference). So
the layer encodes DLSS's scene-linear input before sending it, and inverts that on the answer
(`preupscale/hdr.rs`):

```
e     = the game's 1x1 R16_SFLOAT exposure value (read on the GPU every frame),
        else, or once it read over 1,000 or kept jumping by over 32x between holds,
        measured from the frame (auto-exposure, below)
v     = max(scene, 0) * e / W                     W = paper white, default 3
y     = v                                          v <= 0.75
        0.75 + 0.25 * (1 - exp(-5.770780 * (v - 0.75)))   above, per channel
input = sRGB_OETF(y),  alpha = 1
```

```
y      = min(sRGB_EOTF(answer), 1 - 1e-4)            a NaN answer as 0
v      = y                                         y < 0.75
         0.75 - ln(1 - (y - 0.75) / 0.25) / 5.770780        above
scene' = min(v * W / e, 65504)     (the original pixel kept where the encoded peak channel was >= 0.999; alpha kept)
```

The shoulder and sRGB step follow OpenDLSS-NR's documented proxy; the exposure multiply, the
paper white of 3 and the inverse are this project's, chosen by measurement (PRE_UPSCALER_DESIGN.md,
"E1b"). Precision on lavapipe: the round trip is within about 2.6e-3 relative where the encoded
value is at most 0.9.

**Auto-exposure** (`shaders/preupscale_exposure.comp`, `hdr::AutoExposure`; PRE_UPSCALER_DESIGN.md,
"Auto-exposure when the game gives DLSS none (RE Requiem)"). When DLSS's inputs have no readable
1x1 exposure image, the capture measures `e` from the colour input before the encode: a 256-bin
histogram of log2 Rec.709 luma over every other pixel in each direction (NaN/Inf skipped, black
skipped), the trimmed (1% each end) mean log2 luma, `target = log2(0.6) - mean`, and 5% per frame
towards the target in log2 space, kept in a small host-visible state buffer (reset when the
identification changes). The result is written as a half into the same exposure buffer the game's
texel would be copied into, so the encode and the decode of a hold use the very same `e`. The key
0.6 is calibrated on GTA V's own exposure (within -21% / +27% of it on both E1b dumps). The source
is logged once per identification: `[preupscale] exposure: the game's 1x1 R16F` or `[preupscale]
exposure: measured from the frame (auto)`, and the 300-hold summary ends with `exposure median=...
(auto|game)`. Where the game gives an exposure the auto-exposure runs too, writing only its state
(`relative` 2, `hdr::AutoUse::Observe`): `Session::check_exposure` compares the frame's measured target with
the game's `e`, and when the game's puts the frame more than 5 stops below the key while the frame as given is
within 3 stops of it, on every hold for 2.5 s of the holds' clock (and 30 holds at least; a hold under 4 stops,
or a gap of over 500 ms, starts the run over) with the game's `e` held within half a stop meanwhile, the colour
input is taken for one the game already exposed (Clair Obscur: Expedition 33, #51): that identification's holds
measure `e` from the frame, not bounded by the game's (`[preupscale] the colour input looks pre-exposed: ...`).
The game's texel is still copied in and kept in the exposure buffer's high half (`relative` 3,
`hdr::AutoUse::Beside`), and the same run the other way (under 4 stops, or the frame as given more than 3 stops
from the key, for 2.5 s; a hold past 5 stops starts it over) hands the frame back to the game's `e` (`... no
longer looks pre-exposed: ...`). Each direction is logged at most once a minute, the changes left out counted.
The steadiness is what tells a scene-referred game whose eye adaptation lags (GTA V walking from daylight, `e`
0.15, into a tunnel of luma 0.1: as far below for a second or so) from a pre-exposed one: its `e` moves.

### 4.7 Failures and the hand-back

- **The network not ready** (still loading, building for a new extent, a failed build, no model
  extracted, a device without the network's features): the hold forwards the DLSS submit untouched
  and counts a miss; the Status tab's placement line ends with the layer's status line ("native
  network running" or "... not running: <why>"). Failed builds are retried after 0.5, 1 and 2 s, the
  4th attempt closes and reopens the network, then every 30 s (`neural_forge_protocol::rebuild`).
- **Counter-chain timeout:** the graph is rebuilt with barriers and the history reset.
- **Hand-back.** Once a device has held, the after-the-upscaler path stays off on it until the hand-back
  (`preupscale::hand_back_at`), counted from the last held frame (`Session::last_hold`): 30 s (`HAND_BACK`) while
  DLSS's evaluates go on being submitted with no frame held, held or not (`Tracker::observe`, `note_sr_launch`):
  inputs not identified, every frame refused (counted from the start of that run of evaluates when it began later, so a resume
  is not one); else 5 minutes (`PAUSE_HAND_BACK`): a game that stops calling DLSS altogether is in a pause menu or a
  loading screen, whose picture (Cyberpunk 2077: the last frame under the menu) already carries the edit. Only then
  is the status `PAUSED` (6) (`Session::status_at`: no Super Resolution launch within `RECENT`); while DLSS launches
  it is `IDENTIFIED` with the reason, or `WAITING`. Loading screens and menus are presented untouched, and the
  network is not rebuilt at the output size and back (#49).
- **Nothing freed under a frame in flight.** The loader thread closes the network or frees a build only while no
  frame that used it may still run (`native::Claims::in_flight`, checked under the loader's lock right before):
  no hold recorded into DLSS's buffers, no split hold whose fence is pending or whose work no fence covers (until
  `FENCE_WAIT_TIMEOUT` after its submit), no after-the-upscaler frame running or stalled with its fence unsignalled.
  The VRAM guard's idle step (`LoaderState::apply_idle_step`) also needs both paths quiet (`Claims::unused`, as for
  lending the network to another device): a frame whose 5 s wait timed out can still run after `IDLE_STEP`, and
  closing the network under it is a copy-engine read of freed memory (Xid 31, #59). While a step down is pending and
  other holds may still run, no hold takes the build (`Loader::ready_sizes`), so holds that keep coming cannot keep
  the step from being applied.
- **A pending rebuild yields to a path on the current build.** When one path takes the current build while the
  other path's request for another set of sizes waits for the loader thread, the request is dropped
  (`LoaderState::want_sizes`), so the thread never frees a build under a frame just recorded with it.

### 4.8 Timings, 1440p Balanced (render 1485x836, padded 1486x836)

From NATIVE_BACKEND.md (1.4, Phase 3):

| Stage | ms |
|---|---|
| Hold, CPU time the DLSS submit is held | 0.08 |
| `N` on the GPU (preprocess, network, composite), median per 300 holds | 6.46-6.66 |
| the network alone on the idle GPU | 5.50 |
| `W` on the GPU | 0.11-0.12 |

At 4K Balanced (render 2228x1253) the network alone takes 10.7 ms on the idle GPU and 18.8-19.5 ms in
game (likely VRAM-bound). For comparison, 2.0's hold through the helper held the submit for about
10.2 ms of CPU time (3.6-4.4 ms of it draining the game's queue, 5.9-6.1 ms the helper's round
trip; PRE_UPSCALER_DESIGN.md, "Hand-off latency").

### 4.9 Depth, and the pre-upscaler cache dump

**Depth.** With the edit cache on, every native hold copies DLSS's depth into a device-local buffer of
the layer's at the render extent (`native::DepthCopy`), as the first command of `C`, timed alone
(`depth_copy_gpu_ms` in the `[preupscale]` summary line); with it off nothing of depth is copied. Which
depth (`Tracker::hold_depth`): for the split hold, the source of a copy the launch buffer makes into the
one the input launch names before the launch (`vkCmdCopyImage`/`vkCmdCopyImage2` into a watched image are
tracked per buffer, `Tracker::copy_source`); else the named one, where its layout is known and the launch
buffer does not write it before the launch; else a depth image the launch buffer synchronizes reads of
before the launch (the frame's depth it copies into DLSS's own, as far as barriers tell); else the named
one; else the identified one. The split hold reads the motion vectors and the exposure image the same
way: the source of the launch buffer's copy into the named one before the launch, of the same shape,
else the named one. A depth/stencil image after a barrier on one of its aspects only is not copied until
a barrier on both says where they are, and the split hold copies only from the layouts
`depth_copy_layout` takes, as the hold inside DLSS's buffer. GTA V Enhanced
alternates two depth images frame by frame and copies the frame's one into a ring of three that
DLSS reads, inside the launch buffer, and its motion vectors (one image) likewise into a ring of three,
with no barrier on the rings' images there: the identified image held the previous frame's depth on every
other hold, and the ring's image is written after the hold. Once the rings' layouts were known from
earlier frames, 4.0's split hold read the named ring images, three frames old, and the edit cache
rejected all of a cached hold's history (2026-11-11). The split hold copies the chosen
image's depth aspect; the hold inside DLSS's buffer copies it into its staging buffer there (in a
layout `depth_copy_layout` takes) and its `C`, in the same buffer, copies that over. The texels stay raw, tagged
with the game's format: 4 bytes (D32, D24 with its top byte, depth handed over as R32), or 2 for D16.
A barrier on that image in front of the launch that may follow a write (a layout transition, an
ownership transfer, a write in its source access; `Scan::depth_hazard`) leaves that hold without
depth instead of stopping it. Every depth image at the identified depth's extent has its barriers
tracked. `NEURAL_FORGE_PROBE_DEPTH=1` logs the first 120 held buffers' depth choice and barriers.
While the pre-upscaler path and the edit cache are on, depth images get `TRANSFER_SRC` added at
creation, as RG16F images do (`added_usage`; `NEURAL_FORGE_EDIT_CACHE=off` adds it to RG16F images
only, `NEURAL_FORGE_PREUPSCALE=off` creates every image as asked). Colour candidates (2D single-sample
RGBA16F or B10G11R11 images with `SAMPLED` or `STORAGE`) get `TRANSFER_SRC | TRANSFER_DST`, which the
hold inside DLSS's buffer copies its colour input with: a native Vulkan game creates its images with the
usage it needs and nothing more (Indiana Jones and the Great Circle, #51). Never an image whose memory
is shared, and only where the added usage leaves the image's memory requirements (size, alignment, memory
types) as they would have been (`added_usage.rs`): an engine that places its images in its own heaps (id Tech)
sizes and aliases them by those numbers. Each create info is judged once (a chain of one
`VkImageFormatListCreateInfo`, vkd3d-proton's placed resources, by its view formats too; one with any other
`pNext` chain each time): by the application's own `vkGetDeviceImageMemoryRequirements` query for it where it makes one, else by creating
the image both ways, comparing and destroying the one not kept (Vulkan 1.0 calls only). On a difference the
image is created as asked, which the log says once per format and usage with both sets of numbers
(`[preupscale] adding ... changes its memory requirements (as asked: ...; with it: ...)`). The
memory-requirements queries by create info are answered for the create info the image is made with.

**The cache dump** (`preupscale::cache_dump`) writes K consecutive model-mode holds for the offline
replay of the edit cache (`cargo run --release -p cache-replay -- DUMP`, crates/cache-replay). Requests: `neural-forge-cli shmctl dump-cache
[--holds K]` (the header's `preupscale_dump_request`, v17; the layer zeroes it when it takes it), a
file `dump-cache` next to the channel (`/tmp/neural-forge-$UID/dump-cache`, holding K or nothing for
16; looked for at most once a second, removed when taken), or
`NEURAL_FORGE_CACHE_DUMP_AT=<resume>:<ms>[:K][,...]` (resumes counted as for
`NEURAL_FORGE_CAPTURE_AT`). K is 1 to 64, 16 by default. The model runs on every hold as always; an
armed hold only adds copies: the colour input before the model in `C`, and in `W` after the decode
the colour input (the answer written back), the motion vectors and the depth copy, into host
readbacks built for the dump and freed after it. They are read once the hold's `W` fence was waited
on (the next hold on the split path; inside DLSS's buffer, once that buffer is released after it ran,
from readbacks of the slot's own). A hold
that misses, or a DLSS frame between two armed holds that went unheld, ends the dump there. At most 8
holds wait for the writer; a hold waits up to 2 s for it beyond that, then the dump ends. With the
edit cache off a dump has no depth.

Directory `$XDG_DATA_HOME/neural-forge/captures/preupscale-cache-<unix ms>/`, `manifest.json`
rewritten after every hold:

```json
{
  "format": "neural-forge-cache-dump", "version": 1,
  "holds": K,                            // frames written
  "width": W, "height": H,               // the render extent; every file is cropped to it
  "path": "split" | "inline",
  "paper_white": 3.0,
  "mvec_scale": [sx, sy],                // stored vectors times this are render pixels
  "depth_format": "D32_SFLOAT_S8_UINT", // the game's depth format; "none" when no hold had depth
  "reverse_z": null,                     // unknown in the layer; the replay tool infers it
  "game": "GTA5_Enhanced.exe",
  "frames": [
    {"index": 0, "hold": 12345, "time_ms": 1791680000123,
     "jitter": [jx, jy],                 // render pixels as the hold received them (null: unknown)
     "exposure": e,                      // what the encode and decode used (0: unusable)
     "history": true,                    // the network used its history
     "mvec_valid": true, "depth_valid": true,
     "files": {"colour": "hold-00/colour.rgba16f", "answer": "hold-00/answer.rgba16f",
               "mvec": "hold-00/mvec.rg16f", "depth": "hold-00/depth.r32f"}}
  ]
}
```

Per-hold files, little-endian, row-major, top row first, W x H with no padding: `colour.rgba16f`
(DLSS's colour input before the model, scene-linear), `answer.rgba16f` (the same image after `W`;
clamped-keep pixels equal `colour`), `mvec.rg16f` (DLSS's vectors, current to previous, jitter
excluded: `prev = x + mv * mvec_scale + jitter[t-1] - jitter[t]`; zeros where `mvec_valid` is false)
and `depth.r32f` (device depth as f32: D16/D24 divided by their maximum; only for holds with
`depth_valid`).

### 4.10 The edit cache (model every Nth frame before the upscaler)

`crates/layer/src/preupscale/cache.rs`, `shaders/preupscale_cache_*.comp`; the reference they
mirror step for step is `crates/cache-replay` (its `common` module; the `cache-replay` tool measures it
offline on a 4.9 dump, and the layer's shader tests compare with its exports). Ported from optiscaler-dlss5's `dlssnr_cache.hlsl` (ATTRIBUTION.md).

The cache is on by default and sets its own cadence (below): while the camera moves the network runs
on every second hold (a **refresh**: C, N, W as in 4.5) and the hold between is **cached**: C as
always (exposure, vectors, depth, the encode), no N, and a write-back that carries the refresh's
correction to this hold; while the camera is still every hold refreshes. `model_interval` is the
after-the-upscaler path's setting (5.3) and is not read here. `NEURAL_FORGE_EDIT_CACHE=off` (read
once at start-up, like `NEURAL_FORGE_PREUPSCALE`) is the A/B and rollback switch: every hold
refreshes at interval 1, and the hold is 3.2.0's: no depth image made copyable or copied, none of the
cache's passes (nothing depends on them building), and the frame shaders read DLSS's packed vectors
directly as 3.2.0's did; the picture is bit for bit 3.2.0's (the test
`at_interval_1_the_network_sees_exactly_what_it_saw_before_the_accumulated_field`).

- **Accumulated motion.** The network's history reads `NativePass::acc` (f32 x, y per texel, in the
  vectors' own units) instead of DLSS's packed vectors. The capture's `motion` pass writes it: at
  interval 1 DLSS's vectors as they are (an exact conversion); above 1, `acc_t(x) = mv_t(x) +
  acc_{t-1}(x + mv_t(x) + jitter[t-1] - jitter[t])` (the previous field read bilinearly, zero right
  after a network frame; `mv` from the nearest surface of the 3x3 depth neighbourhood; NaN where the
  chain leaves the frame, which the network's `hasHistory` and the cache both read as no history). A
  hold without vectors copied writes NaN everywhere and counts nothing for the cadence, and refreshes.
  The jitter telescopes: the network adds `last_jitter - jitter` (the last refresh's) as before, the
  cache `jitter[refresh] - jitter[t]`.
- **Refresh capture** (in W, between the answer's copy and the decode): the edit `log2((v_answer +
  eps) / (v_frame + eps))` per channel in the exposure-normalised `v = max(scene, 0) * e / W`, eps
  2^-9, clamped (luma within 1.5 stops, each channel within 1 stop of it), from what the decode is
  about to write (its own rules: clamped-keep pixels give 0), with this hold's depth and fingerprint
  (log luma, log r/g, log b/g). An unusable exposure stores nothing and
  the next hold refreshes.
- **No walk**: a refresh shows its answer at once. Upstream's keyframe crossfade with soft refresh
  (the shown edit walking from what was on screen to each refresh's answer across the interval) was
  tried and removed: offline it evened the refresh pulse at the cost of lag; live after DLSS it changed
  neither flicker nor trailing measurably (LESSONS.md, "3.3 edit cache: what was tried").
- **Cached write-back** (W, in place of the decode): `history` (the refresh's edit read at the chained
  position: four depth-admitted bilinear taps, the edit their strongest tap's own, not their blend;
  the colour check and the fingerprint against this hold's 3x3), `reduce` x3 (the coverage-weighted pyramid, 1/4, 1/16, 1/64), `apply`
  (the low band with the same-surface fill plus the high band by its confidence, clamped), `guided` x3
  at half size and `apply` again (a fast guided filter of that edit on this hold's log luma, 2x2 means,
  3x3 window, eps 0.005, blended in by sat(staleness / 2), staleness one per 4 px of each hold's motion
  since the refresh, accumulated by the motion pass; clamped; `v_out =
  (v + eps) * 2^edit - eps` back to scene with the decode's rules: original kept where the encode
  clamped, alpha kept, nothing written with an unusable exposure). Debug view 6 writes the rejection
  mask instead (red rejected, green the high band's confidence, blue off the chain).
- **Adaptive cadence** (`cache::Regime`, mirrored by `cache-replay --adaptive`): the motion pass
  counts the texels whose vector (the nearest surface's) is shorter than a quarter of the pace,
  max(0.1% of the render width, 0.5 px) / 3 a hold (0.124 px at 1440p Balanced), and how many it
  counted (`STAT_STILL`, `STAT_MOTION_N`, read when the hold's fence was waited on). A hold reads
  as still when that is most of them; the regime changes after 3 holds in a row that want the still
  regime, or 20 that want out of it. Still: the network runs on every hold, since what a cached hold cannot carry (the part of the
  answer that follows each hold's jitter) is what a player sees on a still view; moving: every
  second hold (`cache::MOVING_INTERVAL`; 3 trails further). Upstream's direction (still: a long interval) and its GPU budget and early
  refresh were measured and not taken (LESSONS.md, "3.3 edit cache: what was tried").
- **When a hold is cached** (`cache::State::plan`): within the regime's interval after a refresh that stored
  an edit, the very next DLSS submit after the previous hold (any frame that went to DLSS untouched
  breaks it), the network's history still good (`HistoryGap::pending`: no skip, no other extent, under
  500 ms, no scene cut on the hold before and no reset by the game on this one: both also drop the stored edit), jitter, vectors, the same depth presence as the refresh, no cache dump armed. A hold that
  misses for any reason takes the stored edit with it. Cached holds keep the network's history as it
  is (parity, seed, `last_jitter`), call `claim_pre` and set `evaluated` like a refresh, and
  `HistoryGap::touch` so the 500 ms rule counts from the last hold, not the last network frame.
  Frame generation is unaffected: the same submits are held.
- **Resources**: the accumulated field lives with the native pass (8 bytes a render pixel). The
  cache allocates nothing of its own: its buffers live in the network's input features
  (`cache::ScratchLayout`, 56 bytes a render pixel of the features' 64 a field texel, 156 MB at a 4K
  output's Balanced render size 2228x1253), which only the network's frame uses
  (`native_preprocess.comp` rewrites them all before the graph reads them). The refresh's edit is
  written after its frame and read until the next refresh's, the staleness goes from one hold to the
  next, and each hold's own buffers (its depth; the previous field's copy in the capture; the history
  read, the pyramid and the shown edit in a cached write-back, the guided filter's grids over the
  first two once the apply has read them) live within it. The fingerprint is read from the frame
  where it is needed, the refresh's depth from the depth again. Edits are kept as three 16-bit
  fixed-point stops (+-2.5, steps of 7.6e-5 stop: the shaders stay within 8e-5 stop of the replay
  tool, measured; the shader-against-tool test's tolerance is 1e-3). A hold checks the features' size, and a rebuilt network (new features) drops the edit.
  With pass 1 below the render extent (a model resolution below Full) its features are too small: the
  native pass then holds a buffer of the layout's size of its own (`NativePass::cache_scratch`). The
  cache always works on the full-size answer (the enlarged edit). The
  cache had 146 bytes a render pixel of its own before (408 MB at 2228x1253; LESSONS.md, "3.3 edit
  cache: what was tried"). Reversed-Z is decided once per extent, when 3 holds in a row with
  conclusive depth counts agree (texels at 0 and 1, else the top and bottom quarters' sums, 64-bit);
  a hold with under 5% of its depth drawn (neither 0 nor 1: a loading screen) tells nothing.
- **Status**: `[preupscale]` gains `cached=N refresh=N still=N cache_gpu_ms median=X rejected=Y%`
  (still: the window's holds in the still regime); SHM v17
  `cache_refresh_holds`, `cache_cached_holds`, `cache_rejected` (1/10000), `cache_gpu_ms_bits`;
  `shmctl status` and the Debug tab show them.

## 5. After the upscaler (1.x path)

`crates/layer/src/capture.rs` (`run`), `crates/layer/src/composition/`,
`crates/layer/shaders/encode.comp`, `compose.comp`. This path runs for every game and frame that
is not held before the upscaler.

### 5.1 Admission and engagement

- **Swapchain admission** (`surface_usage.rs`, `swapchain.rs`): the layer adds `TRANSFER_SRC` and
  `TRANSFER_DST` usage to the game's swapchain when the surface supports them, after checking the
  create info's extension chain and flags. Swapchains it cannot admit stay pass-through. The
  8-bit SDR formats (`B8G8R8A8`/`R8G8B8A8`, UNORM or sRGB) are processed, and the 10-bit ones
  (`A2B10G10R10`/`A2R10G10B10`) in the HDR10 colour space (NATIVE_BACKEND.md, "HDR on the finished
  frame"); float16 and 10-bit SDR swapchains are presented untouched.
- **Primary swapchain:** one per process (the largest plausible game size), so overlays are left
  alone. A swapchain created with `oldSwapchain` takes over the retired one's claim at creation, so a
  recreation is not refused while the application keeps the retired swapchain alive.
- **Warm-up** (`swapchain::Warmup`): the layer engages only after 5 s of steady presents and
  steps back out on loading screens. Composing during GTA V's loading screens used to freeze it.

### 5.2 Capture

- **Direct, zero-copy capture** (default when available): the game's swapchain image is copied on
  the GPU into a device-local image and into slot 0's proxy region, which the layer has imported
  as Vulkan memory with `VK_EXT_external_memory_host`. The layer adds that extension at
  `vkCreateDevice` when the game did not request it ([EXTERNAL_MEMORY_HOST_DESIGN.md](EXTERNAL_MEMORY_HOST_DESIGN.md)).
  The model server imports the same regions on its side. The `[sync]` log line says `zc=true`.
- **Copy path:** when the import is not possible, or the model works below the frame's size
  (`working_scale` < 1), the layer blits into a smaller scratch image, encodes it
  (`encode.comp`: the white-point divide and the soft knee), reads it back into host-cached
  memory and copies it into shared memory. The scratch is sRGB when the swapchain is (`*_SRGB`), so
  the blit keeps the frame's encoded bytes (a blit converts formats); the encode reads them through
  a `R8G8B8A8_UNORM` storage view (`EXTENDED_USAGE`, Vulkan 1.1) and decodes them once itself.
- **Model size:** at most 3840x2160 pixels (`NEURAL_FORGE_MAX_MODEL_PIXELS`), always even;
  larger frames are scaled down for the model and the answer scaled back up.

### 5.3 The synchronous present

The default since 0.1.78. On frame N's present:

1. Capture frame N and send it (`seq_req`).
2. Wait for frame N's answer, bounded by 250 ms (`SYNC_BUDGET`) and the server's heartbeat. A
   missing or late answer means frame N is presented untouched; the late request is never
   waited on again.
3. Compose answer N onto frame N with `compose.comp` (GPU), then present.

An answer is never applied to a later frame, which is what removed the ghosting
([LESSONS.md](LESSONS.md), "Ghosting"). The application's present wait semaphores are relayed
through a wait-only batch ahead of the layer's work, and the real present waits on the layer's
semaphore.

**Present semaphores** (`present_sync.rs`). The relay's semaphores and the composition's are one
per swapchain image. Those of a destroyed swapchain are freed once the last wait on them is known
complete, which needs a fence:

- On a device with `swapchainMaintenance1` enabled, the layer chains a present fence of its own
  (`VkSwapchainPresentFenceInfoKHR`: its fence for the swapchain it worked on, none for the others)
  to each present it adds semaphores to.
- When the application chains a present fence of its own for the swapchain (DXVK and vkd3d-proton do
  on every present), it stays its own and the layer adds nothing: an application that fences its
  presents waits for those fences before it destroys the swapchain (DXVK's
  `Presenter::destroySwapchain`, vkd3d-proton's `dxgi_vk_swap_chain_drain_swapchain_fences`), so the
  semaphores are freed when it destroys it. 3.8.3 and 3.8.4 instead submitted one more fenced batch per
  such present (signalling the application's wait semaphores again in the present's place); in GTA V
  Enhanced that cost a fifth of the frame rate for the rest of the session after the loading screens
  it ran on, so no present gets a submission of the layer's for this.
- The fences are looked at, never waited on, at each present and when a swapchain is destroyed; a
  signalled one is reset and reused.
- Without the feature, and for a present whose application fences leave out that swapchain (the
  layer's fence cannot be added beside them), the semaphores are kept until the device is destroyed:
  Vulkan has no earlier point at which a present's wait on them is known to be complete.

The layer enables `swapchainMaintenance1` itself (`swapchain_maintenance.rs`): at `vkCreateDevice`, on
an NVIDIA device that offers it and an application that did not enable it, `VK_KHR_swapchain_maintenance1`
(else the EXT) and the feature; at `vkCreateInstance`, for an instance that enables `VK_KHR_surface`
and neither surface maintenance extension, what that depends on (`VK_KHR_surface_maintenance1`,
`VK_EXT_surface_maintenance1`, `VK_KHR_get_surface_capabilities2`). The loader passes each driver only
the instance extensions it offers, and a driver that offers the device extension offers what it
depends on. A request refused with the additions is made again without them. The log says what was
added (`[present]` lines) and, when a swapchain is destroyed, how many semaphores were freed.

**Model every Nth frame** (`model_interval`, default 1): on the presents between model runs, the
last answer is composed onto the current frame without waiting. Used before 2.0 to stop
frame-generated frames from each waiting for an answer.

`NEURAL_FORGE_PIPELINED=1` restores the old pipelined present (never waits, applies answers to
later frames, ghosts).

### 5.4 Composition

`compose.comp` blends the model's answer into the frame. The default path compares the model's
answer with the frame encoded the same way the model saw it, takes a luminance ratio (relighting)
from a neighbourhood, bounds the colour change (colour trust), trusts the model's hue only where
it reported light, and limits the ratio (highlight guard). Transfer modes decide how a smaller
model answer is brought back (classic, matched residual, native + edit). Most of this is ported
from upstream's `dlssnr.hlsl` ([ATTRIBUTION.md](../ATTRIBUTION.md)); `composition/color.rs` is the
one clean-room file. The composition invariants every change must keep are in
[AGENTS.md](../AGENTS.md), "Composition invariants".

### 5.5 The model server

`preupscale/native_post.rs`. A thread the layer starts on an NVIDIA device that has the network.
Per slot, a new `seq_req` with an 8-bit frame runs through `native_post_preprocess.comp` (the
network's input lanes from the RGBA8/BGRA8 proxy), the network (its graph recorded a second time, for
the layer's compute queue family) and `native_post_composite.comp` (the residual, style operator and
intensity, 8 bits out in the proxy's channel order), on a compute queue of the layer's own, waited
for (bounded). There are no motion vectors after the upscaler, so every frame is a first frame, with
a fixed seed. The pre-upscaler hold and the server never use the network at once: each refuses for a
second after the other used it (`Loader::claim_pre`, `claim_post`).

### 5.6 Timings

In the `pan` reproducer (2492x1370 window, no DLSS) the answer takes 15.7 ms, against 11.1 ms through
2.x's helper (NGX's evaluate 10.8 ms): NVIDIA's network is about 20% faster than OpenDLSS-NR's at the
same size on this GPU; 67-68 fps with every frame composited against 75-79 (NATIVE_BACKEND.md, 2.1). Measured
again on 2026-10-22 at 1486x836: the full network 5.35 ms against NGX's 5.1, the small one 3.15 against 3.6.

### 5.7 Captures

`crates/layer/src/series.rs`, `neural_forge_protocol::capture`. The GUI's capture button,
`shmctl capture [--frames N]` and `NEURAL_FORGE_CAPTURE_AT` ask for the next frame (a pair in the
captures folder) or the next N (a `series-<ms>/` folder, N at most 1000). The present hook reads the
swapchain image back before `capture::run` (the game's frame) and after it (what is presented,
waiting on the composition's semaphore), so a capture is the live path's own result and changes
nothing on screen; while frames are held before the upscaler both halves are the presented frame.
PNGs are encoded on writer threads (temporary file, then renamed), never on the present thread; the
last writer publishes the final outcome. Every request ends in an outcome with its id: written (with
whether the effect composed the frames, or why not: effect off, no model server, no answer in time),
failed (unreadable or HDR swapchain, readback or write failure, another capture running) or
cancelled. A request left waiting when a game's layer opens the channel is dropped, so it never
fires on a game started later; the GUI and `shmctl` withdraw a request no game took within 5 s.
With `NEURAL_FORGE_PREUPSCALE=dump` the one-shot is the pre-upscaler dump's.

### 5.8 Sharpening at present

`crates/layer/src/sharpen.rs`, `shaders/present_sharpen.comp`; settings SHM v24 (`sharpen_cas`, `clarity_*`) or
`NEURAL_FORGE_SHARPEN`. With a filter on, the present hook sharpens the presented swapchain image of the primary
swapchain on every path (model before the upscaler, after DLSS, at present, or none): one submit on the present's
queue that copies the image into a buffer as raw words (8-bit RGBA/BGRA, or HDR10's 10-bit words), runs CAS (ported
from FidelityFX CAS, MIT) and Clarity (half-size luma, an edge-stopped separable Gaussian base, the luma detail
weighted toward the midtones and added to the three channels), moves the result back toward the frame inside the HUD
regions, and copies it back. It relays the application's present waits first when nothing else did, and its own
semaphore (one a swapchain image, retired and freed like the relay's) is added to the present's waits. Where frames
are held in the game's frame it runs before a capture's readback, so captures show it; on the after-the-upscaler path
it runs after the composition and the capture. Off (the default) nothing is read, relayed, allocated or submitted.
Buffers: 2 x 4 bytes a pixel plus 3 x 1 byte a pixel (about 41 MB at 1440p, made on first use), shared by three command-buffer slots and
ordered by the queue. GPU time on the RTX 5070 at 2560x1440 (median of 200): CAS 0.29 ms, Clarity r16 0.33, both 0.37,
Clarity r64 0.43 (LESSONS.md, "November 9: sharpening the finished frame").

## 6. The network

`crates/native` (the native API facade over `crates/network`'s Rust graph and device owners;
committed SPIR-V and Rust-generated PTX, with model directories validated in Rust),
`crates/layer/src/preupscale/native.rs` (the loader, the per-device state, the hold).

- **Device setup** (`create_device`): on an NVIDIA device with the pre-upscaler path on, the layer
  checks the network's requirements and adds `VK_NV_cuda_kernel_launch`,
  `VK_KHR_cooperative_matrix`, `VK_NV_cooperative_matrix2`, `VK_EXT_shader_float8` and their
  features to the game's device, and a queue in a compute family without graphics. A device that
  lacks one is created exactly as the game asked and the log names what was missing.
- **Loading**, lazily on the first hold (or the first post-path request): the model directory (hash
  checked, 0.17 s for the full network), the weights' device copies, the kernels, a first run so the driver compiles
  the PTX, and the graph's recording for the frame's extent (0.73-1.15 s at 1485x836), on a loader
  thread and the layer's compute queue, never the game's graphics queue (a graphics-family queue
  faulted the game's channel).
- **Every frame** runs on the game's queue inside its DLSS submit (4.5), inside DLSS's own command
  buffer (recorded into it), or on the layer's compute queue (the after-the-upscaler path).
- **Which network**: the one the `network` setting chooses (`model/full` or `model/small` under the
  model directory); when it is not extracted, the other one, with a log line saying so.
- **Switching the network**: a hold (or a post-path request) passes the setting to `Loader::ready`,
  after its previous work was waited for and while the other path is kept off the network (the
  claims). A build of another network than the one chosen is not handed out: the hold forwards the
  submit untouched and marks the history gap (`gap.skipped`), and the loader thread closes the open
  network and opens and builds the chosen one, as it does for a re-initialisation (nothing of the
  closed one is pending). A barrier fallback made before carries over to the new network. The first
  frame of the new network starts the history afresh (`note_network`: seed 0, no blend toward the
  history, in every pass), and the edit cache refreshes on the new build's generation.
- **Several sizes**: with a model resolution per pass (NATIVE_BACKEND.md, "Model resolution before the
  upscaler") the hold asks `Loader::ready_sizes` for every extent its passes run at, pass 1's first. One
  build makes a graph for each (`nf_native_build_sizes`: one warm-up each, the largest first so the
  split-K scratch is sized for it, then all recordings), sharing the weights and kernels; all carry one
  generation. Another set of sizes rebuilds them all, like another extent.
- The network's Vulkan calls go through the next layer's entry points, so they never pass through
  this layer.

## 7. Settings, status and the GUI

The GUI and CLI write settings straight into the header and bump `control_seq` (several at once,
such as a strength preset, as one unit under `tuning_seq`). The layer reads them live; the native
hold applies a change at the next frame. The GUI's periodic updates hold their widgets weakly and
stop when the window closes; liveness everywhere is one rule (the heartbeat moved within 2 s), and
the Setup tab reads Steam on a worker thread.
Saved settings live in `~/.config/neural-forge/config.ini` as `set_<name>=` (all games) and
`games.ini` (each game's own, 7.3), and are applied by the layer when its session on the channel starts. Status comes from heartbeats and counters, refreshed once a
second; the Status tab's "Model placement" line is `preupscale_state` with the extent, misses (with state 5,
`IDENTIFIED`, the reason no hold runs: `preupscale_reason`) and
the layer's status line (`layer_reason`; a device that cannot run the network is published there as
"device cannot run the network: <first missing>" when the layer opens the channel).

### 7.1 Diagnosis and the report

`crates/supervisor/src/doctor.rs` is the one set of checks behind `neural-forge-cli doctor` and the
Status tab's Diagnose button. Every check reads through `doctor::Roots` (proc/sys roots, the XDG
dirs, the channel path, and `nvidia-smi`/`journalctl` as injected commands), so the tests drive each
one from a fixture tree. The commands run with a 10 s limit (a wedged GPU can hang `nvidia-smi`) and
each question is asked once per run; the doctor only looks (it creates neither the channel nor any
user directory) and checks the model's stage files against the manifest's lengths and SHA-256. A
finding has a severity (ok, info, warning, failure), the evidence it read
and one fix; only a failure makes `doctor` exit non-zero. Log-driven findings match the producer's
exact grammar and take the newest matching line as the verdict: the kernel's `NVRM: Xid (` lines,
and the layer's state log.

The state log (`$XDG_STATE_HOME/neural-forge/layer.log`, rotated to `.1` at 256 KiB; grammar in
`crates/protocol/src/state_log.rs`) is written by the layer only on transitions: the first
engagement in a process, a duplicate layer copy, the device-lost latch, a device that cannot run
the network, each different network failure and the recovery after one, and the first fence-wait
timeout with its breadcrumb trail. It is written only for games launched with
`NEURAL_FORGE_ENABLE=1`, never on the present path in steady state (the stderr sink and
`crates/layer/src/logging.rs` are unchanged). Inside Steam's runtime container the game keeps the
user's home and `XDG_*` variables, so the layer and `doctor` name the same file; a Flatpak Steam
points `XDG_STATE_HOME` into its sandbox, and doctor reports a Flatpak-only Steam as unsupported,
a game switched on in a Flatpak Steam next to a native one, and a game switched on without its
target executable (with the launch options to set). The state log is appended under its `flock`, so
two processes rotating it at once lose no line.

`crates/supervisor/src/report.rs` writes `neural-forge-report-<unix>.zip` (its own zip writer, text
deflated with `miniz_oxide`, already linked through `png`) to the XDG desktop dir, else `~/Desktop`,
else `$HOME`: a summary (version, GPU, driver, compute capability, kernel, session type, the game's
Proton tool from Steam's `CompatToolMapping`, all findings), `config.ini`, the model manifest, the
state logs (last 4 MiB each), this boot's Xid lines, the channel status (`shm_status.rs`, the text
`shmctl status` prints) and the newest capture pair. Every text member and member name is redacted:
the home directory becomes `~` (only a whole path), the user name `<user>` and the host name
`<host>` (whole tokens; a name under three characters only as a whole path component), and the
Xid lines lose their host field. The doctor's findings list the installed Steam games with their
library folders; the CLI help and the GUI say so. The game's app id comes from the executable the
channel names (the game whose targets name it, else the one holding it least deep; a tie is
reported as ambiguous), its Proton from that game's own Steam root. Zip times are local; a second
report in the same second gets its own name.

### 7.2 Steam launch options

`crates/supervisor/src/steam.rs` finds the Steam roots (native, `~/.steam/steam`, Flatpak, Snap;
canonicalised and deduplicated), their libraries (`libraryfolders.vdf`) and games
(`appmanifest_*.acf`, Steam's own tools filtered out). `launch_options.rs` holds the launch option
the Setup tab shows and a symmetric, idempotent merge/strip pair over existing options (quotes
respected, our variables in front so wrappers keep working, game arguments without `%command%` moved
behind one). The edit of `userdata/<id>/config/localconfig.vdf` (`vdf.rs`) never re-serialises the
file: it splices the one quoted value (or inserts the missing key or app block with the file's own
layout and line endings), re-parses the result and requires the tree to equal the original plus
exactly that change. It refuses while a `steam` or `steamwebhelper` process runs (Steam rewrites the
file on exit), backs up to `.neural-forge.orig` once ever and `.neural-forge.bak` before each edit,
holds `.neural-forge.lock` from reading the file to replacing it (two edits at once, the GUI's
switches for two games or the CLI beside the GUI, run one after the other), and replaces the file atomically with its mode kept (a symlinked file is written through, and the
directory is fsynced). Every account that has the game is edited, and switching on also the most
recently modified account (the one signed in), which gets the game's block if it lacks it. Refused
or failed edits return the string to paste instead. An appid listed in two libraries or roots is one
game (the native root's); a game of the Flatpak Steam cannot be switched on.

Switching on always writes `NEURAL_FORGE_TARGET_EXE`: `steam::target_for`, the executable chosen by
hand for the game (`config.ini`'s `target_exe_<appid>`), else `steam::target_exes`, derived from
Steam's binary app cache (`appinfo.rs`: `appcache/appinfo.vdf` version 29, the launch entries for
Windows or Linux and the installed branch) and the game's folder (PHASE1.md, "Target ownership").
Without the app cache the folder's top-level executables and Unreal's binaries are used; either way
the large executables anywhere in the folder are added (PHASE1.md). `steam::TargetFinder` reads each
root's app cache once for all games; `candidates` ranks the folder's executables for the GUI's
per-game target editor. A game's app manifest found twice is the copy whose folder exists, fully
installed, written last. Switching
off removes it with the rest; switching on again writes it again.

### 7.3 Per-game settings

`crates/protocol/src/games.rs` owns the format and the merge, so the layer and the front ends read the
same way. A game is a `GameKey`: its Steam app id (the `SteamAppId` Steam puts in the game's environment,
else Proton's `STEAM_COMPAT_APP_ID`; a Steam launch of GTA V Enhanced has `SteamAppId`, `STEAM_COMPAT_APP_ID` and
`SteamGameId` all 3240220; 0 and a non-Steam shortcut's id above 2^31 do not count), else its
executable's file name, lowercase (`ownership::process_name`, the Windows `.exe` under Proton). `games.ini`
next to `config.ini` holds one section per game (`[570]`, `[exe:game.exe]`) with only the `set_` lines that
differ; other lines and sections are kept on every rewrite. The merge, lowest first: the defaults
(`persist::defaults`), `config.ini`, the overrides shipped in `games::SHIPPED` (empty: no tested game needs its
own), the user's section.

**Where it is applied.** The layer, when its session on the channel starts (`shm.rs::start_session`, a new lease
generation; the fresh-header apply of `config.ini` moved there too): `persist::apply_for_game` stores the game's
scope in `running_game`, and writes the game's merge with `settings_game` = its scope in one unit under
`tuning_seq` when the game has settings of its own; a game without any gets the settings for all games (scope 0)
only where the header holds another game's or is fresh (then only if nothing wrote first, as before), and
otherwise the header is left as the GUI and the CLI keep it. It runs on the game's thread and never waits
(`write_game_settings_without_waiting`; what it cannot write at once the writer thread writes). Because the
merge starts from the defaults, a setting only the previous game overrode goes back too. One game holds the
channel at a time (the lease), so two games at once never fight over it: the one holding the lease has its
settings; a game that takes the lease over later applies its own when its session starts.

**Saving.** Live changes still go straight into the header. Saving them
(`supervisor::game_settings::save_live`, used by the GUI's delayed save, Reset, profiles and `shmctl`) reads
`settings_game`: 0 writes `config.ini` as before; a game's scope writes that game's section, keeping a value only
where it differs from what the game gets without it (the defaults, `config.ini`, the shipped overrides), so a
later change for all games still reaches it. An executable's scope is named back from `games.ini`, the shipped
table and the channel's `game_name`. The GUI's "Settings for" menu and `game-settings set/clear` while the header
holds that game apply a merge with `persist::apply_scope` (the pending save is flushed first, to the settings it
was made in); the menu follows `settings_game` once a second. The GUI's delayed save keeps each change with the
scope the header held when it was made (`game_settings::LiveScope`) and the value, and saves it there
(`game_settings::save_values`): with the header's value at the time of the save while the header still holds
that scope (a profile or Reset in between wins), else with the recorded one, so a game's session starting, or
`game-settings` switching the header, within the delay never moves a change to another scope or loses it. It also keeps
what the scope's file stored for the setting when the change was made (`game_settings::stored_value`) and saves
the change only while the file still stores that: a `game-settings clear` or `set` (or a CLI profile) in the delay
is the newer write and stays. Each bound row learns its setting's name from its `bind_*` call
(`shm::take_pending_name`) and gets a "This game" mark with a button that clears that one key
(`game_settings::clear`), shown while the picked game's section has it.

## 8. Failure behaviour

Everything fails open: a missing model, a network that will not build, a late answer, an
unsupported swapchain, a submit the layer cannot split, or a Vulkan error means the frame goes on
untouched. Every fence wait the layer can hit is bounded (5 s, `FENCE_WAIT_TIMEOUT`); a timeout is
logged once with a breadcrumb trail (`crates/layer/src/breadcrumbs.rs`). The layer is built with
`panic = "abort"`; from the first device it works on, its panic hook (`logging::install_panic_hook`) writes
`[panic] the layer panicked on thread '...' at <file:line:col>: <message>; ...` with the breadcrumb trail into
the log and waits for it to be written (straight to the file when the log's writer thread does not answer, or
is the one that panicked) before the standard hook and the abort. The first split hold that wrote back, the
first hold recorded into DLSS's buffer and the first such hold read back once its buffer ran are each logged
once and flushed, so a crash can be placed before or after them. `VK_ERROR_DEVICE_LOST`
latches the layer off and stamps the header's `device_lost_at`, so the Status tab and `doctor`
can say so without a log; the state log records it too.


### Rust owner selection on finished frames (development)

`preupscale/backend.rs` is the internal owner border. NVIDIA keeps its native
Rust graph and history policy. A successfully negotiated RDNA 4/RADV device uses
`amd-network::Runtime` and its accepted frame Owner on finished frames only.
The layer's SDR/HDR capture, warm-up, VRAM guard, HUD, edit controls, F11 and
composition remain outside that owner. AMD uses Motion::None, no depth, a reset
on every frame and a fixed seed. It cannot enter at NVIDIA's NVX hold trigger.
The reference compute-blit kernel converts encoded byte input to RGBA32F; the
owner's float output feeds the common compositor directly, without applying
NVIDIA's residual or style a second time. Every completed primary is reset
before its finished-frame claim is released, so rebuild/close retains no
executable recording naming retired AMD resources. Card proof is the ignored
`amd_finished_card_proof` test; see [the validation results](MEASURED_RESULTS.md) for game measurements.

At full model resolution, AMD capture, network input and answer composition share
device-local buffers through `resident_frame`. SHM carries request metadata; its
frame addresses identify the buffers and are never imported or dereferenced.
Binary semaphores order capture, the spare compute queue and composition. The
request is answered once the network submission exists, so the game submits
composition behind its signal while the worker waits for completion and retires
the recording. HUD thumbnail means and the movement decision run in compute;
only reduced meter statistics are read by the CPU. HDR conversion is recorded
in that submission too. Frame hold, reduced model resolution and the explicit
pipelined mode still use their existing host transport. The header reports
GPU timestamps, worker thread CPU time and wall time separately.
