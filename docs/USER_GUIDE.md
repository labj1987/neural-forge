# Neural Forge user guide

The [README](../README.md) covers installing and using Neural Forge. This guide has the rest, for the
newest release: how the model runs, every setting, the games it was tested in, the environment
variables, the CLI and the files it writes. Measurements are in [MEASURED_RESULTS.md](MEASURED_RESULTS.md).

## Cards, drivers and Setup

| Card | Driver | Route |
|---|---|---|
| NVIDIA RTX 40 or RTX 50 | NVIDIA's own driver; tested on RTX 5070 with 620.85.02 | Before the upscaler, after DLSS, or finished frame |
| NVIDIA RTX 50 (Blackwell) | NVK with the required binary-import support; tested only with PengVIn's patched Mesa 26.3.1 | Finished frame |
| Radeon RX 9000 and other AMD RDNA 4 | Mesa RADV; tested on Radeon AI PRO R9700 with Mesa 26.2.4 | Finished frame, no history |

Older NVIDIA and AMD cards and Intel cards cannot run this network. A distribution's stock NVK has not
been tested; [NVK_DRIVER.md](NVK_DRIVER.md) lists the missing features and experimental driver opt-in.
Run **Diagnose** to check what your driver offers. The device selects the route; there is no backend setting.
The system, Steam and Proton requirements are in the [README](../README.md#requirements).

In Setup, **Extract from DLL** reads your own `nvngx_dlssnr.dll`. It extracts every supported NVIDIA
network in that file and prepares the AMD model packs from the same DLL. AMD pack preparation has its
own supported weight format; its failure is reported separately from successful NVIDIA extraction.
On a local RDNA 4/RADV card it also builds the disk pipeline cache. On a compatible NVK device it prepares
the source-keyed kernels, downloading the pinned NVIDIA kernel compiler if needed. It requires `curl`,
`tar` and an internet connection for that download. The compiler and its licence stay in Neural Forge's
data folder. No system CUDA installation is needed. Keep the DLL if preparation needs to be repeated.
The CLI's `extract-model FILE [--network full|small]` uses the same preparation operation.

Run a new AppImage to update: it installs its files automatically at startup. Settings and extracted
models stay. It refreshes the NGX wrapper in its own Proton copies and adopts unowned copies for a normal
install; copies owned by another data folder stay untouched. This refresh does not update Proton itself.

## How it works

The network runs inside the game's process, in the Vulkan layer, on the game's GPU. NVIDIA's DLL is
not loaded at run time: the layer reads the model's weights from the folder `extract-model` wrote
(see [Install](../README.md#install)). Two networks come in NVIDIA's DLL; both are extracted, and the Setup
tab's **Network** row chooses which one runs:

- **Full network** (71 blocks), in every build of the DLL, and the default. Its shading and depth are
  stronger.
- **Small network** (31 blocks, the same kinds of blocks with fewer of each), in build 310.9.16. It
  takes about half the GPU time of the full one and changes the picture less. It is what NVIDIA's own
  runtime runs from build 310.9.16 at its default preset.

A game that is running switches to the chosen network at once: its next frames are presented untouched
while the network loads, and the network's history starts afresh. When the chosen network is not
extracted (a DLL without the small one), the other one runs.

When the game and other programs leave too little video memory for the network, the driver would move
part of it to system memory, where it runs many times slower. Instead the network pauses and frames go
untouched. On NVIDIA, the small network needs only about 45 MiB less video memory than the
full one. The guard needs only a couple of slow network frames, so it also steps in when a game slows to a few
frames a second (a pause decided while the game is too slow for the model to run is applied after 6 s). The
network comes back once the memory has had room for it for 10 s (and no sooner than 30 s
after the pause, longer when pauses repeat). While paused, the network releases its weights and working
storage; the layer still needs its capture and composition resources. The Status
tab's Model placement line says when the network is paused.

The NVIDIA implementation's answer for the fixed comparison inputs matches NGX's own. The Rust port
also matches the frozen original implementation for both networks at nine sizes; this is a network
comparison, not a claim that all three drivers produce identical final game frames. See
[NATIVE_BACKEND.md](NATIVE_BACKEND.md#migration-evidence).

The model runs in one of three places. With the Model tab's **Placement** at **Auto** (the default) the
layer picks the place for each game by itself. The first two routes require NVIDIA's own driver and
the NGX records from a Neural Forge Proton copy. AMD and the tested NVK route use the finished frame,
even in games that use DLSS:

- **Before the upscaler**, when the game uses DLSS Super Resolution (at Quality, Balanced,
  Performance or DLAA). The layer recognises the frame the game hands to
  DLSS: the scene at render resolution, in HDR (16-bit float), without the HUD. It holds that DLSS
  submission, runs the network on the frame (every frame while the camera is still, every second
  frame in motion, with the edit cache carrying it between), with DLSS's motion vectors and camera
  jitter for its history, and writes the answer back before DLSS upscales it. DLSS then upscales the
  enhanced frame. The model works on fewer pixels and gets the input it was made for. Games that
  record their frame in DLSS's own command buffer (Crimson Desert) are held inside that buffer.
- **After DLSS**, when the game runs DLSS Ray Reconstruction: Ray Reconstruction's input is the noisy
  ray-traced frame before its denoising, which is not a frame the model can improve, so the model runs
  right after DLSS instead, on its denoised, upscaled frame at the output resolution, before the game's
  post-processing and HUD, with DLSS's motion vectors for its history. Where DLSS's output cannot be
  held there, the model runs on the finished frame. Switching Ray Reconstruction on or off in a game
  moves the model within a few frames.
- **On the finished frame**, for everything else: native resolution, games without DLSS, and
  devices without NVIDIA's `VK_NVX_image_view_handle`. The finished
  frame is captured at present, answered by the network and composited back onto the same frame
  before it is shown. NVIDIA uses zero-motion history by default, rejecting changed pixels; AMD resets
  every frame, with no motion or depth. The frame has the
  game's HUD in it: the layer finds the HUD and keeps the model's change off it (see
  [HUD on the finished frame](#settings)). An HDR10 frame (10-bit, PQ) is shown to the network as an
  SDR picture, its brightness divided by a reference white of 203 nits, and the network's change is put
  back onto the HDR frame in linear light. Highlights get less and less of the change from about 185 nits
  (in their brightest colour channel) and none from about 295 nits, pixels the network did not change keep
  their exact HDR values, and
  the model resolution must be 100% (below it the frame is presented untouched). A 10-bit SDR frame (10-bit
  in the sRGB colour space, as games under gamescope often present) is shown to the network as its 8-bit
  picture, and the change is put back onto the 10-bit frame in linear light, at the same 100% model
  resolution; pixels the network did not change keep their exact values. A float16 (scRGB) swapchain is
  presented untouched, and captures of a 10-bit frame are refused.

On NVIDIA's driver, in a pause menu, a map or a loading screen many games stop calling DLSS (Cyberpunk 2077's Esc menu shows the
last frame, which already has the model's edit, under the menu). The model then stays where it is, with its
network loaded, and runs again on the game's first frame after the menu; the Model placement line says "paused
with the game's DLSS". It moves to the finished frame when the game goes on calling DLSS for 30 s with no frame
worked on before the upscaler (DLAA, or a DLSS input Neural Forge no longer recognises), or sends DLSS nothing for
5 minutes (DLSS switched off for another upscaler, or only Frame Generation on). The same two rules apply from the
start in a game that ships DLSS: its loading screens and menus before DLSS's first frame go untouched, and it gets
the model on the finished frame only once DLSS has not upscaled for 5 minutes, or has for 30 s with nothing held.
Frame Generation alone does not count as DLSS here. A DLSS game that is not on the Neural Forge Proton keeps the
model off while DLSS upscales, unless the placement puts it on the finished frame.

The game's own **DLSS Frame Generation** works with the model before the upscaler and after DLSS.
Generated frames are built from enhanced frames, and the model runs once per real frame.

To run the model on the finished frame instead, set Placement to Finished frame in the Model tab (live,
no relaunch). `NEURAL_FORGE_PREUPSCALE=off` in the launch options loads no network at all: the game's
frames are presented as it made them, the rollback when something looks wrong.

How it works, step by step: [ARCHITECTURE.md](ARCHITECTURE.md).

## Settings

### Which settings apply

The controls remain visible on every card. These rules apply to all of the settings described below;
per-game and per-pass overrides follow the same rules.

| Settings | NVIDIA's driver | NVK | AMD RADV |
|---|---|---|---|
| Neural rendering, F11, network, style, strength presets, intensity, local tone/structure, skin structure, auto mask, passes and feedback | All routes | Finished frame | Finished frame |
| Placement and per-pass placement; model resolution before/after DLSS; model brightness and scale | DLSS routes | No effect | No effect |
| Keep the game's sky; dark-area and fast-motion masks; edit cache and scene-cut controls before DLSS | Before the upscaler | No effect | No effect |
| Model resolution at the finished frame | Finished frame | Applies | Applies; full and reduced sizes stay on the GPU |
| Passes and image settings in After DLSS / finished frame | After DLSS and finished frame | Applies | Applies |
| Model resolution after DLSS in that group | After DLSS only | No effect | No effect |
| Colour of the edit, protections and LUT | All routes | Applies | Applies |
| Find the HUD and HUD regions | Finished frame | Applies | Applies |
| CAS and Clarity; compare/debug views | Finished-frame processing; DLSS-specific debug views need DLSS holds | Applies except DLSS-specific views | Applies except DLSS-specific views |
| Composition blending, colour trust, ratio smoothing, ghost guard, apply model edit, reversible proxy and white point | Finished frame | Applies | Applies |
| Model every Nth frame, frame hold and explicit pipelined mode | Finished frame | Need a spare queue for hold/pipelined mode | Need a spare queue for hold/pipelined mode; slower host transport |
| History environment variables | NVIDIA network only | Zero-motion history; optical flow needs its extension | Ignored: every frame starts afresh |
| Second GPU/offload | NVIDIA implementation; see its requirements below | Not hardware-tested | Unsupported |

HDR input and Colour mode in Composition are reserved controls and have no effect on any route.
HDR10 and 10-bit SDR finished frames require 100% model resolution; scRGB passes through untouched.
On a shared presenting queue the game never waits for a network answer on the CPU. If no frame slot is
free, that frame goes out unchanged. Status counts only actual evaluations as `server_frames`.

### The app's tabs

| Tab | What it has |
|---|---|
| Model | The Neural rendering switch, the placement (where the model runs in the frame), the model's style, strength presets (Light, Moderate, Reference, Overdrive, Remix), intensity, local tone, local structure, skin structure, auto mask, passes, pass feedback, the two model resolutions (before and after DLSS, and at the finished frame), the After DLSS / finished frame group (its own passes, model resolution after DLSS and image settings) and per-pass settings, model brightness and its scale, keep the game's sky, more mask rules (dark areas, fast motion), model every Nth frame (after the upscaler only), the toggle key, the Colour group: saturation, contrast and detail of the model's change, gamut guard, dither, hue, grey, shadow and highlight protection and a look-up table, the HUD group: finding the HUD and HUD regions on the finished frame, and the Sharpening group: adaptive sharpening (CAS) and Clarity on the finished frame. |
| Composition | How the model's answer is blended back on the after-the-upscaler path: detail and colour strength, highlight guard, model resolution at the finished frame (the Model tab's row of that name as a percent; shown while the model runs there), the reversible proxy mode, transfer mode, colour trust, ratio smoothing, ghost guard, apply model edit, hold frame, and the white point; HDR input and Colour mode are shown but not used yet. |
| Debug | Compare views (side by side or wipe, split, zoom, swap), debug views (original/proxy, raw answer, amplified diff, colour trust, the composite before colour trust, and what the edit cache rejected before the upscaler), the edit cache at work (frames with and without the network, the share it rejected, its cost), the scene cuts the model started afresh on, and captures: take one (the next frame as before/after PNGs, with what happened) and open the captures folder. |
| Status | **Proton copies out of date** (shown only when a Neural Forge Proton copy is older than the Proton it was made from, or its name lacks "Proton" so Steam Cloud skips the saves in its prefix: the copy, both versions or the Steam Cloud problem, and the games that run with it; see [Proton with DLSS parameters](#proton-with-dlss-parameters)), Telemetry (the model, the game, the frame rate, and a graph of the time per frame and the model's GPU time), layer state, **Model placement** (before the upscaler with DLSS's render size and missed frames, after DLSS with its output size, both, waiting for DLSS Super Resolution, paused with the game's DLSS (a menu or loading screen), DLSS's input found but not held and why, or after the upscaler; on the finished frame, the size the model runs at and its share of the frame), **Settings in use** (before DLSS, after DLSS / finished frame, or both), **Tested game** (where the model ran in the running game in testing and the version that was, with its setup notes as the tooltip; see [Tested games](#tested-games)), **HDR** (the HDR verdict, see below), the model, reset and profiles, and **Diagnosis**: Diagnose (the same checks as `neural-forge-cli doctor`) and Save report. |
| Setup | The model (present, or extract it from `nvngx_dlssnr.dll`), which network runs (Full network, the default, or Small network; a running game switches at once), your installed Steam games with a Neural Forge switch each, the executable it targets and an edit button to choose another (a game whose folder ships anti-cheat says which, and asks before it is switched on; a tested game says where the model runs in it), the launch option to copy by hand for a game you pick, **Proton with DLSS parameters** (below) and **Uninstall…** (see [Uninstall](#uninstall)). |

![Status tab, lower half, while Cyberpunk 2077 runs: the layer and the model's placement, where the model ran in the game in testing, the HDR line with the game's HDR10 output and the desktop's HDR state, the model, reset and profiles, and Diagnosis](../screenshots/status-details.png)

**The HDR verdict** (the Status tab's HDR line, `hdr_verdict=` in `neural-forge-cli shmctl status`, Save report and the
game's log as `[layer] HDR: ...`) says in one line whether the game presents HDR and, when it does not, why:
"game outputs HDR10"; "game outputs SDR; HDR10 was available" (the game's own HDR setting is off); "game asked for
SDR although HDR metadata was sent" (the game's HDR setting is on but its window is SDR) or "game outputs SDR",
each followed by why the window had no HDR when it had none (gamescope without `--hdr-enabled`, Proton without
`PROTON_ENABLE_WAYLAND=1 PROTON_ENABLE_HDR=1`, or the desktop's HDR off). In brackets follow the window's format and
colour space, whether its surface offered an HDR colour space, the first HDR metadata the game sent, whether
gamescope's layer is loaded and Proton's two HDR switches; after them the desktop's HDR state per display, read from
GNOME (Mutter's display configuration), KDE Plasma (`kscreen-doctor`), Hyprland (`hyprctl`: the colour-management
preset `hdr` or `hdredid` is HDR on; any other preset is named as it is, because with `render:cm_auto_hdr`, on by
default, a fullscreen HDR game switches the display to HDR) or sway (`swaymsg`); a gamescope session says so. COSMIC does not report HDR yet. On any
other desktop, or when the desktop's tool is missing or does not answer, the line says the state was not detected and
why, rather than calling it off.

Before the upscaler the network runs on every frame while the camera is still and on every second
frame while it moves; the frame in between reuses its last result, moved with the game's motion and
checked against depth and colour (the edit cache). Where the picture changes completely from one frame
to the next (a cut in a cutscene, a respawn, a camera switch), the model starts afresh instead of blending
in the previous scene. The model's answer is written straight back (there is no
composition step), so "Model every Nth frame" and the Composition tab only change the after-the-upscaler
path. The Model tab's tuning and the switch apply to both.

**Strength presets** set intensity, local tone, local structure and skin structure together, in every pass: a
pass that had its own values for those four follows the preset again. **Reference** is Neural Forge's reference
look, so it also puts the style and the colour of the edit back to their defaults (style Default; saturation,
contrast and detail of the edit at 1; the hue, grey, shadow and highlight protections and the LUT at 0; the gamut
guard on), for every pass. The other presets leave the style and the colour of the edit as they are. The menu
shows a preset only while everything it sets is in place, and "Custom" otherwise: with a saturation of 2 or a
style on, the four values at 1.00 are not Reference, and choosing Reference resets them.

| Preset | Intensity | Local tone | Local structure | Skin structure | What it matches |
|---|---|---|---|---|---|
| Light | 0.45 | 0.55 | 0.25 | 0.15 | A light touch. |
| Moderate | 0.70 | 0.80 | 0.55 | 0.40 | In between. |
| Reference | 1.00 | 1.00 | 1.00 | follows local structure | NVIDIA's own defaults for the network; Neural Forge's default. |
| Overdrive | 1.30 | 1.25 | 1.45 | 1.20 | Stronger than NVIDIA's defaults, and stronger than NVIDIA's own runtime can go: it stops intensity at 1, so its intensity of 1.30 is Neural Forge's alone. |
| Remix | 1.00 | 0.30 | 0.70 | 0.50 | RTX Remix's defaults for its DLSS neural rendering. |

NVIDIA's own runtime stops intensity at 1: anything above it gives exactly the picture of 1. Neural Forge allows 0
to 4, and above 1 it pushes the model's change further than NVIDIA's runtime ever shows it (1.5 changes the frame
one and a half times as much). Local tone and local structure above 1 are NVIDIA's too: its runtime does not stop
them at 1. Skin structure acts only with the auto mask on, in NVIDIA's runtime and here.

**Keep the game's sky** (on by default) leaves the sky untouched before the upscaler: no edit where the
game's depth is at the far plane, fading in over the distance just in front of it. **More mask rules** can
also fade the edit out in dark areas or in fast motion (both off by default). Together they are a per-pixel
mask of the model's intensity and structure, after NVIDIA's control mask (the semantics come from
GrimsVerk's runtime research).

**Passes** (1 to 10, default 1) runs the model that many times over each frame, before or after the
upscaler: every pass after the first works on the previous pass's picture. Each pass costs about as much
GPU time as the first, and the effect builds up with every pass. In GTA V Enhanced at 3840x2160 (DLSS
Balanced) with frame generation 4x on an RTX 5070 (real frames per second, pass 4 of the built-in benchmark,
one run each, 2026-11-10; 58.1 with the model off):

| Network | 1 pass | 2 passes | 3 passes |
|---|---|---|---|
| Small | 41.0 | 33.6 | 28.3 |
| Full | 36.7 | 27.4 | |

Two passes of the small network cost a little more than one pass of the full network, and look
over-processed: grittier stone and noisier roads. Each pass keeps its own history, so the passes do not
blend toward each other's pictures over time. **Per-pass settings** (Edit…) let each pass use its own
intensity, local tone, local structure, skin structure, style, auto mask, model resolution, colour of the
change or placement instead of the Model tab's. Where the model runs after DLSS or on the finished frame, the
[After DLSS / finished frame](#after-dlss-and-the-finished-frame) group can give the passes their own count and
values.
**Pass feedback** (0 to 1, default 1) sets how much of a pass's picture the next pass works on; lower
values keep more of the pass's own input, so the passes add less to each other.

**Model resolution** is two settings in the Model tab, one under the other, because the model works on
different pictures:

- **Model resolution before and after DLSS** is the size with Placement Before the upscaler or After DLSS, as a
  share of the picture the model works on there (DLSS's input before the upscaler, DLSS's output after it). Each
  pass can have its own in the per-pass settings, and the After DLSS / finished frame group can give the size after
  DLSS its own (**Model resolution after DLSS**, below).
- **Model resolution at the finished frame** is the size with Placement Finished frame, and wherever the model
  runs on the finished frame because it cannot run before or after DLSS, as a share of the frame. It is for every
  pass there, and the Composition tab's "Model resolution at the finished frame" is the same setting as a percent.

"Full" in the first row says nothing about the second: with Placement Finished frame only the second one counts.
The Status tab's Model placement line says the size in use on the finished frame ("the model runs at 1024x768,
50% of the 2048x1536 frame").

Both take **Full** (the default), **Quality** (66.7%), **Balanced** (58%), **Performance** (50%) or
**Ultra Performance** (33.3%). Below Full the model works on a
downscaled copy of the frame and its change is brought back to full size, following the frame's own edges,
so the frame keeps its own detail; the model costs less GPU time and memory but adds less detail of its own.
Before the upscaler the frame is already small (2228x1253 in GTA V at 4K with DLSS Balanced, 1486x836 at
1440p) and the smaller sizes keep little of the model's detail; after DLSS, on the full output (with Ray
Reconstruction), Performance keeps most of it for about a fifth more frames (Crimson Desert at 4K: 84 against
70 fps shown in the [dated measurements](history/measured-results-2026-11.md)). A smaller size does not give a softer copy of the
full-size change but a different one: on area-reduced GTA V Enhanced frames at 2560x1440, the small network's
change enlarged bilinearly at 75% and 50% correlates 0.94 and 0.90 with its full-size change, with 43% and 47%
different, mostly in fine detail. Separate game runs with the default full network on the finished frame took
22.5, 14.0 and 7.2 ms of server wall time per evaluation (`server_eval_ms`) at 100%, 75% and 50% on the Composition
tab's **Model resolution after the upscaler** ([LESSONS.md](LESSONS.md), November 23). Full is the frame exactly as
without the setting. Each pass can have its own model resolution in the per-pass settings: a pass works
on the previous pass's full-size picture at its own size. Changing it starts the model's history afresh
and shows a moment of untouched frames while the model is prepared for the new size.

**Model brightness** (Model tab) sets how bright the picture the model works on is, before the upscaler and
after DLSS; the game's own brightness is kept either way, because the picture is brought back exactly
afterwards. **Game** (the default) uses the exposure the game gives DLSS (measured from the frame instead where a game's is always 0, or too small to use, or, for as long as it does, where the game hands DLSS a frame it already brightened and its steady exposure would make the model's picture far too dark: Clair Obscur: Expedition 33; the layer log says so with `the colour input looks pre-exposed`, and `no longer looks pre-exposed` when it goes back). **Auto** measures it from the frame, within half
to 16 times the game's own so night stays night, for games that give the model a very dark picture: in daytime
Crimson Desert's has a median brightness of 0.14 of white with Game and 0.50 with Auto. How the model treats the
shadows changes with it, so compare the two in the game. **Model
brightness scale** (0.25 to 4, default 1) brightens (above 1) or darkens (below 1) what the model sees on top
of either. `neural-forge-cli shmctl set preupscale_exposure game|auto` and `shmctl set preupscale_brightness
1.5` do the same from a terminal.

**Colour** (Model tab) shapes the model's change to the frame instead of the frame, before and after the
upscaler. **Saturation**, **contrast** and **detail of the change** (0 to 4, default 1) scale how much the
model changes colour, how much it brightens or darkens, and its fine detail against its broad change; at 0
the frame keeps its own colours, its own brightness, or only the broad change. They apply to every pass, and
the per-pass settings can give a pass its own. **Gamut guard** (on) shortens a change that would push a
colour past what the frame can hold instead of clipping one channel, so the hue stays. **Dither** (off)
breaks up banding in smooth gradients after the upscaler. Four **protections** (0, off, to 1) keep parts of the
frame's own look against the model's change, judged by eye-matched colour (Oklab): **Hue protection** keeps each
colour's hue (the model may still make it more or less colourful, brighter or darker), **Grey protection** keeps
greys free of a tint, **Shadow protection** holds back darkening of what was already dark and **Highlight
protection** holds back brightening of what was already bright. Shadow protection also takes away much of the
detail the model adds in darker textures, since that detail is darkening. **Look-up table** applies a 3D `.cube` file (17 to
65 points; the Choose button or `neural-forge-cli shmctl lut FILE`) to the last pass's result where the model
changed the picture: its strength (0, off) grows with the size of the change and is full at **Look-up table
full at**, so a pixel the model left alone keeps its colour. A table that is removed or cannot be read stops
applying, before and after the upscaler alike; so does one whose `DOMAIN_MIN` to `DOMAIN_MAX` span in a channel
is below 0.000001 or too wide to give a usable grid, which the Choose button and `shmctl lut` refuse with the reason. At their defaults the picture is exactly the model's.

**Placement** (Model tab) sets where the model runs in the frame: **Auto** (the default; see
[How it works](#how-it-works)), **Before the upscaler** (with Ray Reconstruction on, the finished
frame), **After DLSS** (on DLSS's output, before the game's HUD and post-processing, at the output
resolution, so it costs more than before the upscaler; where a game's DLSS output cannot be held, it runs
where Auto would) or **Finished frame** (on the presented frame, HUD included; DLSS gets its input
untouched). **Second GPU shows the frame** (Model tab, with a second GPU and Finished frame): see
[The model on a second GPU](#the-model-on-a-second-gpu). Model resolution before and after DLSS applies after DLSS too, as a share of the output size; at Finished frame the Model tab's other row, Model resolution at the finished frame, does. Each pass can have its
own placement in the per-pass settings, so pass 1 can run before the upscaler and pass 2 after DLSS, each
with its own settings and history. Passes run in the frame's order: a pass placed earlier than the pass
before it runs where that one does, and passes on the finished frame after passes held in the game's frame
run after DLSS instead (the model serves one of the two at a time); the log says when a placement is moved.
The passes and values used after DLSS and on the finished frame can differ from the ones before the upscaler: see
[After DLSS and the finished frame](#after-dlss-and-the-finished-frame).
`neural-forge-cli shmctl set placement auto|before|upscaled|present` (and `pass2_placement`, ...) does the
same from a terminal.

What the placement trades: before the upscaler the model works on DLSS's smaller render frame, so it costs much less,
but on a smaller frame NVIDIA's network draws a different change from the one it draws on the full output. In GTA V
Enhanced at 2560x1440, the default full network took 7.0 ms of GPU time per evaluation before the upscaler at DLSS
Balanced, with the edit cache skipping about half the frames. On the finished frame at 100% working scale it took
22.5 ms of server wall time per evaluation; these are different timing metrics. In a separate small-network test,
area-reduced frames with bilinearly enlarged changes correlate about 0.95 (DLSS Quality size), 0.92 (Balanced)
and 0.90 (Performance) with the full-size change, a third to a half different, mostly in fine detail
([LESSONS.md](LESSONS.md), November 23). After DLSS at **Model resolution Full**, or on the finished frame at
**Model resolution after the upscaler 100%** (Composition tab), is closest to the network's full-size picture,
and slowest.

**The game's own sharpening.** With the model after DLSS or on the finished frame, set the game's own
upscaler sharpening (its DLSS, FSR or XeSS sharpness slider) to 0: the model takes the grain that sharpening adds
for detail and strengthens it. This is a community observation from AMDLSS5, not a measurement of Neural Forge's; in
GTA V Enhanced, whose DLSS sharpness slider made no measurable difference to flicker on the finished frame, it
changes nothing. Before the upscaler it does not apply: the model runs before DLSS sharpens.

**HUD on the finished frame** (Model tab): where the model runs on the finished frame, the game's HUD is in
the picture. **Find the HUD** (on) keeps the model's change off what stays still and sharp while the
picture moves: text, icons, the minimap. It needs a few seconds of movement to find them, and a still
scene (a menu, a paused game) never adds to what it found. **HUD regions** are up to eight rectangles in
percent of the frame: **Keep** has no change inside, **Soften** keeps the change's strength (a share) inside;
the change comes back over a few pixels around each one. A region is cut at the frame's edges (Left at 90 %
leaves at most 10 % of width), and the list shows what is kept. With a history after the upscaler, the history is
not used under the HUD either, so changing HUD text leaves no trail. They are saved as `set_hud_regions` in
`config.ini` and can be set with `neural-forge-cli shmctl set hud_regions "0,0.88,0.3,0.12;0.7,0,0.3,0.1,soften,0.5"`
(left, top, width, height in 0-1, then `keep` or `soften` and the strength). Before the upscaler and after
DLSS the HUD is not drawn yet, so neither setting applies there. The regions also keep the sharpening off the
HUD (below), wherever the model runs.

**Sharpening** (Model tab) works on the finished frame in every game, whatever the placement: each presented
frame (frame generation's too) is sharpened just before it is shown, after the model, so the model never sees
it. Both filters are off at 0, the default. **Adaptive sharpening (CAS)** is AMD FidelityFX Contrast Adaptive
Sharpening: each pixel is sharpened by as much as its neighbours leave room for, so soft detail gets the most
and edges that are already sharp, and flat areas, get little; about 0.7 is CAS's own default and 1 its
strongest. **Clarity** (0 to 2) lifts local contrast of brightness: the difference between each pixel and a
blurred surround of **Clarity radius** pixels (at 1440p, scaled with the resolution; 2 to 64, default 16) is
added back times the strength, the same to all three colour channels, so colours keep their hue. **Clarity
midtones** (0.5) keeps it off the darkest and brightest parts (0 evenly, 1 midtones only), and **Clarity edge
protection** (0.5) stops the blur at strong brightness edges so they do not grow bright or dark halos. The
**HUD regions** apply: nothing inside a Keep region, the strength's share inside a Soften one (Find the HUD
does not apply here). Clarity does not use the game's depth: on the presented frame there is none to use.
GPU time a presented frame at 3840x2160 on an RTX 5070: 0.69 ms for CAS, 0.86 ms for Clarity at radius 16 (1.05 ms
at 64), 0.94 ms for both (at 2560x1440: 0.28, 0.32, 0.43 and 0.37 ms); most of it is copying the frame out and back. It is paid on every presented frame, so with
frame generation 4x four times a rendered frame. `neural-forge-cli shmctl set sharpen_cas 0.5` (and
`clarity_strength`, `clarity_radius`, `clarity_midtones`, `clarity_edges`) does the same from a terminal, and
a game can have its own sharpening like any other setting ([Settings for one game](#settings-for-one-game)); `NEURAL_FORGE_SHARPEN` overrides it for one launch, for comparisons. A capture (the Debug tab's Capture button) shows the frame
sharpened where the model runs in the game's frame (before the upscaler or after DLSS), and before the
sharpening where the model runs on the finished frame.

![Per-pass settings: the pass, and an override switch for each of intensity, local tone, local structure, skin structure, style, auto mask, model resolution, edit saturation, edit contrast, edit detail and placement, each off](../screenshots/passes.png)

### After DLSS and the finished frame

The model costs much more after DLSS than before the upscaler: after DLSS and on the finished frame it works on the
output resolution, before the upscaler on the smaller render resolution. A game can also move the model there by
itself: with Placement Auto, turning on Ray Reconstruction moves it after DLSS, and where DLSS's output cannot be held
(or DLSS is off) it runs on the finished frame. The **After DLSS / finished frame** group in the Model tab (under the
model resolutions) holds the settings for those frames, so the passes and the size can be lower there without
changing them before the upscaler:

- **Passes after DLSS**: how many times the model runs over a frame where no pass runs before the upscaler (after
  DLSS's output or on the finished frame). **0** (the default) is the same as before DLSS: the Passes setting.
- **Model resolution after DLSS**: the size the model works at on DLSS's output, as a share of it, with the same
  choices as the other model resolutions. **Same as before DLSS** (the default) uses Model resolution before and
  after DLSS. On the finished frame the Model resolution at the finished frame applies, as before.
- **Image settings after DLSS** (Edit…): the intensity, local tone, local structure, skin structure, style, auto mask
  and the saturation, contrast and detail of the edit, each with its own switch, as in the per-pass settings. A value
  switched on replaces the Model tab's for every pass after DLSS or on the finished frame; the rest follow the
  Model tab.

Each one is the same as before DLSS until it is changed, so nothing changes for a setup that does not use the group.
The layer picks the group from where the model runs on each frame, so it follows Auto and the fall-backs while the
game runs: Ray Reconstruction switched on in the game's menu moves the frames to the group's settings (the network is
prepared for the new size first, as on any change of size). A pass's own value in the per-pass settings still comes
first, after DLSS too. A frame with pass 1 before the upscaler runs the Passes setting's count; its passes placed
after DLSS in the per-pass settings use the group's image settings and model resolution. The strength presets also
reset the group's own strengths, as they do for the passes. The Status tab's **Settings in use** line says which
group the current placement uses. They are saved as `set_after_passes`, `set_after_scale` (0 for the same as before
DLSS), `set_after_overrides` and `set_after_intensity`, ... in `config.ini`, can be set per game, and
`neural-forge-cli shmctl set after_passes 1` (or `after_scale 0.5`) does the same from a terminal.

![Model tab, the After DLSS / finished frame group: Passes after DLSS at 0 (the same as before DLSS), Model resolution after DLSS set to Same as before DLSS, and Image settings after DLSS with its Edit button](../screenshots/after-dlss.png)

![After DLSS image settings: an own-value switch for each of intensity, local tone, local structure, skin structure, style, auto mask, edit saturation, edit contrast and edit detail, each off](../screenshots/after-dlss-settings.png)

Settings are live: the GUI and the running layer share them through shared memory.
`neural-forge-cli shmctl status|set|toggle|capture` does the same from a terminal. The Debug tab's
Capture button (and `shmctl capture`) saves the next presented frame before and after Neural
Forge's composition and says what happened: where the files are and whether the effect changed the
frame, or why nothing was written; clicking again while it waits cancels it, and a request no game
takes is withdrawn after 5 seconds. On a shared presenting queue, captures read back after the GPU
finishes on a worker; a series captures the next available frames, skipping presents while its
previous pair is still being read or written. The game keeps presenting.

![Debug tab: compare mode, split, zoom and swap, the debug view, the edit cache and scene cuts, and Captures with the Capture button and the captures folder](../screenshots/debug.png)

### Proton with DLSS parameters

To run the model before or after DLSS the layer needs what the game gave DLSS: its input and output images, the camera
jitter, how the motion vectors are measured, a reset, the exposure. Games run with a **Neural Forge copy of Proton**
hand the layer exactly that, by name (docs/PROTON_NGX.md). A DLSS game without one keeps the model off (the status
and `doctor` say so), unless you choose the finished frame as the placement; games without DLSS run on the finished
frame as before. This placement and wrapper requirement applies to NVIDIA's own driver. AMD and the tested
NVK route use the finished frame without NGX records.

**Switching a game on sets its Proton.** With Steam closed, switching a game on in the Setup tab (or `neural-forge-cli
enable GAME`) also sets the game's Steam compatibility tool to a Neural Forge copy of the Proton it runs with (of
Steam's default, else Proton Experimental), making the copy first if there is none; switching it off (or `uninstall
--purge`) puts back the Proton it had. A Proton chosen for the game that is not installed is refused, never replaced
with another; a native Linux game keeps running without Proton. Copies are made from Proton 10 or newer (Wine 10+):
the wrapper finds the game's process through Wine's `ProcessWineUnixPid`, which Proton 8 and 9 lack. Neural Forge edits Steam's `config/config.vdf` for this the way ProtonPlus and
ProtonUp-Qt do, only while Steam is closed, with a backup beside it. Restart Steam after a new copy was made.

The Setup tab also lists your installed Protons (GE-Proton, Proton-CachyOS, Valve's Proton and Proton Experimental) with
**Make copy**. The copy is made next to the original in Steam's `compatibilitytools.d`, named `<version>-NeuralForge`
(`GE-Proton11-12-NeuralForge`), with `Proton-` before it when the version name does not say Proton
(`Proton-experimental-11.0-20261105c-x86_64-NeuralForge`, `Proton-hotfix-20261110-x86_64-NeuralForge`,
`Proton-cachyos-11.0-20261015-slr-NeuralForge`): Steam maps a game's Steam Cloud save folders (AppData, Saved Games,
Documents) into its Wine prefix only for a tool whose name contains "Proton", and syncs none of those saves with any
other. On the same drive it takes no space (hard links). It differs from the original in one
thing: NVIDIA's NGX core (`_nvngx.dll`) is reached through Neural Forge's small wrapper, which passes every DLSS call on
unchanged. Your original Proton is not changed. Then:

1. Restart Steam (it lists new Protons when it starts).
2. In the game's Properties > Compatibility, tick "Force the use of a specific Steam Play compatibility tool" and
   choose the copy.

A copy whose original has changed since (a new GE-Proton in a "Latest" folder, a Proton Experimental update) is out of
date: it keeps the older Proton's files, so a fix the new version brings is missing from it. So is a copy whose name
lacks "Proton": Steam Cloud does not sync the saves its games keep in the prefix. The
Status tab says so (**Proton copies out of date**: the copy, its two versions or the Steam Cloud problem, and the games
that run with it), the game's layer log gets a
`[proton]` line at launch (`NEURAL_FORGE_LOG`, see Files), `doctor` reports it (and warns when Steam changed a Proton's files in place after a copy was made from it), and the Setup tab marks it with
**Make again** (`proton-tool update`; so is a copy that holds another NGX wrapper than the installed Neural Forge): with
Steam closed it makes the copy again (a new version or a name without "Proton" under its new name, its games, Steam's
default Proton included, moved over and the old copy removed; Steam syncs their saves when Steam starts or the game next
runs), or puts the new wrapper in place. With Steam running it makes the new copy and keeps the old one; press it again
once Steam is closed. Switching on a game that is set to such a copy does the same. While a copy waits for **Make
again**, its Proton has no **Make copy** button. A copy whose original was deleted (ProtonUp replaced it with a newer
version) keeps working as it is; if its name lacks "Proton", **Make again** renames it in place (it holds its own
files) and moves its games with it. Updating Neural Forge refreshes the wrapper in copies owned by that install. A copy a
running game uses is never replaced or removed. `PROTON_NO_NEURAL_FORGE_NGX=1 %command%` in a game's launch options turns the wrapper off for
that game while it keeps the copy. Online games with anti-cheat may refuse a changed module: use the copy for
single-player games. From the CLI: `neural-forge-cli proton-tool list|create SOURCE|update|remove NAME`.

A normal install adopts Proton copies made without an ownership record and updates
their wrapper. An install into another data folder leaves those unowned copies alone.
Both leave copies owned by another data folder untouched and report the skip.

### Settings for one game

Every game uses the same settings unless it has some of its own. **Settings for**, the bar under the tab
switcher, picks whose settings the tabs show and change: **All games**, or one of your installed Steam games
(and any other game that has settings of its own or is running). A game's own settings are only the ones you
change while it is picked; every other setting follows All games, so a later change there still reaches it.
Setting a value back to the All games value removes it from the game's own. While a game is picked, each setting
it has its own value of is marked **This game**, with a button beside the mark that drops just that one (the
setting follows All games again); settings without the mark follow All games. **Restore defaults** removes all of
the game's own settings. The line beside the menu says how many it has and whether it is running.

When a game starts, its own settings are put on top of the settings for all games, and the menu switches to
it, so a change you make while it runs is saved for that game. A game without settings of its own runs with the
settings for all games. Picking another entry shows that entry's settings in the running game too, until you
pick the game again or start it again. Reset and loading a profile change the settings shown.

A Steam game is known by its app id; a game outside Steam by its executable's name (`exe:game.exe`). They are
saved in `~/.config/neural-forge/games.ini`, one `[570]` or `[exe:game.exe]` section per game holding only its own
`set_<name>=` lines. From a terminal: `neural-forge-cli game-settings list`, `show GAME`,
`set GAME NAME VALUE` (the names and values `shmctl set` takes) and `clear GAME [NAME]`. Neural Forge can ship
settings for games that need their own; none of the tested games does, so none are built in now. Your own
settings win over built-in ones, and an update never changes your files.

## Tested games

Serious Sam Fusion 2017 is tested in a real level with native Vulkan at
2560×1440 and the full network: RTX 5070 on NVIDIA 620.85.02 at 47–50 fps;
RTX 5070 on the tested patched NVK driver at 54 fps; Radeon AI PRO R9700 on
RADV, Mesa 26.2.4, at 65 fps (finished frame only, no history). A distribution's
stock NVK is untested and lacks the support listed in
[the NVK capability inventory](NVK_DRIVER.md).

Shadow Warrior 3: Definitive Edition is tested under Proton on RTX 5070 with
NVIDIA 620.85.02: 88 fps in the first level at 2560×1440, before the upscaler
at 1488×836 inside DLSS (29 December 2026). F11 also toggles
the game's own window mode.


The other DLSS entries retain their last verified records in `data/games.toml`; they are not new
AMD or NVK tests. They were run on the test machine (RTX 5070, 2560x1440 or 3840x2160, NVIDIA's driver,
Proton) with its own settings as found:
DLSS on, the game's frame generation on wherever it has it, no frame-rate cap. In each one the model
ran with no missed frames and no GPU fault. GTA V Enhanced (`FrameLimit` 120), Cyberpunk 2077, Red Dead
Redemption 2 and Crimson Desert were run again at 3840x2160, the last three with the game's HDR (HDR10) on
(Proton-GE with `PROTON_ENABLE_WAYLAND=1 PROTON_ENABLE_HDR=1`); GTA V has no HDR. God of War was run at 2560x1440
with its HDR on the same way.

The same facts, with the version each game was last seen working in and its known issues, are built into the app:
the Status tab's **Tested game** line shows the running game's, the Setup tab's games list says where the model runs
in each tested game, `neural-forge-cli games --tested` lists them all and `neural-forge-cli games --tested GAME` shows
one game's setup notes. Diagnose says when the model runs somewhere else in a tested game than it did in testing.
Users have reported the model before the upscaler, inside DLSS's buffer, in Stellar Blade, Indiana Jones and the
Great Circle and Clair Obscur: Expedition 33 (#51); the list carries them too.

| Game | Engine, API | DLSS used | Where the model runs |
|---|---|---|---|
| Serious Sam Fusion 2017 | Serious Engine, native Vulkan | None | Finished frame; full network, NVIDIA / tested patched NVK / RDNA 4 RADV (no history on AMD) |
| GTA V Enhanced | RAGE, DX12 | Super Resolution, Frame Generation 4x | Before the upscaler |
| Crimson Desert | BlackSpace, DX12 | Ray Reconstruction, dynamic Frame Generation | After DLSS with Ray Reconstruction on; before the upscaler, inside DLSS's buffer, with it off |
| GTA San Andreas - The Definitive Edition | Unreal Engine 4, DX11 | Super Resolution | Before the upscaler, inside DLSS's buffer |
| Metro Last Light Redux | 4A Engine, DX12 | Super Resolution (the game's own DLSS 5 NR off) | Before the upscaler, inside DLSS's buffer |
| God of War (2018) | Santa Monica Studio, DX11 | Super Resolution | Before the upscaler, inside DLSS's buffer |
| Marvel's Spider-Man Remastered | Insomniac, DX12 | Super Resolution, Frame Generation | Before the upscaler |
| Shadow Warrior 3: Definitive Edition | Unreal Engine 4, DX12 (Proton) | Super Resolution | Before the upscaler, 1488×836 inside DLSS; RTX 5070 / NVIDIA 620.85.02, 88 fps at 2560×1440; F11 also toggles window mode |
| Lords of the Fallen (2023) | Unreal Engine 5, DX12 | Super Resolution, Frame Generation (launch option `-DLSSFG`) | Before the upscaler, inside DLSS's buffer |
| Remnant II | Unreal Engine 5, DX12 | Super Resolution, Frame Generation | Before the upscaler, inside DLSS's buffer |
| Hogwarts Legacy | Unreal Engine 4, DX12 | Super Resolution, Ray Reconstruction, Frame Generation | After DLSS with Ray Reconstruction on; before the upscaler, inside DLSS's buffer, with it off |
| Cyberpunk 2077 | REDengine 4, DX12 | Super Resolution, Ray Reconstruction, path tracing, Frame Generation 3x (its built-in benchmark) | After DLSS with Ray Reconstruction on; before the upscaler, inside DLSS's buffer, with it off; After DLSS on request either way |
| Red Dead Redemption 2 | RAGE, Vulkan | Super Resolution (Quality) | Before the upscaler, inside DLSS's buffer, on a compute queue shared with the game |

Setup notes for these games:

- **Red Dead Redemption 2** runs on Vulkan (Settings > Graphics > Advanced > Graphics API). Start it through Steam as
  usual (its Rockstar launcher checks Steam). The model runs only before the upscaler there, so turn DLSS on.

- **GTA San Andreas - The Definitive Edition** resets its Frame Rate setting to 60 at every launch,
  whatever its settings files say (a game bug). Set it to Unlocked in Options > Graphics each time.
- **Shadow Warrior 3** greys out its NVIDIA DLSS option while FidelityFX CAS is on (Settings >
  Video): set CAS to Off and DLSS becomes selectable. Its first launch also benchmarks the machine and
  picks the Low preset under Proton; set Overall Quality yourself.
- **Marvel's Spider-Man Remastered** starts with DLAA-like dynamic resolution (target 60 fps), V-Sync
  on and frame generation off: set Upscale Quality to a fixed mode, Frame Generation to DLSS Frame
  Generation and V-Sync off (Settings > Display and Graphics).
- **Crimson Desert** compiles shaders on its first launch after a Neural Forge update; the effect
  starts once it is in the world.
- **Lords of the Fallen (2023)** has no Frame Generation option in its menu: the developers turned
  DLSS Frame Generation off in patch 1.009 (October 2023), and the launch option `-DLSSFG` turns it
  back on (patch 1.1.193): add `-DLSSFG` after `%command%` in the launch options Neural Forge wrote
  (`NEURAL_FORGE_ENABLE=1 NEURAL_FORGE_TARGET_EXE=<exe> %command% -DLSSFG`). While the game's settings file
  says frame generation is on (`DLSSFrameGenerationEnabled=True` in
  `AppData/Local/LOTF2/Saved/Config/Windows/GameUserSettings.ini`), VSync and Reflex are on and
  greyed out; set it to `False` with the game closed to change them, at the cost of frame generation.

## Environment variables

Set in a game's launch options unless the table says otherwise. Every variable was checked against
the code (`crates/`). Variables about DLSS input, holds, motion, depth, exposure and the edit cache apply
to NVIDIA's own driver only. AMD ignores the history variables and always resets each frame. NVK uses
the NVIDIA finished-frame implementation; it cannot use the DLSS hold diagnostics. General settings,
HDR, captures, logging and hotkeys apply to all three routes.

| Variable | Read by | Effect |
|---|---|---|
| `NEURAL_FORGE_ENABLE=1` | layer (manifest) | Turns the layer on for this game. |
| `NEURAL_FORGE_DISABLE=1` | layer (manifest) | Forces it off, overriding `ENABLE`. |
| `NEURAL_FORGE_TARGET_EXE=a.exe,b.exe` | layer | Only these executables (case-insensitive basenames) may use the layer, even one whose name is on the built-in list of launchers and helpers (a game whose executable is `Launcher.exe`). Switching a game on sets it to the game's own executables. Without it, the first process not on that list to present steadily takes the layer. |
| `NEURAL_FORGE_PREUPSCALE=off` | layer | Rollback: the network is not loaded, so no frame is changed (the layer log says so once). The model on the finished frame is the Placement setting's Finished frame instead. Unset (or `model`) is the default. An unknown value is logged and treated as `off`. |
| `NEURAL_FORGE_PREUPSCALE=dump\|identity\|roundtrip` | layer | Diagnostics: write DLSS's input to `captures/`, hold without the model (raw copy back), or run the HDR encode and decode with no model. They wait for their own work inside the game's submit, so a submit that waits on an event or on a timeline value not reached yet goes to DLSS untouched. See [RUNNING_AND_MEASURING.md](RUNNING_AND_MEASURING.md). |
| `NEURAL_FORGE_PRE_RR=1` | layer | Experimental, opt-in. In games that run DLSS Ray Reconstruction, run the model before Ray Reconstruction instead of after it: the network's answer is turned into a smoothed brightness change (within half and double) that is applied to Ray Reconstruction's input, so it keeps its own denoising. Needs the Neural Forge Proton (NGX's records). The network then runs on every frame there (no edit cache). Checked in one game so far, by a user (Cyberpunk 2077, 4K path tracing, RTX 4090, #63): clean edges and no trails in stills, flicker not judged; it cost 12 ms a frame there (54.8 to 32.6 fps). If the picture flickers or ghosts, leave it unset (the default: the model runs after Ray Reconstruction). Games without Ray Reconstruction are not affected. |
| `NEURAL_FORGE_EDIT_CACHE=off` | layer | Before the upscaler, run the network on every frame instead of the edit cache's cadence (every frame while the camera is still, every second frame while it moves), with none of the cache at all (the game's depth is neither made copyable nor copied). For A/B comparisons, benchmarks and rollback; unset (or `on`) is the default. An unknown value is logged and the cache stays on. |
| `NEURAL_FORGE_GAME_RESET=off` | layer | Before the upscaler, ignore the game's own signal that DLSS should start afresh (a camera cut the game knows of; read where Neural Forge knows how the game's DLSS passes it on, such as GTA V Enhanced), so the model keeps its history through it. For testing; unset (or `on`) is the default. |
| `NEURAL_FORGE_EXPOSURE_JUMP=off\|N` | layer | Before the upscaler, how much the frame's exposure must change between two frames of the model for it to start afresh: N stops, above 0 and up to 16 (default 1, twice or half as bright), or `off` to keep the history through any change. For testing; an unknown value is logged and the default stays. |
| `NEURAL_FORGE_SCENE_CUT=off\|N` | layer | Before the upscaler, how different two frames must be for the model to start afresh: the mean change of brightness, 1 to 255 (default 40), or `off` to never start afresh on a cut. For testing; an unknown value is logged and the default stays. |
| `NEURAL_FORGE_PREUPSCALE_PAPER_WHITE=3` | layer | The HDR encode's paper white (default 3; a positive number up to 1000). Tuning only. |
| `NEURAL_FORGE_PIPELINED=1` | layer | After the upscaler: a pipelined present. Higher frame rate, but answers land on later frames and ghost. HDR10 frames are presented untouched in this mode. |
| `NEURAL_FORGE_HDR_REFERENCE_NITS=203` | layer | On the finished frame of an HDR10 game, the brightness (in nits) the network's SDR picture takes as white before its highlight roll-off (default 203, clamped to 80-1000). Higher shows the network a darker picture and lets brighter highlights be changed. Tuning only. |
| `NEURAL_FORGE_HDR_PRESENT=off` | layer | Testing aid: present HDR10 frames on the finished frame untouched, as for float16 ones. |
| `NEURAL_FORGE_SHARPEN=off\|cas=0.5,clarity=0.4,...` | layer | The sharpening of the finished frame for this game, in place of the Model tab's: `off`, or comma-separated `cas`, `clarity`, `radius`, `midtones` and `edges` with their values (clamped to the settings' ranges); a setting not named keeps the Model tab's value. For A/B comparisons; a value that cannot be read is logged and the settings apply. |
| `NEURAL_FORGE_TOGGLE_KEY=F10` | layer | Toggle key by name (`F1`-`F12`, `Home`, `N`...) or Linux key code; overrides the GUI's. |
| `NEURAL_FORGE_HOTKEY_BACKEND=evdev\|x11` | layer | Forces one keyboard backend (default: evdev, then XInput2). |
| `NEURAL_FORGE_HOTKEY_GLOBAL=1` | layer | The toggle key acts even when another window has the focus. By default a press is ignored only while another window is known to have the focus; where that cannot be told (inside gamescope) the key acts. |
| `NEURAL_FORGE_MAX_MODEL_PIXELS=N` | layer | Largest raster the after-the-upscaler path gives the model (default 3840x2160 = 8294400). |
| `NEURAL_FORGE_LOG=/path` | layer | Log file (default: stderr), written by its own thread and rotated to `/path.1` at 64 MiB. |
| `NEURAL_FORGE_LOG_TIME=1` | layer | Testing aid: timestamp every log line. |
| `NEURAL_FORGE_SHM`, `NEURAL_FORGE_UID` | all | The shared-memory file, and the uid its directory is named after. Normally left alone. |
| `NEURAL_FORGE_PROBE_NGX=1` | layer | Testing aid: log the game's DLSS work as it reaches Vulkan ([PRE_UPSCALER_PROBE.md](PRE_UPSCALER_PROBE.md)). |
| `NEURAL_FORGE_PROBE_KERNEL=<name>` | layer | Testing aid: log every word of a named kernel's parameters. |
| `NEURAL_FORGE_LOG_LAUNCH_QUEUES=1` | layer | Testing aid: log which queue each DLSS launch is submitted on. |
| `NEURAL_FORGE_CAPTURE_AT=N:MS[:FRAMES][,...]` | layer | Testing aid: capture the presented frame (or FRAMES consecutive frames) MS milliseconds after DLSS's frames resumed (after a gap) for the Nth time; 1 is the first frames. Several entries, separated by commas, are each taken once. |
| `NEURAL_FORGE_CACHE_DUMP_AT=N:MS[:K][,...]` | layer | Testing aid: dump K (default 16) consecutive holds before the upscaler for the offline replay (`cache-replay`, crates/cache-replay), at the same moments `NEURAL_FORGE_CAPTURE_AT` names. `neural-forge-cli shmctl dump-cache [--holds K]` asks for one now. |
| `NEURAL_FORGE_WARMUP_SECS=N` | layer | Testing aid: seconds of steady rendering before the layer engages (default 5). |
| `NEURAL_FORGE_INLINE=off` | layer | Testing aid: never hold inside DLSS's command buffer. |
| `NEURAL_FORGE_NATIVE_CHAIN=0`, `NEURAL_FORGE_NATIVE_INLINE_CHAIN=1` | layer | Testing aids: barriers between the network's launches instead of counter chaining (before the upscaler), or counter chaining inside DLSS's buffer (where barriers are the default). |
| `NEURAL_FORGE_NATIVE_SKIP_GRAPH=1` | layer | Testing aid: record everything but the network's launches. |
| `NEURAL_FORGE_NATIVE_NO_HISTORY=1` | layer | Testing aid: every network frame without history, as after a reset. |
| `NEURAL_FORGE_PREUPSCALE_TRANSFER=aces\|linear` | layer | Testing aids: `aces` encodes the picture before the upscaler with RTX Remix's transfer (an ACES curve, and on the way back the model's change scaled by each pixel's own ratio, with Remix's highlight recovery); `linear` leaves out the sRGB curve (the network sees linear values, and the edit cache decodes the same way). `srgb` is the default. |
| `NEURAL_FORGE_PREUPSCALE_HIGHLIGHTS=off` | layer | Testing aid: before the upscaler (and on an HDR10 finished frame), apply the model's change to the brightest highlights too: no keeping of clipped values, no fade near the top, no highlight recovery with `aces`. |
| `NEURAL_FORGE_PREUPSCALE_DUMP_FRAMES=N`, `NEURAL_FORGE_PREUPSCALE_DUMP_HAZARD=ignore` | layer | Testing aids for `NEURAL_FORGE_PREUPSCALE=dump`: consecutive frames per dump (default 1); dump even where DLSS's buffer synchronises depth or motion vectors. |
| `NEURAL_FORGE_PROBE_DEPTH=1` | layer | Testing aid: log the depth choice and barriers of the first 120 holds. |
| `NEURAL_FORGE_PROBE_IMAGE=<kernel>[+],...` | layer | Testing aid: copy the images a named CUDA launch reads, before it (or after it with `+`), once, into `captures/probe-<ms>/`. |
| `NEURAL_FORGE_NATIVE_SHARED_ACTIVATIONS=0` | layer | Gives every network activation its own allocation again instead of sharing memory by lifetime (more video memory, same result). |
| `NEURAL_FORGE_OFFLOAD_GPU=same\|N\|vendor:device[@pci-address]` | layer | Runs the model on another GPU (before DLSS, after DLSS with Ray Reconstruction or with Placement set to After DLSS, or on the finished frame): the one at index `N` (decimal) of the list the layer log prints when the game creates its device on a machine with more than one GPU (`[offload] GPU N: ...`), or the one with that PCI vendor and device ID (4 hexadecimal digits each, `10de:2c02`; add `@0000:73:00.0` where two cards share the ID). `same` puts it on a second device of the game's own GPU, which tests the path and saves nothing. Unset or `off`: the game's GPU. See [The model on a second GPU](#the-model-on-a-second-gpu). |
| `NEURAL_FORGE_OFFLOAD_PACING=cpu\|relay\|gpu` | layer | With `NEURAL_FORGE_OFFLOAD_GPU` and the model on the finished frame. Unset or `relay`: a helper thread waits for the game's GPU to copy each frame out, the game's thread for the answer. `cpu`: the game's thread makes every wait of a present itself. `gpu` (experimental, for two-GPU systems): the game's GPU waits for the answer instead of the game's thread, where both GPUs have sync-file semaphores; a late second GPU then holds the game's GPU for as long as it is late (a visible hitch), and one that hangs freezes the game. |
| `NEURAL_FORGE_OFFLOAD_MOTION=float` | layer | With `NEURAL_FORGE_OFFLOAD_GPU` and the model before or after DLSS: the motion vectors cross to the other GPU as two floats a texel (twice the bytes). Unset, they cross as two halves a texel, which is what DLSS's vectors are. |
| `NEURAL_FORGE_OFFLOAD_TRIAL=off\|on` | layer | With `NEURAL_FORGE_OFFLOAD_GPU`: `off` (or `0`, `false`) never tries the game's GPU (before or after DLSS when the game waits for the second GPU, on the finished frame once it runs there) (see [The model on a second GPU](#the-model-on-a-second-gpu)); `on` tries it with `same` too (tests; unset, `same` is not tried). `NEURAL_FORGE_OFFLOAD_TRIAL_VERDICT=offload` (tests only) sends the model back to the other GPU whatever the trial measured. |
| `NEURAL_FORGE_OFFLOAD_TEST_FAIL=N` | layer | Tests only, with `NEURAL_FORGE_OFFLOAD_GPU` and the model before or after DLSS: the `N`th frame fails on the other GPU, so the model goes back to the game's GPU. Where the second GPU shows the frames itself, its `N`th present fails, so the game gets its own swapchain back. |
| `NEURAL_FORGE_SECOND_GPU_SINK=/path/to/viewer.sock` | layer | With `second_gpu_present=1`, `NEURAL_FORGE_OFFLOAD_GPU` on another device and Placement on Finished frame: the finished frame goes to that Unix socket instead of a screen. The viewer listens on that socket and Neural Forge connects to it, again and again until it is there. The socket's folder must be private to your user (0700), the viewer must run as your user and on the second GPU. 8-bit SDR frames only (BGRA8 or RGBA8 in sRGB nonlinear); an HDR, 10 bit or sRGB-encoded swapchain is refused and the layer logs why. The game's own window stays black (the frames go to the viewer, not to the window), while the game keeps keyboard and mouse. With no viewer connected the frames are dropped and the game carries on; nothing falls back to the window. See [Trying the sink](#trying-the-sink). |
| `NEURAL_FORGE_TEST_REBUILD_AT=N:S` | layer | Tests only: from the `N`th DLSS launch nothing is held for `S` seconds, then the hold's resources are built again as for a change of DLSS's render size. |
| `NEURAL_FORGE_OFFLOAD_STANDIN=1` | layer | Tests only, with `NEURAL_FORGE_OFFLOAD_GPU`: a copy in and back out of the other GPU runs in place of the network (for a GPU that cannot run it), so every frame comes back unchanged. |
| `NEURAL_FORGE_POST_MOTION=zero\|flow\|none`, `NEURAL_FORGE_POST_HISTORY_REJECT=0.12` | layer | After the upscaler (the finished frame), the model's history: its previous output at the same pixel (`zero`, the default), where the GPU's optical flow says the pixel was (`flow`, on GPUs with `VK_NV_optical_flow`; it adds that extension and one optical-flow queue to the game's devices, which hung GTA V Enhanced), or none (`none`: every frame on its own, which flickers in large soft patches on grainy or noisy frames). The history is not used where a pixel changed by more than the threshold (0 to 1, default 0.12) since the previous frame, and is dropped on a scene cut. |
| `NEURAL_FORGE_RAISE_VULKAN=off` | layer | A game whose Vulkan instance asks for a version below 1.3 (Red Dead Redemption 2 asks for 1.1) gets one created for 1.3, which the model needs; `off` creates it as the game asks (the model then cannot run in that game). |
| `NEURAL_FORGE_SHARE_QUEUE=off` | layer | The model prefers an unused compute queue; if none is free, it shares one with the game, every use synchronized. NVK and AMD can also share the presenting queue. Finished frames stay on the GPU; a busy network slot presents that frame untouched. Frame hold, explicit pipelined mode and a second GPU require a spare queue, with the reason shown in Status. `off`: the model needs spare queues. |
| `NEURAL_FORGE_PROBE_VRAM=1` | layer | Diagnostics: the video memory guard logs what it sees once a second (the device's memory use and budget, the network's recent times and its best). |
| `NEURAL_FORGE_FAIL_CREATE=N[@K]`, `NEURAL_FORGE_NATIVE_FAIL=chain`, `NEURAL_FORGE_NATIVE_FAIL=vram` | layer | Testing aids: let K network builds through, then fail the next N; report one counter-chain timeout; or have the video memory guard pause the network at its 600th and 900th frame, as if it did not fit. |
| `NEURAL_FORGE_GUI_OPEN=<tab>`, `NEURAL_FORGE_GUI_SCROLL=<pixels>`, `NEURAL_FORGE_GUI_THEME=dark\|light` | GUI | Testing aids, for screenshots: open a tab (`model`, `composition`, `debug`, `status`, `setup`) or a dialog (`passes` for the per-pass dialog, `after` for the After DLSS image settings, `uninstall` for the Uninstall confirmation, `about`) at start; start the tab scrolled down that far; use the dark or light colours whatever the desktop prefers. |
| `NEURAL_FORGE_GUI_LOG=info\|debug` | GUI | What the window's toolkit logs to stderr (default: warnings and errors). `info` shows which renderer draws the window (Vulkan or OpenGL ES, and the device). |
| `NEURAL_FORGE_BENCH=1`, `NEURAL_FORGE_REQUIRE_VULKAN=1`, `NEURAL_FORGE_TEST_DISPLAY=:N` | layer tests | Testing aids: run the hot-path GPU benchmark; fail instead of skipping when no Vulkan device exists; run the present-fence test on a real swapchain in an X server (an Xvfb's display). |
| `NEURAL_FORGE_NATIVE_TOOLS=<dir>` | development | The pinned shader-development and migration-check tools' folder (default `tools/native`). Normal Rust builds embed committed shaders. |
| `NEURAL_FORGE_NATIVE_RIG`, `NEURAL_FORGE_NATIVE_MODEL`, `NEURAL_FORGE_NATIVE_HEADS`, `NEURAL_FORGE_NATIVE_PROFILE=1`, `NEURAL_FORGE_NATIVE_TRACE` | native tests | Testing aids: run the network tests on a dumped frame, with a model folder, saving or comparing output heads, timing each kernel, or writing the Rust migration's launch/readback trace to a scratch directory. |
| `NEURAL_FORGE_TEST_AMD_SOURCE` | ignored AMD comparison tests | Read-only checkout of the pinned original DLSSNR-AMD source for independent CPU comparisons. Never needed by the application. |
| `NEURAL_FORGE_TEST_AMD_ORACLES` | ignored AMD comparison tests | Explicit read-only directory holding the original C++ oracle scaffolds; kept outside the application tree. |
| `NEURAL_FORGE_NATIVE_CPP_GOLDEN` | native tests | Absolute path to the frozen external C++ oracle library for the ignored Rust migration comparison. |
| `NEURAL_FORGE_SMOKE_SO=/path` | `cargo xtask smoke-test` | Test this layer library instead of building the debug one. |
| `PROTON_NO_NEURAL_FORGE_NGX=1` | a Proton copy's `proton` script | The game runs without the NGX wrapper (NVIDIA's core directly), as with the original Proton. |
| `NEURAL_FORGE_NGX_RING=off\|/path` | layer | `off`: the layer reads no NGX records, so nothing is held before or after DLSS (as without the wrapper). A path: read that ring file (left in place) instead of this process's. |
| `NEURAL_FORGE_NGX_LOG=/path/ngx.log` | NGX wrapper | One line per DLSS creation, evaluate (every named image, the jitter, motion vector scale, exposure and reset) and release. Off by default. A Linux path is used through Wine's `Z:` drive; a Windows path works too, but in Steam's launch options quote it, or the backslashes are lost: `NEURAL_FORGE_NGX_LOG='Z:\home\you\ngx.log' %command%`. |
| `NEURAL_FORGE_NGX_TRACE=/path/ngx-trace-{pid}.txt` | NGX wrapper | For a game that stalls or crashes with the NGX wrapper in: every call into it (each NGX function, its thread, its first arguments, its result and how long NVIDIA's function took) and each step of its loading, in a 64 MB file of text lines. The game's process id goes into the name (in place of `{pid}`, else before the extension; a path ending in `/` names a folder, and the file in it is `ngx-trace-<pid>.txt`), so every process writes its own file. Writing a line costs about a microsecond and no file I/O, and the lines up to a crash are kept. Read it in the order it was written, not sorted by its time column (a line's time is read before the line gets its place in the file, so lines from several threads are not in time order): `tail -c +129 FILE \| tr -d '\0'` (the first 128 bytes are a header line naming `written=` and `next=`; the rest of the file stays zero until written). The file is a ring: once the header says `wrapped`, the oldest lines were overwritten and the oldest one left starts at byte `next` of the ring, so read `{ tail -c +$((129 + NEXT)) FILE; tail -c +129 FILE \| head -c NEXT; } \| tr -d '\0'`. The header can lag the newest line or two. A path as for `NEURAL_FORGE_NGX_LOG`. Off by default. While it is on, a crash dump's or debugger's stack of an NGX call is not reliable (the trace changes the return addresses), so take crash dumps with it off. |
| `NEURAL_FORGE_NGX_CORE=C:\path\_nvngx.dll` | NGX wrapper | Load NVIDIA's core from here instead of `NVIDIA_WINE_DLL_DIR`. |

## The model on a second GPU

With two GPUs in the machine, the model can run on the second one while the game renders on the first, so the
game's GPU no longer spends its frame time on the network:

1. Leave **Placement** on Auto: the second GPU then takes the model before DLSS (where its edit changes textures and
   detail most), or after DLSS in games running Ray Reconstruction (path tracing), where the model always works on
   DLSS's output. Or set it to **After DLSS** (`set_placement=2`) or **Finished frame** (`set_placement=3`). With several passes split
   between before and after DLSS in one frame, the second GPU runs both, one after the other for every frame (the
   Status tab says "second GPU: the model runs on ... before and after DLSS, its edits applied one frame later"), and
   the frame rate is bounded by the two together.
2. Start the game once with Neural Forge on: where the machine has more than one GPU, the layer log lists them when
   the game creates its device (`[offload] GPU 1: NVIDIA GeForce RTX 5080 [10de:2c02@0000:73:00.0], ...`).
3. Add `NEURAL_FORGE_OFFLOAD_GPU=1` (that GPU's index) or its PCI IDs (`NEURAL_FORGE_OFFLOAD_GPU=10de:2c02`) to the
   game's launch options.

Placement can be changed while the game runs: the second GPU follows it. Its device is with one placement at a
time (the finished frame, or the holds before and after DLSS), so on a change the one that had it ends first; a
few frames go out without the model meanwhile, and the network is loaded again at the new size.

This is the NVIDIA implementation's offload route, tested on NVIDIA's driver; it is not an AMD feature.
The second GPU needs everything the network needs (a supported NVIDIA RTX 40 or RTX 50), and so does the game's GPU: the
model goes back to it when the second GPU is given up (the log says so at start where the game's GPU cannot run the
network).

**Before DLSS.** Each frame the game renders goes to the second GPU, and its edit is applied to the *next* frame,
carried along the game's motion vectors, before DLSS runs. Nothing is shown later: DLSS, frame generation and the
display get every frame in its own turn, with its own depth and motion vectors. The edit is always one frame old (on
one GPU it is fresh on every frame while the camera is still, and on every second frame in motion); where the picture
changed in between (something uncovered, a cut) that spot gets no edit for a frame. The frame rate is bounded by the
second GPU's time per frame here too: the game waits, a tenth of a second at most, for the answer to the frame before
the one it is about to hand to DLSS, and a frame whose answer does not come in time goes to DLSS without the edit.
This needs the edit cache (on unless `NEURAL_FORGE_EDIT_CACHE=off`) and the game's motion vectors. With more than one
pass, the second GPU runs all of them, so its time per frame grows with each pass. The Status tab says "the model runs on ... before DLSS, its edit
applied one frame later".

**After DLSS (Ray Reconstruction, or with Placement set to After DLSS).** The same, on DLSS's finished output instead of its input: each output frame goes
to the second GPU and its edit is applied to the next output frame, carried along the game's motion vectors, before
the game's own post-processing, HUD and frame generation. Nothing is shown later. The network runs at the output
resolution here (2560x1440 or 3840x2160, not DLSS's smaller render size), so the second GPU needs longer per frame
than before DLSS and more crosses between the GPUs (about 42 MB out and 28 MB back per frame at 2560x1440, 100 MB
and 66 MB at 3840x2160), and the frame rate is bounded by that time: expect a larger drop than before DLSS. Where the
game's GPU does better with the model on it, the model goes back there (below).
Consider the small network or a lower Model resolution at 4K. The Status tab says "the model runs on ... after DLSS,
its edit applied one frame later".

**The second GPU shows the frame.** With Placement at Finished frame, the Model tab's **Second GPU shows the frame**
(`set_second_gpu_present=1`) makes the second GPU run the model and show the frame on its own, so nothing comes back
to the game's GPU:

1. Plug the monitor into the second GPU. Only the GPU the desktop draws the game's window on may present to it (a
   game under Proton is an X11 window, shown through Xwayland, which uses the desktop's GPU), whichever card the
   monitor is plugged into. Where the desktop draws the window on the other card, the log's `[present2]` line and
   the Status tab name that card ("the desktop draws the game's window on <GPU>, so <second GPU> cannot present to
   it"), the game gets its usual swapchain and the frames come back to the game's GPU: nothing else changes, and
   the model still runs on the second GPU.

   *Optional, on KDE Plasma (Wayland), and untested on two cards:* KWin renders the desktop on the first card of
   `KWIN_DRM_DEVICES`, so naming the second GPU's card first may let it present. **This moves all of the desktop's
   drawing to that card**, not only the game's window: every window, video and the compositor itself then render
   on the second GPU, which also has the model to run. On the one two-card machine it was tried on, the mode still
   did not engage with it. To try it: find the second GPU's card with
   `readlink -f /dev/dri/by-path/pci-0000:05:00.0-card` (your card's PCI address from the `[offload] GPU N` lines;
   here `/dev/dri/card1`) and the game's GPU's the same way, put
   `export KWIN_DRM_DEVICES=/dev/dri/card1:/dev/dri/card0` (the second GPU first) in
   `~/.config/plasma-workspace/env/kwin-gpu.sh` and log in again. The card numbers can change when cards are added
   or the kernel changes: check them again then. **Undo it** (delete that file and log in again) if the Status tab
   still says the desktop draws the window on the other card, or if the frame rate of the game or the desktop
   drops.
2. Start the game once and read the `[offload] GPU N` lines again: the driver often lists the GPU the monitor is on
   first, and the game takes the first GPU it is offered, so it would now render on the card meant for the model
   (the line of the game's GPU ends in "the game's"). Keep the game on the other card by its name, for DirectX 12
   and DirectX 11 games alike, and name the second GPU by its PCI IDs rather than its index, which changes with the
   order: `DXVK_FILTER_DEVICE_NAME="RTX 4090" VKD3D_FILTER_DEVICE_NAME="RTX 4090" NEURAL_FORGE_OFFLOAD_GPU=10de:2c02
   %command%` (the game on the RTX 4090, the model and the monitor on the RTX 5080 `10de:2c02`; use your cards' names
   and IDs from those lines). The filters only change what the game is offered: the layer still sees every GPU.
3. Set Placement to Finished frame for every pass, switch the setting on, then start the game (the setting is read
   when the game creates its window's swapchain). The log's `[offload] GPU` line of the game's GPU then names the
   first card, and `[present2]` the second.

Each frame crosses to the second GPU once (about 15 MB at 2560x1440 and 33 MB at 3840x2160 in SDR or HDR10) and the
game never waits for it. When the link or the second GPU cannot carry every frame, the newest frame wins and the
others are skipped: the game keeps its frame rate, and what you see has the second GPU's rate. The frame is shown
later than on one GPU, by the copy and the model's time. The game's V-Sync no longer limits the game (the second
GPU's swapchain has the game's present mode, but the game is not held to it): use the game's frame limiter. Reflex's
sleep and latency statistics do nothing in this mode, and Frame Generation's frames are handed over like any other.
The Status tab's **Second GPU's present** row says "second GPU shows the frames: <GPU>; game G fps, shown S fps, T ms
a frame there, copy C ms, waiting W ms" over the last second: the game's frame rate and the rate you see, the second
GPU's time per shown frame (the model's where it runs), the copy in it (one frame's way from the game's GPU into the second GPU), and the time the second GPU spent
waiting for the game's frame. When what you see is clearly below the game's rate and the cause is known, two or
three words say why ("the second GPU is the limit", "waiting for the game's GPU" or "the viewer is slow"). With a viewer
program it says "sent to the viewer: game G fps, sent S fps, M with the model", or "second GPU does not
show the frames: <why>". When the second GPU cannot present to the game's window (the desktop draws the window on the other card: step
1), does not offer the
game's format, or anything fails while it runs, the game gets its usual swapchain and the frames come back to the
game's GPU as described below; after a failure while it ran, the mode stays off until the game restarts.

**Finished frame.** The Model interval setting is ignored while the second GPU runs the model (every frame gets its own answer).
Each frame goes to it and back
through system memory and is shown one frame later than on one GPU: the game's GPU renders the next frame while the
second GPU works on this one. The frame rate is then bounded by the second GPU's time per frame (the network and the
copies): a second GPU that takes longer per frame than the game holds the game back to its own rate. Once the answers
come every frame (30 in a row), the game stops waiting at each present for its own GPU to copy the frame out (a helper
thread does); it still waits for the answer. It steps back to its own waits when an answer is late
(`NEURAL_FORGE_OFFLOAD_PACING=cpu` keeps all of them in the game). `NEURAL_FORGE_OFFLOAD_PACING=gpu` is an
experiment for two-GPU systems: where both GPUs' drivers have sync-file
semaphores (NVIDIA's do), the game's GPU waits for the answer before the frame is shown and the game prepares the
next frame meanwhile. A late second GPU then holds the game's GPU until it is done (a visible hitch, with a few frames
shown without their edit after it), and one that hangs freezes the game. Where a frame
comes back too late for its turn, or that could not be captured, is shown in its turn without the model's edit (after three failed captures in a row, the next 30 frames wait for their own answer instead). When the delay
starts (the first frames, and again after the game stalled for a quarter of a second) one frame is shown twice.

The model goes back to the game's GPU for the rest of the session, and the log says why, when the second GPU:

- cannot run the network, or its device cannot be made;
- cannot build or keep the network (it has not run there for 30 seconds while frames came, for example paused by the
  VRAM guard);
- before or after DLSS: gets 30 frames in a row, over at least a second, without the game's motion vectors or jitter (the
  edit could not be carried to the next frame; the Status tab says which, for example "the motion vectors' layout is
  unknown");
- takes more than a second for a frame (after the first frames of a build);
- is far too slow for the game: more than 30 of its last 120 frames came back later than both three of the game's frame
  intervals and 100 ms, or 5 frames in a row got no answer in time (a quarter of a second on the finished frame, a
  tenth before or after DLSS);
- does not finish a frame (or its device is lost): the model goes back only once that frame is done; if it never is,
  the model stays off until the game restarts (the Status tab says the second GPU stalled). Before or after DLSS the
  model is off from that frame on for the rest of the session, and the log says so.

On the finished frame the game never waits for the answer, so nothing above notices a second GPU that makes the whole
frame slow (the copies across a narrow PCIe link, the second GPU also driving the monitor). Once DLSS runs (in
gameplay, not in menus or a long pause menu; in a game without DLSS from the start, and in a game that ships DLSS but
has not run it for five minutes, for example with another upscaler) and two windows of presents have about the same
frame rate (120 frames or 5 seconds each, also at 3 fps), the model is tried on the game's GPU, the same trial as
below, and the faster keeps it. Until then the log says the trial waits for gameplay. Each switch shows a second or
so of frames without the model (the network is built on the GPU that takes over); when the model goes back to the
second GPU, the game's GPU frees the network's video memory a moment later. Frames with the effect switched off do not
count. If the other GPU would later win by the same 10% margin (the GPU that kept the model got slower than that for
two windows in a row), it is tried once more (a tie keeps the earlier choice), and never again after that: a
slowdown that leaves the kept GPU ahead (alt-tab, a heavier scene) and small differences change nothing.
The Status tab says "second GPU: trying the game's GPU for a few seconds" during a trial and "second GPU: not used:
the game's GPU is faster (...)" while the game's GPU keeps the model; the log's `[offload]` lines give both frame
rates. `NEURAL_FORGE_OFFLOAD_TRIAL=off` tries nothing.

Before or after DLSS the game waits for the second GPU's answer to the frame before, so a second GPU slower than the
game's frame sets the frame rate. Where the game waits for it for 60% of each frame or more, 200 frames of that (once
the second GPU has answered 200 frames before them) are enough: 12 to 17 seconds after the start at 36 fps, depending on how long the network takes to load there. A lighter
wait (2 ms a frame or more, and a tenth of its frame time) needs two windows of 600 frames in a row with about the same
frame rate (so 1800 frames after the start at the earliest, the first window being skipped: about 50 seconds at 36 fps). Then the model is tried once on the game's GPU: a few seconds of frames there (the network is built there first, about a
second without the model) decide. A game's GPU whose frames come at least 10% faster keeps the model until the game
restarts; otherwise, or when the game's GPU cannot run the model (it is not built within 15 seconds of frames, or 30
frames in a row miss it), it goes back to the second GPU, and nothing is tried again. Each stage is measured on its
own — the hold before DLSS and the hold after DLSS keep their own verdict for the game — so a stage that was measured
before is not tried again, and a stage the game moves to (Placement changed, DLSS turned on) gets its own trial. The
same stage at a size within a quarter, up or down, of the size it was measured at is still that measurement (dynamic
resolution does not start a new trial); a bigger change, or another stage, is a new one. A change during a trial ends
it cleanly: the frames go where the new stage says, the game's GPU's side ends as after a lost trial, and the new stage
is tried in its own turn. At most four trials for the game across all stages and sizes; then each stage keeps its
verdict. The Status
tab says "the game waits for it: measuring whether the game's GPU is faster" after the second GPU's line while the game
waits for it and the trial has not started yet, "second GPU: trying the game's GPU for a few seconds" during the trial
and "second GPU: not used: the game's GPU is faster for the hold after DLSS (18.6 ms vs 22.8 ms a frame)" once it kept
the model there; the log's `[offload]` lines give both frame times,
and the summaries every 600 frames say how long the game waited a frame. Where the frames cross system
memory slowly (a second GPU in a slot with fewer PCIe lanes, or behind the chipset), the copies alone can take longer
than the network: Cyberpunk 2077 with Ray Reconstruction at 2048x1536 moved 72 MB a frame and took 28.6 ms a frame on
an RTX 5080 beside an RTX 4090, where the 4090 ran the network itself in 7.2 ms. `NEURAL_FORGE_OFFLOAD_TRIAL=off`
keeps the model on the second GPU whatever the frame rate.

Keep the display connected to the game's GPU. With the display on the second GPU, every frame the game presents is
also copied across to the second GPU for the screen (PRIME), on top of the model's own traffic there, and the
compositor on that GPU waits for that copy: more latency, nothing gained. The Model resolution setting works with the
second GPU; below Full the frames pass through the CPU on the game's side (a few milliseconds of copies a frame), at
Full they stay on the GPUs.

The Status tab's Model placement line and `doctor` say which GPU runs the model, or why it went back. Every 600
frames the log has an `[offload]` line with the time per frame on the second GPU, the time from sending a frame to
its answer, how many frames were shown with the model and without, and the time saved on the game's GPU; before
and after DLSS it counts the frames sent, those answered in time, and the frames that carried the edit of the frame before them.

## Trying the sink

The sink sends the finished frame to a program that listens on a Unix socket, so you need something to
listen. Neural Forge ships one: `cargo xtask finished-frame-probe --sink /tmp/neural-forge-$(id -u)/viewer.sock`.
It takes the frames the game's GPU exports, copies each one to memory, tells the GPU it may reuse the frame,
and prints one line a second (frames received, source numbers skipped, frames per second, and the median and
p99 copy time). `--save DIR` also writes the first frame and one frame a second as PNG, so you can see the
picture without a viewer window (saving pauses it for a moment each time, so leave it out to measure). Start it before the game, or after: it waits for a producer either way.
It uses the first GPU; where that is not the second GPU of the game, name the right one with `--gpu N`.

    mkdir -p /tmp/neural-forge-$(id -u) && chmod 700 /tmp/neural-forge-$(id -u)
    cargo xtask finished-frame-probe --sink /tmp/neural-forge-$(id -u)/viewer.sock --save /tmp/nf-frames

With `NEURAL_FORGE_SECOND_GPU_SINK=/tmp/neural-forge-$(id -u)/viewer.sock` in the game's launch options (and
the second-GPU settings above), the game's window stays black and the frames go to the probe instead. Stop the probe and the game drops the frames and carries on. `--delay-ms 30` holds every frame that
long before letting the GPU reuse it (a slow viewer), `--frames N` stops after N frames and `--die-holding N`
exits without cleanup while holding frame N, to see what the game does when a viewer disappears. `--stall-ms 130` holds
one frame that long every second, as a viewer does that has other work.

Frames received do not show that the model worked on them. The Status line counts those that carry its edit ("M with
the model"). With the layer's `pan` example as the game, the probe reads it from the pixels: `--pan` counts edited and
unedited frames apart, and `--pan --expect-model --frames 2500` fails when none was edited. The model starts once the
game has rendered steadily for five seconds, so the first frames are always unedited.

## CLI

The CLI is installed as `~/.local/share/neural-forge/bin/neural-forge-cli`; add that folder to your
`PATH`, or call it by that path, for the commands in this guide.

`neural-forge-cli <command>`: `init`, `status`, `doctor`, `report [--appid ID] [--trace FILE]`, `games [--tested [GAME]]`,
`enable GAME [--target-exe EXE[,EXE...]|auto] [--anti-cheat-ok]`, `disable GAME`, `config`, `import-binaries DIR`,
`extract-model FILE [--network full|small]`, `install --appdir DIR`, `uninstall [--purge]`, `profile list|save|load|delete NAME`,
`proton-tool [list|create SOURCE|update|remove NAME]` for the Proton copies (above),
`game-settings list|show GAME|set GAME NAME VALUE|clear GAME [NAME]` for a game's own settings, and
`shmctl status|set NAME VALUE|toggle NAME|capture [--frames N] [--view V]|capture --cancel|dump-cache [--holds K]|reset|lut FILE|none`
for the live settings. `doctor` and `shmctl status` inspect the current state; `report` writes a diagnostic zip.

Finished-frame timing in `shmctl status` separates `server_gpu_ms` (GPU timestamps),
`server_cpu_ms` (the worker thread's CPU time), and `server_eval_ms` (wall time,
including queueing and waits). The three values measure different costs.
The Status tab shows the same network state and reason. While a new driver needs kernels, it says
"Preparing the network for this driver"; AMD pipeline building shows "Preparing AMD shaders: N of M".
Frames pass through unchanged until preparation finishes. A failed download or build shows its reason
and asks you to check the connection and use **Extract from DLL** in Setup. A missing model also needs Setup.
Diagnose names the missing device extension or feature. For AMD it says "AMD: finished frame only.
Inside the upscaler: NVIDIA only"; after a frame runs, Status adds the actual network, such as "running full".
For NVK, Diagnose reports "NVX kernels prepared" or "preparing the network for this driver on first start
(kernels missing or stale)". Driver support alone does not mean a game has evaluated a frame.
`doctor` (and the `summary.txt` of **Save report**) lists the **NGX versions**: the file version of NVIDIA's NGX core
from the driver, of every NGX file a game loaded in its last run with the folder it was loaded from (the game's own,
the NGX models folder an over-the-air update fills, the driver's), and of the NGX files present in each switched-on
game's folder and Proton prefix. A DLSS update by the game or NVIDIA, or a DLSS file you replaced yourself, shows there.
The loaded files are recorded by the wrapper once a game has created a DLSS feature, so a game that has not run with
Neural Forge on and created a DLSS feature has none yet.
`neural-forge-cli help [COMMAND]` (or `COMMAND --help`) has the details; an unknown or misspelt
argument prints the usage and exits with status 2.

`enable` switches on a game whose folder ships anti-cheat only with `--anti-cheat-ok`; `games` names
the anti-cheat each game ships, and `doctor` warns about a game that is on with it. What is seen: Easy
Anti-Cheat, BattlEye, EA Javelin, RICOCHET, XIGNCODE3, NetEase, HoYoverse, Denuvo Anti-Cheat, FACEIT,
EQU8, nProtect GameGuard, Anti-Cheat Expert (ACE) and Nexon Game Security, by the files and folders
they leave in the game's folder. Anti-cheat installed outside it (Riot Vanguard, FACEIT's client,
Valve's VAC) cannot be seen.

## Files

| Path | What |
|---|---|
| `~/.config/neural-forge/config.ini` | Paths (`binaries=`, `shm=`, `edit_lut=` for the look-up table) and every setting as `set_<name>=`. The layer applies the saved settings when it opens the channel. |
| `~/.config/neural-forge/profiles.ini` | Named profiles. |
| `~/.config/neural-forge/games.ini` | Each game's own settings: a `[<app id>]` or `[exe:<file.exe>]` section with only the `set_<name>=` lines that differ from `config.ini`'s. The layer applies the game's when it starts. |
| `~/.local/share/neural-forge/` | The installed layer and GUI, the extracted model (`model/`), an imported DLL (`binaries/`), captures (`captures/`). |
| `~/.local/share/neural-forge/model/amd/`, `model/kernels/` | Prepared AMD packs and source-keyed NVX kernels. Re-extraction reports any preparation failures. |
| `~/.local/share/neural-forge/cache/amd/`, `tools/` | Driver/device-keyed AMD pipeline caches and the pinned NVX compiler with its licence. These can be rebuilt. |
| `~/.local/state/neural-forge/layer.log` | The layer's session log: state changes and errors only, never per frame (kept to 256 KiB, the previous one as `layer.log.1`). Diagnose and the report read it. |
| `/tmp/neural-forge-$UID/shm.bin` | The shared memory the layer and the GUI talk through. |
| `~/.local/share/neural-forge/lib/neural-forge/proton/_nvngx.dll` | The NGX wrapper the Proton copies get. |
| `<Steam>/compatibilitytools.d/<version>-NeuralForge/` | A Proton copy (`Proton-<version>-NeuralForge/` when the version name does not say Proton) (`neural-forge-proton.txt` in it says what it was made from). |
| `/dev/shm/neural-forge-ngx-<pid>.ring` | The wrapper's records for one game process; the layer removes the file when it opens it. |

## Uninstall

**Uninstall…** at the bottom of the Setup tab removes everything Neural Forge put on the computer, after a
confirmation that lists it: what `neural-forge-cli uninstall --purge` removes (below), Neural Forge's own Proton
builds (the `*-NeuralForge` folders in Steam's `compatibilitytools.d`), and the AppImage file it runs from. With
Steam running, the launch options cannot be changed: close Steam first, or the games that keep Neural Forge's
variables are listed afterwards with the options to set by hand (the variables do nothing without the layer). The
app quits when it is done. Deleting only the AppImage file does not uninstall Neural Forge: the layer it installed
under `~/.local/share/neural-forge` stays, and games switched on keep loading it.

![The Uninstall confirmation: everything it removes, what happens to the launch options while Steam runs, and that deleting only the AppImage does not uninstall](../screenshots/uninstall.png)

`neural-forge-cli uninstall` removes the files it installed (files you changed are kept). The
games you switched on keep Neural Forge's variables in their launch options, which do nothing without
the layer.
`neural-forge-cli uninstall --purge` removes everything Neural Forge wrote. First it takes its
variables out of every game's Steam launch options (your own options stay), in every Steam account,
and removes the files it keeps next to each account's `localconfig.vdf` (`.neural-forge.orig` and
`.neural-forge.bak`, its copies of that file, and `.neural-forge.lock`). Steam must be closed for
that: while it runs, or while a game's options cannot be changed safely, the purge removes nothing and
names each game with the launch options to set by hand instead. Then it removes Neural Forge's Proton builds
(`compatibilitytools.d/*-NeuralForge`), the config,
everything under `~/.local/share/neural-forge` (the model, an imported DLL, captures),
`~/.local/state/neural-forge` and `/tmp/neural-forge-$UID`. Games return to their recorded earlier Proton;
a copy chosen by hand, or whose record is missing, goes back to Steam's default.

## More known issues

- **AMD and NVK placement:** DLSS-specific controls cannot move these routes inside the upscaler.
  AMD also ignores motion/history controls. Frame hold and pipelined mode need a spare queue and
  use slower host transport on AMD. Use the normal resident route for the measured performance.
- **First-start preparation:** NVK kernels take about ten seconds with a cached compiler. AMD pipeline
  building can take about a minute if Setup has not warmed that card/driver's cache. The game keeps
  presenting unchanged frames; Status shows preparation or its failure reason. Setup can prepare again.
- **A DLSS game that is not in [Tested games](#tested-games)** usually works, because Neural Forge reads what the
  game hands DLSS. If the Status tab's Model placement line says DLSS's input was found but not held, the model runs
  on the finished frame instead; attach **Save report** to an issue so the game can be added.
- **With Ray Reconstruction, where DLSS's output cannot be held,** the model runs on the finished frame at the
  output size, which costs far more frame rate (14 against 70 fps shown in Crimson Desert at 4K).
- **Hogwarts Legacy with Ray Reconstruction:** its Ray Reconstruction does not say what unit its motion vectors are
  in, so the model after DLSS takes them as render pixels. If the model's history drags or smears behind moving
  things there, set Placement to Finished frame.
- **HDR on the finished frame:** HDR10 is handled (above); float16 (scRGB) swapchains are presented untouched, and
  HDR frames cannot be captured.
- **Comparing with NVIDIA's own DLSS 5 in a game that ships it:** Proton's dxvk-nvapi 0.9.3 or newer passes
  NVIDIA's driver override for it, so the launch options
  `DXVK_NVAPI_DRS_NGX_DLSS_NR_OVERRIDE=on DXVK_NVAPI_DRS_NGX_DLSS_NR_OVERRIDE_RENDER_PRESET_SELECTION=render_preset_a`
  (presets `a` to `d`) pick which of NVIDIA's presets the game runs. They do not change Neural Forge. Switch
  the game's own DLSS 5 off while Neural Forge runs, or the frame gets both.

## More troubleshooting

- **HDR does not come on.** Read the HDR verdict (above) on the Status tab while the game runs. Where it says the
  window offered no HDR colour space, the game could not choose HDR whatever its settings: on a desktop with HDR on,
  Proton offers it with `PROTON_ENABLE_WAYLAND=1 PROTON_ENABLE_HDR=1` in the launch options (Proton-GE or a Proton
  with its Wayland driver), and gamescope with `--hdr-enabled`. Where it says HDR10 was available, switch on the
  game's own HDR setting. Where HDR metadata was sent but the window is SDR and HDR10 was available, the game
  itself chose SDR; attach Save report to an issue.
- **The model does not run.** The Status tab's Model placement line, or Diagnose, gives the reason:
  no model extracted, a missing device feature, or a failed build (retried on its own). The full
  layer log (`NEURAL_FORGE_LOG=/path` in the launch options) has the `[native]` lines.
- **Model placement says "DLSS input identified, not holding".** The layer found the frame the game hands
  to DLSS but could not hold it, so the model runs on the finished frame; the reason follows on the same
  line (`preupscale_state=5` and `preupscale_reason=` in `neural-forge-cli shmctl status`). "The model is switched
  off" (F11 or the app) and "the Placement setting runs no pass before the upscaler" are your own choices, not a
  problem. The layer log
  says each reason once: `[preupscale] no hold inside DLSS's buffer (identification N): <why>; colour input ...`
  when the hold inside DLSS's own command buffer refuses the frame, and `[preupscale] <why>; not holding` when
  the hold that splits the game's submission does. Attach **Save report**'s zip and that log to an issue.
- **The game crashes with Neural Forge on.** Run it with `NEURAL_FORGE_LOG=/path` (and `NEURAL_FORGE_LOG_TIME=1`)
  in the launch options and attach that log. If Neural Forge itself failed, its last line starts with
  `[panic]` and says where. Otherwise the last milestone lines say how far it got: `first hold recorded into
  DLSS's command buffer` (the model's work was put into the game's own DLSS work), `the first hold recorded into
  DLSS's command buffer ran` (that work ran on the GPU), or `first split hold written back`. A
  `hold inside DLSS's command buffer available on this device` line alone means nothing was held yet.
- **Steam overlay problems.** The layer leaves the overlay's own small swapchain alone, and only the
  executables in `NEURAL_FORGE_TARGET_EXE` (which switching a game on sets) can use Neural Forge.
- **"Installing the layer for Steam games failed: refusing to overwrite ..."** A file Neural Forge
  installed under `~/.local/share/neural-forge` was changed, or something else put a file there, so
  the AppImage leaves it alone and games keep the layer installed before. The message names the file
  and what to do: move that file aside and start the AppImage again; when the install record
  (`~/.local/share/neural-forge/installation.json`) is missing, run
  `~/.local/share/neural-forge/bin/neural-forge-cli uninstall` first.
- **32-bit games** are not supported (see [Requirements](../README.md#requirements)).

### Kernel interfaces in the Rust backend

The device's offered features choose the kernel interface. NVIDIA's CUDA kernel
launch extension takes priority. A Blackwell device offering binary import
instead uses cubins prepared in Setup or automatically on first start in the background with the pinned compiler.
Setup stores the compiler, its licence and the source-keyed kernels below Neural
Forge's data directory. The first start shows “Preparing the network for this driver” and
presents frames untouched until preparation finishes (about ten seconds when the compiler is cached).
A compiler download needs an internet connection; refusal, offline access or another failure is shown
in Status with the instruction to check the connection and prepare the model in Setup. A normal build
needs no compiler download. Doctor and the window
show the exact unsupported extension/feature rather than selecting another math
implementation. Stock NVK does not normally advertise its experimental binary
import extension and cannot use the proprietary driver's Float8 shader route.
The stock/patched-driver inventory and frozen-head hardware comparisons are recorded
in [NVK_DRIVER.md](NVK_DRIVER.md) and [the validation results](MEASURED_RESULTS.md).

## Viewer route and Rust backend limits

The finished-frame viewer uses the NVIDIA second-GPU presenter and requires spare
queues on both devices. It cannot use a game's only shared queue, a second device
with only one compute queue, or the AMD card-resident backend. The shared-queue
and AMD card-resident routes support local processing with offload disabled; they
do not export viewer images. Active offload on a shared queue leaves frames
untouched, with the missing spare queue reported in Status. No two-card viewer
run with the Rust network has been performed for this port.
