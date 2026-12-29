# Neural Forge

Neural Forge runs the DLSS 5 neural-rendering network in Linux games, on NVIDIA and AMD graphics cards. It works in
native Linux games and in Windows games through Proton. A settings app (and a CLI) sets it up and tunes it, and one key
switches the effect off and on while you play.

It is written in Rust, from the settings window to the network itself.

This is experimental, personal-use software that runs NVIDIA's proprietary model weights outside NVIDIA's own runtime.
Read [Legal](#legal) before you use it.

| Model settings | Setup | Status |
|---|---|---|
| ![Model tab with the per-game Settings for bar, the switch, style, strength preset and its values](screenshots/settings.png) | ![Setup tab with the model, the network choice and the Steam games with a switch each and where each was tested](screenshots/setup.png) | ![Status tab while Cyberpunk 2077 runs: the model before the upscaler, the frame rate, the graph of frame time and the model's GPU time, and the layer and placement rows](screenshots/status.png) |

| Composition | Debug | Setup: Proton copies and Uninstall |
|---|---|---|
| ![Composition tab: detail and colour strength, highlight guard, transfer mode, colour trust, ratio smoothing, ghost guard, apply model edit and hold frame](screenshots/composition.png) | ![Debug tab: compare mode, split, zoom and swap, the debug view, the edit cache and scene cuts, and Captures](screenshots/debug.png) | ![End of the Setup tab: installed Protons with Make copy (and why Proton 8 and 9 cannot be copied), and Uninstall Neural Forge](screenshots/setup-proton.png) |

## Which cards and drivers work

| Card | Driver | Where the network runs | Tested on |
|---|---|---|---|
| NVIDIA RTX 40 and RTX 50 | NVIDIA's own driver | Before DLSS upscales (after it with Ray Reconstruction), or on the finished frame in games without DLSS | RTX 5070, driver 620.85.02 |
| NVIDIA RTX 50 | NVK, the open driver in Mesa | On the finished frame | RTX 5070, with PengVIn's patched NVK only |
| AMD Radeon RX 9000 and other RDNA 4 cards | RADV, the open driver in Mesa | On the finished frame | Radeon AI PRO R9700, Mesa 26.2.4 |

- **NVIDIA with NVIDIA's driver** has every feature.
- **AMD** works on each finished frame by itself, without memory of the frames before it, so the picture can be a little
  less steady than on NVIDIA. Frame hold and pipelined mode are slower there.
- **NVK:** the NVK in a normal Linux distribution does not offer everything the network needs by default and has not been
  tested. **Diagnose** names what is missing. Details: [docs/NVK_DRIVER.md](docs/NVK_DRIVER.md).
- RTX 20 and RTX 30, older Radeon cards and Intel cards are not supported. Games on them run normally, without the
  network.

## Speed

Measured at 2560x1440 with the full network, in short runs:

| Game | Card and driver | Frames per second |
|---|---|---|
| Shadow Warrior 3 (Proton, network before DLSS) | RTX 5070, NVIDIA 620.85.02 | 88 |
| Serious Sam Fusion 2017 (native, finished frame) | RTX 5070, NVIDIA 620.85.02 | 47 to 50 |
| Serious Sam Fusion 2017 (native, finished frame) | RTX 5070, patched NVK | 54 |
| Serious Sam Fusion 2017 (native, finished frame) | Radeon AI PRO R9700, RADV | 65 |

The network costs frame rate. It costs least in games with DLSS on NVIDIA's driver, because it works on the smaller
picture there. The small network takes about half the GPU time of the full one and changes the picture less. More games
and numbers: [docs/MEASURED_RESULTS.md](docs/MEASURED_RESULTS.md).

With two NVIDIA cards, the network can run on the second one while the game renders on the first
(`NEURAL_FORGE_OFFLOAD_GPU`): see [the user guide](docs/USER_GUIDE.md#the-model-on-a-second-gpu).

## Requirements

- One of the cards and drivers above.
- x86_64 Linux with glibc 2.39 or newer (Ubuntu 24.04, Fedora 40 or later). There is nothing else to install: the window
  is drawn by Neural Forge itself and needs no GTK or Qt. It was tested on GNOME, KDE Plasma, Hyprland and COSMIC.
- 64-bit games. For Windows games: Steam with Proton 10 or newer (GE-Proton10+, Proton-CachyOS, Valve's Proton 10/11 or
  Proton Experimental). Flatpak Steam cannot see the layer: use your distribution's package.
- Your own `nvngx_dlssnr.dll` (from a game that ships it, or NVIDIA's SDK), once, on AMD too. It is not shipped here.

## Install

1. Download the AppImage from [Releases](https://github.com/labj1987/neural-forge/releases), then
   `chmod +x neural-forge-*-x86_64.AppImage` and run it. Nothing needs root.
2. Setup tab: **Extract from DLL** and pick your `nvngx_dlssnr.dll`. This prepares AMD model packs and, on a compatible
   card, AMD pipelines or NVK kernels too. NVK may download a compiler. Check the result; keep the DLL to prepare again.
3. Close Steam, then switch your games on in the Setup tab's Steam games list. Start Steam again.
4. Play. The model starts after 5 seconds of steady rendering. The first start on a new card or driver can take longer
   while the network is prepared; the Status tab shows it. Settings apply live, and the app can be opened or closed at any
   time.

**F11** switches the model off and on. Keyboard input uses evdev, with an X11 fallback. For evdev, add your user to
the `input` group (log out and in again afterwards): `sudo usermod -aG input "$USER"`. Some games use F11 themselves, for
example to leave full screen.

**Updating:** run the new AppImage; it installs the update automatically. Your settings, the model and your games'
switches stay. It updates the wrapper in Proton copies owned by this install.

## How it works

A Vulkan layer inside the game runs the network on the game's own graphics card.

**Games without DLSS, and every game on AMD or NVK:** the layer takes the finished frame, runs the network on it and shows
the result. This route needs no DLSS inputs or NGX records.

**DLSS games on NVIDIA's driver:** the network runs on DLSS's input and DLSS upscales the result (with Ray Reconstruction
it runs right after DLSS). For that the layer needs to know exactly what the game hands DLSS, so Neural Forge makes a copy
of your Proton (`GE-Proton11-12-NeuralForge`, next to the original, no extra space on the same drive) with a small hook in
the NGX module that reports it. Switching a game on sets its Proton to the copy automatically, which needs Steam closed;
switching it off puts the old one back. Your own Proton is not changed. A DLSS game without that copy keeps Auto placement
off; the Status tab says why. Choose Finished frame to run without it.

HDR10 works too; float16 (scRGB) frames pass through unchanged. The Status tab shows an HDR verdict. In detail:
[docs/USER_GUIDE.md](docs/USER_GUIDE.md#how-it-works).

**Online and anti-cheat games:** anti-cheat may refuse the hook or the layer and ban the account. Use Neural Forge in
single-player games. A game that ships anti-cheat asks before it is switched on. Online modes with anti-cheat are not
supported.

## Settings

The Model tab holds the switch, style and strength presets, passes, where the model runs and the colour
and sharpening groups. The Setup tab picks the full network (the default) or the small one, which takes
about half the GPU time and changes the picture less. Settings can be set per game (**Settings for**
under the tabs). On AMD and NVK, DLSS placement, brightness and depth/motion masks have no effect; AMD also ignores
history controls. Every setting, the tested games, environment variables and the CLI:
[docs/USER_GUIDE.md](docs/USER_GUIDE.md).

## Troubleshooting

The Status tab shows the active game's readings and reports device loss, including during startup.

Start with **Diagnose** on the Status tab (or `neural-forge-cli doctor`). It checks the install, the
GPU and driver, video memory, GPU faults, the last game's log, the NGX hook, each Neural Forge Proton copy's
NGX wrapper and each game's Proton, and says what to do.

- **"Preparing the network for this driver".** The first start on a new card or driver builds the network's programs. The game runs
  unchanged until it is done. If it fails, the Status tab and **Diagnose** say what to do.
- **AMD: the network does not start.** It needs an RDNA 4 card and Mesa's RADV driver. **Diagnose** names what is missing.
- **NVK: Diagnose says "cannot run the NVIDIA network".** Your Mesa lacks something the network needs
  ([docs/NVK_DRIVER.md](docs/NVK_DRIVER.md)). NVIDIA's own driver works.
- **"off: this game uses DLSS but isn't on the Neural Forge Proton".** Close Steam, switch the game
  off and on again in the Setup tab (or **Make copy** under **Proton with DLSS parameters**), and
  restart Steam. If the line says the game *is* on a Neural Forge Proton but no record of DLSS reached
  the layer, run **Diagnose**: the copy's NGX wrapper is outdated or did not load.
- **"Proton copies out of date" on the Status tab.** The Proton a copy was made from has been updated
  since, or the copy's name lacks "Proton": Steam then does not sync the Steam Cloud saves a game keeps in
  its Wine prefix (AppData, Saved Games, Documents). Close Steam and press **Make again** next to the copy
  in the Setup tab: its games move to the new copy (or, when the Proton it was made from is gone, the copy is renamed
  and they move with it), and Steam syncs their saves when Steam starts or the game next runs.
- **The model runs on the finished frame in a DLSS game.** DLSS is not upscaling there: switched off,
  another upscaler, Frame Generation only, or DLAA. Loading screens and menus before DLSS's first frame
  stay untouched; the finished frame takes over after 5 minutes without DLSS, or 30 s of DLSS with no
  frame worked on.
- **"waiting for DLSS Super Resolution".** The game is not using DLSS Super Resolution (native
  resolution counts as not); the model runs on the finished frame.
- **"DLSS input identified, not holding".** The reason follows on the same line; the model runs on
  the finished frame. Attach the Save report zip to an issue.
- **"the network is paused: too little video memory for it (VRAM guard)".** The model resumes once there is room. A 12 GB
  card is at its limit at 4K: close programs that hold video memory (browsers with hardware
  acceleration).
- **Neural Forge does not open.** If a system library is missing (the X11 or Wayland client libraries, a Vulkan
  or OpenGL ES loader) it says which and how to install it, in a dialog where one can be shown; with no working
  graphics driver at all it says so the same way. Started from a terminal with `NEURAL_FORGE_GUI_LOG=info`, it
  prints which renderer it draws with. Games do not need the window: the layer and `neural-forge-cli` work without it.
  "Already running but not responding" means an earlier window is stuck: close the process it names and start again.
  "Still starting" needs nothing: the window that is opening appears when it is ready.
- **HDR does not come on.** The Status tab's HDR line says why. Under Proton add
  `PROTON_ENABLE_WAYLAND=1 PROTON_ENABLE_HDR=1` to the launch options (Proton-GE), or start gamescope
  with `--hdr-enabled`; if HDR10 was available, switch on the game's own HDR setting. The line also
  shows whether the desktop's HDR is on for each display, on GNOME, KDE Plasma, Hyprland, sway and in a
  gamescope session; COSMIC does not report HDR yet, and on other desktops it says the state was not
  detected.
- **Something looks wrong.** Press F11 to compare. `NEURAL_FORGE_PREUPSCALE=off` in the launch
  options keeps the network from loading at all.
- **A game refuses to start or go online.** `PROTON_NO_NEURAL_FORGE_NGX=1` in its launch options runs
  it without the hook.
- **F11 does nothing.** Add yourself to the `input` group (see [Install](#install)).
- **Steam Linux Runtime:** if the game cannot reach Neural Forge, add
  `PRESSURE_VESSEL_FILESYSTEMS_RW=/tmp/neural-forge-$UID` to the launch options.
- **NVIDIA `Xid 109` or `Xid 119` GPU hangs** are a known NVIDIA driver bug under Proton, also
  without Neural Forge ([NVIDIA/open-gpu-kernel-modules#1097](https://github.com/NVIDIA/open-gpu-kernel-modules/issues/1097)).

More: [docs/USER_GUIDE.md](docs/USER_GUIDE.md#more-known-issues).

## Known issues

- **Games that change their render resolution as they run** (dynamic resolution) make the model start its
  history again at each new size, so the picture can lose some steadiness for a moment after a change.
- **On the finished frame, Find the HUD can treat a first-person weapon as HUD.** Switch it off in
  the Model tab where that shows.

More: [docs/USER_GUIDE.md](docs/USER_GUIDE.md#more-known-issues).

## Uninstall

Use **Uninstall…** at the bottom of the Setup tab (Steam closed). It removes the layer, the model,
the settings, Neural Forge's Proton copies (each game gets its recorded earlier Proton, otherwise Steam's default), its entries in
your games' launch options and the AppImage. Deleting only the AppImage leaves the layer installed.
From a terminal: `~/.local/share/neural-forge/bin/neural-forge-cli uninstall --purge`.

## Reporting a bug

Use the [issue form](https://github.com/labj1987/neural-forge/issues/new/choose) and attach the zip
that **Save report** (Status tab) writes to your desktop, ideally while the game is running. It holds
the layer's log, the live status, your settings, the game's entry in the tested games and the HDR
verdict. Personal names are removed, and of a game's launch options only Neural Forge's part is
included. Building from source: [docs/RUNNING_AND_MEASURING.md](docs/RUNNING_AND_MEASURING.md),
section 1. Everything else: [docs/README.md](docs/README.md).

## Legal

Neural Forge does not load or run NVIDIA's DLL, and it contains no workaround for NGX's caller
check. `extract-model` reads the model's weights out of the resource data of your own copy of
`nvngx_dlssnr.dll`: no code is read, nothing is decrypted, no check is bypassed. The weights are
NVIDIA's; they are not distributed here, and running them outside NVIDIA's runtime may be restricted
by NVIDIA's NGX licence, depending on jurisdiction and how you use it. There's no licence grant
here for NVIDIA's model and none implied. Use it at your own legal risk, for personal,
non-commercial use.

This project reads and adapts source from
[DLSS5VKLayer](https://github.com/bmitch87/DLSS5VKLayer) (AGPL-3.0); see
[ATTRIBUTION.md](ATTRIBUTION.md) for what is taken and from where. Upstream's license is AGPL-3.0,
which is why this project's license is AGPL-3.0-or-later as well: a requirement for the adapted
code, not just a preference.

## License

This project's own code is licensed under the **GNU Affero General Public License v3.0 or later
(AGPL-3.0-or-later)**; see [LICENSE](LICENSE). NVIDIA's model weights, which the user extracts from
NVIDIA's DLL, are not covered by it and are not redistributed here. The network's source in
`crates/network` and `crates/amd-network` keep their MIT source licences, and the PengVIn import/setup parts retain
GPL-3.0-or-later (`crates/network/UPSTREAM.md`); the Rust
crates and their licences are listed in [THIRD_PARTY_CRATES.md](THIRD_PARTY_CRATES.md).

## Acknowledgements

- [DLSS5VKLayer](https://github.com/bmitch87/DLSS5VKLayer) (bmitch87): the architecture, the
  composition strategy and many ported functions ([ATTRIBUTION.md](ATTRIBUTION.md)).
- [OpenDLSS-NR](https://github.com/maanHimself/OpenDLSS-NR) (maan): the network on NVIDIA cards follows it. Our Rust
  version is in `crates/network`, its kernel generators in `crates/ptx`.
- [DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD) (mochizuki0323): the network on AMD cards. Our Rust version is
  in `crates/amd-network`.
- [PengVIn](https://git.gtahub.st/Panzanella/PengVIn): parts of the NVK import and setup, and the patched NVK it was
  tested with.
- [vk-layer-for-rust](https://github.com/google/vk-layer-for-rust) (Google): the Vulkan layer
  framework (in `third_party/vk-layer-for-rust`).
- [OptiScaler](https://github.com/cdozdil/OptiScaler),
  [OptiScaler_DLSSNR](https://github.com/Dagherbou/OptiScaler_DLSSNR), RenoDX (clshortfuse), hhkbble
  and xenmods ([DLSSNR-Cost-Scaler](https://github.com/xenmods/DLSSNR-Cost-Scaler)): ideas and
  composition techniques.
- Development assistance: Claude Code (Anthropic) and Codex (OpenAI).
