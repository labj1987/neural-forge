# Neural Forge changelog

## Test build

**A forward-only switch for the NGX wrapper, to tell whether a game's trouble comes from the wrapper's own work**

- New `NEURAL_FORGE_NGX_FORWARD_ONLY=1` launch option: Neural Forge's NGX wrapper then only passes every DLSS call
  straight to NVIDIA's NGX core, unchanged. Nothing of its own runs: no DLSS records for the layer (so the model is
  not placed before or after DLSS, as without the wrapper), no trace, no NGX versions record, and no function is
  hidden from the game. NVIDIA's core is loaded the same way as without the switch. It is meant for a game that
  misbehaves only on a Neural Forge Proton copy (Indiana Jones and the Great Circle): if the game still fails with
  the switch on, the cause is the wrapper being in the chain, not anything it does with the calls.

**Diagnose shows which NGX core a game ran, even when DLSS never started, and checks each Proton copy**

- The NGX versions in Diagnose, `doctor` and Save report now show what a game loaded as soon as NVIDIA's NGX core
  is loaded, with which core the NGX wrapper loaded and why, not only after the game started DLSS. A game whose last
  run never started DLSS is marked so, and one whose NGX core could not be loaded says why. After DLSS starts, the
  list of DLSS files it loaded replaces it as before.
- Diagnose and `doctor` check each Neural Forge Proton copy's NGX wrapper: that it is there and is the file Neural
  Forge put there, that the copy's `proton` script sets the DLL overrides it needs, and that the copy's Wine version is
  one Neural Forge was checked with. A wrapper file that was replaced is put back when Neural Forge starts.
- A core named by `NEURAL_FORGE_NGX_CORE` whose path lacks a lower-case `nvngx.dll` is now warned about in the NGX
  log, the trace and Diagnose: NVIDIA's DLSS files refuse calls from it, so DLSS silently never started.
- With `XDG_STATE_HOME` set, the NGX wrapper now writes that record where Neural Forge reads it (it used to write it
  under your home's `.local/state`, so Diagnose showed nothing).
- New `neural-forge-cli ngx-audit` checks the NVIDIA driver's NGX core for Proton against what the NGX wrapper was
  built for: its functions and their numbers, the ones the wrapper hooks, which ones find their caller's folder from
  their return address (read from the core's code), and that DLSS's own files still refuse callers outside
  `nvngx.dll`. Run it after a driver update: any difference is listed and it exits 1.

**The NGX wrapper runs NVIDIA's core from where Proton puts it (Indiana Jones and the Great Circle)**

- Neural Forge's Proton copies now run NVIDIA's NGX core from a copy in the game's prefix
  (`system32\neural-forge\_nvngx.dll`), as Proton's own setup does, instead of straight from the driver's folder.
  NGX treats the folder its core runs from as its own, and the driver's folder holds NVIDIA's own Frame Generation
  and Ray Reconstruction files; Indiana Jones and the Great Circle crashed about 5 seconds in only when the core ran
  from there. The copy is made on the game's first start and refreshed after a driver update, Neural Forge adds what
  your existing Proton copies need when it starts, and `uninstall --purge` removes the copies.
- `NEURAL_FORGE_NGX_TRACE` no longer changes what NGX finds: the calls in which NGX looks at which game module
  called it are now traced on entry only, so a traced run behaves like an untraced one.
- `NEURAL_FORGE_NGX_CORE` takes a normal Linux path too. The user guide also shows how to turn on NVIDIA's own NGX
  log (`__NGX_LOG_LEVEL=2`), which says which DLSS files NGX loaded and why a feature is not supported.

## 5.0.2 — 2026-12-31

- The Status tab keeps the current game's readings when two parts of the layer open the same session. It also keeps device loss visible if it happens during startup.

## 5.0.1 — 2026-12-30

- A game no longer starts with what the last one left in the Status tab, `doctor` and `shmctl status`, such as its status messages, its name, its HDR line or its frame counts.
- Updated D-Bus libraries (`zbus` and `zvariant`) fix two security issues (RUSTSEC-2026-0740 and RUSTSEC-2026-0741) where a message could disconnect the app from D-Bus or use up its memory.
- Model brightness now correctly recognises a game exposure of zero on every driver, including Mesa 26.3, so the measured brightness is no longer mistaken for the game's own.

## 5.0.0 — 2026-12-29

**Neural Forge now runs on AMD, and its network is written in Rust**

- AMD: Radeon RX 9000 and other RDNA 4 cards with Mesa's RADV driver run the network on the finished frame. It works in any Vulkan game the layer supports and needs nothing from the game. Placement before the upscaler stays NVIDIA only. There is no history between frames there, so the picture can be a little less steady than on NVIDIA. Frame hold and pipelined mode are slower on AMD.
- NVIDIA's open driver (NVK): the network runs on RTX 50 when the driver has what it needs. A stock Mesa may not have it yet; Diagnose says what is missing. Tested with PengVIn's patched NVK only.
- The network's C++ code is gone. The Rust version gives the same picture on NVIDIA's driver, compared at nine sizes from 640x360 to 4K with both networks, at the same speed.
- Games that offer only one graphics queue now get the network too. The game never waits for the network there: a frame it is not ready for is shown unchanged.
- The first start on a new driver or card prepares the network in the background and says so in the Status tab. Setup does it ahead of time on AMD.
- The Status tab, Diagnose and `shmctl status` say which network runs and why it does not. `shmctl status` shows GPU and CPU time separately.
- An unsupported second card no longer puts its error on the card the game runs on.
- Captures and capture series work on every route.
- Installing into another data folder leaves the Proton copies of your normal install alone.

**Thanks**

- The AMD network is based on DLSSNR-AMD by mochizuki0323 (MIT).

## 4.7.1 — 2026-12-13

- When the second GPU shows the frame itself, it now shows every frame it can keep up with. Before, it could show only
  a half to a quarter of the game's frames, most of all at 4K, because it waited for the newest frame while finished
  ones were thrown away. Thanks to the-cave-dweller for the measurements and the cause (#63). It uses about 63 MB more
  system memory at 4K.

## 4.7.0 — 2026-12-13

**The second GPU with Ray Reconstruction**

- With `NEURAL_FORGE_OFFLOAD_GPU` set, the second GPU now also runs the model in games using DLSS Ray Reconstruction
  (path tracing), where the model works on DLSS's output, and in any game with Placement set to After DLSS. Until now
  the model stayed on the game's GPU there. With Ray Reconstruction there is nothing to change: leave Placement on
  Auto.
- It works as before DLSS does: each of DLSS's output frames goes to the second GPU and its edit is applied to the
  next one, carried along the game's motion vectors. No frame is shown later; the edit is one frame old. The network
  runs at the output resolution there, so the second GPU needs longer per frame than before DLSS, and the frame rate
  is bounded by it. At 4K the small network or a lower Model resolution helps.
- With more than one pass, every pass now runs on the second GPU, before or after DLSS. Until now only the first pass
  ran there and the others were left out.
- With passes both before and after DLSS in one frame (for example pass 1 before the upscaler and pass 2 set to After
  DLSS), the second GPU now runs both. Until now it took only the pass before DLSS, and the passes after DLSS did not
  run. The second GPU does all of their work for every frame, so the frame rate is bounded by the two sides together.
- When the model goes back to the game's GPU because its frames cannot be sent to the second GPU, the Status tab and
  the log now say what was missing (the game's motion vectors, their layout, the jitter or the edit cache's room).
- When a game is started with Ray Reconstruction already on, the model after DLSS now gets the game's motion vectors.
  Without them it could not run on a second GPU and ran without its history, which could show as a slight flicker
  with one pass (#63).
- Placement can be changed while the game runs, and the second GPU follows it. Before, switching from Finished frame
  to Before DLSS (or back) in a running game put the model on the game's GPU for the rest of the session.
- When building the network failed on one GPU, the second GPU could no longer take the model and gave up after 30
  seconds. The network is now handed over.
- Before and after DLSS on the second GPU, the motion vectors sent with each frame are half the size (about 42 MB per
  frame instead of 56 MB at 2560x1440 after DLSS). They are DLSS's own half-precision vectors, so the picture does
  not change. `NEURAL_FORGE_OFFLOAD_MOTION=float` sends them as before.
- Finished frame on the second GPU: the game no longer waits at every present for its own GPU to finish copying the
  frame out. It still waits for the second GPU's answer, and frames are still shown one frame later.
  `NEURAL_FORGE_OFFLOAD_PACING=cpu` keeps every wait in the game, as before.
- 10-bit SDR games with the model on a second GPU at the finished frame are now composed as SDR. Before, their frames
  were composed as HDR10, which showed wrong colours.
- Experimental: `NEURAL_FORGE_OFFLOAD_PACING=gpu` lets the game's GPU wait for the answer instead of the game, where
  both GPUs' drivers support it (NVIDIA's do). When the second GPU is late this shows as a visible hitch, and if it
  hangs the game freezes, so it is off by default.

**The second GPU: the model goes where the game runs faster**

- With the model on a second GPU, the model is now also tried on the game's GPU, and the GPU with the higher frame rate
  keeps it until the game restarts. Where the frames cross system memory slowly, the game's own GPU is often faster:
  on an RTX 4090 with an RTX 5080 beside it, Cyberpunk 2077 with Ray Reconstruction ran at 27-36 fps with the 5080 and
  at its 75 fps cap on the 4090.
- Before or after DLSS, the try starts once the game has waited for the second GPU for most of several hundred frames;
  until then the Status tab says "the game waits for it: measuring whether the game's GPU is faster". At the finished
  frame it starts once the game is in gameplay, and if the GPU that kept the model later slows down a lot, the other
  one is tried once more. The time the network takes to build on the game's GPU no longer counts against it.
- Each switch shows about a second of frames without the model. The log gives both frame rates, and the Status tab
  says which GPU runs the model. `NEURAL_FORGE_OFFLOAD_TRIAL=off` keeps the model on the second GPU.

**The second GPU can show the frame itself (asked for in #63)**

- New switch "Second GPU shows the frame" in the Model tab, for the model on a second GPU with Placement set to
  Finished frame. The second GPU then runs the model and shows the frame itself. Each frame crosses to it once and
  nothing comes back, so the game no longer waits for the second GPU: when the link or the second GPU cannot keep up,
  frames are skipped instead of the game's frame rate dropping.
- To use it: plug the monitor into the second GPU, set `NEURAL_FORGE_OFFLOAD_GPU`, set Placement to Finished frame,
  switch the setting on and start the game (it takes effect when the game starts). The desktop must draw the game's
  window on the second GPU; when it draws it on the other card, the log and the Status tab name that card, and the
  frames come back to the game's GPU as before. On KDE Plasma, `KWIN_DRM_DEVICES` can move the desktop to the second
  GPU; the user guide has it as an optional step, with its warning.
- What it costs: the frame is shown later by the copy and the model's time on the second GPU. The game's V-Sync no
  longer limits the game (use its frame limiter), and Reflex does nothing in this mode.
- The Status tab's new "Second GPU's present" row says which GPU shows the frames, how many were shown and skipped,
  and the copy's time, or why the mode is not used. When anything fails, the game gets its usual swapchain back.

**After DLSS and the finished frame: their own passes, size and image settings (#73)**

- The Model tab has a new **After DLSS / finished frame** group with its own Passes, Model resolution after DLSS and
  image settings (intensity, local tone and structure, skin structure, style, auto mask and the colour of the edit).
  They apply wherever the model runs after DLSS or on the finished frame, whether set by Placement, moved there by
  Auto when Ray Reconstruction is on, or by a fall-back. The model costs far more there than before the upscaler, so
  one pass or a lower size after DLSS can now go with two passes before it. Switching Ray Reconstruction on or off in
  a running game switches between the two sets.
- Each setting of the group is the same as before DLSS until changed, so existing setups look and perform as before.
  A pass's own values in the per-pass settings still come first.
- The Status tab's new **Settings in use** line says whether the current placement uses the settings before DLSS,
  the After DLSS group's, or both.

**Model resolution and the Status tab (#63)**

- The Model tab now has both model resolutions, one under the other: "Model resolution before and after DLSS" (the
  row that was just "Model resolution") and "Model resolution at the finished frame". With Placement Finished frame
  only the second one counts; before, it was only in the Composition tab, and only while a game ran, so "Full" in the
  Model tab could sit over a frame that ran at 50%. The Status tab's Model placement line says the size the model runs
  at on the finished frame.
- The Status tab's Model row says where the model runs: before the upscaler, after DLSS, or on the second GPU before
  DLSS, after DLSS, both, or on the finished frame. The frame-time graph shows no model time while the second GPU
  runs the model (that time is not spent on the game's GPU).
- Model every Nth frame and the finished frame's resolution in the Composition tab are now shown whenever the model is
  not running before the upscaler or after DLSS, not only when it is not running before the upscaler.

**The picture**

- The Reference strength preset now gives the reference look: besides the four strengths it puts the style and the
  colour of the edit back to their defaults, in every pass. Before, a grade set earlier
  stayed on under "Reference", and the menu showed Reference while it did. The menu now shows "Custom" until
  everything a preset sets is in place.
- Every strength preset now reaches every pass: a pass that had its own intensity, local tone, local structure or
  skin structure follows the preset again. Light, Moderate, Overdrive and Remix still leave the style and the colour
  of the edit alone. The presets set the After DLSS group's own strengths too.
- Model every Nth frame above 1, on the finished frame: on the frames between two runs of the model, the model's
  colour is no longer laid on what has moved since the frame it answered, which showed as pink, orange or green edges
  on moving things, most of all with a strong edit saturation. Ghost guard 0 keeps the old behaviour.
- With the Model resolution at the finished frame below Full, the ghost guard now compares the frame with the frame
  the model answered at the model's own size. Before, it took the soft edges of the enlarged picture for motion on a
  still frame, and missed small movements in texture.
- Ray Reconstruction with the model after DLSS: opening a menu or the map no longer moves the model to the finished
  frame a second later, which cost frames without the model when the game resumed.
- The log now says when the effect is switched off and on (the Neural rendering switch, the toggle key, Apply model
  edit), so frames without the model in a session are explained.

**Another build replaces the open window (#73)**

- Starting a different Neural Forge build (older or newer) while another build's window is open now closes that
  window, with its settings saved, and opens the new one (once the open window is 4.7.0 or later). Before, the new copy installed its layer and then only
  brought the other build's window forward. Starting the same build again still brings its open window forward.
- Closing Neural Forge from outside (logging out, `kill`) now saves the settings changed in the last moments first.

## 4.6.0 — 2026-11-19

**10-bit SDR games get the model, and a trace for games that stall with the NGX wrapper**

- Games that present a 10-bit SDR picture (common under gamescope with HDR on) now get the model on the finished
  frame instead of being presented untouched. The model sees the frame's 8-bit picture and its change is
  put back onto the 10-bit frame, so pixels it leaves alone keep their full precision.
- New `NEURAL_FORGE_NGX_TRACE=/path/to/trace.txt` launch option: Neural Forge's NGX wrapper then logs every DLSS call
  with its thread and timing, and how it loaded, and keeps the last lines even if the game crashes. It is meant for
  games that freeze or crash only with a Neural Forge Proton copy (Indiana Jones and the Great Circle). The game's
  process id is added to the file name, and the file is a 64 MB ring read in the order it was written; the user guide
  says how.
- `NEURAL_FORGE_NGX_LOG` (and the new trace option) take a normal Linux path now. A Windows path still works; the user
  guide shows how to quote it in Steam's launch options.
- `proton-tool list`, the Setup tab and everything else that looks for Steam no longer stop at a stray
  `~/.local/share/Steam` folder that only has a `steamapps` folder in it: Neural Forge finds Steam the way Steam does
  and uses every real Steam install.
- The layer's log now counts the frames the model runs on inside the game's frame (before or after DLSS) in its
  per-5-seconds `[present]` line, next to the finished-frame count, which used to read 0 while the model ran before
  the upscaler.

## 4.5.3 — 2026-11-17

**Fixes from a full read of the code**

- With the model on a second GPU before DLSS, the model's picture is now used on a game GPU that cannot share host
  memory. Until now the status said the second GPU ran the model, but the game showed its own frame.
- HDR10 with the model on a second GPU: red and blue are no longer swapped in the blend on swapchains that store blue
  in the low bits.
- A game with two Vulkan devices keeps the model when its first network build fails once (for example short of
  VRAM): the second device can borrow the network again instead of retrying every 30 seconds for the rest of the run.
- Games whose DLSS exposure is a 32-bit value no longer get frames at the wrong brightness: only a 16-bit exposure is
  read as the game's, anything else is measured from the frame. A game exposure of 0 counts as unusable, as it should.
- Switching DLSS's mode or resolution and back again is now recognised as a new input, so the model follows the right
  image after the switch.
- After a black start (a fade-in or loading screen), the automatic exposure takes the first real frame's brightness at
  once instead of adapting to it over about a second.
- HUD detection after DLSS treats red and blue HUD elements alike on BGRA swapchains.
- Sharpening keeps working when a game moves its presents to another queue.
- The toggle key works with a keyboard plugged in or woken after the game started.
- Switching Neural Forge off for a game puts back the Proton you chose last, also when you changed it in Steam and
  switched Neural Forge on again.
- Launch options with a quoted `%command%` are recognised; ones where `%command%` is part of a longer command are left
  for you to edit, with the line to paste.
- Settings saved from the window and from `neural-forge-cli` at the same moment no longer overwrite each other; the
  same for making or removing a Neural Forge Proton.
- Doctor no longer warns about low VRAM while the model already runs after DLSS or with Ray Reconstruction, no longer
  calls a game on a Neural Forge Proton set as Steam's default "not on one", and says plainly that no game has started
  since boot instead of naming a wrong cause. A damaged network you don't use is a warning, not a failure.
- The Status page's Model row says where the model runs, after DLSS included.
- The Setup tab no longer reads every Proton from disk each time the window redraws; other file reads moved off the
  window too, so it stays smooth.
- A value typed into a number field is kept even when it rounds to the shown value; the toggle-key wait ends when you
  switch tabs; the game switches become usable once Steam is closed, without a new scan.
- `neural-forge-cli shmctl capture --view` puts the debug view back afterwards.
- On Bazzite, Silverblue and other image-based Fedora systems, the missing-library message suggests `rpm-ostree
  install`.

## 4.5.2 — 2026-11-16

- **The window takes your desktop's accent colour.** On GNOME, KDE Plasma and COSMIC, primary buttons, switches,
  checkboxes and radio buttons, sliders, focus rings, links and text selection now use the accent colour you picked, in
  light and dark mode alike, and change with it at once. Text on accent-coloured buttons stays readable: it is white or
  near-black, whichever stands out. On desktops without an accent colour (Hyprland, sway, GNOME before 47) the colours
  stay as they were. The "This game" tag on a per-game value switches to the link colour when the accent is too light to
  read on the window.

## 4.5.1 — 2026-11-16

- **A second start while Neural Forge is still opening says so, kindly.** If the first window takes a while to appear
  (a cold start, or a software renderer), the second start now tells you that Neural Forge is still starting, with its
  process number, and that its window will appear when it is ready. It is information, not an error: nothing needs
  closing.
- Starting Neural Forge right after closing its window opens a new one at once, instead of waiting or calling the
  closed one stuck. The same when a copy could not open its window: starts made meanwhile no longer say it is still
  starting.
- A start that catches the open copy while it is closing waits a moment and then opens the window itself.
- Messages shown without a window (a missing library or graphics driver, a copy that does not respond) now fall back
  to the next way of showing them when a dialog program cannot reach the display, instead of showing nothing.
  Information disappears on its own like any notification; an error stays until you close it. On desktops without
  notify-send, a message with backslashes or quotes in it (a Windows path) now reaches the notification as written.
- The terminal no longer shows two harmless warnings: the D-Bus library's "Failed to populate properties cache", and
  "set_focus called more than once" with a screen reader on.

## 4.5.0 — 2026-11-16

**The same window on every desktop, and no GTK needed**

- The settings window is drawn by Neural Forge itself now (with GPUI) instead of GTK 4 and libadwaita. It looks and
  works the same on GNOME, KDE Plasma, COSMIC, Hyprland and sway, with its own title bar, and follows the desktop's
  light or dark mode. Every tab, setting, status line and dialog is where it was; your settings, profiles and games
  are untouched, and nothing changes in the games.
- The AppImage no longer carries a copy of GTK and needs none on the system. It takes only the windowing and graphics
  libraries every desktop has (libxcb, libxkbcommon, Wayland's client library, and Vulkan or OpenGL ES; Mesa's software
  drivers count). If one is missing, it says which and how to install it instead of not opening, also on desktops
  without zenity or kdialog (through the desktop's notifications).
- The window is drawn with the graphics card only when something in it changes: left open beside a game it takes no
  GPU time, and a little video memory. It never loads Neural Forge's own layer into itself.
- Starting Neural Forge a second time shows the window that is already open. If that window no longer responds,
  the second start says so, with the process to close, instead of doing nothing.

What works differently:

- A dialog no longer dims the window behind it, and a click outside it does not close it: use its buttons, its close
  button or Esc. While one is open, drag the window by the dialog's title.
- The file dialogs (the look-up table, `nvngx_dlssnr.dll`) list every file; a file that is not the right kind is
  refused with a message after you pick it.
- The "Settings for" menu is a plain list (no type-to-search).
- The toggle key: press the key as before. It is taken as the key in that place on your keyboard, whatever the
  layout (AZERTY, QWERTZ and the rest included), with the number pad's keys told from the main block's, and shown
  by its name on your layout. Where the desktop does not report the key itself, the key that carries its name on
  your layout is taken instead.
- The tabs sit in the title bar; in a window narrower than about 760 pixels they move to the bottom.
- `NEURAL_FORGE_GTK` is gone (there is one window now, not a GTK to choose).

## 4.3.0 — 2026-11-15

**Neural Forge looks and starts right on KDE Plasma, Hyprland and COSMIC**

- The tab and button icons ship with the app, so they look the same under any icon theme. Under KDE's Breeze, the
  Composition and Status tabs showed a missing-image placeholder and the Model tab a grey blob.
- The window opens wide enough to show the tabs at the top (on a smaller screen, at 90% of it, with the tabs at the
  bottom), and has a minimum size, so COSMIC no longer prints a warning about it at startup.
- **Runs on desktops without GTK 4 or libadwaita.** The AppImage now brings its own GTK 4 and libadwaita, so it starts
  on a stock KDE Plasma or Hyprland install (a fresh Fedora KDE, for one), where it used to not open at all. Where the
  desktop has GTK 4 and libadwaita that are new enough, Neural Forge still uses those, so it keeps the desktop's newer
  look (accent colours on GNOME, for one); it follows the desktop's dark mode either way. If a basic system library is
  missing (graphics drivers, fonts), it names it in a dialog instead of not opening. The AppImage is larger: about
  37 MB instead of 5 MB.

**The HDR line knows more desktops**

- The Status tab's HDR line, `shmctl status` and Save report now show whether the desktop's HDR is on for
  each display on Hyprland and sway too, as they did on GNOME, KDE Plasma and in a gamescope session.
- Where the desktop's HDR state cannot be read (COSMIC, which does not report HDR yet, another desktop, or a missing
  `kscreen-doctor`, `hyprctl` or `swaymsg`), the line says it was not detected and why instead of leaving it out.

## 4.2.1 — 2026-11-14

**Steam Cloud saves sync with the Neural Forge copies of Proton Experimental, Proton Hotfix and Proton-CachyOS (#71)**

- Steam syncs the Steam Cloud saves a game keeps in its Wine prefix (AppData, Saved Games, Documents) only when the
  Proton's name contains "Proton". The copies of Proton Experimental, Proton Hotfix and Proton-CachyOS were named
  after their version (`experimental-…-NeuralForge`), so Steam left those saves unsynced. Their copies are now named
  `Proton-<version>-NeuralForge`; GE-Proton's copies keep their names.
- A copy with the old name shows under "Proton copies out of date" on the Status tab, and Diagnose and the game's
  layer log say Steam Cloud can't sync its saves. Close Steam and press **Make again** next to it in the Setup tab (or
  run `neural-forge-cli proton-tool update`, or switch one of its games on again): its games, Steam's default Proton
  included, move to the new copy and the old one is removed. If the Proton it was made from is no longer installed, the
  copy is renamed in place instead (it holds its own files) and its games move with it; where a copy of the same
  version already has the new name, the games move to it and the old copy is removed. If a rename stops half way,
  Make again, `proton-tool update` or switching a game on moves the games it left behind, and Diagnose reports them.
  Switching a game on when the rename cannot happen yet keeps it on its copy and says the rename is pending. Steam
  syncs the waiting saves when Steam starts or the game next runs.
- The Setup tab no longer offers **Make copy** for a Proton whose copy is waiting for **Make again**.

**The model on a second GPU no longer crashes the game when the resolution or DLSS mode changes back and forth (#63)**

- Fixed a crash where the game's GPU could lose its device (the game froze or closed) after the game's resolution or
  DLSS mode changed back and forth while the model ran on a second GPU before DLSS. The same could possibly happen
  when the model paused because video memory ran short and then came back.

## 4.2.0 — 2026-11-13

**The model on a second GPU**

- With two GPUs, the model can run on the second one while the game renders on the first: add
  `NEURAL_FORGE_OFFLOAD_GPU=<index or vendor:device>` to the game's launch options; the log lists the GPUs and their
  indices (the user guide's "The model on a second GPU").
- Before DLSS (Placement on Auto or Before DLSS): each frame goes to the second GPU and its edit is applied to the
  next frame, carried along the game's motion vectors, before DLSS runs. No frame is shown later and DLSS and frame
  generation get every frame in its own turn; the edit is one frame old. It needs the edit cache (on by default).
- On the finished frame (Placement set to Finished frame): each frame is shown one frame later than on one GPU.
- Either way the frame rate is bounded by the second GPU's time per frame. If the second GPU
  cannot run or build the network, is far too slow for the game, or takes over a second for a frame, the model goes
  back to the game's GPU for the session; if a frame never finishes there, the model goes back once it has, and stays
  off until the game restarts if it never does. The log, the Status tab and `doctor` say which.
- It works at any Model resolution (below Full the frames pass through the CPU on the game's side). Keep the display
  on the game's GPU: with it on the second GPU every frame is also copied across for the screen.
- Every 600 frames the log says how the second GPU is doing (its time per frame, the time from sending a frame to
  its answer, frames shown with and without the model, and frames that had to wait for their own answer).

## 4.1.3 — 2026-11-12

**God of War no longer goes black with the model before the upscaler**

- On recent NVIDIA drivers, God of War and other DX11 games running through Proton's DXVK showed a black picture
  with only the HUD whenever Neural Forge was on, since 4.1.1. The call 4.1.1 skipped for GTA San Andreas – The
  Definitive Edition is one DXVK needs right before DLSS runs; it is now passed on in a form NVIDIA's driver
  handles, instead of skipped, so DLSS gets its images again and GTA San Andreas – The Definitive Edition still
  does not hang at the menu.

## 4.1.2 — 2026-11-12

**Build**

- Built with Rust 1.100, with a 3-day wait before newly published dependency versions are used and Cargo's own
  lints switched on.

## 4.1.1 — 2026-11-12

**GTA San Andreas – The Definitive Edition no longer hangs at the menu**

- On NVIDIA cards, GTA San Andreas – The Definitive Edition could freeze at the menu when Rockstar's Social Club
  overlay started, then close about two minutes later. A call the game's renderer makes that does nothing, but that
  NVIDIA's driver mishandles, is now skipped while Neural Forge is on for the game, so the game keeps running.

## 4.1.0 — 2026-11-11

**The model works on exactly what DLSS uses, and outdated Proton copies show up**

- Games that render into part of a larger image (many Unreal Engine games, Hogwarts Legacy and GTA San Andreas –
  The Definitive Edition among them) now get the model on exactly the part DLSS uses, with their motion vectors. In
  Hogwarts Legacy at 4K the model now also gets the motion vectors, which it missed before. This also removes the
  thin line that could appear at the right or bottom edge of the picture in such games.
- Neural Forge's Proton copies need the new NGX wrapper for this; Neural Forge puts it into every copy when it is
  installed or started. A copy with the old wrapper keeps the model off before the upscaler, and `doctor` says so.
- A Neural Forge Proton copy older than the Proton it was made from (Proton Experimental updates often) is now shown
  on the Status tab with the games that use it, marked on the Setup tab next to **Make again**, and noted in the
  game's log when it starts. `doctor` also warns when Steam has changed a copy's source files in place.
- `doctor` and **Save report** list the DLSS files each game loaded in its last run and has installed, with their
  versions (the game's own, an NVIDIA over-the-air update, or the driver's), so bug reports show which DLSS a game
  really ran.

## 4.0.0 — 2026-11-11

**DLSS games need a Neural Forge Proton, and Neural Forge reads what the game gives DLSS**

- Neural Forge no longer works out from DLSS's kernels which images are DLSS's input, motion vectors, depth, output
  and exposure, or how the motion vectors are measured, the camera jitter, a reset of the game's history, or
  whether Ray Reconstruction runs. A **Neural Forge copy of Proton** hands it exactly what the game gives DLSS, by
  name, in every DLSS game: Direct3D 12, Direct3D 11 and Vulkan. Games whose engine Neural Forge did not know now
  work the same way as the tested ones.
- Switching a game on (Setup tab, or `neural-forge-cli enable`) with Steam closed now also sets the game's Proton to
  a Neural Forge copy of the Proton it runs with (GE-Proton, Proton-CachyOS, Valve's Proton or Proton Experimental),
  making the copy first: `<version>-NeuralForge` next to the original in Steam's compatibilitytools.d, no extra
  space on the same drive. Restart Steam after a copy was made. Switching the game off, and uninstalling, put back
  the Proton it had. The Setup tab's **Proton with DLSS parameters** makes, updates and removes copies;
  `neural-forge-cli proton-tool` does the same.
- A DLSS game that does not run with a Neural Forge Proton keeps the model off: the Status tab, `doctor` and the
  game's log say why and how to fix it. Choose the finished frame as the placement to have the model there anyway.
  Games without DLSS run the model on the finished frame as before.
- In a DLSS game the model no longer runs on the finished frame over the menus and loading screens before DLSS's
  first frame, which at 4K built the network at the output size: behind hangs in GTA V Enhanced and video-memory
  spills in Cyberpunk 2077 with Ray Reconstruction. A game that ships DLSS but does not upscale with it (DLSS off,
  another upscaler, Frame Generation only, DLAA) still gets the model on the finished frame, after 5 minutes
  without DLSS or 30 seconds of DLSS with no frame worked on.
- `doctor` checks that the NGX wrapper is installed and forwards every function of your driver's NGX core, that
  each switched-on game is set to a Neural Forge Proton, and which copies were made from an older Proton than is
  installed now.
- Neural Forge Proton copies are made from Proton 10 or newer (Wine 10+); Proton 8 and 9 are refused, because the
  NGX wrapper cannot find the game's process there. A Proton chosen for a game that is not installed is refused
  instead of being replaced with another, Valve's Protons are found by Steam's own name for them ("Proton 9.0
  (Beta)" folders included), and switching on a native Linux game no longer forces Proton on it.
- Updating Neural Forge puts its new NGX wrapper into every existing copy. **Make again** (`proton-tool update`)
  moves the old copy's games to the new copy and removes the old one, with Steam closed; a copy a running game uses
  is never replaced or removed, and a replaced copy is swapped in in one step.
- `uninstall --purge` takes every game off Neural Forge's Proton copies, even ones it has no record of, and removes
  only copies it made. The NGX wrapper's ring files are made only in games Neural Forge is on for, and those of
  games that are gone are removed when Neural Forge starts; a running game's is never touched.
- With an older driver whose NGX core lacks some functions, only those report failure; DLSS is unavailable only if
  the core lacks one of the ten Neural Forge watches. `doctor` compares the wrapper with your driver's core both
  ways and reports copies on an old Wine or with another wrapper.
- Fixed possible crashes in the NGX wrapper after a failed DLSS feature creation and from an exposure image left
  stale with auto-exposure on; it no longer keeps a game's first D3D12 device alive for the whole session.
- GTA San Andreas - The Definitive Edition (Direct3D 11): an evaluate whose work never reached the GPU no longer
  leaves every later frame matched to an older one's camera jitter, and DLSS's output there is learnt.
- GTA V Enhanced no longer flashes green and white with the model on: its exposure images are copies DLSS's own
  buffer makes, which hold no exposure where the model reads them; the exposure is measured from the frame there.
  The edit cache carries the model's change between frames again (a few % rejected, not all of it).
- A game that hands DLSS brand-new images after a load (007 First Light) keeps the model on them without a frame or
  two of the game's own picture at each.
- Games that hand DLSS different images frame by frame (GTA V Enhanced rotates its motion vectors, depth and
  exposure image) keep the model and its history on every frame.
- Online games with anti-cheat may refuse the changed module: use the Neural Forge Proton for single-player games.
  `PROTON_NO_NEURAL_FORGE_NGX=1` in a game's launch options runs it without the wrapper.

**Everything 3.14.0 was going to bring** (never released on its own)


**The model before the upscaler in more games**

- Native Vulkan games whose DLSS input is created without copy usage (Indiana Jones and the Great Circle) can now
  have the model before the upscaler: Neural Forge gives the images that may be DLSS's input the usage it needs to
  work on them inside DLSS's own command buffer. Before, every frame of such a game went to DLSS untouched and the
  model ran on the finished frame.
- Games whose frame moves DLSS's colour input out of the general layout in a command buffer just before DLSS's own
  (and back after it) no longer fall between both ways of holding the frame, which left every frame unedited.
- Images whose memory needs would change with the copy usage Neural Forge adds are created exactly as the game
  asks: an engine that places its images in its own memory (id Tech, Indiana Jones and the Great Circle) relies on
  those needs. The game's log says so once, with the numbers.
- Games that hand DLSS a frame they already brightened, with a very small exposure value beside it (Clair Obscur:
  Expedition 33), no longer get a white fog over the picture and a line down its right edge with Model brightness
  on Game: after about two and a half seconds in which the game's exposure stays steady and would make the
  model's picture far too dark, Neural Forge measures the brightness from the frame instead and says so in the
  game's log (`the colour input looks pre-exposed`); once that has passed for as long, it goes back to the game's
  exposure (`no longer looks pre-exposed`). A game walking from daylight into a dark interior, whose eye
  adaptation catches up over a second or two, keeps its own exposure.
- Games that hand DLSS their frame in one of several images in turn (Clair Obscur: Expedition 33) now have the
  model on every frame. Before, only the frames in one of those images were worked on, and the others flickered
  through unedited while the camera moved.
- In Stellar Blade the model before the upscaler now carries its result from frame to frame. Its frames were
  already worked on inside DLSS's command buffer, but the way the game marks its depth buffer made Neural Forge
  throw the model's history away on every frame, so each frame was worked on afresh.

- Cyberpunk 2077 has the model before the upscaler again (with Placement on Auto). A game update hands DLSS its
  motion vectors in a four-channel image, which Neural Forge did not recognise, so every frame went to DLSS
  untouched and the model ran on the finished frame.
- When a game replaces DLSS's input images while the old ones stay alive (a loaded save can do that), Neural Forge
  now finds the new input again. Before, the old images' traces could keep it waiting for DLSS's input until the
  game was restarted.
- In games that give DLSS their motion vectors as fractions of the frame rather than in pixels (Cyberpunk 2077),
  the model's history now follows the motion. Neural Forge reads the motion vectors' unit from what the game tells
  DLSS instead of assuming pixels; before, the history barely moved with the picture.
- Crimson Desert (Ray Reconstruction off): the model's history before the upscaler now follows the motion. It read
  one of DLSS's own internal motion-vector images instead of the game's, which moved the history by less than half
  of the camera's motion and a frame late on every second frame; it now reads the game's motion vectors, in the
  unit and direction the game gives DLSS (fractions of the frame, y pointing up).
- In Cyberpunk 2077 the model before the upscaler now knows the camera's sub-pixel jitter on every frame. On every
  second frame it went without, so its history lost the jitter's step on two frames in a row and could not carry the
  model's edit from one frame to the next.
- Placement "After DLSS" works in Cyberpunk 2077. With Ray Reconstruction off, the model was put on an internal
  image of DLSS instead of its output, so nothing changed on screen (and DLSS's own history was disturbed); it now
  works on the picture DLSS hands the game, and its history there follows the motion.
- With Ray Reconstruction on in Cyberpunk 2077 (with or without path tracing), Placement Auto and "After DLSS" now
  run the model right after DLSS, on its denoised, upscaled picture. Before, Neural Forge did not find Ray
  Reconstruction's output and the model fell back to the finished frame, HUD included. Ray Reconstruction writes its
  picture in several parts, and the model now waits for the last one. The model's history there follows the motion
  also when Ray Reconstruction is on from the start of the game (it reads the motion vectors' unit from Ray
  Reconstruction itself); before, it barely moved with the picture.

- Red Dead Redemption 2 (Vulkan) has the model before the upscaler with DLSS on. Three things kept the model out of
  it, and every Vulkan game like it: its instance asks for Vulkan 1.1 (Neural Forge now creates it for 1.3, which
  the model needs; `NEURAL_FORGE_RAISE_VULKAN=off` keeps the game's), it uses the older buffer-address extension
  (the model now uses that one's feature), and it takes every compute queue of the GPU (the model now shares one of
  the game's, with every use of it synchronized; `NEURAL_FORGE_SHARE_QUEUE=off` turns that off). Where the queue is
  shared, the model runs before the upscaler only, not on the finished frame.
- Games that record many of DLSS's command buffers ahead (Red Dead Redemption 2 about 15) no longer get every other
  frame without the model, which flickered: the hold inside DLSS's buffer now has room for 32.

**A steadier picture on the finished frame**

- A Vulkan swapchain that carries a single-GPU device-group description is no longer left untouched: the model can
  work on its finished frame (Red Dead Redemption 2's Vulkan renderer makes one; there the model runs before the
  upscaler only, see above).
- With the model on the finished frame (no DLSS, or the Placement setting "At present"), it now carries its result
  from frame to frame, as it does before the upscaler. Before, every frame was worked on afresh, and on grainy or
  noisy pictures (film grain in Cyberpunk 2077) large soft patches of the picture flickered.
  `NEURAL_FORGE_POST_MOTION=none` brings the old behaviour back. A working scale below 1 makes this flicker
  stronger.

**Pause menus and loading screens**

- A pause menu (Cyberpunk 2077's Esc menu) no longer moves the model to the finished frame after 30 seconds. The
  menu shows the last frame, which already carries the model's edit; after half a minute the model ran over the
  menu a second time, at the output size (about 50 ms a frame at 4K), and was rebuilt for it and rebuilt again on
  resume, so the model was gone for one to six seconds after each long pause, and on a 12 GB card at 4K the video
  memory guard turned it off for the rest of the game. While the game sends DLSS nothing at all, the model now stays
  where it was for 5 minutes, and runs again on the first frame after the menu. A game that goes on calling DLSS
  with no frame worked on before the upscaler (DLAA, or a DLSS input Neural Forge no longer recognises) gets the
  model on the finished frame 30 seconds after the last frame worked on, and the Status tab never says paused
  meanwhile; one switched to another upscaler, after 5 minutes.
- While DLSS is paused that way, the Status tab's Model placement line says "paused with the game's DLSS (a menu
  or loading screen): the model resumes with its next frame" (`preupscale_state=6`) instead of "after the upscaler:
  waiting for DLSS Super Resolution", which read as if the model had moved. The game's log says when DLSS frames
  resume and after how long.
- Fixed a GPU crash (Xid 13, device lost) when the game came back from a pause menu at the moment the model moved
  from the finished frame back to before the upscaler: the network could be rebuilt for the finished frame under a
  frame that had just been recorded with the old build.
- The video memory guard now pauses the network when it runs out of video memory in a game it slows to a few frames
  a second (Cyberpunk 2077 at 4K with Ray Reconstruction and path tracing on a 12 GB card: 0.1-7 fps with the network
  at 0.4-1.7 s a frame, and no pause ever). Four things kept it out: it needed five network frames within a second
  to judge, which such a game never delivered; the network's frames on the finished frame were never timed for it;
  the device's memory reading stayed a little under the budget the driver reports (217 MiB) while the network was
  over fifty times slower than its best; and once it had decided to pause, the pause waited for the next frame to
  use the network, which never came, because the layer stops working on a game below 15 fps, so the network kept the
  memory the game needed. Now two slow frames within five seconds are enough, both places time the network, a
  network ten times slower than its best counts within 512 MiB of the budget, and the decided pause is applied once
  no frame has used the network for six seconds and none that did can still be running on the GPU (closing the
  network under such a frame would crash the game); while it waits, no new frame takes the network, so a game that
  keeps handing it frames still gets the pause. Measured: the game back at 65-69 fps seconds after the pause was
  decided, steady from there.
- In a game that uses DLSS, the model no longer runs on the finished frame over the loading screens and menus before
  DLSS's first frame (with Placement on Auto): they go untouched, and the model starts with DLSS. Neural Forge knows
  the game uses DLSS from its DLSS libraries (or DLSS's kernels) as the game starts. Before, the model was built at
  the output size for the first loading screen and run over it; in GTA V Enhanced at 4K this ended in the game's
  own hang detector closing the game when that happened before the game had set up DLSS (3 of 6 launches in one
  test), and in Cyberpunk 2077 at 4K with Ray Reconstruction it filled the video memory, so the model was paused
  and the game ran at half its frame rate. A game that ships DLSS but runs another upscaler gets the model on the
  finished frame after 5 minutes without DLSS, or 30 seconds of DLSS frames the model cannot work on. Placement
  set to the finished frame (present) is unchanged.
- When the model moves from the finished frame to the game's frame (DLSS starts, or resumes after a menu), the
  finished-frame path's buffers are freed at once instead of staying in video memory beside the game's.
- With Ray Reconstruction, the model no longer jumps to the finished frame for the first moments of DLSS or while
  it waits for the network: it stays in the game's frame after DLSS. While the video memory guard has the network
  paused, the finished-frame path no longer copies every frame for nothing (Cyberpunk 2077 at 4K ran at 28-29 fps
  instead of 55-65 after such a pause).

**Seeing why the model does not run before the upscaler**

- When Neural Forge finds the frame a game hands to DLSS but cannot work on it, the Status tab's Model placement
  line now says "DLSS input identified, not holding" and why, instead of "waiting for DLSS Super Resolution" as if
  the game did not use DLSS: a reason it found in the game, or that the model is switched off or the Placement
  setting runs no pass before the upscaler. `neural-forge-cli shmctl status` and **Save report** show the same
  state and reason (`preupscale_state=5`, `preupscale_reason=`). When the video memory guard has paused the network,
  the reason says so (too little video memory for it; it resumes once there is room) instead of being empty.
- The game's log says once each why a frame was not worked on inside DLSS's command buffer (missing copy usage, the
  input's format, size or layout, a render pass left open across DLSS), with the image it was. The reasons that
  said nothing before (DLSS's command buffer recorded before its input was found, DLSS's work not readable, the
  work inside DLSS's buffer not set up yet) are now counted in the log every few seconds, and the log says when a
  frame refused before DLSS's buffer was not tried inside it either, and why.
- The log's periodic count of DLSS submissions now also says how many frames were actually worked on, by each way
  of holding them, instead of only how many named DLSS's input.
- Where a frame cannot be worked on in front of DLSS's command buffer but is worked on inside it, the log no longer
  says "not holding, frames go to DLSS untouched": it says the work inside DLSS's buffer takes such frames, and
  which lines say whether it does.
- The game's log now says when a game sends HDR metadata for its window, and whether the window was created as HDR10
  or as SDR (sRGB). A game with HDR switched on whose window is still SDR is either drawing SDR or putting HDR10
  code into an SDR window, which Neural Forge leaves untouched.

**What to expect in a game, and HDR at a glance**

- The Status tab says whether the running game is one Neural Forge is tested in, where the model ran in it (with
  and without Ray Reconstruction) and in which version, with the game's setup notes and known issues as the line's
  tooltip. The Setup tab's games list says where the model runs in each tested game, and
  `neural-forge-cli games --tested [GAME]` lists them or shows one game's notes. Diagnose (and
  `neural-forge-cli doctor`) says when the model runs somewhere else in a tested game than it did in testing.
- A new HDR line on the Status tab says in plain words whether the game presents HDR and, when it does not, why:
  the game's HDR setting is off although HDR10 was available, or the game asked for SDR although it sent HDR
  metadata because its window offered no HDR (gamescope without `--hdr-enabled`, Proton without
  `PROTON_ENABLE_WAYLAND=1 PROTON_ENABLE_HDR=1`, or the desktop's HDR off), with the window's format and colour
  space and the desktop's HDR state per display (GNOME, KDE Plasma). `neural-forge-cli shmctl status`
  (`hdr_verdict=`), Save report and the game's log (`[layer] HDR:`) say the same.

**Uninstall from the app**

- The Setup tab has **Uninstall…**: after a confirmation that lists what goes, it removes everything Neural Forge
  put on the computer (the layer, the app, settings, the model and imported DLL, captures, logs, Neural Forge's
  part of every game's launch options), Neural Forge's own Proton builds and the AppImage file it runs from, then
  quits. With Steam running the launch options cannot be changed; the games that keep Neural Forge's variables
  are listed with the options to set by hand. Deleting only the AppImage file does not uninstall Neural Forge:
  the layer stays installed. `neural-forge-cli uninstall --purge` now removes Neural Forge's Proton builds too.

**Bug reports that can be answered the first time**

- Save report now also names the tested game and its entry (where the model should run, its known issues), and
  the HDR verdict with the desktop's HDR state. `neural-forge-cli report --trace FILE` adds a trace the game's
  layer recorded, when you are asked for one.
- Save report lists every game switched on with the Proton Steam runs it with and whether that is a Neural Forge
  Proton, and how many DLSS records the running game's Neural Forge Proton handed over.
- The bug report form asks whether the game is set to the Neural Forge Proton, for the store, the DLSS features
  that are on and the HDR line, next to the Save report zip, so the first reply can be a fix instead of questions.

**Diagnosing crashes**

- If Neural Forge itself fails inside a game, the game's log (`NEURAL_FORGE_LOG`) now ends with a `[panic]` line
  saying what failed and where, instead of stopping at whatever was last written.
- The log says when the model's work was first put into DLSS's own command buffer and when that work first ran,
  and when the first frame was worked on before DLSS otherwise, each written out at once, so a crash can be
  placed before or after them. The line at start-up that said the hold inside DLSS's command buffer is
  "available" now also says nothing is held yet.

**Captures**

- While the model runs after DLSS (with Ray Reconstruction, or the Placement "After DLSS"), the Debug tab's Capture
  row and the capture's message now say that both images are the presented frame with the model's edit, as they
  already did before the upscaler.

## 3.13.0 — 2026-11-09

This release fixes what a full review of Neural Forge found.

**Picture and stability in games**

- Games with an sRGB swapchain got a much too dark picture from the model on the finished frame (the frame was
  decoded twice before the model saw it). The model now sees the frame as it is.
- The sharpening (Adaptive sharpening and Clarity) could crash a game on its first sharpened frame when another
  Vulkan layer runs below Neural Forge (the validation layers, MangoHud, OBS game capture).
- A native game that presents from another queue after recreating its swapchain no longer gets Vulkan errors on
  every frame: Neural Forge rebuilds its work for that queue.
- After a game recreates its swapchain, the model applies to the new one at once, instead of staying off until
  the game destroyed the old one (or for good when it never did).
- When Neural Forge runs out of memory allocating command buffers for a game, the game now gets the empty handles
  Vulkan requires instead of stale ones it might free. The same holds for every command of that kind that Neural
  Forge hooks (descriptor sets, pipelines, shared swapchains).
- Two fixes in the Vulkan layer framework Neural Forge is built on: when the layer or driver below resolves no
  `vkCreateDevice`, creating a device now fails cleanly instead of running into undefined behaviour, and a layer's
  own `vkGetInstanceProcAddr` hook is now asked, as the framework documents.
- In games where the model works inside DLSS's own command buffer, a frame whose input layout had to be guessed
  and was guessed wrong no longer leaves the next frames unedited: the picture no longer flickers between edited
  and unedited frames while the camera moves after such a frame. The log names this reset for what it is.
- A game whose own exposure value is too small to use now falls back to the exposure Neural Forge measures from
  the picture, instead of leaving every frame unedited.
- A corrupt network file can no longer overflow memory in the game, and the network's GPU work is ordered so that
  two runs back to back cannot disturb each other.
- A `.cube` look-up table whose `DOMAIN_MIN` to `DOMAIN_MAX` span is too narrow (below a millionth) or too wide to
  give a usable grid is refused, with the reason, in the app, `neural-forge-cli` and the game alike. Before, the
  app accepted such a file and a game could read outside the table.

**Settings and the app**

- The network's tuning variables now read like every other `NEURAL_FORGE_*` variable: the
  `NEURAL_FORGE_NR_NO_FUSE_*` and `NEURAL_FORGE_NR_NO_PTX_MLP` switches need `=1` (`=0` used to turn them on), and
  a value that is not a valid switch or number is reported once on the game's standard error and ignored, instead
  of being read as 0.
- A setting changed in the app is no longer lost, or saved for the wrong game, when a game starts (or
  `neural-forge-cli game-settings` switches whose settings are shown) right after the change. And a
  `game-settings clear` or `set` made right after a change in the app is no longer undone by it.
- Editing a HUD region that the frame clips or drops now shows its real values, and the rows below it edit the
  right region.
- A game whose switch cannot be used (Flatpak Steam, an unknown executable) no longer gets a usable switch after
  you switch it off.
- The video memory estimate for the network is now interpolated between measured sizes instead of taken from the
  next larger one: an ultrawide 3440x1440 needs about 920 MiB, not the 4K figure. Diagnose's warnings and the
  video memory guard's decision to switch back on use it.
- **Save report** no longer copies your other launch options (which can hold passwords or keys) into the report:
  only Neural Forge's part of each game's launch options is included.
- Diagnose (`neural-forge-cli doctor`) no longer reports a failure when there is no `config.ini` yet (nothing writes one until you change a
  setting); a `config.ini` that cannot be read is still a failure, with what to do.
- Diagnose's suggested `--target-exe` command is quoted for names with spaces and keeps the game's other targets.
- Install errors name the file and say what to do; a missing install record suggests `neural-forge-cli uninstall`
  first. The app no longer installs another AppImage's files when it was started from one.
- `neural-forge-cli uninstall --purge` now also takes Neural Forge out of every game's Steam launch options and
  removes its copies of Steam's `localconfig.vdf`. It refuses while Steam is running (Steam would write the old
  launch options back), naming each game left to change.

## 3.12.0 — 2026-11-09

- Settings can now differ per game. **Settings for**, the bar under the tabs, picks All games or one of your
  games; a game keeps only the settings you change while it is picked, and follows All games for the rest, so a
  later change for all games still reaches it. **Restore defaults** removes a game's own settings. When a game
  starts, its own settings apply and the app switches to them, so changes made while it runs are saved for that
  game. Games without settings of their own run exactly as before. From a terminal: `neural-forge-cli
  game-settings list|show|set|clear`. They are saved in `~/.config/neural-forge/games.ini`, which updates never
  change.
- The model now starts afresh when the game itself tells DLSS a new shot begins, as it already did when the
  picture changes as a whole. In GTA V Enhanced this catches camera cuts the picture-based check missed, which
  carried the last shot's look into the new one for a moment. It works where Neural Forge knows how the game's
  DLSS passes that signal on (GTA V Enhanced so far); `NEURAL_FORGE_GAME_RESET=off` turns it off.
- The model also starts afresh when the game's exposure jumps (after a pause, a menu or the map), so the first
  frames after it no longer carry a look made at the old brightness. `NEURAL_FORGE_EXPOSURE_JUMP` sets how big a
  change counts (1 stop by default) or turns it off.
- A new **Sharpening** group in the Model tab, off by default: **Adaptive sharpening (CAS)** (AMD FidelityFX
  Contrast Adaptive Sharpening) and **Clarity** (local contrast of brightness, with its radius, a midtone setting
  that keeps it off the darkest and brightest parts and an edge protection against halos). Both work on the
  finished frame in every game, after the model, and leave the HUD regions alone. They cost 0.3-0.4 ms of GPU
  time a presented frame at 1440p on an RTX 5070, paid on every shown frame (four times a rendered frame with
  frame generation 4x). Like any setting, a game can have its own; `NEURAL_FORGE_SHARPEN` overrides them for one
  launch, for comparisons.

## 3.11.0 — 2026-11-09

- When video memory runs short, the network now pauses at once instead of first switching to the small network.
  The small network needs only about 45 MiB less video memory than the full one, too little to help, so the
  switch only cost a reload before the pause. When there is room again, the network you chose comes straight back.
- Driver 620.70.06 is tested.
- The user guide shows how to choose NVIDIA's own DLSS 5 preset in a game that ships it, for comparing it with
  Neural Forge.

## 3.10.0 — 2026-11-07

- HDR10 games now get the model on the finished frame too (placement **Finished frame**, or Auto where there is no
  DLSS hook): the model runs on an SDR picture of the frame (203 nits as white) and its change is added back onto the
  untouched HDR frame in linear light, so the game's HDR is kept. Bright highlights (above about 185-295 nits) get
  little or none of the change. Float16 (scRGB) HDR swapchains are still presented untouched.
  `NEURAL_FORGE_HDR_PRESENT=off` turns it off; `NEURAL_FORGE_HDR_REFERENCE_NITS` moves the white.
- Four new protections in the Model tab's Colour group, all off by default: **Hue protection** keeps the frame's
  hues (the model may still change how colourful or bright a colour is), **Grey protection** keeps greys free of a
  tint, **Shadow protection** holds back darkening of what was already dark (this also takes away much of the
  detail the model adds in darker textures) and **Highlight protection** holds back brightening of what was already
  bright.

## 3.9.9 — 2026-11-01

- A game whose folder ships anti-cheat (Easy Anti-Cheat, BattlEye, EA Javelin, RICOCHET, XIGNCODE3,
  nProtect GameGuard, Anti-Cheat Expert and others) now says so in the Setup tab and in
  `neural-forge-cli games`, and asks before Neural Forge is switched on for it: Neural Forge does not
  hide its layer from anti-cheat, and the game may refuse to start or the account be banned, most of all
  online. `neural-forge-cli enable` needs `--anti-cheat-ok` for such a game, and Diagnose warns about
  one that is already on.

## 3.9.8 — 2026-10-30

Fixes from a review of the whole code base:

- A setting changed in the app is no longer lost when saving `config.ini` fails (a full disk, a folder that cannot
  be written): it is saved with the next change or when the window closes.
- A look-up table whose file is removed or cannot be read no longer stays applied before the upscaler while
  another colour setting (saturation, contrast, detail) is in use.
- A `.cube` file with more rows than its `LUT_3D_SIZE` is refused at the first row too many, instead of being read
  whole into the game's memory first.
- `NEURAL_FORGE_PREUPSCALE_TRANSFER=linear` now works with the edit cache on: before, the frames in between
  the network's carried a slightly different change than the network's own, so brightness could pulse in motion.
- After a GPU device loss, the layer reliably stops working on that device instead of repeating a failing
  submission on some frames.
- Neural Forge no longer reads DLSS5VKLayer's `DLSS5VK_*` environment variables. Set for that separate layer,
  they changed how Neural Forge's network ran. The testing switches they named are now `NEURAL_FORGE_NR_*`.
- A video memory leak when the auto-exposure pass could not be set up is fixed.

## 3.9.7 — 2026-10-30

- Building the network takes no more video memory than it keeps: before, a build briefly held about twice that
  (at 1440p 472 MiB above what was in use before it, now 193; at 4K about 2.9 GB, now 1.3).
- While the network is paused for lack of video memory it now holds none at all: the buffers of the model after
  DLSS and on the finished frame are freed too, and built again when it resumes.

## 3.9.6 — 2026-10-30

- When the game and other programs leave too little video memory for the network, it now steps down to the small
  network, and pauses (frames go to DLSS untouched) when even that does not fit. It comes back, one network at a
  time, once there is room again. The Status tab says when the small network runs in place of the full one or the
  network is paused. Before, the network kept running from system memory, many times slower: GTA V at 4K with 2 GB
  of video memory held by another program ran at about 17 shown fps and its benchmark never finished; it now
  finishes at 74, and is back at 150 with the full network once the memory is free.

## 3.9.5 — 2026-10-29

- `neural-forge-cli doctor` no longer reports the network as running after the game has closed, and it warns
  again when there is too little VRAM free for the network at the last game's size.

## 3.9.4 — 2026-10-29

- The network loads about a third of a second sooner: checking the model's files takes 0.17 s instead of 0.52 s
  for the full network.
- Checking the model's files is stricter, and its errors name the stage and file at fault: a negative or
  fractional number in the manifest, a stage file named outside the model's folder, or a stage listed twice is
  refused. Before, such a number was read as some other value, and of a stage listed twice only the last copy was used.

## 3.9.3 — 2026-10-28

- A damaged or wrong network model is refused with an error that names the file at fault. Before, a misspelt
  true, false or null in the model's manifest could be read as a value, a directory where a model file
  belongs failed with only "std::bad_alloc", and a manifest that named a tensor twice was accepted and kept
  GPU memory for the first copy allocated until the game quit.

## 3.9.2 — 2026-10-28

- Pressing the toggle key in a game running under X11 could crash the game: checking which window had the
  focus read past the end of the window list. It now reads only the list.
- A game that asks Vulkan for its device groups no longer crashes at start.
- Switching two games on (or off) in quick succession, or changing a game in the terminal while the window
  is open, no longer loses one of the changes to the Steam launch options while the window shows it as made.
- Games where the model runs inside DLSS's own work (Crimson Desert and other vkd3d-proton games): a game that
  sets drawing constants for all its shaders and then for its drawing shaders alone no longer gets the older
  values back after the model ran, so its HUD and post-processing after DLSS draw as the game meant.
- With another Vulkan layer installed below Neural Forge, starting a game on an NVIDIA card with
  `NEURAL_FORGE_PREUPSCALE=off` could skip that layer.
- A game that uses a Vulkan 1.2 extension command (such as the KHR names of the synchronization2 and dynamic
  rendering commands) no longer aborts when the driver or a layer below answers only to the extension's name.

## 3.9.1 — 2026-10-27

- A game no longer stalls for a moment at start or when a capture's progress is reported, after an earlier
  game's Neural Forge crashed in the middle of reporting a capture (or of applying the saved settings): the
  report is written in the background instead.

## 3.9.0 — 2026-10-27

- Less ghosting after a frame the model missed (the network still loading, a switch of the Network setting, a
  busy moment): the next frame starts its history afresh instead of blending in one a frame older than its
  motion vectors.
- Games that record DLSS's work ahead on several threads (Crimson Desert, Hogwarts Legacy and other vkd3d-proton
  games): where one of DLSS's inputs changed layout between recording and running, the model no longer builds
  later frames on what it may have read wrongly from it; the following frames start afresh.
- The edit cache no longer throws away a fresh edit because of a late reading from an older frame.
- With more than one pass, a frame whose later passes could not be prepared no longer gives them a history
  they never wrote.
- Games with several graphics devices (Metro Last Light Redux): handing the network from one device to the
  other can no longer close it while the other path is still using it, and quitting the game while that
  happens is safe.
- A look-up table that is removed or cannot be read stops being applied after the upscaler too, as before it.
- After the upscaler with optical flow: a frame that did not reach the graphics card no longer leaves the flow
  comparing the next frame with the wrong one.
- Long sessions no longer gather Vulkan objects: a fence on every presented frame (reused now), and an entry
  for every command buffer the game ever freed.
- Hold resources left behind by a failed submit (hundreds of MB of video memory) are freed once the graphics
  card is done with them, instead of at exit.
- Starting a game whose driver refuses the feature Neural Forge adds for its present fences works: the retry
  without it could reach the wrong Vulkan layer.
- Changing settings in the app or the CLI while a game runs can no longer stall the game for a moment (or hang
  it, if the writer stopped halfway): the game keeps the settings it had until the change is complete.
- Extracting the model from the CLI and the app at the same time no longer loses one of the results: the second
  extraction waits for the first.
- An internal error on one of Neural Forge's threads no longer takes down the game's own threads with it.
- The diagnostic modes (`NEURAL_FORGE_PREUPSCALE=dump`, `identity`, `roundtrip`) no longer freeze the game for up
  to 5 seconds on a submit that waits for something signalled later.
- A little less CPU work per frame on the game's render threads.

## 3.8.14 — 2026-10-26

- New strength preset in the Model tab: **Remix**, the strengths RTX Remix uses with NVIDIA's neural rendering
  (intensity 1, local tone 0.3, local structure 0.7, skin structure 0.5): less change to the picture's tone than
  Reference. The README lists what each preset matches. The default stays Reference.

## 3.8.13 — 2026-10-23

- Hogwarts Legacy with ray tracing no longer crashes while the save loads. Neural Forge prepared the model while the
  game was still loading, and the graphics card gave up on the game (a GPU fault). It now waits until the game
  renders steadily, and prepares the model once instead of twice.
- No more flat, bright patches on brightly lit skin and other highlights in dark scenes, seen in Hogwarts Legacy with
  Ray Reconstruction on. The model's change now fades out toward the brightest values instead of being blown up there.

## 3.8.12 — 2026-10-23

- GTA San Andreas - The Definitive Edition: the model gets the camera's sub-pixel movement, which it lines its previous
  frames up with. It got none on every other frame and a wrong one on the others.

## 3.8.11 — 2026-10-23

- Metro Last Light Redux works: the model runs before the upscaler, inside DLSS's buffer. Turn the game's own DLSS 5
  NR off in its settings so the picture does not get the network twice.
- Games that create several graphics devices (Metro Last Light Redux) no longer leave the model off: the device the
  game's DLSS runs on gets the network from the one that used it for the intro.
- Games whose exposure for DLSS is always 0 now get the model: Neural Forge measures the exposure from the frame.
- The Status tab says where the model runs in games that present on another device than DLSS runs on, instead of
  "waiting for DLSS input".

## 3.8.10 — 2026-10-22

- Opening a menu or a fade no longer makes the picture flicker with the model on. The model started afresh on
  every frame of such a change (35 times in 10 seconds in Crimson Desert); it now starts afresh once per change.
- New in the Model tab: **Model brightness**. **Auto** measures the brightness of the picture the model works on
  from the frame (within half to 16 times the game's, so night stays night) instead of taking the game's, for
  games that give it a very dark picture (Crimson Desert); the game's own brightness is kept. **Model brightness
  scale** brightens or darkens what the model sees on top. Both change how the model treats shadows; try them
  where the model makes a game darker.
- Crimson Desert (with Ray Reconstruction off): the model gets the camera's sub-pixel movement again, which it
  lines its previous frames up with; recent versions gave it none in this game.
- The model no longer starts afresh by mistake in noisy, dark scenes: the check for a new scene compares the
  picture's 8x8 blocks instead of single pixels.
- The Status tab's graph shows something useful: the time per frame and the model's GPU time per frame, with a
  scale and the current values. It plotted two timings that sit at zero while the model runs inside DLSS.
- With Ray Reconstruction on, the Status tab says the size of DLSS's output the model runs on instead of 0x0.
- `neural-forge-cli shmctl status` says whether the game presents HDR (`swapchain_hdr`) and the model's GPU time
  (`preupscale_network_gpu_ms`).

## 3.8.9 — 2026-10-22

- GTA San Andreas - The Definitive Edition runs the model before the upscaler again. Its newer DXVK makes a call
  that binds nothing, which Neural Forge took for a change it could not undo, so it left the game's frames alone.
- `neural-forge-cli doctor` estimates the network's video memory as it is since 3.8.8 (about 0.4-1.4 GB depending on
  the resolution).

## 3.8.8 — 2026-10-22

- The network needs much less video memory: about 800 MB less at 1440p and about 1.8 GB less at 4K, with the same
  picture and speed. `NEURAL_FORGE_NATIVE_SHARED_ACTIVATIONS=0` turns this off.

## 3.8.7 — 2026-10-22

- The network runs a little faster: about 0.7% with either network.
- Neural Forge no longer depends on outside projects that stopped being maintained. The network's code (from
  OpenDLSS-NR, MIT) and the framework its Vulkan layer is built on (Google's vk-layer-for-rust, Apache-2.0) are now
  part of Neural Forge, and the layer is built against newer Vulkan headers (1.3.281). The picture is unchanged.

## 3.8.6 — 2026-10-21

- The Network choice in the Model tab describes each network without quoting one game's frame rates.
- `NEURAL_FORGE_PREUPSCALE=off` loads no network, so the game's frames are shown unchanged; the README
  said it ran the model on the finished frame. The layer log now says so once. To run the model on the
  finished frame, set Placement to Finished frame in the Model tab.

## 3.8.5 — 2026-10-20

- Fixes a frame-rate loss in 3.8.3–3.8.4: after its loading screens, GTA V Enhanced ran about a fifth
  slower for the rest of the session, with more stutter (other games under vkd3d-proton or DXVK could be
  hit the same way). Present semaphores of destroyed swapchains are still freed, now without anything
  extra on the GPU.

## 3.8.4 — 2026-10-20

- `neural-forge-cli doctor` no longer reports a program that creates an older Vulkan instance as a GPU
  that cannot run the network (with advice to update the driver): it names the program in a warning.
  Games under Proton are not affected.

## 3.8.3 — 2026-10-20

- Games that recreate their swapchain (changing resolution, toggling fullscreen or HDR, alt-tabbing) no
  longer leave a few Vulkan semaphores behind each time: they are freed once the GPU is done with them.
- Native Vulkan programs with a Vulkan 1.0 device (vkcube) get a valid device: the zero-copy capture's
  extension is added only where its dependency is there.

## 3.8.2 — 2026-10-20

A review of the whole code base, and its fixes.

- **Bright sunlit scenes** in games with physically based lighting (a very low exposure) could put broken
  pixels into DLSS's input, which DLSS then carried as blotches for several frames. The model's result now
  always stays a valid HDR value, also in frames carried by the edit cache.
- **After changing the model resolution** the scene-cut detection could write into freed GPU memory (a
  possible GPU fault) and stop resetting the history at scene cuts. Fixed, along with two more places where
  a new GPU object under an old one's handle kept the old one's bindings: the colour input's copy inside
  DLSS's buffer after its size changed back and forth, and the look-up table after switching to a `.cube`
  of another size (after the upscaler).
- A broken value from the network can no longer feed itself into the following frames.
- **Settings and profiles:** a `config.ini` or `profiles.ini` holding a byte that is not UTF-8, or that
  cannot be read for a moment, is no longer wiped by the next change, profile save or `enable`; the game
  also keeps the other saved settings. Tabbing through the settings no longer rounds a value that has more
  decimals than its row showed.
- **Launch options:** `NEURAL_FORGE_ENABLE=1` after a wrapper such as `gamemoderun` no longer counts as on
  (the game did not start); `enable` puts it in front. `ENABLE=1 ENABLE=0` reads as off.
- **Crashes:** a deeply nested or damaged Steam file no longer crashes the app or `neural-forge-cli`, and the
  toggle key no longer crashes a game that recreates its Vulkan device when its X connection breaks.
- **Colours:** a red/blue swap that could stick after a game switched to a same-size swapchain with the
  other channel order is fixed, and the replace modes keep a bright light's colour.
- **The native network:** a counter-chain timeout no longer keeps the network off for the rest of the
  session (the next build runs without chaining instead); a game whose Vulkan instance is older than 1.3
  gets a clear reason instead of a possible crash; the hold inside DLSS's buffer uses much smaller
  descriptor pools, and GPU timer pools no longer pile up with each rebuild.
- **Holds:** no hold runs on a DLSS buffer recorded before its inputs were identified; a held frame whose
  submit runs short of memory is retried rather than handed back to the game as failed after part of it
  ran; holds in a game that submits DLSS on two queues no longer overlap; games that record DLSS into
  secondary command buffers get the camera jitter and the hold after DLSS.
- **Smaller fixes:** a full `/tmp` no longer stutters every frame; the toggle key and the app no longer lose
  each other's on/off change; the Status tab no longer shows "device lost" after a game recovered; a newly
  chosen `.cube` is applied even if its loader could not start once; an `edit_lut` that names a device, a
  pipe or a huge file is refused; `install --appdir` refuses an AppDir with symlinks and uninstall never
  deletes through a symlinked data folder; an interrupted model extraction no longer leaves the model
  missing; `import-binaries` checks the file is a DLL and never truncates the one already imported.
- The Composition tab's resolution setting is now called **Model resolution after the upscaler**, and its
  detail step costs much less GPU time with the same picture.

## 3.8.1 — 2026-10-20

- **Games that render their frame inside DLSS's own work** (Crimson Desert, Cyberpunk 2077, Black Myth:
  Wukong, some of Hogwarts Legacy's frames): the model now runs inside that work, where DLSS reads its
  frame, instead of pausing it while the model ran on a queue of Neural Forge's own and the CPU let it
  go on. That way of working was not allowed by the Vulkan specification and depended on how a driver
  handles it; the game's device no longer gets an extra queue from Neural Forge either. Right after you
  change a model setting in such a game, a frame or two go to the upscaler without the model while the
  frames the game had already prepared finish.
- **Hogwarts Legacy with Ray Reconstruction**: the model now runs right after DLSS there too, before the
  HUD, as in Crimson Desert: 137 frames a second shown instead of 25 on the finished frame. Its Ray
  Reconstruction writes to two images in turn, which kept Neural Forge from finding DLSS's output.
- A little faster: the full network takes about 0.2 ms less per frame, the small one about 0.06 ms
  (1486x836 on an RTX 5070), with the same picture to the bit.
- Fixes a Vulkan validity error with the model on the finished frame (after the upscaler).

## 3.8.0 — 2026-10-19

- **With DLSS Ray Reconstruction on, the model now runs right after DLSS**, on its denoised, upscaled frame
  and before the game's HUD, instead of on the finished frame. In Crimson Desert (Ray Reconstruction and
  frame generation on, 1440p) that is 120 frames a second shown with the model at Full instead of 36, against
  183 with the model off. Where a game's DLSS output cannot be held there, the model runs on the finished
  frame as before.
- **Placement** (Model tab): choose where the model runs. **Auto** (the default) picks the place for each
  game as above; **Before the upscaler**, **After DLSS** (on DLSS's output, before the HUD, at the output
  resolution) and **Finished frame** (on the presented frame) choose one place. Each pass can have its own
  placement in the per-pass settings, so one pass can run before the upscaler and the next after DLSS; the
  log says when a placement cannot be followed and where the pass runs instead. `neural-forge-cli shmctl set
  placement` takes `auto`, `before`, `upscaled` or `present`.
- **Model resolution** (Model tab): run the model at **Full** size (the default, unchanged) or at
  **Quality**, **Balanced**, **Performance** or **Ultra Performance** (66.7%, 58%, 50% or 33.3%) for less GPU
  time and memory; each pass can have its own. Below Full the model works on a smaller copy of the frame and
  its change is brought back to full size along the frame's own edges. Before the upscaler, where the model
  sees only DLSS's input (1486x836 in GTA V at 1440p), the smaller sizes keep little of the detail the model
  adds. After DLSS, on the full 2560x1440 output (the Ray Reconstruction case), Performance keeps most of it:
  in Crimson Desert 143 frames a second shown at Quality, 153 at Performance and 161 at Ultra Performance.
  Changing it shows a moment of untouched frames while the model is prepared for the new size.
- **Colour of the model's change** (Model tab, Colour group): **saturation**, **contrast** and **detail of
  the change** (0 to 4, default 1) scale how much the model changes colour, how much it brightens or darkens,
  and its fine detail against its broad change, without touching the frame's own colours. They apply to
  every pass; the per-pass settings can give a pass its own.
- **Gamut guard** (on by default): when a stronger change would push a colour past what the frame can hold,
  the change is shortened instead of one channel clipping, so the hue stays. At the colour controls'
  defaults the picture is exactly as before.
- **Dither** (off by default) breaks up banding in smooth gradients after the upscaler.
- **Look-up table**: choose a 3D `.cube` file (17 to 65 points) in the Colour group, or with
  `neural-forge-cli shmctl lut FILE` (`none` removes it), and raise its strength. It grades the last pass's
  result where the model changed the picture, more where it changed more ("Look-up table full at" sets how
  much change gets the full strength); a pixel the model left alone keeps its colour.
- **The HUD on the finished frame** (Model tab): when the model runs on the presented frame, it now finds
  the game's HUD (text, icons, the minimap: what stays still and sharp while the picture moves) and keeps
  its change off it, so HUD text is no longer smeared (**Find the HUD**, on by default; it needs a few
  seconds of movement). **HUD regions** add up to eight rectangles of your own where the change is kept off
  or softened; `neural-forge-cli shmctl set hud_regions` sets them from a terminal.
- Close any game running with Neural Forge before opening the updated app: this version changes the
  settings the app and the game share.

## 3.7.0 — 2026-10-19

- **Choose the network in the Setup tab, while a game runs.** Extracting the model now writes both
  networks the DLL has (build 310.9.16 carries a full and a small one; older builds only the full one),
  and the Setup tab's Network row chooses which one runs: **Full network**, the default, with stronger
  shading and depth, or **Small network**, faster with a subtler effect. A running game switches at once:
  a moment of untouched frames while the other network loads, then the new one. The choice is saved
  with your other settings and in profiles; when the chosen network is not extracted, the other one runs
  and the Setup tab and `neural-forge-cli doctor` say so.
- **The full network is the default again**, also for a DLL that carries the small one.
- `neural-forge-cli extract-model DIR` extracts every network the DLL has; `--network full|small`
  extracts only that one and leaves the other as it is.
- **The game's sky stays as it is.** Before the upscaler, Neural Forge no longer edits the sky (found from
  the game's depth), so it stays clean and steady. "Keep the game's sky" on the Model tab turns it off.
- **More mask rules** (Model tab): the model's edit can fade out in dark areas or in fast motion, each with
  its own brightness or motion and how much intensity and structure to keep. Both are off by default.
- **Pass feedback** (Model tab): with more than one pass, how much of a pass's picture the next pass works
  on. Lower values keep more of each pass's own input, so extra passes add less: three passes at 0.5 look
  about like two at 1. The default, 1, is the pass's picture itself.
- **Scene cuts start the model afresh.** Before the upscaler, when the picture changes completely from
  one frame to the next (a cut in a cutscene, a respawn, a camera switch), the model no longer blends
  the previous scene into the first frames of the new one. The Debug tab counts these frames under
  Scene cuts.
- After updating, extract the model again (Setup tab, Extract from DLL): the networks are now kept in
  their own folders, and the layer does not read a model extracted by an earlier version. Close any game
  running with Neural Forge before opening the app: this version changes the settings the app and the
  game share.

## 3.6.0 — 2026-10-19

- **Passes.** The Model tab has a Passes setting: the model can run up to 10 times over each frame,
  every pass after the first working on the previous pass's picture, before or after the upscaler. Each
  extra pass costs about as much GPU time as the first, and the effect builds up with every pass: in GTA V
  Enhanced at 1440p with frame generation, two passes of the small network cost about 14% of the real
  frame rate, about as much as one pass of the full network, and look over-processed. One pass stays the
  default.
- **Per-pass settings.** Per-pass settings (Model tab, Edit…) let each pass use its own intensity,
  local tone, local structure, skin structure, style or auto mask instead of the Model tab's. Passes and
  their settings are saved with your other settings and in profiles.
- **The model after the upscaler works in every game session again.** Where the model runs after the
  upscaler (games with Ray Reconstruction on, or without DLSS), only the first game after the computer
  started got the effect; later games showed the frame untouched.
- Timed captures with `NEURAL_FORGE_CAPTURE_AT` work again. Every one of them stopped before its
  first frame.
- After updating, close any game that is running with Neural Forge before opening the app: this version
  changes the settings the app and the game share.

## 3.5.3 — 2026-10-17

- **Extracting with an older DLL works the first time.** With no model yet, the Setup tab's Extract
  button now writes the small network when the DLL has it and the full one from builds before
  310.9.16, as `neural-forge-cli extract-model` does. Before, it asked for the small network and
  failed on older builds until you picked Full.
- **Changing the network can no longer leave a broken model.** The Network row and the Extract button
  are greyed out while a model is being extracted. Before, changing the network again during an
  extraction, or extracting from the button at the same time, could leave a damaged model or one
  that wasn't the network the row showed.
- The Network row always shows the network that is installed. If an extraction fails, it goes back to
  it instead of staying on the one that failed.
- If a later build of the DLL changes the small network, extracting without choosing a network writes
  the full one instead of failing, and says why.
- A model whose network this version doesn't know is shown as an unknown network, and Diagnose
  reports it, instead of calling it the full network.

## 3.5.2 — 2026-10-17

- **The small network is now the default.** Extracting the model (the Setup tab's Extract button, or
  `neural-forge-cli extract-model` without `--network`) writes the small network when the DLL has it
  (build 310.9.16), and the full one from older builds. It runs in about half the GPU time. You can
  still pick Full in the Setup tab's Network row.
- **The small network is verified.** Its output is now confirmed bit for bit against NVIDIA's own
  runtime, which runs the small network by default from build 310.9.16. The full network of build
  310.9.16 is confirmed the same way. Neither shows "not verified" any more.
- If your model came from build 310.9.16, extract it again (or pick its network in the Setup tab
  again) to have it shown as verified.

## 3.5.1 — 2026-10-16

- The check mark beside a present model (Setup tab) and beside each passing Diagnose check (Status
  tab) now shows with every icon theme. It used an icon that only some themes have, so with GNOME's
  default theme a broken-image placeholder appeared instead.

## 3.5.0 — 2026-10-16

Neural Forge can now run the small network that build 310.9.16 of NVIDIA's DLL added: about half the
network time of the full one.

- **The small network.** Build 310.9.16 of `nvngx_dlssnr.dll` carries a second network next to the full
  one: 31 blocks instead of 71, the same kinds of blocks with fewer of each. Choose it in the Setup tab's
  new Network row, which re-extracts from the imported DLL, or with
  `neural-forge-cli extract-model DIR --network small`. Measured in GTA V Enhanced at 1440p with frame
  generation 4x: 63.7 real fps (256.2 shown) instead of 56.8 (228.1) with the full network, the network's
  time per frame 9.95 ms instead of 16.0 ms, and 108 MB of weights on the graphics card instead of 140 MB.
  It changes the picture a little less than the full network. It has not been compared with NVIDIA's
  runtime, so it is always shown as not verified.
- The full network is unchanged and stays the default: on the reference frame its output is bit for bit
  NVIDIA's, as before.
- The Setup tab, `status`, `doctor` and the layer's log say which network the model is.

## 3.4.1 — 2026-10-13

- The model uses about 140 MB less video memory: it no longer keeps a second, unused copy of its
  weights on the graphics card. Measured in GTA V Enhanced at 1440p, loading and building the model
  takes 1536 MB instead of 1674 MB. The picture is exactly the same, and the frame rate is unchanged.

## 3.4.0 — 2026-10-12

Neural Forge now always knows which program is your game, captures show exactly what you saw, and
fixes across the model before the upscaler, the app and its diagnosis.

- Switching a game on, on the Setup tab or with `neural-forge-cli enable`, now also names the game's
  own executable in its launch options, found from Steam's data for that game. No store launcher or
  helper the game starts first (Rockstar, Ubisoft Connect, EA app, Battle.net, Epic, GOG Galaxy, Riot
  and others) can take Neural Forge any more. The games list shows which executable each game uses.
  A game switched on with an earlier version has none named yet: switch it off and on again, or run
  `neural-forge-cli enable GAME` (Diagnose lists these games). `--target-exe` names the executable by
  hand and is remembered for that game; a game whose executable happens to be called like a launcher
  works when it is the one named. Games whose launcher sits in a folder of its own (The Elder Scrolls
  Online, FINAL FANTASY XIV) get the real game executable from anywhere in their folder.
- Each game in the Setup tab has an edit button to choose the executable Neural Forge targets, from
  those found in the game's folder (best first) or by typing a name.
- Diagnose now says when a game ran but its target left out the executable it ran as, and gives the
  exact command to fix it.
- Without a named executable, store launchers and helpers can no longer take Neural Forge either, and
  a program that stops showing frames gives it up after 10 seconds.
- Switching a game on also covers the Steam account you are signed in with when it has never run the
  game. Games of the Flatpak Steam, which cannot load Neural Forge, can no longer be switched on, and
  the list says why.
- Captures now show exactly what the game presented: the capture button and `shmctl capture` read the
  frame before and after Neural Forge's own composition, instead of composing a separate, different
  version of it. Taking a capture no longer flashes a differently composed frame or stalls the game
  while the PNGs are written.
- The capture button and `shmctl capture` say what really happened: where the files are and whether
  the effect changed the frame (or why not: effect off, no answer from the model in time, model
  running before the upscaler), or why nothing was written (HDR or 10-bit game, unreadable picture,
  disk error). "Captured" is no longer shown when nothing was saved.
- A capture requested while no game was running no longer fires on the next game you start: it is
  withdrawn after 5 seconds with a message. Clicking the button again while it waits cancels it;
  `shmctl capture --cancel` stops a running series. A cache dump asked for with no game running no
  longer fires on the next game either.
- `shmctl capture --frames` takes at most 1000 frames and `--view` only valid debug views. Capture
  files are written completely or not at all, and two captures in the same millisecond no longer
  overwrite each other.
- `NEURAL_FORGE_EDIT_CACHE=off` is now a full return to 3.2.0's model before the upscaler: the game's
  depth is no longer touched, and none of the edit cache is built.
- Highlights the model cannot bring back are kept as whole pixels: a pixel with one clipped channel no
  longer mixes the original's and the model's colours, which could tint the edges of bright lights.
- The edit cache picks the depth DLSS itself reads when it can, decides whether depth is reversed only
  after several frames agree (a loading screen no longer settles it wrongly), works at 8K and 5K DLAA,
  and no longer carries motion from an older frame when a frame comes without motion vectors.
- Very bright scenes in games without their own exposure value no longer drop the model for a frame
  now and then.
- More robust holds before the upscaler: a failed GPU submission can no longer let the next frame reuse
  work still running, and the hold inside DLSS's command buffer is no longer recorded where it cannot
  run or while the model is switched off (F11).
- A game that turns on the older form of a Vulkan feature the network needs keeps working, without the
  network, instead of having its device created wrongly; the game's own device settings are no longer
  modified.
- Less stutter in DLSS games with the effect after the upscaler.
- The toggle key no longer switches the model while another window has the focus, so typing the key
  there does nothing (set `NEURAL_FORGE_HOTKEY_GLOBAL=1` in the game's launch options to have it act
  anyway). Inside gamescope, which shows only the game, it works as before.
- The toggle key can no longer close the game when the X server connection drops, and setting it to
  none really disables it. A full `/tmp` no longer crashes the game: frames simply go through untouched.
- Debug view 2 shows the model's own answer again when the model runs below the frame's size, and the
  composed frame keeps the game's alpha.
- The layer's log no longer slows the game when its output is slow; a log file set with
  `NEURAL_FORGE_LOG` is rotated at 64 MB.
- Diagnose, `doctor`, the report and `shmctl status` only look now: they no longer create the settings
  channel or Neural Forge's folders. A hung `nvidia-smi` or `journalctl` can no longer freeze them, or
  the app's Diagnose and Save report buttons: they return after 10 seconds, even when the driver keeps
  the command from stopping. Diagnose checks the
  extracted model's files, not only its description, and warns about a game switched on in a Flatpak
  Steam next to a native one.
- The report also hides your computer's name, finds the game's Proton in the Steam install the game is
  in, uses your local time, and a second report in the same second no longer replaces the first. Its
  help now says it lists your installed Steam games and their library folders.
- The Setup tab no longer freezes the app while it reads Steam, and switching a game happens in the
  background. Game, profile and file names with `&` or `<` show correctly in the app's messages.
- A strength preset is applied to the game as one change, never half of one. `shmctl toggle` only
  flips on/off settings (it used to change others to wrong values). Profile names that would break the
  profiles file are refused.
- Uninstalling without the install record, or with a damaged one, still removes Neural Forge's layer,
  and `uninstall --purge` never leaves the layer registered with its files gone.
- Launch-option values with a stray space (`NEURAL_FORGE_PREUPSCALE="off "`) now work.
- The Status tab's frame rate is measured over the time that really passed, and the edit cache's line
  says "Not running" once the game has closed.
- The AppImage now carries the full licence texts of everything built into it.
- After updating, restart any game that was running: the app and the layer share a new layout.

## 3.3.0 — 2026-10-11

More frames per second with the model on, without giving up its detail.

- Before the upscaler, the network no longer runs on every frame. While the camera moves it runs on
  every second frame, and the frame in between reuses its result, moved with the game's own motion
  vectors and checked against depth and colour so it is not carried onto things that moved or were
  uncovered. While the camera is still it runs on every frame, so a still view keeps all of the model's
  detail. GTA V Enhanced's benchmark at 1440p: 81 fps instead of 72 with frame generation off, and 223
  fps shown instead of 198 with frame generation 4x; at 4K: 44 fps instead of 40 with frame generation
  off.
- The Debug tab shows the edit cache at work (frames with and without the network, the share it
  rejected, its cost) and has a view of what it rejected.
- For comparisons, `NEURAL_FORGE_EDIT_CACHE=off` runs the network on every frame again.
- After updating, restart any game that was running: the app and the layer share a new layout.

## 3.2.0 — 2026-10-10

Finding out why nothing happens, switching games on from the app, and a report to attach to a bug.

- `neural-forge-cli doctor` and the new Diagnose button on the Status tab now say why neural rendering
  is or isn't running, worst problem first, each with what was checked and what to do about it. They
  check the install and the Vulkan layer's registration, the GPU, driver and whether the card can run
  the network at all, free video memory, GPU faults (Xid) in this boot's kernel log, a GPU device lost
  during the last game, a GPU missing a feature the network needs, a game whose layer never attached,
  the `input` group for the toggle key, the errors of the last game session, and which of your Steam
  games launch with Neural Forge. `doctor` exits with an error only on a real failure.
- The layer now keeps a short log of what happened in each game session (attached, switched off and
  why, the network failing or recovering, a lost GPU device, a stall) in
  `~/.local/state/neural-forge/layer.log`. It never writes on every frame. The diagnosis reads it, so
  you don't have to capture a log yourself first.
- The Status tab now says "device cannot run the network" with the first missing feature when the
  GPU lacks one, instead of showing nothing.
- The Setup tab lists your installed Steam games with a switch each: turning one on adds
  `NEURAL_FORGE_ENABLE=1` to that game's Steam launch options and keeps whatever options you already
  had there; turning it off removes only what Neural Forge added. Steam must be closed while you
  switch, because it rewrites its settings when it exits; while it runs the switches are greyed out,
  and the launch option to paste by hand is still below. The same from a terminal:
  `neural-forge-cli games`, `neural-forge-cli enable GAME` and `neural-forge-cli disable GAME` (GAME is
  an app id or a name). Steam's file is backed up next to it before every change
  (`localconfig.vdf.neural-forge.bak`), and the first state found is kept for good
  (`localconfig.vdf.neural-forge.orig`).
- Steam installed only as a Flatpak is now reported: games it runs can't see Neural Forge's layer.
- New "Save report" button next to Diagnose, and `neural-forge-cli report`: saves a zip to your
  desktop with the diagnosis, your system (GPU, driver, kernel, the game's Proton version), settings,
  the layer's logs, GPU faults from the kernel log, the live status and the newest capture. Your home
  folder and user name are replaced with `~` and `<user>` in everything in it. Nothing is uploaded:
  attach the file to an issue yourself.
- The Debug tab can take a capture (the next frame as before/after pictures) and open the captures
  folder. While the model runs before the upscaler (DLSS games), both pictures show the frame as
  presented, with the model's change already in it; the button says so.
- The Model tab has strength presets: Light, Moderate, Reference (the defaults) and Overdrive set
  intensity, local tone, local structure and skin structure together.
- Requirements: the network needs an RTX 40-series or newer card. RTX 20 and 30-series cards can't
  run it, and the diagnosis now says so. The app and `neural-forge-cli` now need glibc 2.39 or newer
  (Ubuntu 24.04, Fedora 40 or later; 2.38 before).
- After updating, restart any game that was running: the app and the layer need the same version.

## 3.1.5 — 2026-10-10

Hogwarts Legacy gets the model's history.

- Hogwarts Legacy: the model now builds on the previous frame, as it does in other games, instead
  of starting fresh on every frame. The game gives DLSS its motion vectors at the full screen size,
  which Neural Forge couldn't use before; it now shrinks them to the size the game renders at and
  scales their values to match.

## 3.1.4 — 2026-10-09

DLSS Ray Reconstruction, and Hogwarts Legacy.

- With DLSS Ray Reconstruction on, the model now runs after the upscaler instead of before it. Ray
  Reconstruction's input is the noisy ray-traced frame before its denoising, so running the model on
  it gave the model a frame it can't improve and wrote its answer into what Ray Reconstruction then
  denoises. Neural Forge now recognises Ray Reconstruction (Crimson Desert's and Hogwarts Legacy's)
  and leaves its input alone; switching Ray Reconstruction on or off in a game moves the model within
  a few frames. This costs frame rate with Ray Reconstruction on (Crimson Desert about 68 fps shown,
  Hogwarts Legacy about 64), because the model then runs on every frame shown. With it off, the model
  runs before the upscaler as before.
- Hogwarts Legacy with the model before the upscaler: the picture no longer turns into green noise
  within seconds. The game's exposure value reacts to the frames the model changes and ran away from
  frame to frame; Neural Forge now notices an exposure that keeps jumping and measures it from the
  frame instead. The check for an implausible game exposure (Black Myth: Wukong) works with the
  built-in network again too.
- Hogwarts Legacy: the model no longer rebuilds itself and loses its history on most frames. Some of
  the game's frames were held in one place and some in another; all are held in the same place now.
- Crimson Desert with Ray Reconstruction off: the model's history now uses the camera jitter, so it
  lines up with the previous frame exactly instead of to within a pixel.
- The About window links to the issue tracker.

## 3.1.3 — 2026-10-09

Fixes from two code reviews of 3.1.2.

- Games no longer crash at start-up when another Vulkan layer sits below Neural Forge. When the
  driver refused the first way Neural Forge asked for the game's device, the next attempt handed the
  layers below a broken link.
- Launchers, excluded programs and games Neural Forge is switched off for now get their GPU device
  exactly as they asked for it, with no extra queues and no worker thread.
- The target filter judges a wrapper such as gamescope, or a launcher script that carries the game's
  `.exe` on its command line, as itself, so it no longer gets the effect meant for the game.
  gamescope is never treated as the game.
- Switching a game to a larger resolution (for example 720p, then 4K) no longer leaves the model
  off at the new size.
- A GPU stall in the model is handled without freeing memory the GPU may still be using, and the
  model is no longer retried on a device where it stalled. A model that fails to build is retried on
  a backoff instead of on every frame.
- Model after the upscaler: starting it no longer stalls the game for a third of a second, and a start
  that fails is retried instead of leaving the effect off until the game is restarted.
- Model after the upscaler: with ratio smoothing or the ghost guard on, highlights (and the whole
  picture at a white point other than 1) were shifted in brightness even when the model changed
  nothing. They now stay as they are. With both off, the picture is unchanged.
- Detail strength below 1 now works: 0 leaves the frame as it is, and values between 0 and 1 apply
  the model's change partly. At the default (1) the picture is unchanged.
- With the effect switched off, Neural Forge no longer adds any GPU work to the game's presents.
- The toggle hotkey also works when the game presents to an HDR or 10-bit window.
- The "Bypass composition" switch is gone from the Model tab. It never did anything.
- The launch option the Setup tab shows quotes the game's executable name when it contains spaces
  or other special characters, so it can be pasted into Steam as it is.
- Settings are checked against their ranges everywhere: an out-of-range or invalid value in
  `config.ini` or from `neural-forge-cli shmctl set` is clamped or refused instead of being used.
- Installer: an install that was interrupted no longer blocks the next one. If the installation
  record is damaged, install and uninstall stop and say how to recover instead of treating the
  install as empty.
- Command line: an unknown or misspelt argument prints the command's usage and exits with status 2
  instead of being ignored (`uninstall --purg` no longer uninstalls), and every command has `--help`.
  `uninstall --help` shows help and removes nothing.
- Command line: after a restart, `shmctl` and the profile commands start from your saved settings
  instead of the defaults, and changes made with `shmctl set`, `toggle` and `reset` are saved.
  `import-binaries` fails when the folder has no `nvngx_dlssnr.dll`, and `doctor` checks that the
  channel to the game can actually be opened.
- Extracting the model builds the new copy beside the old one and swaps it in whole, so an
  interrupted extraction leaves the previous model working. **A model extracted by 3.0.0 now shows as
  not verified: extract it again once** (Setup tab, Extract from DLL).
- Setup tab: the "model is missing" banner and the Status tab's model row update right after an
  extraction. Loading or deleting a profile acts on the profile selected, by name. Settings are saved
  a moment after the last change, and a failed save is shown.

## 3.1.2 — 2026-10-08

- Remnant II: the model runs before the upscaler, inside DLSS's buffer, instead of after it. Its DLSS
  alternates its input between two 1488x836 images that share one exposure image, and its motion
  vectors are 1485x836, so neither the input kernel's parameters nor the size rule chose an input.
  Several inputs whose buffers all name the same exposure image, with one extent, are now taken as
  one evaluation alternating its input when the size rule finds nothing; each frame is held with the
  input DLSS reads. At the character select screen with frame generation on: 139.0 fps shown (68.7
  real frames held) against 77.8 with the model after the upscaler; no missed frames, no GPU fault.

## 3.1.1 — 2026-10-08

- Status tab: with the model before the upscaler, the Game row read "none attached", the Layer row
  "idle" and the presents/s row 0 while the model ran (seen in Lords of the Fallen). The layer only
  updated its heartbeat, frame count and the game's name when it captured a frame after the
  upscaler, which it does not do when the model runs before it. It now updates them on every present
  once the game renders steadily, whichever path the model takes; presents/s counts presents.
- README: 3.1.0 measurements for every game installed on the test machine, frame generation on
  wherever the game has it; Lords of the Fallen in game with frame generation (`-DLSSFG`) and its
  setup note. The 2.0 against 1.x comparison is removed.

## 3.1.0 — 2026-10-08

**Extract from DLL** (and `neural-forge-cli extract-model`) takes any build of `nvngx_dlssnr.dll`
that carries the network the graph implements, not only build 310.8.0, so a retrained model in a new
DLL build works by extracting it once. The frame path is unchanged.

- The extractor checks the network's shape instead of the DLL's version: `WEIGHTS_HT` must hold
  exactly the 153 tensors the graph implements, with the same names and byte lengths
  (`crates/supervisor/src/model_shape.rs`, generated from build 310.8.0.0's manifest by
  `scripts/gen_model_shape.py`). Any other DLL is refused, and nothing is written, with a report:
  tensors, blocks and bytes found against expected, then the names missing, the names not expected
  and the tensors whose length differs, ten of each.
- Build 310.8.0 stays the verified build: its output was compared bit for bit with NVIDIA's runtime.
  Another build with the same network is extracted and marked not verified: the manifest's new
  `source.verified` field, a second line from `extract-model`, and the Setup tab's model row,
  `status` and `doctor` say so.
- The layer logs the model's build, and whether it is verified, when it loads the model.
- The Setup tab's description no longer names build 310.8.0.

## 3.0.0 — 2026-10-07

The model runs inside the Vulkan layer. The layer runs OpenDLSS-NR's implementation of the DLSS 5
Neural Rendering network on the game's own GPU, from weights extracted once from NVIDIA's
`nvngx_dlssnr.dll`; its answer for an input frame is bit-exact with NGX's. The Windows helper, Wine,
the runners and NVIDIA's runtime are gone. Against 2.0.10 on the RTX 5070 at 1440p (one run per game
unless noted): GTA V Enhanced benchmark 71.4 against 69.7 fps (two and three runs; 49.7 real / 199.5
shown against 50.1 / 200.4 with frame generation 4x), Crimson Desert in game 148.5 against 146.3 fps,
GTA San Andreas - The Definitive Edition 87.6 against 77.1 frames held per second, Spider-Man
Remastered (menu) 120 against 109 fps, Shadow Warrior 3 (menu) 115.7 against 99.3 fps, God of War
27-30 against 27.5 fps. Lords of the Fallen (Unreal Engine 5, its first-launch menus only) is held inside
DLSS's buffer every frame at 109 frames/s with no GPU fault. At 4K the network is probably slower than NGX was (one run, 21.9 fps), and
after the upscaler it is about 12% slower and has no history. Details:
[docs/NATIVE_BACKEND.md](docs/NATIVE_BACKEND.md).

- Removed: the Windows helper (`crates/helper`, `neural-forge-helper.exe`), its runners (Proton
  builds, system Wine), the managed Wine prefix, DXVK and DXVK-NVAPI provisioning, the helper's
  start/stop/restart and its log, GPU detection, the caller-identity spoof, and the CLI commands
  `setup`, `start`, `stop`, `restart`, `runners` and `detect-gpu`. The GUI no longer starts or stops
  anything. The AppImage no longer carries a Windows build.
- Removed: the 32-bit layer (`VK_LAYER_neuralforge_neural_32`). Without the helper it did nothing,
  and the network cannot run in a 32-bit process (no `VK_NV_cuda_kernel_launch` there). The installer
  removes the old 32-bit files on update.
- Removed settings: Passes, Per-pass settings, Unlock pass limit, Rebuild spacing and the Motion tab
  (estimated motion vectors), which only the helper read: the network runs once per frame with the
  Model tab's values and DLSS's own motion vectors and jitter. Preset and Sharpness (SHM v12; neither
  changes the 310.8.0 model's output, `scripts/preset-sweep.py` established it and goes with them),
  and the Supersampling filter (Downscaler, SHM v14; nothing read it). Model resolution and Model
  every Nth frame are shown only while the model runs after the upscaler.
- Setup: one step, **Extract from DLL** (or `neural-forge-cli extract-model`), which writes the
  model directory under `~/.local/share/neural-forge/model`. The DLL is not needed afterwards.
- Channel (SHM v15): the helper's fields are removed (per-pass array, motion settings, rebuild
  spacing, VRAM and feature counts, its reason string, the DMA-BUF exchange); what the in-process
  model server writes is renamed `server_*`. `native_running` (v13) says the layer runs the model
  before the upscaler. The layer applies the saved settings from `config.ini` itself when it creates
  the channel; `config.ini` keeps only `binaries=`, `shm=` and the `set_` settings.
- After the upscaler: frames are answered by the network on a thread of the layer
  (`preupscale/native_post.rs`), through the same shared-memory request slots.
- Native backend: games held inside DLSS's command buffer (Crimson Desert, Cyberpunk 2077, Black
  Myth: Wukong) run the network in the layer too, on the layer's compute queue, with DLSS's motion
  vectors copied beside the colour input for the history and the jitter from the input launch.
- Native backend: the after-the-upscaler path always releases its claim on the network (a claim kept while
  the network was not built at its size faulted the GPU in Black Myth: Wukong), and the hold before the
  upscaler follows the on/off toggle (F11, the GUI, `apply_model`), which it ignored.
- Native backend: the camera jitter is read from Wukong's SR input kernel (`cuda_engine_input_kernel*`, bytes
  80-87) and Ray Reconstruction's first encoder (`rr2_enc0_kernel`, bytes 400-407) too; the hold inside DLSS's
  buffer runs the network with barriers instead of counter chaining (chaining faulted the GPU in Wukong); the
  post path's "keep off" from that hold has its own slot. Diagnostics: `NEURAL_FORGE_PROBE_KERNEL`,
  `NEURAL_FORGE_LOG_TIME`, `NEURAL_FORGE_NATIVE_INLINE_CHAIN`.
- Native backend: the history is keyed on the input's extent, not its identification (DLSS's input alternates
  between two colour images every frame in Wukong with frame generation); RG16F images get `TRANSFER_SRC` so the
  motion vectors can be copied; the network's input is cleared of NaN and clamped to [0, 1] (a no-op on valid
  frames). Diagnostics: `[queues]` lines, `NEURAL_FORGE_LOG_LAUNCH_QUEUES`, `NEURAL_FORGE_NATIVE_SKIP_GRAPH`.
- Status: "paused" is gone from the Model placement line (the circuit breaker went with the
  helper); the line ends with the network's own status ("native network running" or why not).
- Requirements: the layer needs glibc 2.38 and a device with `VK_NV_cuda_kernel_launch`,
  `VK_KHR_cooperative_matrix`, `VK_NV_cooperative_matrix2` and `VK_EXT_shader_float8`; it grew to
  about 9 MB (the network's embedded kernels).
- Not tested with 3.0: Cyberpunk 2077 (out of scope), and the Black Myth: Wukong Benchmark Tool,
  where the network faulted the GPU intermittently in its first frames with frame generation on
  (`Xid 13` then `Xid 32`, about 1 run in 5 with the default barriers) and DLSS's motion vectors could
  not be copied. Open for Unreal Engine 5 games.
- Deferred (layer): the frame path's capture fence bound is not shortened; it needs the worst-case
  `capture_wait` numbers from real play (loading, resolution change, alt-tab, shutdown) first.
- Deferred (layer): retired present and relay semaphores (`present_sync.rs`,
  `GpuCompose::retire_present_images`) are still only freed at device teardown; freeing them
  earlier needs proof that the presentation engine's wait on them has completed, which core
  Vulkan cannot give without `VK_EXT_swapchain_maintenance1`.
- Deferred (layer): clippy still flags a few functions with too many arguments (the native hold
  and its resources) and test helpers' `chunks_exact` use; CI does not run clippy.


## 2.0.10 — 2026-10-07

No change to the picture or the frame rate. The helper now needs only NVIDIA's
`nvngx_dlssnr.dll`; `nvngx.dll` and `nvapi64.dll` are no longer imported, shipped, validated or
loaded. Both were carried over from DLSS5VKLayer. Confirmed on the RTX 5070: the model initialises
and evaluates with only `nvngx_dlssnr.dll` present, byte-identical to before.

- Helper: loads only `nvngx_dlssnr.dll`. It no longer loads `nvngx.dll` (the loader resolves the
  model's dependency on it when the model itself is loaded) or an `nvapi64.dll` of its own (NVAPI
  comes from the runner: Proton's DXVK-NVAPI, or the managed prefix's for plain Wine). The dead
  `NEURAL_FORGE_SKIP_NVAPI` variable is gone.
- Setup: `import-binaries` and the GUI's Setup tab handle only `nvngx_dlssnr.dll`. An existing
  `nvngx.dll` / `nvapi64.dll` in the binaries folder is now unused and can be deleted.
- Scripts: `install.py --cli PATH` uses that CLI or fails; it no longer falls back to another copy
  when PATH is missing (the install test then ran the fake CLI its first install had put in place,
  "Exec format error"). `test_install.py` builds the debug CLI itself when it is missing.

## 2.0.9 — 2026-10-07

No change to the picture or the frame rate. The layer and helper in this release held GTA V
Enhanced before the upscaler at 48.5 holds/s against 2.0.8's 48.7 (same benchmark, frame
generation on, 2026-10-06). It ships the diagnostics and tools from the Neural Rendering parameter
audit, the DLSS kernel catalogue and the preset comparison, with their documents:
docs/DLSSNR_PARAMETERS.md, docs/DLSS_KERNEL_CATALOGUE.md, docs/DLSSNR_EXPERIMENTS.md and
docs/RE_TOOLKIT.md, and the agent rules for NVIDIA's binaries in CLAUDE.md/AGENTS.md.

- Tools: `scripts/preset-sweep.py` compares Feature 18 presets through the helper with no game running
  (channel lease, helper restart per trial, settings restored and verified). `neural-forge-cli shmctl
  status` shows `pass0_override_mask` and `pass0_effective_preset`. `trigger_helper_roundtrip` writes a
  per-request `--csv`, tells evaluations from echoes by `seq_eval` on slot 0, and waits for the helper's
  heartbeat before its first request (a request sent straight after a restart was never answered).
  Result on 310.8 (docs/DLSSNR_EXPERIMENTS.md): presets 0-15 give a byte-identical answer at the same
  cost; default preset 0 unchanged.
- Layer: with `NEURAL_FORGE_PROBE_NGX=1`, one `[probe-ngx] layout` line per kernel and parameter-buffer
  size: what each 8-byte word of the launch's parameters holds (a view with its role, two packed
  views, two integers, two floats, or raw). docs/DLSS_KERNEL_CATALOGUE.md is built from these lines.
  Nothing changes with the probe off.
- Helper: logs once per run each NGX parameter the DLLs read from its parameter object, with its
  type and whether the helper set it (`[params] read <key> as <type>: set|unset`). The model's
  answers are unchanged. What it showed on 310.8 is in docs/DLSSNR_PARAMETERS.md: 41 keys read, 5
  of them optional resources the helper never sets, and 18 helper writes never read, among them
  `Sharpness` (so the per-pass sharpness setting does nothing on this DLL).
- Helper: `abi::feature_flags` now has the public SDK's bit values. It used `0x4 | 0x8` for
  DoSharpening | AutoExposure, which the SDK reads as MVJittered | DepthInverted. No visible effect:
  the feature does not read `Feature_Flags`, and four alternating runs gave byte-identical answers.

## 2.0.8 — 2026-10-06

Every DLSS game tested is held before the upscaler: Black Myth: Wukong with DLSS Frame Generation,
GTA San Andreas - The Definitive Edition, Resident Evil Requiem, Shadow Warrior 3, God of War (the
first DX11 game) and Marvel's Spider-Man Remastered join GTA V, Cyberpunk 2077 and Crimson Desert.
The README's "Tested games" has the results and each game's setup notes.

- **Frame generation that re-creates DLSS's views and images every frame (Wukong).** An image stays
  registered after its last view is destroyed, until the image itself is; a new depth image, or a
  short gap without one, is no new identification; a buffer whose DLSS input-kernel launch names a
  new colour image at the render extent is held with that image (upscaling only, never at DLAA).
  Before, the identification changed every frame and nothing was held, with the post-upscaler
  compose also off: no effect at all with frame generation on.
- **No hold inside frame generation's buffers.** The hold inside DLSS's buffer never goes before a
  launch of DLSS Frame Generation's kernels (`main_kernel`, by name); in Wukong they took every
  staging slot within a frame. Staging slots are also freed on `vkResetCommandPool`,
  `vkDestroyCommandPool` and `vkResetCommandBuffer`, not only at the buffer's next begin.
- **A sampled RGBA16F colour input** is taken when DLSS's input launch names no storage one (Unreal
  Engine 4's DLSS plugin, GTA San Andreas DE), and **layouts come from `vkCmdBeginRendering`'s
  attachments** too: its colour input is never transitioned by a barrier once identified, so the
  hold inside DLSS's buffer had no layout for it.
- **Quieter log:** an unchanged identification (only the candidates beside it changed) is not logged
  again (it was 97% of Wukong's log with frame generation on); a one-time line says when the hold
  inside DLSS's buffer finds no layout; the running tally counts kept and destroyed registrations.
- `scripts/game-reg.sh`: one unattended run of a Steam game with controller steps.

## 2.0.7 — 2026-10-05

Crimson Desert is held before the upscaler in play again (2.0.6 held it on the title screen only).

- **The input kernel is followed to any colour candidate, not only the first four.** When two of
  DLSS's buffers name different colour images, the layer takes the lowest handle and switches to
  the one DLSS's input kernel keeps reading. The switch, and the per-buffer retarget, only looked at
  the three candidates kept beside the lowest handle for the log. Crimson Desert registers up to ten
  at its render extent once it has loaded into the world from the title screen, and in play its
  input kernel read one of the later ones: it was never switched to, nothing was held, and the
  model ran after the upscaler. The tracker now keeps every candidate (`Tracker::candidates`); the
  identification line still lists three and counts the rest. Where the hold goes inside DLSS's
  buffer still depends on the identified input and the three kept beside it only: widened to every
  candidate it moved Wukong's hold to an earlier launch reading another image (caught in the
  regression run, not shipped).
- README: in-game screenshots with the effect on and off (GTA V, GTA V at 4K, Resident Evil
  Requiem).

## 2.0.6 — 2026-10-05

Unreal Engine 5 (Black Myth: Wukong's benchmark tool) is held before the upscaler.

- **DLSS's input is found when its kernel packs two 32-bit view handles into one parameter word.**
  Unreal Engine 5's DLSS does (`0x3201c2301401c00` is the handles `0x3201c23` and `0x1401c00`);
  GTA V's, Crimson Desert's and Cyberpunk 2077's give each handle its own 8-byte word. Each word is
  now also read as its two halves, in memory order. Before, Wukong's input kernel named only the
  output, and nothing was ever identified.
- **A sampled `B10G11R11_UFLOAT` colour input is held,** inside DLSS's buffer: blitted to the
  RGBA16F staging image and back, with its layout (`SHADER_READ_ONLY_OPTIMAL` there) moved to the
  transfer layouts and restored. The hold inside the buffer also takes an RGBA16F input outside
  `GENERAL` now. RGBA16F colour inputs still must be storage images to be candidates.
- **An implausible game exposure is not used.** Wukong uses DLSS's own auto-exposure; the 1x1 its
  DLSS buffer names read 0.22 in some scenes and up to 59,456 in others. A value over 1,000 makes that
  identification's holds measure the exposure from the frame instead (GTA V reads 0.15-0.34, Crimson
  Desert 0.02-0.06, Cyberpunk 2077 2.7-3.3).
- When DLSS's input kernel names images the layer cannot read as an input launch, what it names is
  logged once (formats, extents, parameter words, registered keys).
- Benchmark (frame generation off: the tool refuses it under Proton, see below): every frame held
  (19-90/s by scene), hold 8.4 ms, 0 misses after the model's first build, no Xid. Frames look
  natural with the model on (no blown or crushed exposure, no colour shift).
- Not Neural Forge: the benchmark tool will not turn on DLSS Frame Generation under Proton ("enable
  Hardware-Accelerated GPU scheduling"), with Proton Experimental or Proton-GE, with
  `WINE_DISABLE_HARDWARE_SCHEDULING=0` or `WINE_ENABLE_HARDWARE_SCHEDULING=1`.

## 2.0.5 — 2026-10-05

- **Pre-upscaler: Cyberpunk 2077 with DLSS Frame Generation is held for the whole session.** With
  frame generation on, Streamline copies DLSS's inputs inside DLSS's command buffer right before its
  launches, the depth into an `R32_SFLOAT` image, and no depth-format image is registered at all:
  DLSS's input was never identified and the model only ran after the upscaler (75 fps shown). A
  single-channel 32-bit image at the render extent now counts as DLSS's depth when an input launch
  names no depth-format image. And when DLSS's input kernel names several same-size colour images
  (Cyberpunk names two), the first in parameter order is the colour input: dumped, the first is the
  rendered frame and the second a near-uniform dark buffer. Before, such a launch was not used, and
  with frame generation off the size rule's pick held for about 11 s until the game switched images.
  Benchmark, frame generation 3x: every real frame held (about 39/s, 0 misses after the model's first
  build), 116 fps shown on average (107 minimum), no Xid.
- `dump` runs through the hold inside DLSS's buffer too (colour and exposure only).
- Tests: the breaker test checks that only the misses that open it wait, each about one budget,
  instead of a total over 100 submits that a CI runner's jitter pushed past its margin (2.0.4's first
  release build).

## 2.0.4 — 2026-10-05

- **Pre-upscaler: the hold runs inside DLSS's own command buffer where the split is refused.**
  Crimson Desert and Cyberpunk 2077 render the frame in the same command buffer as DLSS (draws,
  dispatches and write barriers before DLSS's first launch), so 2.0.2's rule rightly refused to run
  the model in front of that buffer, and the model never ran before the upscaler there. Now, right
  before the buffer's first launch that reads the colour input, the layer records a copy of the
  colour input (and DLSS's 1x1 exposure input) into its own images, an event, a wait on a second
  event set by the host, and the copy back. A worker thread runs the ordinary hold (encode, helper,
  decode) on the staging image on a queue of the layer's own, added to the device in a compute-only
  family (the game's graphics family faulted: Xid 69), with staged buffers, then always releases
  the GPU; a late, failed or skipped hold leaves the staging image as copied, so the copy back
  changes nothing. Only copies, barriers and event commands go into the game's buffer. GTA V's
  buffers, which the split takes, are unchanged. `NEURAL_FORGE_INLINE=off` turns it off
  (`NEURAL_FORGE_INLINE=release` records it but never runs the hold, for diagnostics). Crimson
  Desert, played: every real frame held, 148-164 fps shown with dynamic frame generation, no Xid.
  Cyberpunk 2077 is held this way for its first seconds only: its DLSS input then switches between two
  same-size colour images and the layer loses it (the post-upscaler compose takes over, as before).
  See docs/PRE_UPSCALER_DESIGN.md, "The hold inside DLSS's command buffer".
- Releases carry their changes on the release page (this changelog's section), not a link.
- Diagnostics: when DLSS's input kernel names several colour candidates, they are logged in
  parameter order, and `NEURAL_FORGE_PREUPSCALE_PICK=N` takes the Nth (for `dump`).

## 2.0.3 — 2026-10-05

- **Pre-upscaler: GTA V with DLSS Frame Generation is held again.** 2.0.2 refused every DLSS submit
  in GTA V Enhanced once frame generation was on in its settings (`the DLSS launch buffer has a
  same-layout barrier on a DLSS input before its launch; not holding`): GTA copies depth and motion
  vectors for frame generation inside SR's launch buffer, between `GENERAL -> GENERAL` barriers,
  before the input launch. The model then ran after the upscaler on every shown frame, generated
  ones too: 22.7 real fps and 90.5 shown at 4x on the test machine. A barrier inside the launch
  buffer now forbids a hold only when it is on an image the hold reads (the colour input, the
  exposure input); depth, motion vectors and the 1x1 exposure candidates are read only by a
  `dump`, so a barrier on them stops only a dump. Every other refusal is unchanged.

## 2.0.2 — 2026-10-05

Remediation of two static code reviews (Vulkan submit handling; shared-memory protocol and CI).
Measured on the test machine (GTA V Enhanced, 1440p): with DLSS Frame Generation off, every DLSS
frame is held and frame rates match 2.0.1 (NR off 92.0, NR on 64.9, post path 62.4, layer loaded but
idle 91.7). With frame generation on, as it is played, no frame is held (fixed in 2.0.3). See
docs/HARDWARE_VALIDATION.md, "2.0.2".

- **Pre-upscaler: a DLSS submit is only split when that is provably safe.** Forwarded untouched,
  with one log line per reason: a barrier on a DLSS input (also `GENERAL -> GENERAL`, also a
  queue-family transfer), a global memory barrier with a write in its source access, or
  `vkCmdWaitEvents*` inside the launch buffer before the launch that reads the colour input; a
  colour input last transferred to another queue family; a protected submit; a `VkSubmitInfo2`
  with `VkFrameBoundaryEXT`; dynamic rendering suspended in the buffer before the launch buffer and
  resumed in it. GTA V's pattern (nothing before the first launch) is held as before. See
  docs/PRE_UPSCALER_DESIGN.md, "When a submit is not split".
- **Tracked layouts advance only after an accepted submit.** The scan commits nothing; the
  layer issues `vkQueueSubmit`/`vkQueueSubmit2` to the next layer itself and commits the command
  buffers of what was accepted (head and tail separately for a split call). The render tap's
  source layouts follow the same rule.
- **Shared memory: a channel path naming an unrelated file is refused untouched.** It used to be
  sized to the mapping's length and have a header written over its start. Only this project's
  runtime directory is ever chmod'ed to 0700; any other directory must already be private.
- **Shared memory: request numbers survive the `u32` wrap** (`next_request`, 0 skipped, answered
  when `seq_resp == request`), and the two wire slots are a type (`Slot`), so a third cannot be
  named.
- **CI: actions pinned to commit SHAs** (the release workflow can write to the repository), with
  Dependabot proposing the updates.
- **Pre-upscaler: the hold's fence waits are named by class** (`FRAME_CAPTURE_WAIT`,
  `CLEANUP_WAIT`), both still 5 s, and the phase line reports the worst capture wait of the window
  and the session.

## 2.0.1 — 2026-10-03

Fixes from the maintainer's first day of play on 2.0. Measured on the test machine: Crimson Desert (4K, HDR,
DLSS frame generation) and GTA V Enhanced (4K) hold every DLSS frame on the before-the-upscaler path.

- **Pre-upscaler: the colour input follows what DLSS's input kernel reads.** Crimson Desert
  registers three 1516x852 RGBA16F candidates; the size rule took the lowest handle while SR's
  buffers read another, so almost nothing was held (`1 held ...; 6871 forwarded buffers named
  another colour candidate`), and whether it worked depended on handle order per launch. Now the
  first identification takes the candidate SR's input launch names when that evidence is there;
  later, the same other candidate named by 8 consecutive input launches switches the colour input
  (`colour input switched to 0x... (DLSS's input kernel reads it; the size rule had picked 0x...)`,
  one submit not held, as on any re-identification); and every SR buffer whose input launch names
  another size-rule candidate with the same depth and motion vectors is held with that candidate
  (a game alternating its input per frame is held every frame; logged once as `DLSS's input kernel
  alternates between colour candidates ...`). Single-candidate games (GTA V) and DLAA are
  unaffected. See docs/PRE_UPSCALER_DESIGN.md, "Several colour candidates".
- **Kernel names no longer decide anything.** The Ray Reconstruction guard that required
  `hiluma_engine_input*`/`cuda_engine_input_kernel*` launches switched Crimson Desert off: its
  newer DLSS Super Resolution launches `custom_block*`/`k_initial_merge` kernels instead. Names
  are kept for log lines only (`GATE_BY_KERNEL_NAME = false`) until a reliable Ray Reconstruction
  signature exists.
- Fixed a flaky supervisor test that raced the helper's reaper thread (it failed twice on CI).
- Pre-upscaler (layer): DLSS Ray Reconstruction is never held. Resident Evil Requiem with ray
  tracing runs RR, not Super Resolution, and at Balanced the size rule had identified RR's noisy
  1486x836 B10G11R11 input. `vkCreateCuFunctionNVX` is now hooked in every non-off mode, and once
  kernel names are known nothing is identified (by either rule) unless SR's input kernel
  (`hiluma_engine_input*`, `cuda_engine_input_kernel*`) launched within the last 64 launch-bearing
  submits; only that kernel's launch is parameter evidence, and a buffer that launches it is the only
  possible hold point. Logged once: `DLSS Ray Reconstruction detected (... launched, no DLSS Super
  Resolution input kernel)`; the post path runs instead. Without kernel names the rules are as
  before. See docs/PRE_UPSCALER_DESIGN.md, "DLSS Ray Reconstruction".

- Pre-upscaler (layer): auto-exposure for games that give DLSS no exposure texture. When the inputs
  have no readable 1x1 R16_SFLOAT image, the capture measures the exposure from the colour input on
  the GPU (`preupscale_exposure.comp`: a log2-luma histogram over a quarter of the pixels, NaN/Inf
  and black skipped, 1% trimmed at each end, `e = 0.6 / 2^mean`, 5% per frame adaptation in log
  space, reset on a new identification) and writes it into the same buffer the game's texel goes
  to, so the encode and decode of a frame use the same value. The key 0.6 is calibrated on GTA V's
  own exposure (within -21% / +27% on both E1b dumps). A DLAA input whose buffer names no exposure
  is now identified when it has SR's whole shape (its output kernel names it with the output, no
  other buffer reads it, a single such entry). Logged once per identification: `exposure: the
  game's 1x1 R16F` or `exposure: measured from the frame (auto)`; the 300-hold summary adds
  `exposure median=... (auto|game)`. About 0.43 ms on an Intel Iris Xe at 1440p, estimated
  0.04-0.05 ms on an RTX 5070. See docs/PRE_UPSCALER_DESIGN.md, "Auto-exposure when the game gives
  DLSS none (RE Requiem)".

- Pre-upscaler identification (layer): DLSS's colour input is now what DLSS Super Resolution's own
  input kernel names in its CUDA parameters. That is the first launch of a buffer naming one depth
  image, motion vectors and exactly one RGBA16F/R11G11B10 storage image at the depth's extent. The
  colour input no longer has to be smaller than the output, so DLAA is found (Resident Evil
  Requiem waited forever with `UpscalingQuality_DLSS=MaxQuality`). DLSS Frame Generation cannot
  win, for two reasons. Its launch names the output-size frame beside the render-size depth. And an
  output-size candidate counts only when its buffer also names the 1x1 R16_SFLOAT exposure, which FG
  does not take. The decision waits for 16 launch-bearing submits without new evidence.
  Ambiguous launches or buffers are logged once and leave the decision to the size rule, which stays
  as the fallback. The identification line ends with `identified by the input kernel's parameters`
  or `identified by size`. GTA V and Crimson Desert keep the same images and hold target with no
  re-identification; their line appears a second time with the new rule. An R11G11B10 input is
  identified but not held. With DLAA the model runs on the full output-size frame every frame. See
  docs/PRE_UPSCALER_DESIGN.md, "Identification by the input kernel's parameters (DLAA)".

- Pre-upscaler identification (layer): on a device that knows no swapchain, DLSS's colour input is
  now compared with the largest registered RGBA16F/R11G11B10 storage image. Before, such a device
  gave up, which is why Cyberpunk 2077 logged `no DLSS input among 11 registered views (swapchain
  None)`. Motion vectors may also be RG32F. A failed identification now logs why, with the
  registered views grouped by extent, format and usage (capped). Identification lines name their
  device. While any device holds, the post-upscaler compose stays off on every device, so DLSS on a
  device other than the swapchain's cannot get the model twice. Other colour candidates are listed,
  and a forwarded buffer naming one is counted, but nothing new is held. GTA V's identification and
  hold are unchanged. See docs/PRE_UPSCALER_DESIGN.md, "Several colour candidates (2.0.1)".

## 2.0.0 — 2026-10-02

**The model now runs before the game's upscaler.** When a game uses DLSS Super Resolution, Neural
Forge enhances DLSS's own input (the game's HDR picture at render resolution, no HUD) every frame,
before DLSS upscales it; everything else keeps the 1.x path. Measured on GTA V Enhanced, RTX 5070,
DLSS Balanced, script mods off:

| | 1.x path | 2.0 |
|---|---|---|
| 2560x1440 | 61.4-62.2 fps | 64.6 fps (three-run mean), model every frame |
| 3840x2160 | 28.7 fps | 39.0 fps |
| 2560x1440, DLSS Frame Generation 3x | 28.7 real / 86 shown | 53.0 real / 159 shown |
| 2560x1440, DLSS Frame Generation 4x (an hour of play, mods on) | - | ~50 real / ~198 shown, 0 misses in steady play |

The game's own frame generation now works with the effect: generated frames are built from enhanced
frames, and the model runs once per real frame. The launch option is just
`NEURAL_FORGE_ENABLE=1 %command%`; `NEURAL_FORGE_PREUPSCALE=off` restores the 1.x path. Shared-memory
protocol 11: the helper and the game must be restarted together after updating (an older
`/tmp/neural-forge-$UID/shm.bin` that nothing holds open can be deleted).

- **Frame generation: the game's own.** The Setup page no longer has a Smooth Motion switch, and its
  launch option is just `NEURAL_FORGE_ENABLE=1 %command%` (plus the target executable when set). With
  the model before DLSS, the game's DLSS Frame Generation builds its frames from enhanced ones and
  the model runs on real frames only (GTA V Enhanced: 53 real / 159 shown vs 28.7 / 86); NVIDIA
  recommends the in-game generator, and every game on the test machine has one. The saved
  `launch_smooth_motion` key is no longer read.

**The model now runs before the game's upscaler when the game uses DLSS Super Resolution.** The
layer recognises DLSS's input (the scene at render resolution, HDR, no HUD) on the game's Vulkan
device, holds the game's DLSS submit, sends that frame to the model every frame (HDR-encoded with
the game's own exposure) and writes the answer back before DLSS upscales it. Every other case (DLAA,
native resolution, no DLSS, a device without NVIDIA's NVX extensions) keeps the after-the-upscaler
path exactly as in 1.1.0. Measured on GTA V Enhanced on an RTX 5070 at DLSS Balanced, 2560x1440,
script mods off: **66.1 fps** (three-run mean, model every frame) against 61.4-61.9 fps for the
after-the-upscaler path (model every 2nd frame) and 93 fps with the effect off. Nothing to set: the
launch option is unchanged. `NEURAL_FORGE_PREUPSCALE=off` switches back to the after-the-upscaler
path everywhere (for comparisons, or to roll back); `dump`, `identity` and `roundtrip` stay as
diagnostics. In detail:

- **Default** (`NEURAL_FORGE_PREUPSCALE` unset = `model`). The tracking and the NVX hooks are set up
  per device, only on a device with `VK_NVX_image_view_handle`; any other device gets 1.1.0's
  hooked-command list. On a device with NVX but no DLSS, the per-command-buffer and per-submit hooks
  are one atomic read (no lock, no copy of the submit's batch lists). With
  `NEURAL_FORGE_PREUPSCALE=off` the hooked commands, resolved entry points and logs are 1.1.0's. F11
  (and the GUI's or `shmctl`'s `enabled`) switches the model off and on in this path too. An unknown
  value of the variable is logged and treated as `off`.
- **Captures while frames are held.** `neural-forge-cli shmctl capture` and `capture --frames N` used
  to stay pending while the model ran before the upscaler. They are now served from the present:
  each pair's original and composited are both the presented frame (the model's edit is already in
  it); the one-shot request is written as a series of one frame.
- **Status page:** a "Model placement" line says where the model runs: before the upscaler (holding
  DLSS's WxH input, with the missed-frame count), waiting for DLSS Super Resolution, or after the
  upscaler. No new settings.
- **Logs and reports:** the `[preupscale] HDR encode: paper white` line only prints in the modes that
  encode (model, roundtrip); each 300-hold summary line ends with `holds_per_s=`, and
  `scripts/bench-report.py` reports that as "held before upscaler/s" when present, since the
  post path's "composited/s" then only counts loading screens (`--self-test` checks the parsing).
- **Docs:** README explains the two paths, the measurement and the switch; ATTRIBUTION credits
  OpenDLSS-NR's documented proxy encode and shoulder, OptiScaler_DLSSNR's exposure-texture idea and
  OptiScaler's pre-SR mod (design only, no code).

- **DLSS Frame Generation works with the model before the upscaler** (`docs/PRE_UPSCALER_DESIGN.md`,
  "DLSS Frame Generation"). The layer held every submit that launched CUDA kernels, so with GTA's FG
  on it also held FG's two submits per frame (on another queue) and ran the model three times per
  real frame, twice on the wrong input: 22.4 real / 67 displayed fps. Now only the command buffer
  whose kernel launches name DLSS's colour input (its registered handle, read from the launch's
  parameter buffer) is held; FG's submits go through untouched, and anything undecidable is held as
  before. GTA V Enhanced, DLSS Balanced, FG on (3 presented frames per real frame): **53.0 real /
  159 displayed fps** against 28.7 / 86 for the after-the-upscaler path.
- **A model that fails to build no longer stays broken or stalls the game**
  (`docs/PRE_UPSCALER_DESIGN.md`, "Robustness: failed feature builds"). At 4K with Smooth Motion
  and VRAM nearly full, one failed NGX feature build (`0xbad00002`) used to leave every later build
  failing, retried every 250 ms until the helper was restarted, while status said the model was up
  and the layer held every DLSS frame for the full 30 ms. Now:
  - the helper retries the model on a schedule (0.5, 1, 2 s, then every 30 s), re-initialises NGX
    (`Shutdown1` + `VULKAN_Init_Ext`) before the 4th attempt and on every 4th after, and never
    gives up for the session. `model_up` is 0 while the model cannot be built and the helper's
    reason says why; `shmctl status` prints that reason;
  - the layer has a circuit breaker: when the helper reports no model, or 8 holds in a row get
    no model answer, DLSS frames go through untouched with no wait, with one probe every 2 s; a
    model answer resumes holding. An answer that is only an echo of the frame is no longer
    written back. The status page's "Model placement" shows "paused" meanwhile
    (`preupscale_state` 3);
  - once the model has run before the upscaler on a device, the after-the-upscaler path no longer
    takes over at loading screens: it waits until DLSS has not run for 30 s (was 500 ms), and
    loading screens are presented untouched. The helper no longer rebuilds its feature at the
    output size and back at every loading screen.
  - Rig: a forced failure streak (`NEURAL_FORGE_FAIL_CREATE=6@2`, new, debug only) mid-benchmark
    kept the game at 97 fps (NR off: 93) with `model_up=0` and recovered after 6 attempts, with a
    real NGX re-initialisation on the way. 4K + Smooth Motion twice back to back: 32.6/65.0 and
    35.3/70.7 fps real/displayed, 2 misses per run (was 64), no failed build. 1440p: 65.0 fps
    (two runs; 66.1 before, within the spread), 2 misses per run instead of 85-89.
  - Shared-memory protocol **11** appends `seq_eval` (which request the model actually answered).
    An old protocol-10 `shm.bin` must be removed once (nothing holding it open) before the new
    helper starts.
- **Fixes from the 2.0 review** (pre-upscaler path and helper):
  - helper: the model's input image (Color) now has `TRANSFER_SRC` usage; the 8-bit optical-flow
    path blits from it, a validation error since before 1.1.0 (the HDR path reads it through a
    shader and was not affected).
  - helper: the optical flow's input and the scene-cut thumbnail of an RGBA16F frame no longer
    tone map it (`x / (1 + x)`, then sRGB). The layer's proxy is already encoded into [0, 1], so
    that was a second tone map: white came out at 188 of 255 and the scene-cut threshold was about
    a third less sensitive than on 8-bit frames. The value is now clamped to [0, 1] and quantised
    as it is, on the GPU (`hdr_to_flow.comp`) and the CPU (a half-to-byte table, as before).
  - helper: after a change of DLSS render resolution or quality, or an SDR/HDR switch, the model
    is rebuilt at once instead of 250 ms later (unless it was built less than that ago). The
    wait echoed ~15 frames, which opened the layer's circuit breaker for 2 s on every such change.
  - layer: the pre-upscaler path no longer switches the after-the-upscaler path off on a request
    it did not make. Before the first hold, the after-the-upscaler path's own request still in
    flight was counted as a late answer of the pre path, which engaged it; in a game where every
    hold then failed before reaching the helper (exposure 0, a submit it cannot split, resources
    it cannot build) the model was applied nowhere for as long as DLSS ran. Such failures now count
    toward the circuit breaker, and after 8 in a row the after-the-upscaler path takes over
    again until a hold reaches the helper.
  - layer (`NEURAL_FORGE_PIPELINED=1` only): a pre-upscaler request still in flight after its
    hold gave up on it could later be read by the pipelined after-the-upscaler path as its own
    answer; the layer now forgets that path's slot-0 answer whenever a hold starts a request.
  - layer: the DLSS submit on which DLSS's inputs are (re)identified is no longer held. Their
    layouts were not known yet (barriers are only tracked once the images are watched), and the
    hold assumed `GENERAL`; the next submit is held with the layouts tracked.
- **Pre-upscaler hold: hand-off latency cut** (`docs/PRE_UPSCALER_DESIGN.md`, "Hand-off
  latency"). GTA V Enhanced, DLSS Balanced, model every frame: **50.5 -> 66.1 fps** (three runs),
  above the 61.6 gate; the hold went from 14.7 to about 10.2 ms. The ~4.8 ms "hand-off" was the
  helper's CPU scene-cut thumbnail of the RGBA16F frame: ~60000 `powf` calls through the Windows
  C runtime under Wine, 4.9 ms per request. It now goes through a 64K-entry table built at
  helper start (identical results, 0.13 ms). Also:
  - the helper records a request as two command buffers (upload; every pass's
    `EvaluateFeature` plus the download) with the optical flow's submissions between them on the
    same queue, and waits once on both fences, instead of a submit and fence wait per stage
    (the flow is no longer waited on separately: `GpuFlow::estimate(.., FlowSync::Chained)`).
    `helper_upload_ms`/`helper_eval_ms` are now record+submit times and `helper_readback_ms` the
    one wait;
  - the helper's loop yields instead of sleeping for 50 ms after each request (it went back to
    200 us sleeps once quiet), and the layer spins (with yields) on the answer instead of
    sleeping 50 us between checks;
  - instrumentation: a `[preupscale] phases ms (median)` line after each hold summary (prep,
    capture wait, round trip, the helper's own time, hand-off, write-back) and a helper
    `[frame] stages ms (median)` line every 300 requests. Shared-memory protocol **10** appends
    `helper_busy_us` (the helper's wall time for its last slot-0 request; `shmctl status` shows
    `helper_busy_ms`). An old protocol-9 `shm.bin` must be removed once (nothing holding it
    open) before the new helper starts.
- **Helper: RGBA16F (scene-linear HDR) frames**, the model's side of the pre-upscaler path
  (`docs/PRE_UPSCALER_DESIGN.md`, "Implementation (helper)"). A slot whose `proxy_format` is
  `RGBA16F` is uploaded and answered as half floats with no conversion, and its NGX feature is
  created with `DLSSNR.Hdr=1, SDR=0` (8-bit frames keep `Hdr=0, SDR=1`). Switching a slot
  between 8-bit and RGBA16F rebuilds the feature like a size change and resets the model's
  history. Optical flow and the scene-cut check see an 8-bit picture of an HDR frame (the
  proxy's values clamped to [0, 1]); the model gets the proxy's half floats as the layer sent
  them (the layer's encode, see below). 8-bit frames behave exactly as before.
- `trigger_helper_roundtrip` can send a raw RGBA16F frame from a file to a running helper
  (`--rgba16f FILE --width W --height H [--out FILE] [--repeat N]`) and prints per-channel
  statistics of input and answer; `optical_flow_rig_check --hdr` checks the flow's tone-map pass
  on the rig.
- **Pre-upscaler path, layer side** (`NEURAL_FORGE_PREUPSCALE`; built off by default, the default
  since the summary above). At the game's DLSS submit the layer splits the submit around the DLSS
  command buffer, captures DLSS's colour input (render resolution, RGBA16F, padded to even sizes)
  into the shared-memory proxy region, and per mode dumps it with depth and motion vectors
  (`dump`), writes the same bytes back (`identity`), or writes the helper's answer back
  (`model`, every frame, 30 ms budget; the post-upscaler compose is off while it holds). See
  `docs/PRE_UPSCALER_DESIGN.md`, "Implementation (layer)". Run on the rig since: see "Rig results
  (E2-E3)" and "Hand-off latency" there.
- **Pre-upscaler path: the HDR encode** (E1b). In `model` mode the layer now encodes DLSS's
  scene-linear colour input for the model on the GPU before sending it (the game's 1x1 R16F
  exposure value multiplied in, divided by a paper white of 3, a per-channel shoulder above 0.75,
  sRGB) and inverts that on the answer as it writes it back, keeping the original value where the
  encoded input was clamped (>= 0.999: sky, sun) and the original alpha. Two compute shaders
  (`preupscale_encode.comp`, `preupscale_decode.comp`) run inside the hold's own capture and
  write-back submits. No exposure image, or a zero/non-finite exposure value, means the frame goes
  to DLSS untouched. New mode `NEURAL_FORGE_PREUPSCALE=roundtrip`: encode and decode with the
  encoded frame itself as the answer (no helper), to check on the rig that the transform alone
  leaves the picture unchanged. `NEURAL_FORGE_PREUPSCALE_PAPER_WHITE` overrides the paper white for
  tuning. `identity` stays the raw copy-through. Run on the rig since (E2-E3).
- `shmctl status` shows `preupscale_state`, `preupscale_extent`, `preupscale_hold_ms` and
  `preupscale_misses`. Shared-memory protocol 9: restart the helper and the game together after
  updating.

## 1.1.0 — 2026-10-02

Measurement groundwork for 2.0. The picture and frame rate at the default settings are unchanged.

- **GPU timestamps for the layer's own work.** Every capture slot and async compose slot
  carries a timestamp pair, read back without waiting once the slot's fence is seen
  signalled. The results are in `shmctl status` (`layer_capture_gpu_ms`,
  `layer_compose_gpu_ms`) and at the end of the `[sync]` log line (`gpu_capture=`,
  `gpu_compose=`). Shared-memory protocol 8: restart the helper and the game together after
  updating.
- **`helper.log` no longer grows without limit.** Starting the helper moves a log over 20 MB to
  `helper.log.1`.
- **Benchmark runner in the repo.** `scripts/gta-bench.sh` runs GTA V Enhanced's built-in
  benchmark unattended, and `scripts/bench-report.py` summarises it (real and displayed fps,
  GPU load, `[sync]` medians, three-run means). `--set working_scale=0.66` lowers the model
  resolution for one run and restores it afterwards. See README, "Benchmarking".
- **Tools to measure where the edit lands.** `crates/layer/examples/pan.rs`, a deterministic
  panning Vulkan app with its frame number stamped in the corner; `shmctl capture --frames N`,
  which captures N consecutive presented frames on whichever present path runs; and
  `scripts/agreement.py`, which scores how closely a test run's edit matches a reference
  run's. `shmctl capture` without `--frames` is unchanged.
- **Pre-upscaler probe** (`NEURAL_FORGE_PROBE_NGX=1`, diagnostic only, off by default): logs
  the game's DLSS work as it reaches Vulkan (`docs/PRE_UPSCALER_PROBE.md`). In GTA V Enhanced
  it found DLSS's input image and the submit that runs it.
- 2.0 baseline recorded in `docs/HARDWARE_VALIDATION.md` (1.0.1, mods off: 93.2 fps without the
  effect, 61.6 with it at model interval 2).
- Fixed a test that failed when CI's 32-bit runner starved its fake helper for over a second.

## 1.0.1 — 2026-10-01

- **No stale picture after a pause.** The model keeps its own history: the last picture it
  produced, blended into the next answer. That history used to survive switching the effect
  off and on, the layer passing frames through (warm-up, loading screens), and failed
  evaluates, so the first answers after a pause were blended with a scene that could be
  minutes old. The helper now resets the model's history, and the motion-vector reference
  frame, on the first evaluate after any of those, or after more than 500 ms without one.
  The helper log says `resetting model history` when it does.
- **Review against OpenDLSS-NR** (`docs/OPENDLSS_REVIEW.md`): what the model's own pipeline
  does around the network, what Neural Forge controls of it, and GTA V measurements of model
  resolution and the hand-off. A higher queue priority for the model was tried and dropped:
  NVIDIA's Linux driver refuses it to unprivileged processes.

## 1.0.0 — 2026-09-25

- **The game no longer stalls when capture setup fails.** If the layer cannot set up capture
  for a frame (out of video memory, or the driver refusing the zero-copy import), it presents
  the frame untouched at once instead of waiting out its 250 ms budget on every frame. A
  refused zero-copy import falls back to the copy path for the rest of the session.
- **No GPU stall on swapchain recreation.** Resizing, alt-tabbing or changing display mode no
  longer waits for the whole GPU to go idle. The layer now waits only for its own work, and
  only on swapchains it actually submitted work for.
- **Fixed a crash on buffer-only pipeline barriers** (`vkCmdPipelineBarrier2` with no image
  barriers) in debug builds, plus the same guard on every other array the layer reads from
  the game.
- **Safer capture source.** Admitted swapchains are always captured from their own image. On
  swapchains the layer leaves alone, it reads the game's render target only when that target
  matches the swapchain's size and format, and it no longer changes the target's layout.
- **The picture now matches the proxy curve the model saw.** Composition rebuilds the proxy
  with the same curve as the encode, including the peak normalisation and the Neutwo and hybrid
  curves, and the two replace modes now work. The default soft-knee output is bit-identical
  to 0.1.99.
- **Corrected NGX calls in the helper.** It no longer calls
  `NVSDK_NGX_VULKAN_GetFeatureRequirements` with the wrong signature. The parameter object now
  uses the vtable layout NVIDIA's SDK header produces and converts between number types the
  way NVIDIA's own object does. The fault guard no longer wraps DLL loading, and after a
  caught fault it skips every further NGX call, including shutdown, instead of risking a hang.
- **Clearer helper failures.** Missing NGX binaries, or a failed identity setup, now show as
  "no binaries" with the cause instead of an unexplained model failure. The helper no longer
  resets shared memory written by a different Neural Forge version: it exits, and the GUI and
  `neural-forge-cli status` say which versions disagree.
- **Only one helper at a time.** Starting and stopping take a lock, so a second start (the GUI
  auto-start racing `neural-forge-cli start`, or a double click) no longer launches a second
  helper, and a leftover pid file from another program no longer reads as "already running".
- **The GUI stays responsive while the helper starts.** Starting runs in the background with
  a "Starting…" state, and the window appears before the launch-time auto-start begins.
- **The first-run runner is saved.** On a fresh install the runner shown on the Setup page is
  written to `config.ini`, so auto-start works without running `neural-forge-cli init`.
- **Closing the settings window leaves the helper running**, unless that window started it.
- **"HDR input" and "Colour mode" are marked unavailable.** Nothing reads them yet.
- **Other fixes:**
  - Resetting settings no longer overwrites live status.
  - Config files are written atomically.
  - The runtime directory must be private to you.
  - Proton runners are matched regardless of case and ranked by full version.
  - Downloads time out.
  - The toggle-key row shows key names such as "F11".
  - Importing NGX files checks that they are Windows DLLs.
- **CI runs the GPU tests for real** on lavapipe (64- and 32-bit), fails if no Vulkan device
  is found, and runs the smoke test before release builds.
- **Release builds now fail rather than publish without the AppImage's `.zsync` file.**

## 0.1.99 — 2026-09-25

- **Smooth Motion switch** on the Setup page's Steam launch option. When it's on, the copied
  string adds `NVPRESENT_ENABLE_SMOOTH_MOTION=1` and
  `VK_INSTANCE_LAYERS=VK_LAYER_neuralforge_neural:VK_LAYER_NV_present:VK_LAYER_VALVE_steam_overlay_64`.
  - **Why the order line is needed:** the Vulkan loader does not order implicit layers, and
    without it NVIDIA's generator and the Steam overlay both loaded above this layer. Generated
    frames then skipped the effect, and the overlay's fps counter only counted real frames.
  - **Measured** in GTA V Enhanced's own benchmark at 2560x1440 on an RTX 5070 (model every
    2nd frame): 116.4 fps displayed against 60.9 without Smooth Motion, for 2.6 real fps.
  - **Details:** the switch is on by default and saved in `config.ini`. Measurements are in
    `docs/FRAMEGEN_SPIKE.md`.
- Loading a settings profile no longer wipes `config.ini` entries that are not model settings.

## 0.1.98 — 2026-09-24

- **Motion vectors are on by default.** Estimated on the GPU they now cost about 2-3% of the
  frame rate: in GTA V at 2560x1440 on an RTX 5070 (FG off, zero-copy active), 44.9 -> 43.4 fps
  with the model every frame and 62.4 -> 61.0 every 2nd frame, 0.65 ms per estimate. The switch
  on the Motion page still turns them off (effective the next time the helper starts).
- For reference, 0.1.97 in GTA V against 0.1.95 (which fell back to CPU copies there): 36.0 ->
  44.9 fps every frame, 50.4 -> 62.4 every 2nd frame.

## 0.1.97 — 2026-09-24

- **Fixed: 0.1.96 stopped the Rockstar Games Launcher (GTA V) from starting.** 0.1.96 learned
  whether a device had `VK_EXT_external_memory_host` by reading the device's extension list in
  its per-device setup, but on the layer framework's own device-creation path that list has
  already been freed by then; reading it crashed the launcher's GPU process, and the launcher
  exited with code 3 ("Unable to launch game"). The layer's device-creation hook now creates
  and records a device that already requests the extension itself, exactly as it does one it
  adds the extension to, and the per-device setup no longer reads the list at all. Verified by
  starting the launcher under the game's own Proton prefix with the layer on and off.

## 0.1.96 — 2026-09-24

- **Zero-copy capture and composition now work in DirectX 12 games (vkd3d-proton), such as
  GTA V.** vkd3d-proton enables `VK_EXT_external_memory_host` on its own, so the layer's
  device-creation hook correctly stood aside, but the layer only recognised the extension when
  it had added it itself; those devices were treated as not having it and fell back to the
  CPU-copy path (`[sync] ... zc=false`). The layer now also reads the application's own request.
  Measured on 0.1.95 in GTA V at 2560x1440, the copies this removes were ~4.6 ms of the ~24 ms
  per frame. If adding the extension is ever refused by the driver, the layer now says so once.

## 0.1.95 — 2026-09-24

- **Frames stay on the GPU between capture and composition.** When the direct capture path is
  active, the layer no longer copies each full frame through the CPU four times (the captured
  original, the helper's answer, and both again into the composition's staging buffer). The
  capture also copies the game's frame into a device-local image, the answer region is imported
  as Vulkan memory, and composition reads both on the GPU, including for frames that reuse an
  answer. Every other case keeps the previous path. Measured in GTA San Andreas DE at 2560x1440
  on an RTX 5070, model every frame: 43.8 -> 53.3 fps.
- **Motion vectors run entirely on the GPU.** The helper scales its already-uploaded frame to
  half resolution, runs optical flow on the flow queue, and converts the result into the model's
  motion image with a compute shader (`flow_to_mvec.comp`), with no frame copied through the CPU.
  0.75 ms per estimate at 2560x1440 instead of 16+ ms. San Andreas with motion vectors, model
  every frame: 18.2 -> 51.4 fps; every 2nd frame: 32.5 -> 83.5 fps.
- The helper no longer zero-fills and uploads a full frame of empty motion when motion vectors
  are off; it clears the motion image on the GPU. Scene cuts are detected from a small luma
  thumbnail instead of a copy of the previous frame.
- The layer's `[sync]` log line now splits the time: `capture_gpu`, `copy_out`, `meter`,
  `wait_answer`, `helper` (the helper's own stages) and `zc` (whether zero-copy was used).
- The layer's capture tests no longer leave shared-memory files in `/tmp`.

## 0.1.94 — 2026-09-24

- **The layer installs itself.** Every launch from the AppImage now copies its Vulkan layer and
  helper into `~/.local/share/neural-forge` when they differ from what is installed, so an
  updated AppImage never runs against a stale installed layer (which 0.1.93's shared-memory
  change would break). When everything is already current it writes nothing. The Setup tab's
  "Install layer for Steam games" button is gone; a failed install shows a message instead.

## 0.1.93 — 2026-09-24

- **The model's temporal history was reset on every frame.** With "Estimate motion vectors"
  on but no motion available (which was always the case), the helper sent `DLSSNR.Reset = 1`
  with every evaluate, so the model treated each frame as the first and never used its
  history. History now resets only on a detected scene cut.
- **Motion vectors work, from the helper.** The "Estimate motion vectors" switch is now the
  only switch (the `NEURAL_FORGE_MVEC_HELPER` variable is gone), and the Motion page's
  controls are live again with an accurate description. The switch takes effect the next
  time the helper starts: the optical-flow queue is only requested then.
- **Optical flow was ~50x slower than it needed to be.** Its readback buffer used uncached
  memory and was read byte by byte; it is now host-cached and copied out in one piece.
  Measured on an RTX 5070 under Proton: 216 ms -> 4.2 ms per estimate at 1280x720,
  16.6 ms at 2560x1440, with the vectors exact on synthetic motion.
- The optical-flow wait is now bounded (`FENCE_WAIT_TIMEOUT`) instead of `queue_wait_idle`;
  a stalled session turns motion off for that session instead of freezing the game.
- The "Motion units" setting was ignored (the helper read an internal field that was always
  "Pixels"); it is now honoured.
- The helper's startup log says exactly why optical flow is or isn't available.
- Removed the old layer-side motion path (disabled since 0.1.5x) and the shared-memory motion
  region and fields it used (`SHM_VERSION` 7).
- New `crates/helper/examples/optical_flow_rig_check.rs`: runs the helper's optical-flow path
  on real hardware under the helper's runner and checks the vectors and for stalls.
- Not yet measured in gameplay: whether motion vectors reduce ghosting, and their frame-rate
  cost at gameplay resolutions.

## 0.1.92 — 2026-09-24

- **New `scripts/check-stalls.sh [LOG]`** checks a layer log (default `$NEURAL_FORGE_LOG`, then
  `~/nf-layer.log`) for the bounded fence-wait timeouts and breadcrumb dumps, and summarizes
  engage/disengage transitions and the `[present]` frame rate. It exits 0 when no stalls are
  found, 1 when stalls are found and 2 when there is no log.
- Cleanup, not a bug fix: removed a dead assignment at the end of a swapchain-admission unit
  test (a leftover since 0.1.73) that caused the only compiler warning in the workspace.

## 0.1.91 — 2026-09-24

- **Removed all compatibility with the app's former names.** Releases no longer publish a
  legacy-named `NeuralForge-*` AppImage copy; `NEURALFORGE_*` environment variables are no
  longer read (use `NEURAL_FORGE_*`); the pre-0.1.77 `neuralforge` directory migration, the
  `/tmp/neuralforge-$UID` runtime link, the old `neuralforge-helper.exe` name, the legacy
  Vulkan manifest cleanup and `install.py archive-legacy-manifest` are gone. The guards that
  keep this app away from the upstream project's own files, variables and shared memory stay.

## 0.1.90 — 2026-09-24

- **Only one Neural Forge entry in the app menu.** Installing the layer for Steam games (the
  Setup tab's Install button, `neural-forge-cli install`, `scripts/install.py`) also wrote its
  own `.desktop` file, icon and AppStream metainfo pointing at the installed copy of the GUI,
  so anyone who had integrated the AppImage into their menu got a second, identical "Neural
  Forge" launcher. The install now copies only what Vulkan and the helper need; launching stays
  with the AppImage and whatever integrated it. The entry, icon and metainfo an older install
  wrote are removed on the next install, provided they are still exactly as it wrote them.

## 0.1.89 — 2026-09-23

- **GTA San Andreas – The Definitive Edition now gets the effect.** DXVK creates that game's
  swapchain with `MUTABLE_FORMAT` and a view-format list (UNORM storage, sRGB views) plus the
  Reflex latency struct. The capture admission check refused any mutable-format swapchain,
  so the game's window stayed pass-through; it renders straight into the swapchain, so there was
  no render source to tap either. The layer attached to nothing and the GUI showed no game. A
  mutable-format swapchain is now admitted when it carries the format list the spec requires,
  and the enlarged TRANSFER usage is checked against every listed view format with
  `MUTABLE_FORMAT` image creation. The copies move raw bytes, so the view formats don't change
  what is captured. Device groups and exclusive full-screen swapchains are still refused.

## 0.1.88 — 2026-09-23

- **The layer now logs the real presented frame rate every 5 s, effect on or off**
  (`[present] N fps (M/s composited by the effect)` in `nf-layer.log`). The existing
  `layer_frames` counter only counts captured frames, so it stops when the effect is off and
  could not show whether turning it off gave the frames back. First use, on the rig at 1440p
  with DLSS Frame Generation and Reflex on: GTA V runs at 37 fps with the effect on and ~100 fps
  with it off. The effect's off switch does restore the frame rate; watching over a
  remote-desktop stream hides the difference. Each presenting process gets its own line, so the
  Rockstar Social Club overlay (a separate process presenting ~50 fps, never composited) shows up
  as a second, unaffected rate.

## 0.1.87 — 2026-09-22

- **The helper's per-frame evaluate/transfer waits are bounded too, closing the gap 0.1.86 left
  open.** `crates/helper/src/frame.rs::FrameResources` reuses a single `cmd`/`fence` pair across
  every frame at a given size (no double-buffering, unlike the layer's own async slots), so
  bounding its two `wait_for_fences` calls needed more than a timeout swap: a genuine timeout now
  latches a new `stalled` flag on that instance, which `evaluate` checks before touching `cmd`
  again (refusing rather than racing whatever the abandoned wait was guarding), and which
  `matches` folds into its own answer so the normal resize-rebuild path in `main.rs` picks it up
  for free. The one new piece, `retire_frame_resources` (`main.rs`), destroys the old instance on
  a resize as before -- unless it was stalled, in which case it's deliberately leaked (a one-time,
  anomalous cost) rather than freed out from under GPU work that might still be running. Motion
  vectors' `device_wait_idle` calls (`ngx.rs`, `optical_flow.rs`) remain deliberately unbounded:
  `device_wait_idle` has no timeout in the Vulkan API at all, and motion vectors are off by
  default and untested on the rig (`docs/UPSTREAM_PARITY.md`), so that gap is real but lower
  priority. Continues v0.1.85/0.1.86; see ATTRIBUTION.md.

## 0.1.86 — 2026-09-22

- **The helper's own NGX feature-build wait is bounded too, and a breadcrumb trail now
  survives a stall.** 0.1.85 bounded every fence wait the *layer* can hit on the game's own
  present thread; this does the layer-process counterpart and adds a diagnostic. The helper's
  `CreateFeature` setup wait (`crates/helper/src/ngx.rs`) also used to pass `u64::MAX` -- bounded
  to the same 5s budget, but with its own recovery: a real timeout there means GPU work may still
  be in flight, so the setup command pool and fence are deliberately leaked (a rare, anomalous
  leak, not a routine cost) rather than freed out from under it. Several other unbounded waits in
  the helper (`device_wait_idle` in `ngx.rs`/`optical_flow.rs`, and `frame.rs`'s own per-frame
  evaluate wait) were deliberately **not** touched this pass: fixing them safely means changing a
  documented cross-file invariant ("nothing is in flight when a feature is destroyed"), not
  swapping a timeout value, and that's a bigger design decision than this pass was scoped for.
  New: `crates/layer/src/breadcrumbs.rs`, a small always-on ring of the last 64 pipeline-stage
  markers on the game's present thread (`capture::run` entry, every bounded fence wait), dumped to
  `nf-layer.log` only when one of those fence waits actually times out -- so a real stall is
  diagnosable from the log afterward instead of just "the game stopped responding". Idea from PR
  #22 against DLSS5VKLayer (bmitch87), commits `4aa730c0` and `0b41c98c`; see ATTRIBUTION.md.

## 0.1.85 — 2026-09-22

- **Every fence wait the layer can hit on the game's own present thread is now bounded (5s),
  instead of passing `u64::MAX`.** A lost device already returns `VK_ERROR_DEVICE_LOST` from an
  unbounded wait rather than hanging, so this never guarded against that; it guarded against a
  driver that stalls *without* losing the device, where the wait simply never returns, the game's
  present thread parks, and nothing gets logged because there is no result for anything to see.
  Seven call sites across `capture.rs` and `composition/gpu.rs` (the compose dispatches, their
  async-slot reuse waits, and the rare pipeline/direct-capture rebuild-on-resize drains) are
  affected; every one already had a safe fail-open return for an ordinary Vulkan error, so a
  timeout now takes that exact same path instead of blocking forever, and is logged once by site
  name if it ever actually happens. Prompted by reading PR #22 against DLSS5VKLayer (bmitch87),
  which documents the identical failure mode and fixes it the same way; a real occurrence here
  would be the first solid lead on why compositing during GTA V's loading screens has stalled the
  game in the past (`docs/UPSTREAM_PARITY.md`, "Not done yet") -- not confirmed as the cause, but
  no longer silently unrecoverable if it is.

## 0.1.84 — 2026-09-22

- **Debug views work in GTA V (and any other game that blits into its swapchain).** They used to
  be silently ignored there, gated behind a fallback path that only ever served games with no
  blit step -- the exact case GTA V isn't. All six now run through the same GPU pipeline compare
  views already use, so they get colour trust and ratio smoothing too, not just the classic
  formula. Two new views ported from upstream: colour trust's engagement (green passes whole, red
  held back) and the colour before that bound is applied, for comparing frame by frame -- plus a
  new "Debug view 5 amplification" slider (Debug tab) to make a subtle difference easier to see.

## 0.1.83 — 2026-09-21

- **Frame generation now adds frames.** "Model every Nth frame" (Model tab; header v6): at 2 the
  model runs on every other presented frame and the frames between reuse its last answer (with the
  ghost guard). With DLSS Frame Generation on in GTA V at 1440p: about 54 presented frames per
  second against 42.
- **Multipass keeps its precision.** Chains of passes go through 16-bit working images instead of
  8-bit ones between passes (falls back to 8-bit if the model refuses them).
- **32-bit games.** A 32-bit layer ships alongside the 64-bit one (`VK_LAYER_neuralforge_neural_32`,
  same `NEURAL_FORGE_ENABLE=1`), for frames up to 3840x2160.
- The launch-option builder no longer offers a DMA-BUF switch that did nothing.

## 0.1.82 — 2026-09-21

- A 0.1.81 layer refused every answer from an older helper (which does not report the size it
  answered), silently switching the effect off until the helper was updated. A helper that does
  not report is trusted again; a reported size that does not match is still refused.

## 0.1.81 — 2026-09-21

- **System Wine works as a runner.** With `runner_type=wine`, `neural-forge-cli setup` (and every
  helper start) prepares the managed prefix: DXVK's `dxgi.dll` and DXVK-NVAPI's `nvapi64.dll`
  from your binaries folder, an installed Proton, or SHA256-pinned DXVK 3.1 / DXVK-NVAPI 0.9.2
  downloads (`NEURAL_FORGE_AUTO_DOWNLOAD=0` to forbid), plus `dxvk.conf` with your GPU's IDs.
  Verified end to end under Wine 10. `doctor` checks the prefix's DLLs.
- **Answers are checked against the frame they are for.** The helper echoes the size it answered
  and the layer refuses a mismatched answer (another swapchain's, or from before a resize).

## 0.1.80 — 2026-09-21

Composition controls from upstream (section 9 of the parity work), each tested on a real GPU.

- **Compare views.** Side by side (letterboxed, zoom 1-2) or a wipe with a movable split, and swap.
  Both halves are the same frame, so this works in GTA V. Debug tab.
- **Colour trust** (default 2) bounds how far the model may shift a pixel's colour: edge fringing
  is shortened, never reversed. **Ratio smoothing** (default 100%) takes the relighting from a
  five-pixel neighbourhood, removing speckle. Composition tab.
- **Transfer modes** for a model working below 100%: classic, matched residual (default) and
  native + edit (sharpest text and edges). Classic rings at edges; the other two do not. Identical
  at 100%.
- **White meter.** With White point source set to Measured, the proxy is normalised by the frame's
  own measured white, so dark scenes reach the model well exposed. (Measured used to take the
  manual slider's value.) `shmctl status` shows the reading.
- **Frame hold.** Keeps working on one captured frame, so a settings change is judged against the
  same picture.
- **Highlights.** The composition now compares the model's answer with the frame encoded the same
  way the model saw it; comparing with the raw frame dimmed every highlight above the knee.
- **Settings survive.** Saved settings are re-applied whenever the shared memory was re-created by
  the game or the helper (a game started first, or an upgrade); they used to reset to defaults.
- The Game row shows the game's executable name while its frames are moving.
- The shared-memory header is version 5; run matching layer, helper and app.

## 0.1.79 — 2026-09-21

- **The app follows changes made elsewhere.** Every setting row updates within a second when a
  value is changed with `neural-forge-cli shmctl`, a loaded profile, Reset or another window; no
  more "restart Neural Forge to see it".
- **Per-pass settings.** A dialog (Model tab, Per-pass settings) lets each pass of the model
  override any Model value; overrides are saved (`set_pass_<n>_*` in `config.ini`).
- **Honest status.** Helper running / not running and the game's active / idle / not attached
  come from live heartbeats (a killed helper or closed game used to keep showing as running);
  the helper's reason is shown, and a version mismatch is called out. A button opens the helper
  log.
- **Upstream ranges.** Preset 0-15, intensity and local strengths 0-4, detail strength 0-4,
  highlight guard 1-30, compare zoom 1-2; model resolution is a percentage (25-100). New rows:
  rebuild spacing and ghost guard. The supersampling filter row is disabled (model resolution
  cannot exceed 100%).
- **`neural-forge-cli uninstall --purge`** also removes the config, imported DLLs, managed
  prefix, logs and `/tmp/neural-forge-$UID`.
- README: environment variable, CLI, file and troubleshooting reference;
  `docs/UPSTREAM_PARITY.md` records what was and was not carried over from upstream 0.3.1-1.

## 0.1.78 — 2026-09-21

Upstream parity (DLSS5VKLayer 0.3.1-1) and live testing on GTA V Enhanced.

- **No more ghosting.** Each frame now gets its own answer: the layer waits (at most 250 ms)
  for the model's answer to the frame it captured and composites it onto that frame. The
  pipelined mode, which applied answers to later frames and laid pale copies of old edges and
  text over moving scenes, is available with `NEURAL_FORGE_PIPELINED=1`.
- **No more freezes on launch.** Composing while GTA was on its loading screens froze the game.
  The layer now engages only after 5 s of steady rendering and steps back out on loading
  screens (ordinary stutters do not switch the effect off).
- **Start order no longer matters.** Start the helper before or after the game, or restart it
  mid-game; a helper whose heartbeat has stopped is never waited on.
- **Tuning controls work.** Style, intensity and the local strengths are applied when the
  model's feature is built (writing them each frame did nothing); changing one rebuilds the
  feature after `rebuild_settle_ms`. `PerfQualityValue` is Balanced.
- **Multiple passes.** One model feature per pass, each with its own tuning; a pass the driver
  will not build holds the chain at what fits.
- **Any resolution.** The model raster is capped at 3840x2160 pixels and always even; a failed
  build is retried when the size changes instead of disabling the model for the session.
- **Colour.** The model's hue is only trusted where it reported light, removing blue, green
  and pink specks in dark areas (upstream's hue trust).
- **Hotkey.** evdev plus XInput2 raw keys, loaded at run time (no libX11 link);
  `NEURAL_FORGE_TOGGLE_KEY` and `NEURAL_FORGE_HOTKEY_BACKEND` overrides.
- **Robustness.** Inert on non-NVIDIA devices and on a duplicate layer copy; latches off on
  `VK_ERROR_DEVICE_LOST`; drains before freeing swapchain resources; releases the primary
  swapchain claim when capture setup fails; a capture or debug request can no longer switch
  the layer off. HDR and 10-bit swapchains present untouched (SDR 8-bit only for now).
- **Helper.** Wine's `OutputDebugString` exceptions no longer count as faults; faults are
  capped and logged with module offsets; the non-unwinding `_setjmp` is used; features below
  64x64 are refused; `NEURAL_FORGE_SKIP_NVAPI` is honoured.
- **Licensing.** `project_license` is AGPL-3.0-or-later; `third_party/` notices,
  `THIRD_PARTY_CRATES.md` and `LICENSE` ship in the AppImage; the README's clean-room claim now
  matches ATTRIBUTION.md.
- The shared-memory header is version 4 (adds `ghost_guard`); run the matching layer, helper
  and GUI together.

## 0.1.77 — 2026-09-21

- **Runtime identifiers renamed to `neural-forge`.** Environment variables are now
  `NEURAL_FORGE_*` (the old `NEURALFORGE_*` spelling is still read as a fallback, by the
  layer, helper, GUI and CLI alike), the runtime dir is `/tmp/neural-forge-$UID`, config, data and
  state live in `neural-forge` directories, the install dir is `lib/neural-forge/`, the layer
  library is `libneural_forge_layer.so` and its manifest `neural_forge_layer.json`, and the log
  prefixes are `[neural-forge-layer]`/`[neural-forge-helper]`. The Vulkan layer name
  `VK_LAYER_neuralforge_neural` and the app ID are unchanged.
- **Automatic migration.** The GUI, every CLI command and `install` first rename the old
  `neuralforge` config/data/state directories (atomically, so the Wine prefix is moved, not
  copied; merged without overwriting if a new dir already exists) and rewrite recorded absolute
  paths (`config.ini`, `installation.json`, the installed manifest and `.desktop`, the Wine
  prefix registry and symlinks). A helper still running from the old layout is stopped first.
  Installing then removes the old `lib/neuralforge/` files, empty dirs and the old
  `VK_LAYER_neuralforge_neural.json` manifest.
- **Old layers keep working.** The old `/tmp/neuralforge-$UID` `shm.bin` and `shm.bin.owner` are
  hard-linked to the new ones, so a game that loaded an older layer still reaches the new helper.
- **Action needed:** the manifest now enables the layer with `NEURAL_FORGE_ENABLE=1` (the
  Vulkan loader honours only one variable). Update Steam launch options that still say
  `NEURALFORGE_ENABLE=1`; the GUI shows the new string. Restart games that were running during
  the upgrade.

## 0.1.76 — 2026-09-21

- **Rename to Neural Forge naming.** Repo, Cargo packages (`neural-forge-*`), executables
  (`neural-forge`, `neural-forge-cli`, `neural-forge-helper.exe`), the icon
  (`neural-forge.svg`) and the AppImage (`neural-forge-<version>-x86_64.AppImage`) now use
  hyphenated lowercase. Frozen on purpose: the app ID `io.github.labj1987.NeuralForge`
  (and its `.desktop`/appdata filenames), the layer `VK_LAYER_neuralforge_neural`, its
  manifest and `libneuralforge_layer.so` (under `lib/neuralforge/`), all `NEURALFORGE_*`
  variables, and the `neuralforge` config/data/state/`/tmp` paths. See CLAUDE.md
  "Naming convention".
- **Upgrading from an older install.** Installing this release removes the old
  `bin/neuralforge`, `bin/neuralforge-cli`, `neuralforge-helper.exe` and `neuralforge.svg`
  (only if unchanged since they were installed) and rewrites the desktop entry to launch
  `bin/neural-forge`. Helper lookup, stop and the layer's own-process exclusion accept
  both helper names. Anything of yours that launches the old `neuralforge` /
  `neuralforge-cli` path (shell aliases, symlinks, custom launchers) must be pointed at
  the new names. The release also publishes a `NeuralForge-<version>` copy of the AppImage
  so already-installed AppImages can still self-update by zsync.

## 0.1.75 — 2026-09-21

- **Synchronization fixes in the present path (likely relevant to the Xid 109 hangs).**
  The layer's capture/compose submissions no longer race the game's own rendering: the
  application's present wait semaphores are relayed through a wait-only batch on the
  presenting queue ahead of any layer work, and the real present waits on the layer's
  semaphore(s) instead. Render-tap source layouts are now tracked at
  `vkQueueSubmit`/`vkQueueSubmit2` time (recorded per command buffer, applied in
  submission order) rather than at recording time, so the barrier issued at present no
  longer uses a guessed `oldLayout`. A pass-through swapchain is only written to when it
  was actually created with `TRANSFER_DST`. Tap bookkeeping moved out of the per-device
  mutex (which present holds across fence waits) and the per-barrier logging was
  dropped. **Verified with unit tests and lavapipe only. This synchronization change,
  the encode and mode 2 are all still unverified on real hardware.**
- **Resource lifecycle and correctness.** The spawned helper is reaped (a helper that
  exited used to read as running forever as a zombie); the stop path checks the PID's
  command line before signaling its process group. The helper rejects zero, oversized,
  odd or unknown-format frame dimensions read from shared memory, and
  `FrameResources::new` frees everything it created on every early return (it used to
  leak VRAM on each failed retry). The shared-memory seqlock is now a real one (odd while
  writing) and `load64` no longer tears. Stopping the helper from the GUI no longer
  blocks the main thread. Installs record ownership as files land and remove files an
  older install shipped that the new one does not.
- The blocking round trip inside `vkQueuePresentKHR` is capped at one second; the hotkey
  poll runs at most every 50 ms and closes its X display; a shared and a mutable view of
  the mapped capture frame no longer coexist.
- **Packaging.** Design documents moved to `docs/`; committed SPIR-V is tied to its GLSL
  by a hash manifest checked in CI (`scripts/check_shaders.py`); `scripts/install.py`
  delegates to `neuralforge-cli` so there is a single install implementation; `once_cell`
  dropped; the release workflow runs the tests first; `appimagetool` is pinned to 1.9.1
  and checksum-verified; AppStream `<releases>` is generated from this changelog.
- The display name is now "Neural Forge" wherever it is shown to a person; internal
  identifiers are unchanged. Credits use the full name, the About dialog credits
  DLSS5VKLayer and states the license, and `ATTRIBUTION.md` now says AGPL-3.0 is
  required by upstream's own license.

## 0.1.74 — 2026-09-17

- **the layer was inert on real games, and now isn't.** Admission refused any
  swapchain whose create info carried a `pNext` chain or non-empty flags, left as a
  "validate extended creation semantics later" placeholder. Both games on the test rig
  hit it: DXVK and vkd3d-proton each attach an extension struct (sType 1000505007,
  newer than the headers this crate builds against). Admission was therefore always
  declined, the swapchain stayed pass-through, and GTA -- which renders straight into
  the swapchain image as a colour attachment rather than blitting into it -- offered no
  render source to tap either. The measured result was a layer that loaded, enabled
  itself, owned the session lease, reported healthy, tracked 793,394 barrier
  transitions and captured zero frames. Reading the frame at all needs TRANSFER_SRC on
  the swapchain, which needs admission. The chain is now walked and only structures
  that genuinely redefine the images are refused (format lists, device-group,
  full-screen-exclusive), with the same treatment for flags (protected, mutable-format,
  split-instance); anything unrecognised passes through untouched, because this module
  rewrites `image_usage` and nothing else. If the enlarged usage is rejected anyway,
  the application's own unmodified creation is retried once with `oldSwapchain`
  cleared, so admission can never cost a game its swapchain. Both 2560x1440 swapchains
  now report `pass_through=false`, on both backends.
- **Every silent "does nothing" now names itself.** Five paths used to skip compositing
  with no output at all -- a pass-through swapchain whose render source is missing or
  not in GENERAL, a swapchain that is not the session's primary claim, a presenting
  queue never seen through `vkGetDeviceQueue`, and a model the helper marked
  permanently unavailable. Each logs its reason once. This is what turned "the app does
  nothing" from a guess into a diagnosis.
- **The proxy encode is wired end to end** (`composition::encode_pass`, `encode.comp`):
  the scratch image gains STORAGE usage and a MUTABLE_FORMAT `R8G8B8A8_UNORM` view, the
  encode dispatches over it in place between the blit that fills it and the copy that
  downloads it, and the scratch is requested at every working scale including 1.0.
  `compose.comp` gains mode 2, the encoded-proxy ratio transfer: proxy and model are
  both in the encoded space, so their luminance quotient is dimensionless and only a
  broad relighting factor crosses the round trip -- which is why upstream needs no
  motion mask, and why the per-pixel mask that produced the shimmer is gone from that
  path. Mode 1 remains the fallback where the proxy cannot be encoded.
- **The encode verifies itself on real hardware.** The untouched frame and the
  GPU-encoded proxy sit in CPU memory at the same moment, so `compare_to_reference`
  checks the GPU's output against the exact arithmetic it should have performed and
  logs the max/mean delta, plus a one-shot line saying whether the encode dispatched at
  all. **Still unverified: no frame has yet been through the encode or mode 2 on real
  hardware.**
- **`scripts/rig-test.sh`**: builds both halves, deploys both atomically, forces the
  helper to launch from the installed path, runs the game, and reports fps, round-trip
  rate, timings, composition mode and any Xid -- read out of shared memory and the
  layer log rather than off a screen. Written after half the day's test rounds were
  wasted on the layer being hand-copied to the installed path while the helper ran from
  a stale AppImage.

## 0.1.70 — 2026-09-17

- **fix: real motion-vector device setup was NOT actually gated behind
  `NEURALFORGE_MVEC_HELPER`, and it hung the helper on real NVOF hardware.** v0.1.69
  claimed device creation was a no-op without the opt-in env var; it wasn't. Only the
  runtime `estimate_motion()` call checked the env var --
  `create_vulkan_context()`'s `find_flow_family()` probe, second-queue request, and
  `VkPhysicalDeviceOpticalFlowFeaturesNV`/`Synchronization2Features` chaining into
  `vkCreateDevice` ran unconditionally whenever the driver exposed an optical-flow
  queue, regardless of the env var. On real NVOF-capable hardware (confirmed live on
  an RTX 5070) this hung the helper silently after roughly a thousand frames with no
  error output, which -- because the layer calls the helper synchronously on every
  present, matching the upstream architecture this project adopted -- froze the game
  on the last composited frame at a crawl, whether the enhancement itself was toggled
  on or off. Never caught earlier because Wine (used for all pre-release testing of
  this feature) has no real NVOF-capable Vulkan driver and always reports the
  extension unavailable, so this exact code path never actually ran under test.
  Fixed in `crates/helper/src/main.rs` by gating `find_flow_family()` itself behind
  `NEURALFORGE_MVEC_HELPER`, so device creation is now genuinely byte-identical to
  pre-v0.1.69 behavior for anyone who hasn't opted in. See `docs/GHOSTING_PLAN.md` §4a.

## 0.1.69 — 2026-09-17

- **real motion vectors, built and cross-compiled, opt-in pending real-hardware
  validation.** New `crates/helper/src/optical_flow.rs`: `VK_NV_optical_flow` estimated
  between consecutive proxy frames, on the helper's own already-created device (never a
  private one, never touching the game process) -- the architecture DLSS5VKLayer's own
  AGPL-3.0 helper actually uses, confirmed by reading it directly. Scene cuts reset the
  session (CPU luma delta, independently reimplementing the same technique upstream's
  `DetectSceneCut` uses) instead of carrying a flow field across them. Feeds
  `frame::evaluate`'s existing `motion`/`reset_history` parameters, which have been wired
  and unused since before this module existed. **Correction (see v0.1.70 above): the
  claim below that device setup was fully gated behind the env var was wrong** --
  only the runtime estimation call was. Compiles clean (native and the real
  `x86_64-pc-windows-gnu` cross build, dev and release); 8 real unit tests pass under
  Wine; the actual `neuralforge-helper.exe`, run under Wine without a real NVIDIA GPU,
  starts cleanly and correctly falls back with zero effect on NGX -- which is exactly
  why Wine testing didn't catch the device-creation gap.

## 0.1.67 — 2026-09-17

- **`working_scale` is wired in, real: run the model at a fraction of the
  frame's resolution.** The earlier CPU-resample attempt (below) was measured too slow
  for the present thread and shelved; this is the GPU-blit version instead
  (`vkCmdBlitImage`, a hardware resize unit, sub-millisecond): `CapturePipeline` blits
  the captured frame down to the model's resolution before it crosses SHM as the
  proxy, and `composition::gpu` blits the helper's smaller answer back up before the
  existing, unmodified compose shader ever reads it. The full-resolution frame itself,
  and the compositor's motion-mask reference, are unaffected either way.
  `working_scale` above `1.0` (supersampling) is not wired into the compose side yet --
  only `<= 1.0` (downscaling the model's own work) runs end to end tonight. Measured
  live on the test machine with `working_scale=0.75`, a real GTA session: model evaluation
  resolution 2560x1440 → 1920x1080, helper eval time (p50) **26 ms → 11.3 ms** (~2.3x),
  no Xid/driver errors, no Vulkan validation errors, layer stayed mapped into the game
  process. 61 layer tests pass (two new ones added: a real-Vulkan integration test
  confirming the proxy actually shrinks and the pipeline still composites, and a
  compose-level test confirming the upscaled answer actually reaches the shader and an
  oversized answer is safely rejected rather than overflowing the staging buffer).
  Visual correctness (does the enhancement still look right at the blit-upscaled
  resolution) still needs a live look, same as every visual check this project has
  ever needed. Full account in `docs/GHOSTING_PLAN.md` §1c.

## 0.1.66 — 2026-09-16

- **step 1/step 4 investigation, no behavior change (superseded above).** Attempted to wire
  `working_scale` (run the model at a fraction of the frame's resolution) into
  `capture::run`'s hot path via a CPU resample. Built and tested a real, separable
  resize (`composition::downscale::resample_rgba8`, finally putting the project's
  existing but previously-dead Lanczos/Catmull-Rom/Mitchell-Netravali/Kaiser kernels to
  use) — measured at GTA's real resolution it costs 315-546 ms, far worse than the
  87 ms bug fixed earlier tonight, and unusable inline on the present thread. Not wired
  in; nothing new deployed. The real fix needs a GPU blit (`vkCmdBlitImage`) inserted
  into the capture and compose pipelines instead of a CPU resize — left for a session
  where live testing on real hardware is possible. Separately investigated re-enabling
  motion vectors (`optical_flow.rs`): confirmed the documented crash trigger is a
  *second Vulkan device created from within the game's own process during its
  swapchain transition*, not motion vectors themselves being unsafe — so the
  helper-side design in `docs/GHOSTING_PLAN.md` (compute flow in the separate Windows
  helper process, which already owns its own independent device) is the right target,
  now for a verified reason. Both findings, and the corrected plan, are in
  `docs/GHOSTING_PLAN.md`.

## 0.1.65 — 2026-09-16

- **ghosting mitigation and the plan for the real fix.** Live GTA testing on
  v0.1.64 confirmed the fps fix ("great performance", 120s) with the enhancement applied,
  and ghosting still present. Tightened `compose.comp`'s `carry_delta` motion mask
  (0.005..0.032 threshold, cubic falloff) — the best of three variants tried live against
  GTA's built-in benchmark ("closer to upstream"); a variant scaling the threshold by the
  model's own edit strength made the picture worse and was reverted. This is a band-aid:
  the ghost is structural (an answer computed ~26 ms ago re-applied onto frames that have
  since moved). `docs/GHOSTING_PLAN.md` records what upstream does instead — synchronous
  per-frame presentation, the model at ~0.75 scale, optical-flow motion vectors with
  history — and the proposed steps (wire `working_scale`, a synchronous "Quality" mode,
  an explicit `DLSSNR.Reset` policy, real motion vectors, and closing the layer-deploy
  gap where AppImage updates never refresh the installed layer `.so`).

## 0.1.63 — 2026-09-16


### Phase 2

- First real GTA sessions against this pipeline (see `docs/HARDWARE_VALIDATION.md`'s
  2026-09-16 entries, including the correction at the end of the first): real
  telemetry shows `EvaluateFeature` taking a consistent ~15-25ms/frame -- the model's
  own eval cost, not transport, dominates. Real ghosting during motion; its actual
  mechanism is the deliberate "re-present the held answer every frame" design in
  `capture::run` (one answer's delta re-applied across ~8-10 real frames at native
  rate), not the motion-vector default -- motion-vector estimation has been stubbed
  out in `shm.rs` since 2026-09-14 and never ran. The maintainer's read of the longer session was
  "input lag and stuttering". Phase 1's own "~10% of native" fps gate is not met and
  stays open; upstream is still not validly compared (every same-day attempt was
  either accidentally still NeuralForge or crashed before gameplay).
- A repeat GTA crash (`Xid 109 CTX_SWITCH_TIMEOUT` -> `Xid 119` GSP firmware
  timeout -> full-chip GPU reset required). First read as a purely external NVIDIA
  driver bug (it is a widely reported one -- see `README.md`'s "Known issues"), but a
  real NeuralForge bug that could plausibly produce exactly this was then found and
  fixed in v0.1.61 (the render-tap source-image leak below), and a ~20-minute session
  on the fix ran clean. Treat the external-bug theory as unproven, not established.

## 0.1.60 — 2026-09-16


### Phase 6

- Migrated off the deprecated `AdwViewSwitcherTitle`/`AdwViewSwitcherBar` pairing to
  `AdwViewSwitcher` + `AdwToolbarView` + `AdwBreakpoint`, now that CI's real
  libadwaita version (1.5.0, confirmed against a real CI run's own build log) is
  past the v1.4 this needs -- closes the "Deliberately not done" item in `CLAUDE.md`.
  A real screenshot caught the first pass shipping a genuine layout bug (all six tab
  labels truncated to one character at the app's own natural window size); fixed by
  raising the breakpoint threshold, re-verified both states with real screenshots. See
  `docs/HARDWARE_VALIDATION.md`'s 2026-09-16 entry for the full detail.
- Fixed a stale GUI label: "Estimate motion vectors" said "On by default", the real
  default is off (`mvec_enabled=0`), matching `docs/PHASE1.md`'s documented baseline.

### Phase 4

- Investigated DMA-BUF transport (see `docs/DMABUF_TRANSPORT_DESIGN.md`): real hardware
  evidence (the test machine, RTX 5070, driver 615.71.09) that a Wine-hosted Windows guest's
  `vkGetMemoryWin32HandleKHR` handle cannot be converted to a real Unix fd via Wine's
  own `wine_server_handle_to_fd` -- a well-formed `STATUS_OBJECT_TYPE_MISMATCH`, not a
  crash or a wrong-signature guess. This blocks the specific mechanism the protocol's
  already-reserved `proxy_pid`/`proxy_fd`/`answer_pid`/`answer_fd` fields imply, on a
  real Wine/NVIDIA-driver constraint, not a gap in this project's own code. No
  production code changed; `crates/helper/examples/dmabuf_probe.rs` (the diagnostic
  that found this) is kept for whatever's tried next.
- Investigated the reverse direction too (layer exports a dma-buf fd, helper opens it
  via `Z:\proc\<pid>\fd\<fd>`): also blocked, but for a different, more fundamental
  reason confirmed independent of Wine -- dma-buf fds are anon-inode-backed and Linux
  does not support re-opening one via `/proc/<pid>/fd/<N>` from any process (`ENXIO`),
  confirmed with a plain, non-Wine `cat`/`os.open()` before Wine was ever blamed. Both
  directions this document considered are now empirically closed, not just judged
  unlikely; a working transport would need real `SCM_RIGHTS` fd-passing over a Unix
  socket instead. No production code changed; `crates/layer/examples/dmabuf_export_probe.rs`
  and `crates/helper/examples/dmabuf_import_probe.rs` (the diagnostics that found this)
  are kept alongside `dmabuf_probe.rs`.
- Investigated the "skip Wine with a native Linux NGX helper" idea named as this
  project's longer-term direction (see `docs/NATIVE_NGX_HELPER_DESIGN.md`): NVIDIA does ship
  a genuine native Linux NGX runtime (`libnvidia-ngx.so.1`) that boots cleanly on real
  hardware with no caller-identity workaround needed, but no native Linux
  implementation of this project's target feature (DLSS 5 Neural Rendering,
  `NVSDK_NGX_Feature_Reserved18`) exists anywhere -- confirmed reserved/unallocated in
  NVIDIA's own current public SDK header, and the identical, well-known
  `FAIL_UNABLE_TO_INITIALIZE_FEATURE` result this project already recognized from the
  Windows side came back from the real native library too. A control experiment against
  a genuinely public feature (Super Resolution) confirmed this machine has no NGX
  snippet installed for anything, and a follow-up attempt to point Core at NVIDIA's own
  official redistributable Super Resolution `.so` via the documented `__NGX_CONF_FILE`
  mechanism didn't change the result either -- Core needs more than a file in the right
  directory to load a feature, not fully reverse-engineered this session. No production
  code changed; `crates/layer/examples/native_ngx_probe.rs` (the diagnostic that found
  this, including a small native `sigsetjmp`/`siglongjmp` signal guard, this project's
  Linux-native counterpart to the Windows helper's VEH-based one) is kept in the repo.

## 0.1.59 — 2026-09-15


### Phase 3

- Add protocol v3 (see `docs/PROTOCOL_V3_DESIGN.md`): a second, fully independent
  request/response wire slot, so the layer can have a captured frame already sent to
  the helper instead of idling a single wire slot while the previous answer is still
  pending. `CapturePipeline`/`DirectCapture` on the layer side and `FrameResources` on
  the helper side both become slot-indexed (one dedicated GPU resource set per wire
  slot); the single NGX feature/model stays deliberately serialized across both slots
  rather than betting on undocumented concurrent-evaluate safety for a
  reverse-engineered feature. Validated on the test machine: `cargo test` (48/48, including
  a new test proving the two slots are fully independent), Khronos validation +
  synchronization validation (no new warnings versus the pre-v3 commit),
  `scripts/smoke-test.sh`, and a real running helper answering both slots correctly
  when triggered concurrently, repeatedly, in well under a second total. GTA fps
  against this change is not measured as part of this work.

## 0.1.58 — 2026-09-15


### Phase 6

- Add a Telemetry group to the Status tab: model/game/frame-rate rows and a live
  sparkline (last 5s of layer/helper-round-trip/model-eval time), all from fields
  already on `ShmHeader` -- no layer/Vulkan changes.

## 0.1.57 — 2026-09-15


### Phase 6

- First-run flow: with `nvngx_dlssnr.dll` missing, the window now opens directly on
  Setup (instead of Model) with a dismissible banner explaining why, rather than a
  silently fail-open app that never says why neural rendering isn't doing anything.
- Refresh `screenshots/` for the new Setup tab and update the README screenshot table
  and AppStream metainfo to match.

## 0.1.56 — 2026-09-15


### Phase 6

- Fix a real CI-only flake in `run_never_blocks_on_a_slow_helper_and_eventually_composites`:
  a fixed per-call timing ceiling (tuned against local/real-hardware timing) failed
  three times running on GitHub's shared runners, once on a call nearly *double* the
  helper's own simulated delay -- not evidence of a real blocking regression, just
  scheduler/software-rasterizer jitter this infra has and this machine doesn't. Now
  judges the pattern across the whole loop (few calls near the delay is noise, most
  of them is the real regression) instead of any single sample.
- Add a screenshot and the current release entry to the AppStream metainfo.
- Port `scripts/install.py`'s install/uninstall to Rust
  (`neuralforge_supervisor::install`; `neuralforge-cli install --appdir DIR` /
  `uninstall`) -- same hash-tracked, symlink-refusing, atomic-rename installer and
  `installation.json` record, confirmed to interoperate with `install.py` itself in
  both directions against a real `build-appimage.sh` output, not just a fixture.
  Runner discovery (Proton/Wine) moved from the CLI crate into
  `neuralforge-supervisor` so the GUI can reuse it too.
- Add the Setup tab: per-file NGX binaries status, a compatibility-tool picker, an
  "Install for Steam games" button (sourced from `$APPDIR` when running as an
  AppImage), and a Steam launch-option generator (target exe + DMA-BUF toggle -> the
  exact `NEURALFORGE_ENABLE=1 ... %command%` string, with a copy button).

## 0.1.55 — 2026-09-15


### Phase 1

- Rename the application and GitHub repository to NeuralForge; update binaries,
  Vulkan identity, private environment variables, paths, desktop metadata and releases.
- Isolate process ownership and add explicit game targeting; preserve upstream installs.
- Add safe installation/removal and identity-checked legacy manifest archival.
- Keep the host-transport GTA baseline; document benchmarks before later optimizations.
- Validate the host-SHM/full-model path at 2560x1440 on the RTX 5070: swapchain
  transfer usage is admitted only after capability checks, private device resources
  are released before device destruction, and present semaphores are image-scoped.
  The longer Vulkan and synchronization-validation smoke runs completed without
  validation errors. This is a correctness gate, not a GTA performance claim.
- Verify the target-process filter on the RTX 5070 with a real Vulkan test process:
  an `explorer.exe` name is excluded without advancing helper frames, while an
  explicitly targeted `GTA5_Enhanced.exe` name acquires the lease and advances them.
- Add pipeline timing telemetry and record the first GTA comparison gate: the upstream
  layer processed 4,540 frames in 61.5 seconds, while NeuralForge safely passed GTA
  through because its surface exposes `TRANSFER_DST | COLOR_ATTACHMENT`, not the
  `TRANSFER_SRC` usage required for legal capture. This is not a performance comparison.
- Add `scripts/bench.sh`, the repeatable native/upstream/neuralforge benchmark
  driver Phase 1 still needs run for real; it restarts Steam per mode and waits for a
  human to confirm the saved route before timing. Investigated the eleven Vulkan
  validation warnings Phase 1 flagged as outstanding; could not reproduce them on this
  machine's current validation-layer version under `vkcube`, so left unresolved rather
  than guessed at.

### Phase 2

- Implement the non-blocking two-slot capture pipeline (`docs/ASYNC_CAPTURE_DESIGN.md`):
  `run`'s present-hook capture submission no longer blocks on its own GPU fence --
  only a resize/queue-family change still takes a real (bounded to that rare event)
  wait. Validated on the RTX 5070 by running the layer crate's own test suite
  directly against the real driver with Khronos validation and synchronization
  validation active: 45/45 tests pass, zero synchronization hazards. Add
  `NEURALFORGE_HELPER_DELAY_MS` (test-only) to simulate a slow helper for this kind
  of validation. GTA fps has not yet been measured against this change -- `vkcube`
  cannot exercise the render tap at all (see `docs/HARDWARE_VALIDATION.md`), so this still
  needs a real session before Phase 2 can be called done.

### Phase 6

- Release Cargo profile: `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`,
  `strip = true`. Measured on `libneuralforge_layer.so`: 1,774,464 -> 1,184,760 bytes
  (~33% smaller); full test suite still green.
- Add `ShmHeader::reset_persisted_settings` (`neuralforge-cli shmctl reset`, and a
  "Reset…" button on the GUI's Status tab): resets every user-tunable setting to its
  default while preserving the live helper/layer session -- seq words, status
  counters, DMA-BUF transport fields, HDR detection, motion-vector validity, the
  free-text reason/name fields. Upstream shipped a real bug here (PR #16), wiping the
  live session out from under a running process on every settings reset; a test
  (`reset_persisted_settings_changes_settings_but_preserves_the_live_session`) guards
  against reintroducing it.
- Add named settings profiles: `neuralforge-cli profile <list|save|load|delete>` and a
  "Save current as" / "Load profile" pair on the GUI's Status tab. Profiles are
  `[name]` sections of the same `set_<field>=<value>` lines `config.ini` itself
  stores, kept in their own `profiles.ini` so the flat, upstream-compatible
  `config.ini` format is untouched. `load` applies to the live session and re-snapshots
  the full setting set into `config.ini` so it survives a reboot too, the same pattern
  `reset_persisted_settings` already established.
- Move `HANDOFF_2026-09-12.md` into `docs/history/` alongside the other pre-rename
  archival record; trim `README.md` to what it does, requirements, install, usage,
  status, building and legal -- raw measurement evidence stays in
  `docs/HARDWARE_VALIDATION.md`.

### Phase 3

- Add device-extension injection (`NeuralForgeInstanceHooks::create_device`,
  see `docs/EXTERNAL_MEMORY_HOST_DESIGN.md`): adds `VK_EXT_external_memory_host` to the
  game's own `vkCreateDevice` call when the physical device supports it and the app
  hasn't already requested it, the precondition Phase 3's zero-copy capture path
  needs. Falls back to the framework's default, unmodified path whenever there's
  nothing safe to add, and retries with the original request if the extended one is
  refused. Validated on the RTX 5070 at both 1280x720 and GTA's real 2560x1440 under
  Khronos validation + synchronization validation: injection confirmed active, zero
  hazards, no regression. The actual host-memory import this unblocks is not wired up
  yet -- this commit only adds the mechanism for getting the extension enabled.
- Implement the actual zero-copy import (`DirectCapture`, see
  `docs/EXTERNAL_MEMORY_HOST_DESIGN.md`): a capture's `vkCmdCopyImageToBuffer` now writes
  straight into the SHM proxy region when the device extension is available, no
  staging buffer. A new test that checks captured bytes are exactly correct (not just
  "didn't crash") found two real bugs on its first real-hardware run: a missing
  `VkExternalMemoryBufferCreateInfo` on the buffer, and a misaligned allocation size --
  neither caught by this project's local software Vulkan ICD. Both fixed; the test now
  passes on both, on the test machine under full synchronization validation. GTA fps still
  unmeasured -- the real payoff of this phase needs a live session.
- Add the helper-side half of the zero-copy import (`FrameResources::imported_proxy`/
  `imported_answer`, see `docs/EXTERNAL_MEMORY_HOST_DESIGN.md`): `EvaluateFeature`'s
  Color/Output now read from and write to the live SHM regions directly when the
  device extension is available, no staging-buffer copy either direction. Confirmed
  live on the test machine via a new `trigger_helper_roundtrip` tool that drives a real
  request/response round trip with no game involved.
- **Fixed two real, live bugs found only after everything above had already validated
  clean** (see `docs/HARDWARE_VALIDATION.md`'s own account): real undefined behavior in the
  device-extension-injection hook (`slice::from_raw_parts` on a pointer that's
  legitimately null when zero extensions are requested -- every earlier release-mode
  `vkcube` validation run this session had this same UB and simply never visibly
  crashed), and a real crash from `vk::ExtExternalMemoryHostFn::load(...)` panicking
  instead of failing open when a function doesn't resolve. Neither was caught by
  Vulkan validation layers or `cargo test` -- only `scripts/smoke-test.sh`'s
  debug-mode UB checker and a live `vkcube` crash surfaced them.

> Historical record: pre-NeuralForge names and deployment instructions below are
> archival, not current instructions. Do not remove or modify upstream installations.
> See docs/PHASE1.md for current paths, safety constraints and the benchmark plan.

## 0.1.30 — 2026-09-11

- **Fixed the AppImage update mechanism itself** — reported live: "I cannot update
  dlssnr using Gear Lever" (its own "check for updates" ran but reported nothing
  newer, despite this exact release existing). `build-appimage.sh` embedded
  `gh-releases-zsync|labj1987|Dlssnr|latest|...` (capital `D`) as the update-check
  info, but the real repository is `labj1987/dlssnr` (lowercase). GitHub's own
  API/web redirects resolve the case mismatch fine (confirmed directly), but Gear
  Lever's own update client apparently does not — matching the exact real-world
  symptom reported, not a hypothetical. Fixed to match the repo's real casing
  exactly, rather than relying on any client redirecting a mismatch correctly.
  Also gave `zsyncmake` a real, absolute `-u <url>` (this exact release's GitHub
  download URL) instead of letting it default to a bare relative filename in the
  `.zsync` sidecar's own internal "URL:" header — a second, separate piece of
  update metadata from `UPDATE_INFORMATION` above, used by whatever client
  actually downloads the new bytes once an update is found.
- **Separate, real mistake found and corrected the same session**: every AppImage
  rebuild from v0.1.24 through v0.1.29 was manually deployed to
  `~/AppImages/dlssnr.appimage` on the test machine — a plain, unversioned file, *not*
  the one Gear Lever actually integrates and manages
  (`~/AppImages/dlssnr.appimage_0_1_25.appimage`, confirmed via its own `.desktop`
  launcher entry). The two are completely independent files (different inodes);
  none of those GUI/CLI-level fixes (the console-window fix, the orphaned-helper
  `stop()` fix) ever reached the copy the user's desktop icon actually launches.
  The game's own real rendering fixes were unaffected by this mistake — those load
  the Vulkan layer `.so` directly from a separate, already-correct path.

## 0.1.29 — 2026-09-11

- **Fixes a real bug in 0.1.28's own fix, caught testing it on the test machine before
  trusting it**: `stop()`'s new `wineserver -k` call used `paths::prefix_dir()`
  directly as `WINEPREFIX`, but for `runner_type = "proton"` that's not the real
  prefix Wine itself uses — Proton's own launch script internally re-derives and
  uses `STEAM_COMPAT_DATA_PATH/pfx`. Confirmed directly against the exact orphaned
  process 0.1.28 was meant to clean up: `wineserver -k` with the bare prefix dir
  exits `1` and kills nothing; with `/pfx` appended, exits `0` and actually works.
  New `real_wineprefix` (a pure function, 2 new tests) computes the correct value
  per runner type — plain Wine has no such nesting and is unaffected.

## 0.1.28 — 2026-09-11

- **Fixed a real bug found while investigating "GTA V Enhanced has no effect and no
  performance cost"**: `dlssnr_supervisor::stop()`'s process-group kill could report
  success while the actual Wine-hosted `dlssnr_helper.exe` survived anyway, once
  wineserver took it over — Wine's own internal process management doesn't reliably
  stay inside the original `setsid()` process group. Confirmed via a real orphaned
  helper left running after a `stop()`/`start()` cycle on the test machine: it kept
  writing to the same live SHM mapping as the newly-started helper, silently
  corrupting shared state (`helper_state` flapping between two independent writers,
  with no crash or error anywhere pointing at the real cause). `stop()` now also
  runs `wineserver -k` against the exact configured prefix afterward (best-effort,
  same recovery this project's own manual testing has used by hand every time this
  exact symptom came up) — closes the gap so a routine stop/restart no longer needs
  a human to notice and clean up the orphan by hand. New `wineserver_binary` helper
  (4 new tests) resolves the real wineserver binary next to whatever Proton build is
  configured.
- Fixed a real, confirmed-intermittent (not hypothetical) test race:
  `paths::tests::finds_a_real_steam_install_under_xdg_data_home` and
  `returns_none_when_no_candidate_exists` both mutated the process-wide
  `XDG_DATA_HOME` env var with no synchronization — Rust's default parallel test
  harness let them race for real (failed ~1 run in 3 under `cargo test`'s
  workspace-wide scheduling). Added a shared lock; 5/5 clean runs confirmed after.

## 0.1.27 — 2026-09-11

- **Hid the pointless console window `dlssnr_helper.exe` popped up on every real
  launch**, reported live: "it doesn't do anything." A plain Rust binary links as a
  CONSOLE-subsystem PE by default, so Wine allocates and shows one at startup even
  though this helper never had anything worth reading in it — real deployments
  always set `DLSSNR_LOG`, so its `Stderr` fallback is already unreachable in
  practice. Added `#![windows_subsystem = "windows"]` to `crates/helper/src/main.rs`
  — confirmed via `file` that the rebuilt binary now links `(GUI)` instead of
  `(console)`, matching upstream's own compiled helper's subsystem type.

## 0.1.26 — 2026-09-11

- **Fixed a real red/blue channel swap affecting every real game session**,
  reported live as "flickering... doesn't look like the game" while running
  GTA San Andreas with DLSS 5 NR on. Root cause: `vkCmdCopyImageToBuffer`/
  `vkCmdCopyBufferToImage` are raw, format-preserving byte copies — they never
  reorder channels — but this project's own code (`swapchain::proxy_format_for`,
  the composition math in `composition/apply.rs` and `shaders/compose.comp`,
  and the debug PNG dump) all hardcoded an `R,G,B,A` byte order regardless of
  the swapchain's real format. This machine's real swapchain (and this game's)
  is `B8G8R8A8_UNORM` — confirmed via real `vkcube`/game testing, not
  hypothetical — so every captured/composited/presented byte had red and blue
  silently swapped, visible as a uniform blue tint across real captured
  frames. Fixed by threading a real `bgr_order: bool` (from
  `swapchain::is_bgr_order`, new) through the whole capture/composition
  pipeline — both the CPU path (`apply_rgba8`) and the GPU compute path
  (`compose.comp`, recompiled with a new `bgr_order` push constant) now read
  and write through the correct channel indices. A real, deliberately strict
  regression test (`bgr_order_produces_the_same_true_colors_as_rgb_order_on_swapped_bytes`)
  verifies the *true* colors this produces match an independently-computed
  RGB-order reference exactly, not just that the GPU and CPU paths agree with
  each other (which they could do while both being equally wrong).
- Corrected two doc comments in `composition/gpu.rs` that had asserted a
  buffer-mediated write-back is "correct regardless of the real image format" —
  true for size/layout compatibility, false for channel order, which is
  exactly what caused the bug above.
- **Fixed a second, unrelated real bug found while investigating the above**:
  the GUI's "Enabled" toggle (`ShmHeader::enabled`, read via
  `ShmHeader::neural_enabled()`) was never actually checked by the capture
  path at all — turning it off in the GUI had no effect on anything. Now
  gates `capture::run` the same way `apply_model` already does.
- The NGX model's own `DLSSNR.Color`/`.Output` Vulkan resources
  (`crates/helper/src/frame.rs`) are still hardcoded `R8G8B8A8_UNORM`
  regardless of the real captured format — a real, separate, deferred gap:
  the model itself may still receive/produce mislabeled color data on a BGR
  swapchain, independent of the fix above (which corrects what the *layer*
  captures, composites, and presents). Not yet fixed; see CLAUDE.md.

## 0.1.25 — 2026-09-11

- **Real DLSS 5 Neural Rendering works again, end to end, for the first time since
  the app-removal/reinstall that broke it.** A real `vkcube` run on the test machine
  showed `model_up=1`, `helper_frames=128` over a 10-second run, real
  `VULKAN_CreateFeature(18) -> 0x1`, and `EvaluateFeature -> 0x1` on essentially
  every frame. Two separate real bugs were found and fixed to get here — see
  CLAUDE.md's updated NGX section for the full writeup.
- **Fixed the `0xbad00002` (`FAIL_PLATFORM_ERROR`) NGX blocker.** A real
  side-by-side comparison against upstream's own compiled helper (recovered from its
  official GitHub release, `bmitch87/DLSS5VKLayer` `0.2.6-1`) showed upstream hits
  the identical rejection from Core's own allocator in this exact environment, and
  recovers with a self-implemented, in-process `NVSDK_NGX_Parameter` object instead
  of the DLL's own `AllocateParameters`. New `crates/helper/src/selfparam.rs`
  implements the same recovery: a real `NVSDK_NGX_Parameter`-shaped vtable object
  backed by a plain `HashMap`, used whenever the DLL's own allocator fails or isn't
  exported. Also removed an unproven `NVSDK_NGX_VULKAN_Init_ProjectID` call added
  earlier the same day — real testing showed it wasn't the cause of anything.
- **Fixed a second, separate, pre-existing bug found while verifying the first
  fix**: `capture::run`'s first line checked `shm.composition_settings()`, which
  only reads through an already-open SHM mapping — but nothing opens the mapping
  until *later* in the same function, gated behind that same check. On a brand-new
  process the mapping was never open, so the function always bailed out before ever
  capturing a single frame, on every present call, silently. Fixed by calling
  `shm.open()` (already idempotent) unconditionally as the function's first line.
- Fixed a related logging bug: the layer's per-frame log-flush throttle meant a
  `vkcube` process killed by `timeout`'s default `SIGTERM` lost every buffered log
  line since the last flush, including one-time startup milestones. Added explicit
  `logging::flush()` calls after device/swapchain creation (one-time events, not the
  per-frame hot path the throttle protects).
- Full workspace test suite stays green throughout (33 layer tests, full helper/
  supervisor/protocol suites).

## 0.1.24 — 2026-09-11

- **Real progress on the NGX `FAIL_PLATFORM_ERROR` (`0xbad00002`) blocker documented
  in `HANDOFF_NGX_PLATFORM_ERROR.md`**, though the underlying rejection itself is
  still not resolved. Removed the `NVSDK_NGX_VULKAN_Init_ProjectID` call added late
  in 0.1.23's session: upstream's own reverse-engineered notes show the only
  *proven* ProjectID-based init route is `NVSDK_NGX_D3D12_Init_with_ProjectID`
  against a dedicated D3D12 device — a different API family than this helper's
  Vulkan device — and the Vulkan-exports route this helper actually used was never
  exercised by upstream at all, just present as an export. A real bisection on
  the test machine this session tested and ruled out the leading theory that this failed
  call was "poisoning" every later NGX call in the process: with the call removed
  entirely, `AllocateParameters` still returns the identical `0xbad00002`.
- **Real discovery, not a guess**: `nvngx_dlssnr.dll`'s (the "snippet") own
  `NVSDK_NGX_VULKAN_*` exports are PE forwarders straight into `nvngx.dll` (Core) —
  confirmed by deliberately keeping Core unloaded and observing
  `NVSDK_NGX_VULKAN_AllocateParameters` fail to resolve via `GetProcAddress` on the
  snippet either, with the identical wording already seen earlier in this
  investigation when `nvngx.dll` was genuinely missing from the machine. This means
  there was never a real "prefer snippet vs. prefer Core" choice for this call
  family — both always run the exact same Core code. The `0xbad00002` is a real
  rejection from Core's own NGX runtime, reproduced identically against both a
  freshly-recreated Wine prefix and the real, untouched, previously-working
  GTA San Andreas Proton prefix — ruling out an environment/prefix cause.
  `crates/helper/src/ngx.rs` now documents this clearly so it isn't re-investigated
  from scratch.
- Fixed a real incident this session: a manual diagnostic run against the game's own
  prefix (intended read-only) used a different Proton build than that prefix was
  actually associated with, triggering Wine's automatic version-upgrade path and
  leaving a stale `wineserver` holding the prefix locked, which then blocked the
  game from launching normally through Steam. Root-caused and fixed by killing the
  orphaned `wineserver`/`winedevice.exe`/`xalia.exe` processes still bound to that
  prefix; the prefix's own registry rewrite that came with the version bump appears
  otherwise harmless (Wine's builtin-DLL regeneration preserves app-added keys), and
  the game was confirmed launching again afterward.
- Remaining real next steps for the NGX blocker, in priority order: recover
  upstream's real compiled C++ helper binary (still installed as a system package
  before this session, `apt-cache policy`/`.deb` cache may still have it) and run it
  side-by-side against the exact same prefix/game session for a real reference
  comparison; failing that, a real debugger (`winedbg`) attached at the point of the
  `AllocateParameters` call to see exactly which internal Core check rejects it.

## 0.1.23 — 2026-09-10

- **Fixed a real crash-on-start after a from-scratch reinstall** (found immediately
  after reinstalling on the test machine following the full-removal test): `start()`
  passes `paths::prefix_dir()` to Proton as both `WINEPREFIX` and
  `STEAM_COMPAT_DATA_PATH`, but nothing ever created that directory -- invisible on
  every normal run (Proton creates everything *inside* it on first successful init,
  so it's already there afterward), but fatal the moment it doesn't exist yet:
  Proton's own `setup_prefix()` fails opening `pfx.lock` with a `FileNotFoundError`,
  and the helper never starts. Fixed in two places for robustness: `start()` itself
  now creates the directory directly before building the runner's environment, and
  `paths::ensure_dirs()` (already responsible for config/data/state/binaries) now
  includes it too.

## 0.1.22 — 2026-09-10

- **The real architectural fix for the low-FPS problem, not another instrumentation
  pass.** Removing this project's layer entirely and re-testing confirmed the game
  itself and the GPU are completely healthy (99% GPU utilization, normal framerate,
  real clocks/power draw) -- the true cause was `capture::run` (the old function,
  renamed `run_sync` and now used only for `debug_view`/`capture_request`) blocking
  every single `vkQueuePresentKHR` call on a full helper round trip (real per-frame
  cost on the test machine: ~100-150ms, a cross-process, Wine-hosted IPC call that can
  never be as fast as native in-process DLSS), capping the game's own presentation
  rate at the round trip's rate no matter how cheap the actual GPU work involved
  actually was.
- Rewrote the hot path (`capture::run`) as a real pipeline: captures and sends a new
  frame only when no round trip is already in flight
  (`ShmClient::has_pending_request`), polls any in-flight one without ever blocking
  (`ShmClient::begin_async_request`/`poll_async_request`, new), and applies whatever
  answer arrives to whichever frame happens to be current at that moment via the
  existing `dispatch_into_image_async` fast path. Every frame that isn't a capture or
  a fresh-answer frame (the large majority, once the pipeline is running) touches
  `image` not at all and returns immediately. Explicit, deliberate tradeoff (per
  the maintainer's own prior authorization, "do it if it gives us the most frames when NR is
  on"): NR visibly updates at whatever rate the round trip achieves, not every
  frame, and can be composited against a slightly newer frame than the one it was
  computed from -- a real quality cost, in exchange for the game's own rendering and
  presentation no longer being held hostage by a cross-process round trip on every
  single frame.
- Fixed a real, independently-necessary Vulkan layout bug this redesign exposed:
  `composition::gpu::GpuCompose`'s `record_copy_into_image` assumed its target image
  was already `TRANSFER_DST_OPTIMAL`, true only because the old code always ran a
  full capture (which left it there as a side effect) immediately before compositing
  in the same frame. Now that captures and composites can land on different frames
  entirely, that assumption no longer held. Fixed by having the function manage its
  own `PRESENT_SRC_KHR -> TRANSFER_DST_OPTIMAL -> PRESENT_SRC_KHR` round trip
  unconditionally, matching the same state any real swapchain image is already
  guaranteed to be in.
- New tests: `ShmClient`'s non-blocking request API (answers-in-time and
  times-out-without-blocking cases), and a real end-to-end
  `capture::run_never_blocks_on_a_slow_helper_and_eventually_composites` test against
  a live (if software) Vulkan device with a deliberately slow fake helper -- asserts
  every individual `run()` call stays fast regardless, and that a real composited
  result still eventually lands. 33/33 layer tests pass; full workspace build and
  test suite clean.

## 0.1.21 — 2026-09-10

- **Root-caused the remaining ~350ms/frame stall to the hardware level on
  the test machine.** 0.1.20's completed timing breakdown (stage1 ~5ms, snapshot ~78ms,
  write_proxy ~68ms, roundtrip ~128ms, compose ~72ms, all summing correctly to the
  ~355ms total) showed every full-frame-sized (33MB at 4K) operation costing a
  similar ~70-130ms regardless of what it actually was — a heap copy, a write into a
  shared mapping, a cross-process round trip, a GPU dispatch launch. Ruled out disk
  I/O (`/tmp` is genuine RAM-backed `tmpfs`, `Dirty`/`Writeback` near zero, no swap
  used), THP/compaction stalls (`enabled=madvise`, `thp_fault_alloc=0`,
  `compact_stall` static across a 3s sample), and a remote-desktop encoding
  bottleneck (confirmed a real physical HDMI/TV output at 3840x2160@144Hz VRR,
  `is-current=true`, on `seat0`/`tty2` — not primarily a remote session). `perf stat`
  on the live game process during actual play showed the real number: **97.0%
  backend-bound, IPC 0.1** — the CPU is stalling on the memory subsystem almost the
  entire time, a genuine low-level hardware/memory-bandwidth condition, not a logic
  bug in this codebase. Not something a code change can fix outright.
- **Fixed the one clear, unconditionally-correct waste found along the way**:
  `capture::run` allocated a fresh ~31.6MiB `Vec` from scratch every single frame
  (`captured.to_vec()`) just to snapshot the pre-edit frame for composition, instead
  of reusing one. Added `original_scratch: Vec<u8>` to `device.rs`'s per-device
  `State` (already `#[derive(Default)]`, already threaded through
  `queue_present_khr` alongside `shm`/`capture`/`gpu_compose`), reused via
  `clear()` + `extend_from_slice()` every frame. Doesn't fully explain the
  backend-bound stall above (a `perf stat` sample at the same time showed the same
  severe stall even accounting for this), but removes a real, unnecessary
  allocation from the hottest path in the codebase regardless.

## 0.1.20 — 2026-09-10

- **Closed a ~150ms/frame gap in `capture.rs`'s own timing instrumentation.** 0.1.18's
  stage1/roundtrip/compose/stage2 timing summed to only ~208ms on the test machine against
  a measured ~355ms total -- real data, but with an unaccounted gap exactly where two
  full-frame-sized (33MB at 4K) operations sat untimed: `captured.to_vec()` (a fresh
  heap allocation + copy of the whole frame, taken so composition has an unedited
  reference after `read_answer` overwrites the original in place) and
  `ShmClient::write_proxy` (a second full-frame copy into the shared-memory region).
  Added `t_snapshot`/`t_write_proxy` timing around both and included them in both
  timing log lines, so the per-frame timeline is now fully accounted for with no
  remaining gap -- next real capture should show exactly which of these two copies
  (if either) is the actual ~150ms cost, rather than leaving it as an inferred gap.

## 0.1.19 — 2026-09-10

- **Found the real, syscall-verified cause of the per-frame stall via `strace`,**
  after 0.1.16-0.1.18's buffered-file-logging fixes made no measurable difference
  on the test machine (a separate deploy gap meant those builds were never actually
  running in the game at all — see below). `strace -e trace=write` on the live game
  process showed a single `crate::log!()` call in `dlssnr_layer::logging` (called
  once, now twice with 0.1.18's added timing line, per frame from inside the game's
  own `vkQueuePresentKHR` override) fragmenting into several separate blocking
  `write()` syscalls against a redirected pipe — because `DLSSNR_LOG` is only ever
  set for `dlssnr_helper.exe` (by `dlssnr_supervisor::start()`), never for the
  game's own Steam-launched environment, so the layer's sink has always silently
  fallen into the un-wrapped `Stderr` branch in every real deployment, completely
  bypassing 0.1.17's `BufWriter` fix (which only wrapped `Sink::File`). Fixed by
  wrapping `Stderr` in `BufWriter` too, in both `dlssnr_layer::logging` (the actual
  cause here) and `dlssnr_helper::logging` (same latent gap, fixed for consistency
  even though the helper has always had `DLSSNR_LOG` set in practice).
- **Documented a separate, real deploy gap in `CLAUDE.md`** that silently
  invalidated the 0.1.17 and 0.1.18 field tests on the test machine: the game loads the
  layer from a real, fixed path (`~/.local/share/dlssnr/lib/libdlssnr_layer.so`,
  referenced by a real Vulkan implicit-layer manifest under
  `~/.local/share/vulkan/implicit_layer.d/`) that was set up by hand earlier this
  session and that nothing in `dlssnr-gui`/`dlssnr-cli`/`build-appimage.sh` ever
  installs or refreshes — rebuilding and redeploying the AppImage alone does not
  update it. Both prior "restart the game and re-measure" tests silently re-ran the
  stale pre-fix `.so` the whole time. Flagged as an open item: this path should
  either become self-installing/self-updating, or be replaced entirely once it's
  understood why `VK_ADD_LAYER_PATH` (which `AppRun` does set, correctly, for
  `dlssnr-gui`'s own process tree) can't reach a Steam-launched game process, which
  runs as a fully separate process tree.

## 0.1.18 — 2026-09-10

- **Fixed the GUI's "Layer: not attached" status being wrong 100% of the time,
  regardless of whether the layer was actually attached.** `ShmHeader::layer_attached`
  (and every other `layer_*` telemetry field: `layer_heartbeat`, `layer_frames_lo/hi`,
  `layer_width`/`layer_height`/`layer_format`) was declared, reset to 0 by
  `init_defaults`, and read by `crates/gui/src/ui.rs`'s status row — but nothing
  anywhere in `dlssnr-layer` ever wrote `1` to it (confirmed by grep). Found while
  investigating a real report of "still low fps, also still saying layer is not
  attached" on the test machine: `/proc/<pid>/maps` and a live, steadily-advancing helper
  frame counter both proved the real layer was loaded and actively processing frames
  the whole time the GUI displayed "not attached" — the status readout, not the
  pipeline, was broken. Fixed by having `ShmClient::set_frame_info` (already called
  once per frame from `capture.rs`) write all of these fields every frame, not just
  once at `open()` — which also matters because `open_at`'s own idempotent early
  return means a layer that was already attached before a helper restart resets the
  shared header never calls it again to re-set a one-shot flag.
- **Added per-stage timing to the layer's own capture path** (`capture.rs::run`):
  stage 1 (image→buffer GPU readback), the full helper round trip, composition
  (CPU reference or GPU dispatch, sync or async), and stage 2 (buffer→image
  write-back) each logged separately per frame. The 0.1.16/0.1.17 investigation
  measured the *helper*'s own GPU work at ~3ms/frame and ruled out logging I/O as
  the cause of the real, still-unexplained ~350ms/frame gap after buffering fixed a
  real (separately confirmed via 93%+ iowait on one CPU core) but apparently
  non-dominant I/O bug in both crates' loggers — this closes the one remaining
  unmeasured segment of the pipeline: the layer's own native-side Vulkan work,
  which nothing before this could distinguish from "the game's own render time" by
  external observation (GPU utilization, iowait) alone.

## 0.1.17 — 2026-09-10

- **Found and fixed the real cause of the low-FPS reports on the test machine**: the
  0.1.16 timing instrumentation showed real GPU work costing only ~3ms/frame, yet
  the measured frame interval was ~357ms, with the GPU sitting at 2% utilization
  and one CPU core pegged at 92% iowait — a pure I/O stall, not a compute one. Root
  cause: `dlssnr_helper::logging`/`dlssnr_layer::logging`'s sink wrote to a plain
  `std::fs::File`, which has no internal buffering — every single `crate::log!` call
  (2-3 times per frame in each crate's per-frame hot path) issued its own raw OS
  write syscall, immediately followed by an explicit `.flush()`. On the helper side
  specifically, that syscall runs inside a Windows-guest binary under Wine/Proton,
  where a single such write against a real host-filesystem path measured at
  ~150-180ms — accounting for essentially the entire missing frame time on its own.
  This was already present in every prior release, not something 0.1.16 introduced.
  Fixed by wrapping both sinks' file handle in `BufWriter` and flushing only every
  64th call instead of every call, in both `crates/helper/src/logging.rs` (the
  Wine-hosted side, the dominant cost) and `crates/layer/src/logging.rs` (the native
  Linux side, same anti-pattern, much cheaper per-call but still a real syscall on
  every presented frame for no reason). The layer-side fix only takes effect on the
  next game relaunch (the `.so` is already loaded in the running game process); the
  helper-side fix takes effect on helper restart alone.

## 0.1.16 — 2026-09-10

- **Diagnosing real low-FPS reports on the test machine** (GTA San Andreas – The
  Definitive Edition, real RTX 5070, upstream's conflicting package/layer fully
  purged this session): confirmed via `/proc/<pid>/maps` that this project's own
  `libdlssnr_layer.so` (not upstream's) is loaded directly inside the game's real
  Vulkan process and has the SHM buffer mapped — the layer/helper wiring itself is
  correct. The helper's own log showed real `NVSDK_NGX_Result_Success` answers every
  call, but only ~2.8 evaluated frames/sec at 3840x2160 — each `queue_present_khr`
  blocks on a full synchronous round trip to the helper (`shm.rs::try_round_trip`),
  and the helper's own per-frame path (`frame.rs::evaluate`) does three sequential,
  fence-blocking GPU round trips (CPU→GPU upload, `EvaluateFeature`, GPU→CPU
  download) with no per-stage timing to show which one actually dominates. Added
  `Instant`-based timing around all three stages, logged per frame
  (`[frame] timing upload=... eval=... download=... total=...`), to get real numbers
  instead of guessing before attempting any fix — a guess here risks "fixing" the
  wrong stage in a closed, three-layer-translated (Windows guest → Wine → native
  Vulkan) NGX call this project can't step through with a debugger.

## 0.1.15 — 2026-09-10

- **Fixed a real, 100%-reproducible crash on every single helper start attempt**
  with `runner_type = "proton"`: `dlssnr_supervisor::start()` never set
  `STEAM_COMPAT_CLIENT_INSTALL_PATH`, which Proton's own launch script reads directly
  out of the environment with no fallback (`KeyError` otherwise) during its own
  prefix setup, before ever getting to run the helper .exe. Found running a real game
  (GTA San Andreas – The Definitive Edition) on the test machine — every manual SSH test
  this project's own history has done set this by hand for exactly this reason, but
  the fix never made it back into the actual production code path the GUI's "Start"
  button and `dlssnr-cli start` both use. Added `dlssnr_supervisor::paths::steam_install_dir`
  (checks the same native/Flatpak/Snap candidates `dlssnr-cli`'s own Proton discovery
  already scans, picks the first that's a real directory) and wired it into `start()`.
  2 new tests.
- Also found (not a code bug, a real system-configuration conflict, not touched
  without asking): a systemd `~/.config/environment.d/dlssnr.conf` — almost certainly
  left behind by upstream's own installer — globally forces
  `VK_INSTANCE_LAYERS=VK_LAYER_NV_dlssnr:...` for every Vulkan app in the session,
  which very plausibly explains a real game showing this project's own layer as "not
  attached" (upstream's real layer is what's actually active) and could itself cause a
  real performance hit if both layers end up running their own separate neural
  rendering pass on the same game simultaneously.

## 0.1.14 — 2026-09-10

- **Cross-frame async pipelining** (`GpuCompose::dispatch_into_image_async`, new):
  submits the compute dispatch + write-back with a signal semaphore and returns
  immediately instead of blocking on its own fence. `capture::run` now returns
  `Option<vk::Semaphore>`; `device.rs`'s present hook chains it into the real
  `vkQueuePresentKHR` call's own wait-semaphore list (combined with the app's own,
  never replacing them) so the presentation engine — not our code — waits for the GPU
  work before displaying the frame. Explicitly authorized: "do it if it gives us the
  most frames when NR is on."
- Genuinely double-buffered (`ASYNC_SLOTS = 2`, independent images/staging
  buffer/command buffer/fence/semaphore each) to avoid a real data race between two
  in-flight dispatches; the only wait is on a slot's *own* fence from its *previous*
  use, immediately before reuse, never before returning the current result. Verified
  the binary-semaphore reuse discipline is sound both by reasoning (a wait is always
  chained into that same frame's present call before the same slot could ever be
  reused) and by a new test driving it across many more iterations than there are
  slots, against a real device.
- Deliberately did not add reprojection/stale-answer tricks to chase a bigger win:
  without real motion vectors, that would cause real visible ghosting on moving
  content. Every frame's presented image still comes from that same frame's own
  capture and model answer — only *when* the CPU learns the work is done changed.
- Verified thoroughly on real hardware before trusting it: a short run first
  (watching specifically for hangs/crashes), then a real 10s measurement, then a real
  `capture_request` dump (still visually correct), then a 45-second/601-frame stress
  run to rule out a slot-reuse issue only surfacing after many cycles. Zero crashes,
  zero hangs, zero fallbacks except when a capture_request was genuinely pending.
- Real gain: 143 frames/10s, up from 128 (~134/10s sustained over 45s). Documented
  this is likely close to the practical ceiling for the current architecture — the
  remaining gap to the 244-frame no-composition baseline is real GPU bandwidth/work
  volume, not something more scheduling cleverness can remove.
- 3 new tests, 30 tests in this crate now, full suite green.

## 0.1.13 — 2026-09-10

- **Merged GPU compose + write-back into one submission** (`GpuCompose::dispatch_into_image`,
  new): writes the composited result straight into the real swapchain image, in the
  same command buffer as the compute dispatch, when nothing needs to see the bytes on
  the CPU (no pending `capture_request` dump — checked via a new non-consuming
  `ShmClient::capture_request_pending`). Two GPU submissions per frame instead of
  three, no CPU round-trip for the composited bytes in the common case. Deliberately
  routes through an intermediate buffer rather than a raw image-to-image copy, since
  the latter would silently corrupt colors if a real swapchain's format ever differs
  from this module's own hardcoded format (nothing here can vary/test that in this
  environment) — a buffer has no format attached, so the final copy always targets the
  real image's own true format, exactly like the existing stage 2 it replaces.
- Verified byte-for-byte identical to the already-verified separate-dispatch path by a
  new local test, before ever touching real hardware. Verified correct and measured on
  real hardware after: every frame took the fast path except the one a real
  `capture_request` was pending for, which correctly fell back and still dumped a
  visually correct frame. Real gain: 128 frames/10s, up from 118.
- Documented what this reveals: the no-composition baseline already does the same
  number of submissions per frame, so the larger remaining gap (244 vs. 128) is real
  GPU bandwidth/work-volume, not submission count — genuinely closing it further needs
  cross-frame pipelining, which trades in a frame of latency and is a real product
  decision, not attempted here.
- 1 new test, full suite green.

## 0.1.12 — 2026-09-10

- **`shaders/compose.comp` is now really dispatched on the GPU** (`crates/layer/src/composition/gpu.rs`,
  new), tried first in the write-back whenever `debug_view == 0`, falling back to the
  CPU path otherwise. The shader itself moved from `rgba16f` to `rgba8` storage images
  with explicit sRGB decode/encode added (storage-image loads never apply an sRGB
  curve regardless of format), precompiled to SPIR-V and embedded via `include_bytes!`.
- **A real shader bug was found and fixed before it ever touched real hardware**, by a
  new local test that needs only a software Vulkan ICD (lavapipe): `OklabFromLinearSrgb`
  multiplied a matrix by `sign(lms)` before the cube root instead of after, due to GLSL
  operator precedence — diverged from the CPU reference by up to 90/255 with the
  default `colour_strength = 1.0`. Fixed and reverified.
- Verified correct on real hardware after the fix (same real, structured composition
  effect as the CPU path). Real, honest performance finding: 118 frames/10s on the GPU
  vs. 97 for multi-threaded CPU and 244 for no composition — a real but modest gain,
  since the current synchronous one-submit-one-wait-per-frame pattern (three CPU-GPU
  round trips per frame now) is the real remaining cost, not the shader itself.
  Pipelining that is genuinely still-open work.
- 2 new tests (GPU-vs-CPU parity, resize handling), both skip gracefully with no
  Vulkan ICD present rather than breaking the build. Full suite green.

## 0.1.11 — 2026-09-10

- **Expanded the GUI settings surface**: a new "Compare and debug" group
  (`compare_mode`, `compare_split`, `compare_zoom`, `compare_swap`, `debug_view`) and
  five new Composition rows (`colour_mode`, `transfer`, `unlock_passes`,
  `apply_model`, `hold_frame`) — all real, tested, and verified by screenshot. Still
  not bound: white-point HDR tuning and the raw hotkey (`toggle_key`), which needs a
  proper key-capture widget.
- Extended `ShmHeader::persisted_settings`/`apply_persisted_setting` from 21 to 31
  entries so every new row actually survives a reboot through `config.ini`, not just
  appears to save.
- Found and fixed a real bug while verifying the above by actually running the GUI:
  `AdwPreferencesGroup::title` is parsed as Pango markup, and naming the new group
  "Compare & debug" broke it outright. Renamed to "Compare and debug".
- `dlssnr-cli shmctl` now covers all 31 persisted settings (previously 21, with
  `debug_view`/`apply_model`/`compare_mode`/`hold_frame` handled as a separate
  non-persisted special case — folded into the main list now that the GUI needs them
  to persist too).

## 0.1.10 — 2026-09-10

- **`dlssnr-cli shmctl`** (`crates/cli/src/shmctl.rs`, new): the real equivalent of
  upstream's separate `dlssnr-shmctl` debug/introspection tool this project had none
  of before — `status` (all 21 persisted settings plus live `helper_state`/`model_up`/
  `helper_frames`/`debug_view`/`apply_model`/`compare_mode`/`hold_frame`/
  `capture_request`), `set <name> <value>`, `toggle <name>`, and `capture [view]` (the
  same real frame-dump this project used to first visually verify its composition
  output). 10 new tests on the pure resolve/store/toggle logic; full suite green.

## 0.1.9 — 2026-09-10

- Real `ShmHeader::capture_request` support (`crates/layer/src/dump.rs`, new):
  writes a matched before/after PNG pair on request. Plus
  `crates/protocol/examples/trigger_capture.rs`, a small manual tool to trigger one
  (and optionally set `debug_view`) against a running instance from the outside.
- Three real bugs found (via `strings` against the real `nvngx_dlssnr.dll`) and fixed
  in the helper's NGX evaluation, all independently justified, none the actual cause
  of what they were found while chasing (see below): `DLSSNR.Depth`/`DepthInverted`
  and every resource's `*Subrect*` scalar were never bound; `DLSSNR.Reset` was set
  once at creation and never toggled to 0 for subsequent frames; the device extension
  list was copied from a native-Linux reference binary's own strings output without
  adjusting for this crate's actual Windows/Wine platform
  (`VK_EXT_external_memory_dma_buf`/`VK_KHR_external_memory_fd` -> `VK_KHR_external_memory`/
  `VK_KHR_external_memory_win32`; device extension count went 6/9 -> 8/9).
- Found and fixed the actual bug behind an initially-alarming solid-white dumped model
  answer: it was this session's own new PNG dump tool passing through a real answer's
  alpha channel (0 across the whole image) unmodified, which a PNG viewer renders as
  blank/transparent — not a broken model output. A real opaque-composite-mode present
  never reads alpha at all, so this could never have affected an actual displayed
  frame. Fixed by forcing alpha to 255 before encoding.
- **First real visual confirmation the full pipeline produces correct output**: a
  pixel diff between a real captured frame and its real composited answer shows a
  mean per-channel difference of ~17/255 across 100% of sampled pixels — real,
  structured work, not a no-op or garbage. Full writeup in CLAUDE.md.

## 0.1.8 — 2026-09-10

- **This project's own composition math now actually reaches the presented frame**
  (`crates/layer/src/composition/apply.rs`, new): a CPU port of `shaders/compose.comp`'s
  pipeline, built on the already-tested `upgrade_tone_map`/`gamut_compress_reversible`
  functions, wired into `capture.rs`'s real write-back for the `RGBA8` proxy format.
  `debug_view` (composited/original/raw-answer/amplified-diff) and `apply_model`'s
  off-switch are both real now, read live from the SHM header every frame.
- Real, measured performance finding: the naive single-threaded version cost ~800ms/
  frame at 1080p on real hardware (244 -> 11 frames in a real 10s `vkcube` run).
  Parallelized the (fully independent, per-pixel) work across threads —
  ~97 frames in the same real 10s run, an ~8x measured improvement. Still short of the
  244-frame no-composition baseline; real GPU dispatch of `compose.comp` remains the
  actual fix for game-ready framerates and is still open work.
- 5 new tests for `apply_rgba8`'s real invariants; full suite (30 tests) still green.
  Verified on real hardware: round trip still succeeds every frame with composition
  active.

## 0.1.7 — 2026-09-10

- **First confirmed real DLSS 5 Neural Rendering success from this project's own
  code.** With the 0.1.6 crash fix in place, ran a fresh `dlssnr_helper.exe` under real
  Proton + real `vkcube`/`VK_LAYER_dlssnr_neural` (implicit activation) against the
  real, legitimately-signed `nvngx_dlssnr.dll` on the test machine. Result: `VULKAN_CreateFeature(18)
  -> 0x1` (real non-null handle, 1920x1080) and `EvaluateFeature -> 0x1` on 243/244
  captured frames (the one miss is frame 1, before `CreateFeature` had run) — zero
  evaluation failures across a full 10-second run. This is the exact success shape
  previously only ever produced by upstream's C++ build. Doesn't yet prove the visual
  output is correct (composition math still isn't wired in, real optical flow still
  isn't) — see CLAUDE.md's new "First confirmed neural-rendering success" section for
  exactly what this does and doesn't close.
- Repo visibility changed to private.

## 0.1.6 — 2026-09-10

- **Fixed the critical layer crash documented in 0.1.5**: `VK_LAYER_dlssnr_neural`
  segfaulted 100% of the time under real, implicit activation (`VKLayer_DLSS5=1`) in
  the presence of Mesa's `device_select` implicit layer. Root cause, found by
  reproducing the crash locally against Google's own pristine, unmodified
  `vulkan-layer` `hello-world` example (same crash, same backtrace — proving this was
  never a dlssnr-specific bug): `vulkan_layer::Global::create_instance`'s default
  fallback path eagerly resolves all three Vulkan 1.0 global entry points
  (`vkCreateInstance`/`vkEnumerateInstanceExtensionProperties`/
  `vkEnumerateInstanceLayerProperties`) through the chained, `VK_NULL_HANDLE`-instance
  `vkGetInstanceProcAddr`, even though a layer that doesn't hook those extra two never
  calls them afterward. Resolving `vkEnumerateInstanceExtensionProperties` that way
  segfaults inside `libVkLayer_MESA_device_select.so` on this Mesa build 100% of the
  time; `vkCreateInstance` resolves fine through the exact same chained pointer right
  before it. Worked around by implementing `GlobalHooks::create_instance` ourselves
  (`crates/layer/src/lib.rs`'s new `DlssnrGlobalHooks`) and resolving only the one
  entry point this layer actually needs, never making the query that crashes.
  Verified fixed: 5/5 clean runs locally (this sandbox has the identical Mesa
  `device_select` present) and 3/3 clean real `vkcube` runs on the test machine (real
  GPU/driver, the machine the original crash was found on) — capturing and
  round-tripping real frames the whole time, no crash. Full workspace test suite and
  both smoke tests (explicit and implicit activation) still green.

## 0.1.5 — 2026-09-10

- No fix in this release — documenting a critical, confirmed bug found while testing
  against real hardware with a legitimate NGX DLL for the first time: this project's
  Vulkan layer segfaults 100% of the time when loaded the way it will always actually
  be loaded (implicit activation via `VKLayer_DLSS5=1`), in the presence of Mesa's
  `device_select` implicit layer. Upstream, tested side by side on the same machine,
  works correctly end to end. See CLAUDE.md for the full, gdb-verified writeup — what's
  ruled out, what isn't yet, and how to reproduce it.
- Runtime SHM directory permissions note: if DLSS5 NR silently refuses to work, check
  `/tmp/dlssnr-$UID` is `0700` (owner-only) — both this project's and upstream's own
  security check correctly reject a group-writable runtime directory.

## 0.1.4 — 2026-09-10

- The write-back now uses the helper's actual answer instead of always
  re-presenting the untouched capture. Not yet verified against a real present
  cycle (no display/swapchain in this dev sandbox) — the underlying change is
  small and carefully reasoned through, but real confirmation still needs to
  happen against an actual game on real hardware.

## 0.1.3 — 2026-09-10

- Settings changed in the GUI now survive a reboot. Previously they lived only in the
  SHM mapping under `/tmp`, which doesn't persist — found by comparing against a real,
  installed upstream instance's `config.ini`, which does persist them.

## 0.1.2 — 2026-09-09

- Fixes a real crash found on first-ever real-hardware testing: `create_feature_at()`
  set every `DLSSNR.*` parameter through the raw NGX vtable outside any `guarded()`
  call, the only DLL-touching code in `ngx.rs` that wasn't. On a real GPU + real
  `nvngx_dlssnr.dll`/`nvngx.dll`, a fault in that block took the whole helper down
  silently a couple seconds after a successful `VULKAN_Init_Ext`, with no log line and
  no crash dialog. Now guarded like every other call in the file, so a fault latches
  `disabled` and logs `seh=...` instead of killing the process.

## 0.1.1 — 2026-09-09

- Adds a Start/Stop button for the helper to the GUI's Status group. Backed by a new
  shared `dlssnr-supervisor` crate (extracted from `dlssnr-cli`) so both the CLI and
  GUI start/stop the helper through the same code instead of duplicating it.
- Adds an About dialog to the GUI (there wasn't one before) crediting Claude Code
  (Anthropic) in its acknowledgements.
- Adds a "NGX binaries" import button to the GUI's Status group — previously only
  `dlssnr-cli import-binaries` could do this.

## 0.1.0 — 2026-09-09

- First release.
