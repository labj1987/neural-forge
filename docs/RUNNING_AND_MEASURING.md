# Running and measuring

How to build Neural Forge, put a build on a test machine, measure it, and read what it reports.
The current game results are in [MEASURED_RESULTS.md](MEASURED_RESULTS.md). Dated procedures below explain the numbers in [HARDWARE_VALIDATION.md](HARDWARE_VALIDATION.md) and
[PRE_UPSCALER_DESIGN.md](PRE_UPSCALER_DESIGN.md) were taken. The test machine in the examples is
reached as `ssh <host>` (RTX 5070, NVIDIA 615.78.08, Steam with GTA V Enhanced and
Proton-CachyOS); substitute your own host. Up to 2.0.10 the model ran in a Windows helper; sections
that measured it say so.

## 1. Build and test

Use the pinned Rust toolchain in `rust-toolchain.toml` (Rust 1.100 minimum), on x86_64 Linux.
The application and both networks are Rust. Normal builds embed SPIR-V and generate PTX in Rust;
they need no C++ compiler, volk, vendor Vulkan headers or native-source download.
The GUI build needs `libxcb1-dev libxkbcommon-dev libxkbcommon-x11-dev libfontconfig1-dev` on Ubuntu;
GUI tests also need `libglib2.0-dev`. The NGX wrapper uses the MinGW linker for its Rust Windows DLL.
See the system-package step in `.github/workflows/check.yml` for the full CI tool list.

Only for shader development, fetch the pinned GLSL compiler and SPIR-V validator:

```bash
cargo xtask fetch-shader-tools
cargo xtask fetch-spirv-tools
```

The weekly pin job (`.github/workflows/pin-check.yml`, with `pin-bump.yml`) checks the
pins Dependabot cannot see. Locally, `cargo xtask check-pins` reports them and
`cargo xtask check-pins --bump` updates every outdated pin, including archive hashes.
Use `--bump --only "Rust toolchain"` (or another pin's report name) to isolate one pin;
unrelated upstream outages do not prevent that check.

The pin report marks ptxas 12.9.86 and AMD glslang 16.5.0 as `held: needs card proof`.
They are reported without querying upstream, are never bumped, and do not fail the job.
Their numerical programs require renewed card proof before these holds can be removed.

The scheduled job attempts each pin separately from the latest branch head, runs the full
`check.yml`, and fast-forwards every passing bump. A failed bump does not hold up the others.
If a Rust toolchain bump stops only at Clippy, the job first applies
`cargo clippy --fix`, formats, and repeats the full check. Remaining failures appear in the
run summary as a warning (the run itself does not fail); they are tried again the next week. The job never reads or
changes an issue and always removes its temporary `pin-bump` branch. Dispatching it on
another branch follows the same rules and lands passing bumps on that branch.

AMD shader updates require their separately tested glslang 16.5.0, rather than the
shared NVIDIA shader compiler. With that compiler available explicitly:

```bash
cargo xtask check-amd-shaders --update --compiler /path/to/glslang-16.5.0
```

Every workspace crate, including the NVIDIA and AMD networks:

```bash
cargo build --release
```

The AppImage (layer, GUI, CLI):

```bash
bash build-appimage.sh
```

Checks, in the order CI runs them (`.github/workflows/check.yml`, on every push and pull request
and again for a release tag):

```bash
cargo xtask fetch-shader-tools
cargo xtask fetch-spirv-tools
VK_DRIVER_FILES=$(ls /usr/share/vulkan/icd.d/lvp_icd*.json | paste -sd:) cargo test --locked
cargo clippy --locked --workspace --all-targets -- -D warnings
```

```bash
for task in pad release-notes gen-device-chain bench-iq bench-report agreement gen-third-party-crates check-pins check-proton-scripts; do
    cargo xtask $task --self-test
done
cargo xtask hdr-encode selftest
cargo xtask gta-bench --self-test
cargo xtask build-ngx-wrapper --self-test && cargo xtask game-sweep --self-test && cargo xtask smoke-gui --self-test
cargo xtask test-apprun && cargo xtask test-game-reg
cargo xtask check-shaders && cargo xtask sync-appdata-releases --check
cargo xtask check-amd-shaders && cargo xtask check-amd-shaders --self-test
cargo xtask gen-third-party-crates --check && cargo xtask check-namespace
cargo fmt --all --check && (cd third_party/vk-layer-for-rust && cargo fmt --all --check)
cargo xtask cargo-deny
cargo xtask vk-layer-codegen --check
cargo xtask smoke-test
```

The workflow also runs layer tests under Khronos validation (`--test-threads=1`, zero messages),
the framework's tests and clippy in its own workspace, the NGX wrapper's tests and Windows-target
clippy, and `bash build-appimage.sh --self-test`. Then the AppImage (`bash build-appimage.sh`),
AppRun's GUI smoke test on a private X display, its glibc baseline, and its layer installed with its
own CLI into scratch XDG directories and run through the Vulkan loader
(`NEURAL_FORGE_SMOKE_SO=<installed .so> cargo xtask smoke-test`). Both shader checks use SPIRV-Tools v2026.5 or newer for Float8EXT (capability 4212).
`fetch-spirv-tools` builds only `spirv-val` from checked source and matching headers, using CMake,
Ninja, Python 3 and a C++ compiler. These development tools are not needed for application builds.
CI caches the validator with a key containing its source pin; Ubuntu 24.04's system validator is too old.
`cargo xtask` (the alias in `.cargo/config.toml`) runs the repository's development tasks, `crates/xtask`;
`cargo xtask` alone lists them.

AppStream metadata is validated with `appstreamcli validate --no-net
data/io.github.labj1987.NeuralForge.appdata.xml`; desktop metadata with `desktop-file-validate`.
For a documentation change, check relative Markdown links and heading anchors, and run the GUI tests
when app wording changes. Current UI and runtime contracts are in [ARCHITECTURE.md](ARCHITECTURE.md).

- `cargo xtask smoke-test` runs `crates/layer/examples/smoke.rs` through the real Vulkan loader
  with the layer enabled, in a debug build. Run it after any change near device creation: it
  caught a null-pointer slice and a panicking loader helper that validation layers and unit tests
  missed (EXTERNAL_MEMORY_HOST_DESIGN.md). It also checks that `NEURAL_FORGE_PREUPSCALE=off` logs
  no `[preupscale]` line and that the probe stays off unless asked.
- GPU tests run on lavapipe, in CI and locally with `VK_DRIVER_FILES` as above. Without it, on a
  machine with an NVIDIA GPU, they run on the real device, in parallel, and can run out of memory. `NEURAL_FORGE_REQUIRE_VULKAN=1` makes a test fail instead of
  skipping when no Vulkan device exists. The present-fence test on a real swapchain runs only with
  `NEURAL_FORGE_TEST_DISPLAY` naming an X server (start an Xvfb, e.g. `Xvfb :97`, never the desktop's).
- Tests never touch real XDG directories: point `XDG_*_HOME` at a scratch directory when running
  the CLI or `install` by hand.
- The network on the real GPU (`crates/native/tests/rig.rs`, never on lavapipe): `NEURAL_FORGE_NATIVE_RIG=<dump>`
  (a `dlss5vk parity --dump` directory of a 1486x836 frame) runs the parity test (bit-exact against the dump,
  with a back-to-back timing of 40 runs) and the others; `NEURAL_FORGE_NATIVE_HEADS=<existing dir>` saves, then
  compares, the heads at every size the layer builds (save on a known-good build first);
  `NEURAL_FORGE_NATIVE_MODEL` picks the network's directory (the small one: only the heads and profile tests
  apply, the dump is the full network's); `NEURAL_FORGE_NATIVE_PROFILE=1` adds the per-kernel profile, with
  `NEURAL_FORGE_NATIVE_CHAIN=0` for each kernel alone. Run them with `--test-threads=1 --nocapture`.
- The ignored `the_rust_graph_matches_cpp_and_releases_its_allocations` test is the offscreen Rust
  migration check. It uses deterministic inputs and an explicit model directory, compares raw heads
  with the external frozen reference in both chain modes, checks cleanup, and times 20 alternating pairs. For a failed size,
  `NEURAL_FORGE_NATIVE_PROFILE_SIZE=960x540` selects that case and
  `NEURAL_FORGE_NATIVE_TRACE=<scratch directory>` records launch arguments and hashes of per-launch
  output readbacks from both backends through the same observing loader. Use
  `NEURAL_FORGE_NATIVE_SHARED_ACTIVATIONS=0` for that trace: different aliased buffers can have the
  same device address. Readbacks add transfer barriers, so a trace is diagnostic evidence; rerun
  without the trace to prove the actual graph. Hold the exclusive GPU lock and use scratch HOME/XDG
  directories. These network tests require the RTX 5070 and NVIDIA's driver, not lavapipe.

## 2. Deploy to a test machine

```bash
cargo xtask deploy-rig <host>
```

It builds the AppImage from the working tree, copies it to `~/AppImages/neural-forge.appimage` on
the host, installs it with `neural-forge-cli install`, and prints the SHA-256 of the installed
`libneural_forge_layer.so` next to the AppImage's copy. It fails if they differ. It leaves no local
build and no backup behind. The next game started uses the new layer; check it with:

```bash
ssh <host> '~/.local/share/neural-forge/bin/neural-forge-cli doctor && ~/.local/share/neural-forge/bin/neural-forge-cli shmctl status | head -12'
```

(`install` puts the CLI in `~/.local/share/neural-forge/bin`; the shorter `neural-forge-cli` in the
commands below assumes that directory is on the PATH.)

**After a shared-memory protocol change** (`SHM_VERSION`), the GUI and CLI refuse the old
`shm.bin` until a game with the new layer has started: the layer re-creates it.

## 3. The unattended GTA benchmark

`cargo xtask gta-bench` runs GTA V Enhanced's built-in benchmark with a chosen layer environment,
with no one at the machine. It runs on the host, or from the dev machine with `--host` (which copies the
xtask binary to the host over ssh, runs it there and removes it: the host needs no checkout and no cargo). Steam must
be running on the host. The game is launched through the same Steam Linux Runtime entry point and
the Proton Steam has for it (`config.vdf`'s `CompatToolMapping`: a Neural Forge Proton copy when the game is
switched on in Neural Forge; `NF_BENCH_PROTON` overrides it), with only the environment given (Steam's launch
options are bypassed), and `-benchmark -benchmarkIterations 1 -benchmarkFrameTimes`. It exits by itself. It is
not a Steam launch because a benchmark needs exactly the environment given for each side of an A/B, MangoHud as
the last layer and its own process group to classify and relaunch a failed attempt; the game sweep (section 11)
launches through Steam.

```text
cargo xtask gta-bench [--host HOST] [--tries N] [--set key=value]... <label> <VK layers above MangoHud> [env...]
cargo xtask gta-bench --self-test
```

A launch that ends without a result is classified and launched again, up to `--tries` launches
(default 3). Each failed launch's files go to `<label>/attempt-K/` and every launch has a line in
`<label>/attempts`:

- **early exit**: the runner reads the crash dumps GTA wrote during the launch and says when it was GTA's
  hang watchdog (below), and copies any `Xid` line of the kernel log (a GPU hang);
- **stopped presenting**: MangoHud's per-frame log stopped growing for 15 s while the game runs. The runner
  saves every game thread's state and kernel wait channel (`stalled-threads.txt`) and ends the launch after
  90 s (GTA's own watchdog ends it at 60 s);
- **did not start**: no game process 120 s after the launch;
- **stuck**: the game running with no result after `NF_BENCH_STUCK_S` (default 480 s; a run takes
  260-280 s). With Neural Forge in the launch it saves the frame the game shows first
  (`stuck-capture.txt` names the PNG).

The runner refuses to start while a GTA process is running, and after each launch kills the Wine
processes of GTA's prefix that the launch started.

Effect off (no Neural Forge layer), then on, both with GTA's script mods off:

```bash
cargo xtask gta-bench --host <host> nroff-1 '' 'WINEDLLOVERRIDES=xinput1_4=b;dinput8=b'
```

```bash
cargo xtask gta-bench --host <host> nron-1 VK_LAYER_neuralforge_neural NEURAL_FORGE_ENABLE=1 'WINEDLLOVERRIDES=xinput1_4=b;dinput8=b'
```

The 1.x path (the model on the finished frame, placement `present`) for comparison.
`NEURAL_FORGE_PREUPSCALE=off` is not this: it loads no network, so it measures the layer with the model off.

```bash
cargo xtask gta-bench --host <host> --set placement=present post-1 VK_LAYER_neuralforge_neural NEURAL_FORGE_ENABLE=1 'WINEDLLOVERRIDES=xinput1_4=b;dinput8=b'
```

Summarise, and average three runs of one configuration:

```bash
cargo xtask bench-report --host <host> --mean nron-1 nron-2 nron-3
```

**What the numbers are.** The long free-roam pass is GTA's fifth, about 117 s; GTA numbers its
frame-time files from 0, so it is `Pass4-*.txt` and "pass 4" below. Real fps is the pass-4
frame count divided by the sum of its frame times, from GTA's own frame-time file. Shown fps is
MangoHud's per-frame log counted over pass 4's wall-clock window; MangoHud is always the last
layer, so it sits below any frame generator and counts generated frames. GPU utilisation and
power come from `nvidia-smi` over the same window. The report also gives the median of every
field of the layer's `[sync]` lines, and "held before upscaler/s" (from `holds_per_s`) when the
model ran before the upscaler. `cargo xtask bench-report --self-test` checks its parsing.

**Rules that matter for the numbers:**

- **Script mods off** (`WINEDLLOVERRIDES=xinput1_4=b;dinput8=b`). The Enable All Interiors script
  caps GTA at about 63 fps with the GPU half idle (OPENDLSS_REVIEW.md).
- **No remote-desktop session connected.** The runner warns when one is open on port 3390; it
  costs about 8 fps.
- **Three runs** when the difference you are measuring is under about 3 fps (the run-to-run spread
  at 1440p).
- **Model resolution is never left lowered.** `--set working_scale=0.66` sets it with
  `neural-forge-cli shmctl set` for one run and restores the previous value afterwards, printing
  `shmctl status` both times. Any live setting works the same way (`--set model_interval=2`).
- **An early exit is GTA's hang watchdog, not a start-up crash.** A dump at
  `GTA5_Enhanced.exe+0x12c6eb` (or, during the benchmark, at a stage handler such as `+0x951c50` or
  `+0xcfab00`) is written by a thread of GTA's that ends the game once its update loop has not moved
  for 60 s. The update loop is almost always waiting on a D3D12 fence: GPU work that never completed.
  So look for the hang: an `Xid` in `journalctl -k` (the runner copies it to `attempt-K/kernel.txt`),
  a layer change in the GPU path, or `kernel.split_lock_mitigate=1` (keep it at 0). The runner
  relaunches by itself (docs/LESSONS.md, October 20).
- **Test as it is played: frame generation on.** Release checks run with GTA's `settings.xml` as
  the maintainer has it (`FrameGenType` 1, `dlssFrameGenMode` 0/1/2 = 2x/3x/4x). Frame-generation-off runs
  are comparisons only; 2.0.2 passed them and failed with frame generation on.
- **Automated runs check that the model is applied; frame generation is checked in real play.** One
  run per game per change, with GTA's settings as the maintainer has them: every DLSS frame held
  (`holds_per_s` equal to the real frame rate), model answers written back (0 misses, no echoes), no
  `not holding` refusal, no `fence wait timed out`, no Xid. In some benchmark launches GTA turns DLSS
  Frame Generation off itself at a scene change in passes 1-3 (105-125 s after the launch) and leaves it
  off for pass 4: Streamline reports `eDLSSGStatusFailReflexNotDetectedAtRuntime` because GTA had Reflex
  off for its loading screen and DLSS-G presented more than 100 frames before Reflex was back. It happens
  with and without Neural Forge, and in launches through Steam with the maintainer's own launch options
  as much as through this runner (docs/LESSONS.md, October 20), so a run is never repeated for it. The
  runner prints "frame generation stopped at about N s" when it sees the displayed rate fall to a third
  of its best for 20 s (written to `<label>/fg`); `cargo xtask bench-report` gives each run's multiplier, and
  `--fg` names a run where it did not engage and leaves it out of `--mean`. Whether frame generation
  works and how the game feels is the maintainer's check, playing.

**Resolution.** Never change the desktop's display mode for a run (it stays at 2560x1440, 288 Hz, VRR,
HDR); set the game's own resolution instead: `ScreenWidth` and `ScreenHeight` in GTA's `settings.xml`
(the game sweep sets 2560x1440 and puts the file back; `cargo xtask gta-bench` uses the file as found), checked
afterwards with `sha256sum` against the value taken before. The layer's log names the size the game
renders at (`DLSS's output: image ... (2560x1440 ...)`); check it after a change.

**Flicker and added detail.** `NEURAL_FORGE_CAPTURE_AT=<resume>:<ms>:<frames>` makes the layer
capture `<frames>` consecutive presented frames as a series, `<ms>` after the `<resume>`-th time
DLSS's frames resumed after a pause (a loading screen, the start of a benchmark pass), so every run
captures the same moment; cargo xtask gta-bench moves the series into the run's directory.
`cargo xtask bench-iq RUN_DIR [--baseline MODEL_OFF_RUN_DIR] [--fg N]` measures it, and
`cargo xtask bench-report` prints the same beside the fps (`--baseline LABEL`), passing the run's measured
frame generation multiplier:

- *Flicker*: the mean frame-to-frame change of log luma (`log2(Y + 0.05 x geomean)`) over the
  window's frames (9 by default), ignoring the 5% of pixels that change most (people walking,
  particles), as a percentage.
- *Added detail*: the energy of the log-luma Laplacian on the pixels static in both runs, with the
  model over without it (x1.15 = 15% more local contrast).

The moment is GTA's still shot in the long free-roam pass (the fifth: capture resume 5, `Pass4`
above) at about 70.5 s: a cut from a
crane shot over the pavement to people standing beside a parked car, the camera still for about a
second (median motion 0.001 px a frame; at least 0.16 px at every other moment sampled every 2 to
3 s). The camera starts a pass up to about a second earlier or later from run to run, so the series
is captured across the cut and `cargo xtask bench-iq` takes the window from the new shot's 31st rendered frame
(the first frames after a cut are DLSS's history converging; their change decays over about 30
rendered frames). The series holds presented frames, so with frame generation the 30 rendered
frames are 30 x the multiplier presented ones (`--fg N`; `cargo xtask bench-report` passes the run's measured
ratio). A series without a cut is measured from its first frame, and the output says "no cut".
Until 2026-10-11 the window started on the 41st frame: in the slower runs GTA's camera starts
moving again 47-56 frames after the cut, inside that window (interval 1 read x1.133 and x1.172
added detail there against x1.33-1.35 from the 31st), so numbers taken before then with the
default window are from the 41st frame. `--start K` picks a window by hand. GTA
sometimes pauses once more while it starts, which moves the pass to resume 6, so both are given:
`NEURAL_FORGE_CAPTURE_AT=5:69500:200,6:69500:200` (entries separated by commas, each taken once).
200 frames are about 3 GB of PNGs. The baseline is the same layer with the model off
(`--set apply_model=0`; with a development layer whose shared memory is newer than the installed
CLI's, point `NF_BENCH_CLI` at the development `neural-forge-cli`).
Frame generation multiplies the presented frames, so compare runs with the same frame generation
multiplier (gta-bench runs where it did not engage are repeated). Its in-between frames change less
than the real ones, in a cycle of 4 at 4x, so a 6-frame window (5 pairs) counts one phase of the
cycle twice: three model-off runs (2026-10-11, 4x) gave 0.294 / 0.279 / 0.345% over 6 frames (24%
apart), 0.325 / 0.310 / 0.320% over 5 frames (5%) and 0.318 / 0.306 / 0.329% over 9 (8%). With
frame generation on, the window must cover whole cycles: the default is 9 frames (8 pairs, two cycles;
the handoff that introduced this metric asked for 6); in general the window's pair count is the
smallest multiple of the multiplier that is at least 8 (9 frames at 1x, 2x and 4x, 10 at 3x). A
flicker difference under 10% is noise. Added detail between two model-off runs: x0.97 and x0.98. `cargo xtask bench-iq --scan RUN_DIR` lists the change of every pair of a longer
series and its stillest window, for choosing another moment.

Results land in `$NF_BENCH_DIR/<label>` on the host (default `~/nf-spike/gta`): GTA's Benchmark
and FrameTimes files, MangoHud's CSV, `nvidia-smi` samples, `launch.log` with the layer's lines,
`attempts` (one line per launch), `fg` when frame generation stopped, and `attempt-K/` for each
launch that gave no result.

## 4. Where the edit lands: the pan reproducer and agreement

`vkcube`'s background never moves, so it cannot show an edit landing on the wrong frame.
`crates/layer/examples/pan.rs` presents a detailed picture moving `--px-per-frame` right and half
that down every frame, with the frame number stamped in the top-left corner. Frame N is the same
picture in every run. The layer engages on it like on a game (`NEURAL_FORGE_ENABLE=1`); its frames
are answered by the layer's own model server.

```bash
cargo build --release -p neural-forge-layer --example pan
```

```bash
NEURAL_FORGE_ENABLE=1 ./target/release/examples/pan --width 2560 --height 1440 --px-per-frame 6 --grain 0.3 --frames 1100 --capture-at 900 --capture-frames 120
```

```bash
NEURAL_FORGE_ENABLE=1 NEURAL_FORGE_PIPELINED=1 ./target/release/examples/pan --width 2560 --height 1440 --px-per-frame 6 --grain 0.3 --frames 1100 --capture-at 900 --capture-frames 120
```

Other flags: `--contrast C`, `--present-mode fifo|immediate|mailbox`, `--frames 0` (run until
closed), `--save DIR` (every frame as a PNG). `--capture-at`/`--capture-frames` make pan request a
capture series right before a given frame, so every run captures the same frames.

`cargo xtask agreement` matches two runs' frames by their stamped number and reports
the correlation of the two edit fields (`composited - original`; 1.0 means the same edit in the
same place) and the test run's edit strength on the original's sharpest 10% of pixels, as a
percentage of the reference's:

```bash
cargo xtask agreement REF_SERIES_DIR TEST_SERIES_DIR
```

```bash
cargo xtask agreement --runs ref1:test1 ref2:test2 ref3:test3
```

Two synchronous runs may not score exactly 1.0 if the model's answer to the same frame varies.
Compare one synchronous run against another first: that score is the ceiling for any other path.

**Capturing frames from a game.** `neural-forge-cli shmctl capture --frames N` (N at most 1000)
captures the next N presented frames as
`~/.local/share/neural-forge/captures/series-<ms>/<seq>-{original,composited}.png` plus an
`index.tsv`. `capture` with no `--frames` saves the next frame as `captures/<ms>-original.png` and
`<ms>-composited.png`. Either way the frame is read back just before and just after the layer's own
composition, so the pair is exactly what the live path presented. The command waits for the game's
layer to say what it wrote (the paths, and whether the effect composed the frames, or why not); a
request no game takes within 5 s is withdrawn. `shmctl capture --cancel` stops a running series.
While the model runs before the upscaler there is no separate original (the enhanced frame went
through DLSS), so both images of each pair are the presented frame, and the outcome says so.

## 5. Diagnosing the model before the upscaler

### The probe

`NEURAL_FORGE_PROBE_NGX=1` logs the game's DLSS work as it reaches Vulkan: NVX registrations,
kernel names, launches per command buffer, which submit carries them, and the command sequence
inside the launch-bearing buffer. Set GTA to DLSS Quality or Balanced (not DLAA) with frame
generation off:

```bash
cargo xtask gta-bench --host <host> probe-ngx-1 VK_LAYER_neuralforge_neural NEURAL_FORGE_ENABLE=1 NEURAL_FORGE_PROBE_NGX=1 'WINEDLLOVERRIDES=xinput1_4=b;dinput8=b'
```

```bash
ssh <host> "grep -F '[probe-ngx]' ~/nf-spike/gta/probe-ngx-1/launch.log | head -200"
```

What to look for, and what GTA showed, is in [PRE_UPSCALER_PROBE.md](PRE_UPSCALER_PROBE.md). Run it
once on any new game before claiming the model before the upscaler works there.

### The modes

`NEURAL_FORGE_PREUPSCALE` selects what happens at the DLSS submit:

| Value | What it does | Use |
|---|---|---|
| unset or `model` | Encode, the network, decode (the default): the network every frame while the camera is still and every second frame in motion, the edit cache carrying it between (`NEURAL_FORGE_EDIT_CACHE=off`: the network every frame, no cache at all). | Normal play. |
| `off` | Nothing; the 1.x path everywhere, byte-identical to 1.1.0. | A/B comparisons, rollback. |
| `dump` | Once (and again on each `shmctl capture`): write DLSS's colour, depth, motion vectors and the 1x1 exposure images to `~/.local/share/neural-forge/captures/preupscale-<ms>/` (`colour.rgba16f`, `depth.r32f`, `mvec.rg16f`, `exposure.json`, `meta.json`, `colour-preview.png`). The frame goes on untouched. | Getting real DLSS input for offline experiments. |
| `identity` | Capture and write the same bytes back, raw; no network. | The hold's own cost. Set `--set enabled=0` so the 1.x path does not run too. |
| `roundtrip` | The HDR encode and decode with the encoded frame as the answer; no network. | That the transform alone leaves the picture unchanged. |

```bash
cargo xtask gta-bench --host <host> pu-identity-1 VK_LAYER_neuralforge_neural NEURAL_FORGE_ENABLE=1 NEURAL_FORGE_PREUPSCALE=identity 'WINEDLLOVERRIDES=xinput1_4=b;dinput8=b'
```

`NEURAL_FORGE_PREUPSCALE_PAPER_WHITE=2.5` (or 4) tries another paper white in `model` or
`roundtrip` mode.

### The edit cache

In `model` mode the edit cache (ARCHITECTURE.md 4.10) runs the network on every hold while the
camera is still and on every second hold while it moves; `model_interval` does not change it (it is
the after-the-upscaler path's setting). `NEURAL_FORGE_EDIT_CACHE=off`, read once at start-up, runs
the network on every hold, bit for bit as 3.2.0 did: the A/B switch for benchmarks and the rollback.
The layer logs `edit cache off` when it is set, and the `[preupscale]` summaries count the holds
(`cached=0` with it off).

```bash
cargo xtask gta-bench --host <host> cache-off-1 VK_LAYER_neuralforge_neural NEURAL_FORGE_ENABLE=1 NEURAL_FORGE_EDIT_CACHE=off 'WINEDLLOVERRIDES=xinput1_4=b;dinput8=b'
```

### Offline tools

`cargo xtask hdr-encode` encodes a `dump` for the model and judges an answer
(`info`, `encode`, `judge`, `montage`); it is how E1b chose the encode. `crates/native/tests/rig.rs`
runs the network on a dumped frame on the real device (`NEURAL_FORGE_NATIVE_RIG=<dump dir>`,
`NEURAL_FORGE_NATIVE_MODEL` for another model directory) and compares the head with a reference.

### Fault injection

Set in the game's launch environment (for `cargo xtask gta-bench`, as extra arguments):

- `NEURAL_FORGE_FAIL_CREATE=N[@K]`: let K network builds through, then fail the next N. Exercises
  the retry schedule and the network's re-initialisation; frames go to DLSS untouched meanwhile.
- `NEURAL_FORGE_NATIVE_FAIL=chain`: report one counter-chain timeout at the 300th network frame
  (the graph is rebuilt with barriers, the history reset).
- `NEURAL_FORGE_NATIVE_SKIP_GRAPH=1`: record everything but the network's launches.

### The hold inside DLSS's command buffer (2.0.4; recorded into it since 3.8.1)

Where DLSS's buffer renders its own input (Crimson Desert, Cyberpunk 2077) the whole hold is recorded
into that buffer as the game records it (PRE_UPSCALER_DESIGN.md, "The hold inside DLSS's command
buffer"). Its lines: `hold inside DLSS's command buffer available on this device (family N); nothing is held
yet` per device at its creation, `noting the application's compute state from here on ...` at the first hold
point (that buffer, begun before, is not held), then `first hold recorded into DLSS's command buffer on this
device: WxH ...` and `holding inside DLSS's command buffer ...` once, `the first hold recorded into DLSS's
command buffer ran` once its buffer finished on the GPU; every 5 s `inside DLSS's buffer, last
5.0 s: held N, ran M, ...` (holds recorded, holds whose buffers ran, and each reason a hold point got
none, such as `waiting for the holds recorded in DLSS's buffers ...` while a change waits for the
buffers recorded before it); the 300-hold summaries are the ordinary ones, with `hold_ms` the CPU time
of recording the hold on the game's thread and the GPU times read back from each buffer once it ran.
A buffer whose compute state the layer cannot put back is not held (`a DLSS buffer is not held inside:
its compute state cannot be put back ...`, once). `NEURAL_FORGE_INLINE=off` turns it off.

## 6. Reading the logs

**Where they are.** Transitions and errors only (never per-frame lines) also go to the state log, `$XDG_STATE_HOME/neural-forge/layer.log`, which `neural-forge-cli doctor` reads. The full log goes to `NEURAL_FORGE_LOG` if set, otherwise to the game's stderr
(the Proton log; in `cargo xtask gta-bench` runs, `launch.log`). `NEURAL_FORGE_LOG_TIME=1` puts a Unix
timestamp on every line (to match them with `journalctl -k`).
`cargo xtask check-stalls [LOG]` checks a layer log for fence-wait timeouts and breadcrumb dumps
and summarises engage/disengage transitions and the frame rate.

### Layer lines

| Line | When | What it says |
|---|---|---|
| `[present] N fps (M/s composited by the effect on the finished frame, H/s with the model in the game's frame) over Ts; frame time p99 P ms, 1% low L fps (K intervals)` | every 5 s, per presenting process | The real presented frame rate, effect on or off, and the window's present-to-present intervals: their 99th percentile (nearest rank) and the 1% low, 1000 over the mean of the slowest 1% of them (at least one; the "1% low average"), from the latest 4096 intervals. |
| `[sync] WxH: total= capture_gpu= copy_out= meter= wait_answer= server= rest(readback+compose)= zc= gpu_capture= gpu_compose=` | every 300 composed frames (after the upscaler) | Per model frame: total time on the present thread; capture submit to observed completion (includes the game's own frame); CPU copy out (0 with zero copy); the white meter; the wait for the answer; the model server's own time; readback and compose; whether zero copy was used; the layer's own GPU time from timestamps. |
| `[preupscale] mode <mode> (default) in pid N` | once | The mode for this process. |
| `[preupscale] device ...: vkGetImageViewHandleNVX present, ...` or `no VK_NVX_image_view_handle, ...` | per device | Whether the device can hold at all. |
| `[preupscale] colour input: image 0x... (WxH R16G16B16A16_SFLOAT ...), depth ..., motion vectors ..., exposure input 0x...` | on (re)identification | What the layer recognised as DLSS's inputs. |
| `[preupscale] resources for WxH (padded PWxPH) built: zero-copy (SHM regions imported)` | per extent | The hold's resources. |
| `[preupscale] mode=model extent=WxH ... holds=N hold_ms median= capture_gpu_ms median= writeback_gpu_ms median= network_gpu_ms median= misses= (total ) holds_per_s=` | every 300 holds | The hold's cost and rate; `network_gpu_ms` is the network frame's GPU time. `holds_per_s` equals real fps when every frame is held. |
| `[preupscale] inside DLSS's buffer, last 5.0 s: held N, ...` | every 5 s while holding inside DLSS's buffer | What the hold did with its jobs (held, skipped and why). |
| `[preupscale] phases ms (median): prep= capture_wait= writeback=; capture_wait max= (session max , bound  ms)` | after each summary | Where the hold's CPU time goes. `capture_wait max` is the longest capture fence wait of the window and of the session, next to the bound it is waited with (`preupscale::FRAME_CAPTURE_WAIT`): the numbers to collect across loading, resolution changes, alt-tab and shutdown before that bound is changed. |
| `[preupscale] frame went to DLSS untouched: <why>` | at most once per 5 s | A miss: exposure not usable, the network not ready, a failure. |
| `[native] device created with the network's extensions and features, ...` or `the device cannot run the network: <why>` | per device | Whether the device can run the network. |
| `[native] model loaded and verified from <dir> in N ms`, `network built for WxH (field ..., chained ...) in N ms` | on the first hold, per extent | Loading and building the network. |
| `[native] <why>; frames go to DLSS untouched, trying again in N ms`, `the network is up again after N failed attempt(s)` | on a failed build | The retry schedule. |
| `[native] resetting the history (...)` | on a reset | A gap, another extent, or untouched frames. |
| `[native] answering the after-the-upscaler path's requests on queue N of family M` | once per device | The model server for the after-the-upscaler path is up. |
| `[preupscale] launch-bearing submits: N named the colour input, N undecided, N forwarded untouched; holds: N split, N inside DLSS's buffer` | every 3000 forwarded submits | Frame generation's submits being left alone; how many frames were actually held, by each hold (a submit that names the colour input may still be refused). |
| `[preupscale] no hold inside DLSS's buffer (identification N): <why>; colour input 0x… WxH FORMAT USAGE` | once per identification and reason | Why a launch naming the colour input got no hold inside its buffer (missing transfer usage, format, extent, layout, a suspended render pass, or left to the split). |
| `[hotkey] watching N keyboard(s) through evdev` / `watching XInput2 raw keys on :0` / `no way to read the keyboard here ...` | first poll | Which keyboard backend the toggle key uses. |
| `[layer] HDR: <conclusion> (swapchain FORMAT COLOUR_SPACE; surface offers ...; HDR metadata ...; gamescope WSI: yes\|no; Proton: Wayland on\|off\|unset, HDR on\|off\|unset)` | when the game's HDR verdict changes (a game-size swapchain created, its first HDR metadata) | The HDR verdict (`crates/layer/src/hdr_verdict.rs`): whether the game presents HDR10, and when not, whether its surface offered HDR at all and which switch is missing. |
| `[layer] fence wait timed out after 5s at <site> ...` | on a timeout | A driver stall without device loss; a breadcrumb dump follows. |

### `neural-forge-cli shmctl status`

The `# live status` block:

| Field | Meaning |
|---|---|
| `server_state` | The after-the-upscaler model server: 3 model failed, 4 running, 5 stopped (named in the output). |
| `model_up` | 1 when the network is built; 0 while it cannot be. |
| `server_frames` | Requests the model server has answered. |
| `server_upload_ms`, `server_eval_ms`, `server_readback_ms` | Its stage times for the last request. |
| `server_busy_ms` | Its whole time for its last slot-0 request. |
| `layer_reason` | The Status tab's line: the native network's ("native network running", or why not), or the second GPU's ("second GPU: ...") with `NEURAL_FORGE_OFFLOAD_GPU`. |
| `native_running` | 1 while the layer runs the network before the upscaler. |
| `layer_frames`, `layer_ms` | Frames the layer captured, and its last per-frame time. |
| `layer_capture_gpu_ms`, `layer_compose_gpu_ms` | The layer's own GPU time from timestamps (after the upscaler). |
| `preupscale_state` | 0 off, 1 waiting for DLSS input, 2 holding before the upscaler, 3 holding after DLSS, 4 both, 5 DLSS input identified but every frame refused (the model runs after the upscaler). |
| `preupscale_reason` | With state 5, why no hold runs now: the model switched off, a Placement with no pass before the upscaler, or the last refusal of the split hold or the hold inside DLSS's buffer (the log says each once: `[preupscale] no hold inside DLSS's buffer (identification N): ...` for the latter, `[preupscale] <why>; not holding` for the split). Empty otherwise. |
| `preupscale_extent`, `preupscale_hold_ms`, `preupscale_misses` | DLSS's render size, the last hold's CPU time, and holds whose answer did not make it. |
| `layer_measured_white`, `layer_composition_up` | The white meter, whether the compose is up. |
| `capture_request`, `capture_result`, `capture_path` | A capture waiting for the game, and what became of the latest one: written, failed or cancelled, why, and its files. |
| `hdr_verdict` | The layer's HDR verdict for the game's swapchain (the `[layer] HDR:` line), then `; desktop:` and the desktop's HDR state per display, read from GNOME (`org.gnome.Mutter.DisplayConfig`'s `color-mode`), KDE Plasma (`kscreen-doctor -j`), Hyprland (`hyprctl monitors -j`'s `colorManagementPreset`: `hdr`/`hdredid` is on; another preset is named as it is, since with `render:cm_auto_hdr` a fullscreen HDR game switches the display to HDR) or sway (`swaymsg -t get_outputs -r`'s `hdr`), or "gamescope session"; on COSMIC (no HDR yet), another desktop, or when the tool is missing or fails, "HDR state not detected" and why; "no game swapchain seen yet" before a game made one. |

The `# settings` block lists every live setting by name; `shmctl set NAME VALUE` and
`shmctl toggle NAME` change them.

## 7. Validation layers and the loader

- Load Khronos validation with synchronization checks alongside the layer:
  `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation VK_LAYER_VALIDATE_SYNC=1`. The older
  `VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` is deprecated and silently loses
  to it.
- To test a layer build without installing it, use `VK_ADD_LAYER_PATH`, not `VK_LAYER_PATH`: the
  latter replaces the search path and hides the system's validation layer manifest.
- `VK_LOADER_DEBUG=layer` prints the layer order (`vkCreateDevice layer callstack setup to:`,
  application at the top). The loader does not order implicit layers among themselves; use
  `VK_INSTANCE_LAYERS` to force an order (FRAMEGEN_SPIKE.md).
- The capture hot-path benchmark runs a real GPU: build the layer's release test binary, copy it
  to the host, and run it with `NEURAL_FORGE_BENCH=1` and the test name
  `capture_hot_path_cost_per_present`. Results are in HARDWARE_VALIDATION.md.

## 8. Checking the picture by eye

Numbers cannot say whether the picture looks right; the maintainer's eyes decide. The 2.0 check (about 15
minutes, GTA V Enhanced, launch option `NEURAL_FORGE_ENABLE=1 %command%`, DLSS Balanced):

1. Frame generation off. Story Mode, daylight, a street with signs and trees. Press F11 a few
   times. Does "on" look better (skin, foliage, edges, signs), and are the colours right?
2. Turn the camera quickly left and right. Any second copy of edges or text, smearing, or shimmer
   that isn't there with F11 off?
3. At night with headlights and street lights: blown-out lights, colour fringes, flicker?
4. Frame generation on in GTA's settings, at 2x, 3x and 4x: does it look and feel right with F11
   on? (Check the fps counter that frame generation actually engaged.)
5. Optional A/B with the 1.x path: set Placement to Finished frame in the Model tab, look at the same
   spots, then set it back to Auto.

Report better / same / worse for 1-3, how 2x/3x/4x look, and anything odd. The 2.0 result: an hour
of play at DLSS Frame Generation 4x, "everything is working beautifully" (HARDWARE_VALIDATION.md,
"2.0.0").

## 9. Release checklist

1. Bump `version` in the workspace `Cargo.toml` (`[workspace.package]`); `Cargo.lock` follows on
   the next build.
2. Add a `## X.Y.Z — YYYY-MM-DD` heading to `CHANGELOG.md`, with an em dash (`—`), not a hyphen:
   `cargo xtask sync-appdata-releases` only recognises that form. Move the release's entries out of
   "Unreleased".
3. Regenerate the AppStream releases list from the changelog, and check it:

   ```bash
   cargo xtask sync-appdata-releases && cargo xtask sync-appdata-releases --check
   ```

4. Run the checks in section 1.
5. For a release that changes the layer (above all `preupscale`): the game sweep on the test machine with the
   release build (section 11). Every run must pass; a game whose placement changed on purpose gets its
   `data/games.toml` entry updated, and every game that passed gets its `verified` and `verified_on`.
6. Commit, then tag `vX.Y.Z` and push the tag. `.github/workflows/release.yml` runs on `v*` tags:
   tests, the shader check, the smoke test, then builds the AppImage and its `.zsync` and publishes
   the release. The build fails rather than publish without the `.zsync`.
7. Deploy the release to the test machine and confirm the installed hashes (section 2).

## 10. Reverse-engineering toolkit

Installed on the test machine 2026-10-06. The decompilers below are for this project's own binaries
and open-source ones, not for NVIDIA's DLLs or kernels. The wider survey is [RE_TOOLKIT.md](RE_TOOLKIT.md).

| Tool | Where | Registered as | Health check |
|---|---|---|---|
| REA 4.1.0 (MCP + CLI) | `~/.local/bin/rea`; MCP runs `npx -y rea-agents@4.1.0 mcp` | `rea` (Claude Code, user scope) | `rea doctor --format json` |
| Ghidra 12.1.4 | `/opt/ghidra`, JDK 21 at `/usr/lib/jvm/java-21-openjdk-amd64` | (used by both MCP servers) | `rea doctor --provider ghidra --format json` |
| ghidra-headless-mcp 0.1.0 | `/opt/ghidra-headless-mcp`, venv in `.venv` | `ghidra` (Claude Code, user scope) | `/opt/ghidra-headless-mcp/.venv/bin/ghidra_cli --fake-backend call health.ping` |
| Hopper 6 demo (REA's optional provider) | `/opt/hopper/bin/Hopper`, run by REA on a private Xvfb display | (through REA) | `rea doctor --provider hopper --format json` |
| cuobjdump, nvdisasm 13.4.92 | `/opt/cuda-binutils-13.4`, linked from `/usr/local/bin` | none | `cuobjdump --version` |

Notes:

- **CUDA binutils come from NVIDIA's redistributable tarballs**
  (`developer.download.nvidia.com/compute/cuda/redist/`, SHA-256 checked against
  `redistrib_13.4.2.json`), not from Ubuntu's `nvidia-cuda-toolkit`. That package is CUDA 12.4,
  too old for Blackwell's `sm_120`, and it installs `libnvidia-compute-595`/`-590` and
  `nvidia-kernel-common-595`, which would sit on top of the runfile driver installed separately. Do
  not install it.
- **REA needs a provider named** when more than one supports a target: set
  `REA_ANALYSIS_PROVIDER=ghidra` (the `--provider` flag exists on `doctor` but not on
  `inspect-artifact`). REA's Ghidra path rejects Windows DLLs; the Hopper demo cannot save and
  stops after 30 minutes.
- **Ghidra's first analysis of a binary is slow**: `program.open` on the 2 MB Rust coreutils
  `/bin/ls` took about 15 minutes of auto-analysis. Pass `--update-analysis false` to open without
  it when only symbols, strings or bytes are needed. For multi-step work start the persistent server
  (`ghidra_cli --ghidra-install-dir /opt/ghidra server start`, then `server stop`) so the JVM starts
  once.
- **Neither Ghidra MCP server needs a GUI.** `rea` and `ghidra` appear in `claude mcp list` from any
  directory.

## 11. The pre-release game sweep

`cargo xtask game-sweep` runs the tested games installed on the test machine, one after another, each through
its built-in benchmark, and prints a pass/fail table. What it runs is `scripts/game-sweep.toml` (one `[[run]]` per
run: the game's app id, its arguments, its recording window and recorder, frame generation, how long to watch, HDR and Ray Reconstruction, and the game
settings the run sets); what each run must show comes from the game's entry in `data/games.toml` (its placement,
or `placement_rr` with Ray Reconstruction on; HDR10 for a run with `hdr = true`, SDR otherwise). The work is
done by `crates/supervisor/examples/game_sweep.rs`, which the task builds; its unit tests run in `cargo test`.

```bash
# on the test machine, in tmux; the release build under test in place of the installed layer:
cargo xtask game-sweep --layer target/release/libneural_forge_layer.so --cli target/release/neural-forge-cli
cargo xtask game-sweep --dry-run            # each run's launch options, settings edits and expectations
cargo xtask game-sweep --only cyberpunk,gta # some runs
```

Every run is started by Steam (`steam steam://rungameid/<appid>`), on the Proton Steam has for the game; a game is
never launched around Steam (a direct launch through `cargo xtask gta-bench` once ran GTA on that script's default
Proton, without Neural Forge's NGX wrapper). The launch options carry Neural Forge (`NEURAL_FORGE_ENABLE=1`, the
game's executables), the run's log (`NEURAL_FORGE_LOG`), `PROTON_ENABLE_WAYLAND=1 PROTON_ENABLE_HDR=1` for an HDR
run, and the run's arguments after `%command%`, each switch with its values as one unit (Cyberpunk 2077:
`--launcher-skip -skipStartScreen -benchmark`; GTA V Enhanced: `-benchmark -benchmarkIterations 1
-benchmarkFrameTimes`; both built-in benchmarks quit when done). Steam rewrites its config when it exits, so for
each run the sweep shuts Steam down, writes the options, starts Steam with the session's environment
(`systemd-run --user`, so `environment.d`'s variables apply as at login), runs the game, then shuts Steam down
again, puts every account's `localconfig.vdf` back byte for byte and starts it again if it was running.

Each run sets the game's own resolution to 2560x1440 and leaves the desktop at 2560x1440, 288 Hz, VRR (since 2026-11-12: at 4K
the 12 GB card ran out of video memory with Ray Reconstruction and the model after DLSS; LESSONS.md). The run's game
settings (`edit_file`: Cyberpunk 2077's `UserSettings.json` for the resolution, HDR10 PQ and Ray Reconstruction;
GTA's `settings.xml` for the resolution and `FrameLimit` 120, which keeps its frame generation on, see LESSONS.md)
are set from the file as found before each run and put back byte for byte afterwards. `--layer` puts a build in
place of the installed layer for each run and the channel directory (`/tmp/neural-forge-$UID`) aside, so that build
makes its own; both are put back, the layer hash-checked. All of this also happens after an error or
Ctrl-C; `restore:` lines say what was put back. A panic aborts the sweep (the workspace builds with
`panic = "abort"`) and puts nothing back: the files as found are in `<out>/<label>/` (`localconfig/`,
`<settings file>.as-found`, `libneural_forge_layer.so.as-found`).

While a game runs the sweep reads `neural-forge-cli shmctl status` every 5 s (`--cli`: the build's CLI, which reads
its channel version) and stops after the run's `seconds` in the expected placement, when the game quits by itself,
or after `timeout` without the placement; then it ends every process of the game's prefix. A run passes when:

- the expected `preupscale_state` was reached and the edit cache counted holds (the model ran in the game's frame);
- it kept the placement: after reaching it, at most one status sample (5 s) is neither holding nor the game's own
  pause (`preupscale_state=6`, a menu or loading screen); the table's `lost` column counts them. Another placement
  (after DLSS falling back to before the upscaler) and the VRAM guard pausing the model (states 1 and 5 with its
  reason) count as lost;
- with `frame_generation = true`, the layer's presents per DLSS evaluate (`layer_frames` over `ngx_matched`, over
  the samples that hold, each 5 s with at least 25 evaluates) are at least 1.5: the `FG` column (`x3.0` with
  Cyberpunk 2077's 3x, `x1.0` when it is off, `-` when not measured or above 4.5, which is not believed);
- `preupscale_misses` is 0, no device was lost, the log has no `[panic]`, the kernel logged no `NVRM: Xid` since the
  run began, and the HDR verdict says HDR10 for an HDR run and SDR otherwise;
- the picture is right, judged with the model running: every status sample over the recording holds the run's
  placement (not even the game's pause) and holds grow over it, and the game did not exit while it was made. Every
  run is recorded for 10 s, `record_after` seconds after the placement was reached (`--vw`, default
  `~/scratch/vw/bin/vw`: `vw replay start` before the game, so the recorder has its video memory first, with its
  files in `<out>/recorder`; then the last 10 s of `vw replay save`, made on a thread while the sampling goes on;
  the recorder's log is `<label>.mp4.log`). The sweep refuses to start while another GPU Screen Recorder runs (a
  second one fails to capture), and a run is not started when its recorder does not start. A run with `recorder =
  "cpu"` encodes on the CPU (`VW_ENCODER=cpu`, 1920x1080, about 20 MiB of video memory against the GPU encoder's
  ~310 MiB), which keeps only about 115 of 150 frames a second, fewer than vw's thresholds were set with: only for a
  run where the GPU encoder leaves the model too little video memory (none at 1440p). `vw analyze` must flag nothing
  (a colour flash: frames tinted against their neighbours, frames alternating between two states, black frames,
  freezes); the table's `picture` column says `ok` or `FAIL`. Log numbers alone never pass a run: look at each run's
  contact sheet (`<label>-vw/sheet.jpg`) against the game with the model off as well. `--no-record` makes no
  recording, and every run then fails.

The recording windows are usually clear of what is known in the benchmarks (the time from the launch to the
placement varies, so not always): GTA's is in pass 4 (`record_after` 80; passes 0-3 have black loading screens
between them), Cyberpunk 2077's on the street after the bar (`record_after` 22).

Each run's layer log, its status samples (`<label>.samples`) and `results.txt` go to `--out` (default
`~/nf-sweep/<unix time>`).

Each run takes the GPU lock (`--lock`, default `$NF_GPU_LOCK`, else `~/scratch/gpu.lock`, an `flock`; waiting
while another run holds it) from before it changes anything until everything is put back, and lets it go between
runs, so other work on the machine goes in between; a run whose game is already open is skipped. The sweep refuses
to start while the Neural Forge window is open. A parent that holds the lock already sets `NF_GPU_LOCK_HELD=1`. A run takes 4 to 8 minutes, Steam's two restarts included.

The ignored Rust/C++ migration comparator requires
`NEURAL_FORGE_NATIVE_CPP_GOLDEN=/absolute/path/libneural_forge_cpp_golden.so`,
the frozen original C++ ABI-7 oracle retained outside the checkout. It loads it
with test-only `libloading`; this is not an application backend setting. Both
Rust synchronization modes are checked against the reference. The default
chained path is measured in alternating GPU timestamp pairs.

The virtual controller helper is `cargo xtask pad serve`. It uses the same
Xbox 360 identity and button/hat/stick command protocol as the former Python
helper, through `/tmp/neural-forge-<uid>/pad.fifo`. `game-reg` writes that FIFO.
The task needs access to `/dev/uinput`; it creates a controller only with `serve`.
`cargo xtask pad --self-test` records commands and checks a private scratch FIFO
without creating an input device, starting a game, or sleeping for command holds.
The evdev crate owns uinput setup and event synchronization.

## Bridge upload measurements

`cargo xtask finished-frame-probe --bridge-bench BIN_DIR PAN OUTPUT.tsv` compares a built layer with the
same instrumented `pan` and v1 viewer at 720p and 1440p, full and small networks, on one card through
`NEURAL_FORGE_OFFLOAD_GPU=same`. It uses the runner's X display or an available local :0 session, otherwise private Xvfb,
and scratch HOME/XDG state. It never changes the display mode. Keep the
baseline library before changing it. `pan --present-times CSV` and probe `--metrics CSV` pair source
present numbers with completion times; the viewer's normal copy-only latency is not bridge latency.
See [BRIDGE_MEASUREMENTS.md](BRIDGE_MEASUREMENTS.md) for the method, results and two-card limits.
`cargo xtask finished-frame-probe --bridge-tests` runs the layer suite on lavapipe with core and
synchronization validation and fails on any validation warning or error.
