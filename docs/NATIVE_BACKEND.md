# Native model backend (3.0)

The plan: run the neural rendering network inside the layer, on the game's own device, with
[OpenDLSS-NR](https://github.com/maanHimself/OpenDLSS-NR) (MIT), and retire the Windows helper, the
Wine/Proton runner, the shared-memory hand-off, the NGX DLL at run time and the caller-identity spoof.
Branch `native-backend` only; nothing merges, tags or releases until the maintainer has judged the results.

This file is written as the work goes. Every attempt, including the failed ones, is in "Attempt
log" so the next one starts from it.

## Phase 0: go or no-go (2026-10-07)

**Verdict: go, with two cautions.** (the maintainer: go, 2026-10-07.) All three gates hold on the test machine:

| Gate | Needed | Measured |
|---|---|---|
| Model directory loads and benches | yes | yes: `nr::Model` loads it with SHA-256 verification on; bench runs at all four sizes |
| Network time at 1485x836 (1440p Balanced input) | <= 5.5 ms | **5.496-5.500 ms** (minimum of 40, three runs) |
| Network time at 2228x1253 (4K Balanced input) | <= 13 ms | **10.68-10.70 ms** |
| Output matches the helper's | within rounding | **bit-exact** on six GTA V frames (single frame, no history) |

The cautions:

1. **1485x836 passes by 0-4 µs.** The median there is 5.58 ms, and with counter chaining off the
   minimum is 5.93 ms. On an idle GPU the network alone is about 0.7 ms slower than the helper's
   in-game 4.8 ms at that size. The native path saves the hold's other costs (`capture_wait` 3.6-4.4
   ms, optical flow about 0.45 ms, the `C`/`W` copies 0.68/0.52 ms GPU; ARCHITECTURE.md 4.8), so
   the frame rate can still come out ahead, but success criterion 2 (fps equal or better at 1440p)
   is not settled until Phase 3 measures it in game. At 4K the network is clearly faster than the
   helper (10.7 vs 13.4 ms).
2. **Only the single-frame network is proven equal.** The comparison runs the first frame after a
   history reset on both sides. With history, NGX does the reprojection itself from Neural Forge's
   optical flow; the native path will do it from the game's DLSS motion vectors with OpenDLSS-NR's
   demo rules (frame.md). Those can differ, and nothing in Phase 0 compares them. Phase 1's capture
   pairs are where that shows.

### 0.1 Driver capabilities

RTX 5070 (12 GB), driver 615.71.09, Vulkan 1.4.351.

| Extension / feature | Present |
|---|---|
| `VK_KHR_cooperative_matrix` (rev 2) | yes |
| `VK_NV_cooperative_matrix2` (all seven features) | yes |
| `VK_EXT_shader_float8` (`shaderFloat8`, `shaderFloat8CooperativeMatrix`) | yes |
| `VK_NV_cuda_kernel_launch` (rev 2) | yes |
| `VK_KHR_pipeline_executable_properties` | yes |
| `VK_KHR_shader_clock` | yes |
| `VK_NV_shader_sm_builtins` | yes |
| `maintenance4` | yes |
| Cooperative matrix E4M3 x E4M3 with f16 accumulation (K 32) | yes (also f32 accumulation, and E5M2) |

The cooperative-matrix component types come from dlss5vk's `DLSS5VK_LIST_EXTENSIONS=1` listing of
the coopmat2 flexible-dimension table (workgroup and subgroup scope, 32-256 invocations). Because
`VK_NV_cuda_kernel_launch` is present, the PTX route is used and the GLSL fallback numbers were not
needed.

### 0.2 OpenDLSS-NR: the contracts

Commit **`9d08f4184bbcb9d858e2fb7a7834ec0837a9d2f1`** (the same one OPENDLSS_REVIEW.md read; four
commits, no releases). Read in full: README.md, docs/network.md, numerics.md, weights.md,
execution.md, frame.md, demo/README.md, checked against the code.

**Input**: f32 `[field rows][16]` over the padded field:

| Lane | Content |
|---|---|
| 0-2 | Gaussian noise, Box-Muller from a hash of the padded-field `(x, y)` and `seed`, each rounded to half |
| 3 | 1.0 |
| 4-6 | the centred proxy `f16((f16(c) - 0.5) * 0.125)`; proxy `c` = sRGB of the shoulder of `scene / paperWhite` (shoulder above 0.75: `0.75 + 0.25 (1 - exp(-5.770780 (v - 0.75)))`), rounded to half |
| 7-9 | the centred reprojected previous **output** (Catmull-Rom, five taps, clamped to the valid rectangle, no colour clamp), or a copy of 4-6 where there is no history (first frame, reset, or the pixel came from off screen) |
| 10 | style / 128 (0, 1 natural, 2 cinematic) |
| 11 | local tone |
| 12-14 | auto-mask on: `1, skin (< 0 means structure), structure`; off: `structure, -1, -1` |
| 15 | 0 |

Seed: the demo uses its frame counter. The padding (right and bottom) mirrors the image
(`2·valid - x - 2`) with its own noise.

**Output**: f32 `[field rows][4]`: an RGB residual on the proxy and one temporal-blend logit. The
composite: `neural = clamp(proxy + rgb / 4, 0, 1)`, then, with history,
`weight = clamp(sigmoid(logit) · clamp(blendScale, 0, 1), 0, 1)` and `neural = lerp(neural,
history, weight)`; `history' = truncate-to-half(neural)`. `blendScale` is the model's one
`block70.layer0.blend_scale` value (0.7397). The demo then applies style, intensity and
`upgradeToneMap` (luminance ratio plus Oklab hue), the same rule as Neural Forge's own composite.

**Field padding**: per axis, `align = 2^reductions(valid)` (64, or 128 when level 0 needs the extra
step), `field = max(320, alignUp(valid, align))`, plus one more `align` on the width when both axes
are multiples of `4·align`; any valid size of at least 33 px is accepted. The field decides the
window grid, so it changes pixels inside the image and cannot be chosen by the host. For the sizes
here: 1485x836 and 1486x836 -> 1536x896, 2228x1253 -> 2304x1280, 2560x1440 -> 2560x1472,
3840x2160 -> 3840x2176.

**Adopting a device** (demo `NrPass`): `vk::Context(instance, physical, device, family,
queueIndex)` loads every function through volk's process-global pointers and repoints them at that
device; it creates its own command pool, two 8192-set descriptor pools, a 256 MiB host-visible
staging buffer, and destroys only its own objects. Per frame the demo records four pre-recorded
secondary command buffers (`[history parity][NR off, on]`) into the host's primary buffer, ordered
by barriers alone: no semaphores, no fences. Everything outside the frame (uploads, the warm-up
run, resize, the barrier fallback) uses `vkQueueWaitIdle` or `vkDeviceWaitIdle` and assumes the
renderer is idle; on a one-queue family it shares the renderer's queue on that assumption. Only one
network frame may be in flight: activations, chain counters and the status word are single
instances. Device requirements (`vk::DeviceRequirements`): the four kernel extensions above plus
three tooling ones that no shader uses, and `shaderInt16/64`, 8/16-bit storage, `shaderFloat16`,
`shaderInt8`, the Vulkan memory model with device scope, `hostQueryReset`, `bufferDeviceAddress`,
`subgroupSizeControl`, `computeFullSubgroups`, `synchronization2`, `maintenance4`, and
robustBufferAccess **off** (about 15% cost).

What this means for Phase 1, all of which the demo never had to solve: calls must go through the
layer's next-layer dispatch, not volk; the out-of-frame `WaitIdle`s must become bounded waits under
the layer's queue lock; the chain-timeout status word is read without a fence and the fallback is a
process-wide switch; and the inputs come from DLSS's registered images (HDR colour, `RG16F` motion,
the 1x1 exposure), not from Filament.

### 0.3 dlss5vk on Ubuntu 26.04

In the scratch clone (`~/scratch/OpenDLSS-NR/linux/`, not in this repo): `CMakeLists.txt`,
`build.sh`, `run_ptx.py`, `linux-port.patch` and `load_check.cpp`.

- Pins from upstream's `scripts/fetch_tools.ps1`: glslang (official Linux release binary),
  Vulkan-Headers and volk (this repository's current pins: `cargo xtask fetch-native-tools`). CMake 3.31.12 portable (the machine has
  no system cmake), Ninja 1.13.2 and GCC 15.2 from the system.
- Shaders: `glslang -V --target-env vulkan1.3 -I shaders`, one `.spv` per `.comp` (13). PTX: the
  generator invocations of `build_shaders.ps1` (78 files) under Python with `-I`, through
  `run_ptx.py`, because `-I` drops the script's directory from the import path.
- Source changes for GCC (`linux-port.patch`): `#include <cstring>` in `vk_context.h`; the nested
  `Kernels::Chain` struct moved to namespace scope as `KernelChain` (GCC refuses a default argument
  of a nested class with default member initialisers), with `using Chain = KernelChain;` left in
  the class. Nothing else.
- `load_check` (not upstream): constructs `nr::Model` with hash verification on, which `bench`
  does not (`runBench` passes `false`).

### 0.4 The model directory

The imported `nvngx_dlssnr.dll` is **build 310.8.0.0** (`VS_FIXEDFILEINFO`), the build whose output
was compared with NVIDIA's runtime (0.6). Since 3.1.0 the extractor takes any build carrying the same
network (the shape check, below).

**Where the weights are.** Only interface metadata and data were read: the PE section table, the
resource directory, and one data resource's own framing. No code in the DLL was read. The DLL has
two resources, `RT_VERSION` and `RT_RCDATA "WEIGHTS_HT"` (147,695,410 bytes, byte entropy 6.55
bits: stored, neither compressed nor encrypted). Its layout:

| Field | Bytes |
|---|---|
| total length (equals the resource size) | u64 |
| then 153 records, end to end: | |
| name length `n` | u64 |
| name `blockB.layerL.parameter` | `n` |
| record length `a`, counted from the end of this field | u64 |
| `a` again | u64 |
| tensor length | u64 |
| kind, always 1 | u32 |
| the tensor | tensor length |
| trailer (u64 0, u64 1, u32 tensor length / 2), not read | 20 |

The 153 tensors are `block0..70.layer0..4.layer` plus `block70.layer0.blend_scale`, 147,683,778
bytes (140.84 MiB) in total.

**The extractor**: `neural-forge-cli extract-model DIR` (`crates/supervisor/src/model.rs`; `DIR`
holds the DLL or is the DLL). It walks the records refusing any surprise in their framing (a total
that disagrees, a kind other than 1, differing record lengths, a tensor overrunning its record, a
name outside the pattern), checks the network's shape (below), and writes `paths::data_dir()/model`:
`manifest.json` plus `model/<stage>.e4m3`, each file through a temporary name and a rename. (Since 3.7.0
that layout is one network's directory, `model/full` or `model/small`: `extract-model` writes every
network the DLL carries, the whole model directory replaced as one, and the `network` setting picks the
one the layer loads; "The small network" below.) Eleven
stages by resolution: `encoder32` (blocks 0-4), `encoder64` (5-8), `encoder128` (9-14),
`encoder256` (15-22), `encoder512` (23-30), `vit` (31-38), `decoder512` (39-47), `decoder256`
(48-55), `decoder128` (56-61), `decoder64` (62-65), `decoder32` (66-70); tensors 16-byte aligned
in each file. The manifest also records the source DLL's build and SHA-256. Stage hashes are
upper-case hex (the loader, `crates/native/src/model_file.rs`, takes either case). The output
directory is ignored in `.gitignore` (`/model/`, `*.e4m3`) in case it is ever written inside the
tree. Extraction takes 0.26 s.

**The shape check (3.1.0).** Until 3.0.0 anything but build 310.8.0 was refused. That gate was the
project's own, not a technical limit, so the extractor now checks the network instead:
`check_shape` compares the records with `crates/supervisor/src/model_shape.rs`, a table of the 153
tensors the graph implements, each name and byte length (147,683,778 bytes in all). The table was
generated by `cargo xtask gen-model-shape` from the `tensors` array (`name`, `byteLength`) of the
manifest extracted from build 310.8.0.0; it holds no tensor bytes and no hashes of them. It describes
the network the graph in `third_party/opendlss-nr` builds, and changes with it. A build whose
records hold the same set of names, each the same length, is extracted whatever its version. Any
other is refused before anything is written, with a report: tensors, blocks and bytes found against
expected; names expected but missing; names present but not expected (a repeated name included);
names with a different length (`name: found N, expected M`), ten of each; and "This DLL carries a
different network. Neural Forge needs new graph code for it." A retrain that keeps the architecture
passes; `blend_scale` is read from the weights (`nf_native.cpp`), so a new value is picked up.
`VERIFIED` (the full network of 310.8.0 and 310.9.16, the small one of 310.9.16) lists the networks and builds whose output was compared bit for bit with
NVIDIA's runtime; the manifest's `source.verified` says whether the source build is one, the CLI,
the Setup tab and the layer's load log line show it, and it gates nothing. A manifest without the
field was written by 3.0.0, from 310.8.0. Fifteen unit tests run the walk, the shape check and the
extractor on synthetic PE images and blobs, with a small table in place of the real one.

**Checks, in the order the handoff set:**

1. Every tensor's length against OpenDLSS-NR's layouts (`fusedLayout`, `preFusedLayout`,
   `upsampleFusedLayout`, `postFusedLayout`, and the split-512, ViT and transition slices the graph
   reads; script `~/scratch/probe/layoutcheck.py`): 142 of 153 equal the layout's sum exactly. Ten
   (block 4, block 30 `layer4`, blocks 31-38 `layer0`) are the sum plus 16 bytes, and those 16
   bytes are zero in all ten: the trailing padding weights.md lists. `blend_scale` (2 bytes)
   decodes to 0.73975, the 0.7397 OpenDLSS-NR names for the shipped model.
2. `nr::Model` loads the directory with SHA-256 verification on (`load_check`): ok.
3. `dlss5vk bench` runs on it at all four sizes (0.5), and `parity` is bit-exact against the
   helper (0.6).

### 0.5 Network time on the test machine

`dlss5vk bench`, idle GPU (only the desktop and remote-desktop daemon, 0% utilisation, 854 MiB in
use before), minimum and median over 40 frames, three runs. VRAM is the peak of `nvidia-smi`
sampled every 100 ms during the run, minus the idle 854 MiB (the bench's whole process: weights,
activations, staging).

| Valid size | Field | Min, ms (3 runs) | Median, ms | `DLSS5VK_CHAIN=0` min / median | VRAM | Dispatches |
|---|---|---|---|---|---|---|
| 1485x836 | 1536x896 | 5.498 / 5.500 / 5.496 | 5.58 | 5.934 / 5.994 | +945 MiB | 249 |
| 2228x1253 | 2304x1280 | 10.690 / 10.698 / 10.683 | 10.90 | 10.941 / 11.172 | +1511 MiB | 249 |
| 2560x1440 | 2560x1472 | 13.408 / 13.361 / 13.351 | 13.76-13.89 | 13.656 / 13.979 | +1810 MiB | 249 |
| 3840x2160 | 3840x2176 | 30.017 / 30.046 / 30.059 | 31.31-31.36 | 30.101 / 31.262 | +3474 MiB | 248 |

No chain watchdog timeout in any run. About 6% slower than upstream's RTX 4070 SUPER at 1440p and
4K (12.6 / 29.3 ms), which fits the smaller GPU. Chaining is worth 0.44 ms at 1485x836, 0.25-0.3
ms at the middle sizes, nothing measurable at 4K. The sm_89 PTX is JIT-compiled by the driver on
first use, and every module loaded (each run builds the full PTX route). `parity` resubmits the
production schedule three times and compares it with the same graph under barriers; it agreed on
every frame in 0.6, so repeated runs are identical on this GPU.

### 0.6 Against the helper

Six GTA V Enhanced frames from earlier `NEURAL_FORGE_PREUPSCALE=dump` captures (DLSS's colour input
at 1485x836 with the game's exposure; frames 3, 3722, 5089, 7679, 8892, 10011). Two older dumps
without `exposure.json` were skipped. No game was run for this. For each frame:

1. Encode it exactly as the layer does (`cargo xtask hdr-encode encode DUMP opendlss --white 3`:
   the game's exposure, paper white 3, the shoulder, sRGB, half) and pad it to 1486 columns by
   repeating the last one, as the layer does for an odd width.
2. Send it to the helper with `trigger_helper_roundtrip --rgba16f` 32 times (the feature builds),
   wait 2 s (the helper resets the model's history after 500 ms without an answer), then once more:
   that answer is NGX's first frame after a reset, with no history. Helper settings as the maintainer has
   them: style 0, intensity 1, tone 1, structure 1, skin -1, auto-mask on, preset 0.
3. Run the same 1486x836 bytes through `dlss5vk parity` as a proxy fixture (conditioning style 0,
   tone 1, structure 1, skin -1, auto-mask on, seed 0) with the helper's answer as the f32 native
   output.

**Result: bit-exact on all six** (`composed RGB vs native output: bit-exact (3726888)`): every
half-float of `truncate-to-half(clamp(proxy + rgb/4))` equals the helper's answer. So NGX's answer
is the network's `neural` value, before any blend or tone upgrade, and the native network computes
it identically.

What had to match, found on the way (frame `d1`, 1485x836):

| Run | PSNR vs helper | Within one 8-bit code | Edit-field correlation |
|---|---|---|---|
| 1485 columns, seed 0 | 50.7 dB | 94.3% | 0.9957 |
| 1485 columns, seeds 1, 2, 3, 7, 42 | 47.2-47.5 dB | 85.6-86.2% | 0.990 |
| dlss5vk seed 0 against dlss5vk seed 1 | 47.5 dB | 85.7% | 0.991 |
| **1486 columns (the bytes NGX got), seed 0** | bit-exact | 100% | 1.0 |

- **The seed.** NGX's first frame after a reset uses the noise of seed 0. Any other seed differs
  from it by as much as two seeds differ from each other. Whether NGX's seed then counts frames
  (as the demo's does) is not tested here; with history in play it matters only for matching
  NGX's exact noise, not for the look.
- **The valid size.** The layer sends 1486 columns; with 1485 the field is the same (1536x896) but
  the extra real column changes the window contents, and the ViT spreads that over the whole frame
  (50.7 dB). The native path will see the true 1485 and does not need the padding column at all.
  The difference between the two is far below anything visible (50.7 dB, mean 0.002 on 0..1).

Files: `~/scratch/cmp/` on the test machine (`fx-dNw-s0/` fixtures, `cmp-*.png`: proxy, helper,
native and the difference x8 side by side). Not in the repo: they hold game frames and model
output.

### Not in this repo, on purpose

NVIDIA's weights are never committed, uploaded or packaged. The model directory lives in the user
data directory, the DLL stays where `import-binaries` put it, and the scratch clone, fixtures and
captures stay on the test machine.

## Phase 1: the network inside the layer (2026-10-07)

**Status: working in GTA V before the upscaler.** Every DLSS frame goes through the network on the
game's own device; the helper is not running. Failure paths tested. Open items at the end of this
section.

### 1.1 Vendoring and the build

- OpenDLSS-NR: upstream `src/` (minus `main.cpp` and `verify.cpp`), `shaders/`, `scripts/ptx/` (the PTX generators, ported
  from Python to Rust after 4.6.0: `ptx/`, the `opendlss-nr-ptx` crate, with byte-identical output),
  `LICENSE`, `NOTICE`, at `9d08f41`. Vendored in `third_party/opendlss-nr/` until 3.4.0; from 3.4.0 to
  3.8.6 `cargo xtask fetch-native-tools` fetched the commit (SHA-256 pinned) into `tools/native/OpenDLSS-NR`
  and applied the patches kept in `third_party/opendlss-nr/patches/`. After 3.8.6 the source was taken
  back into `third_party/opendlss-nr/` with the ten patches applied, and is this project's to change:
  upstream (unchanged since 2026-09-21) is no longer tracked, and `UPSTREAM.md` there lists the ten
  changes with their reasons. The first four: 0001 and 0002 the two GCC fixes, 0003 the asset loader (kernels come from
  memory, not a directory), 0004 the adoption inside a layer (next layer's proc addresses, bounded
  waits, no `vkDeviceWaitIdle` on an adopted device, a dispatchable-init hook, `CONCURRENT` buffers
  over two queue families). ATTRIBUTION.md has the row.
- `crates/native` (`neural-forge-native`): `build.rs` compiles the 13 GLSL kernels with the pinned
  glslang and generates the PTX kernels at build time (the `opendlss-nr-ptx` build-dependency: upstream
  `build_shaders.ps1`'s 78 generator invocations, less the two FFN kernels nothing launches),
  embeds both (`.incbin`), and compiles the network's C++ with the glue (`cpp/nf_native.cpp`) into the
  rlib. Nothing prebuilt is committed. `cargo xtask fetch-native-tools` fetches glslang,
  Vulkan-Headers and volk (the versions and SHA-256 pinned there) into `tools/native/`
  (ignored); CI runs it. A clean native build takes 3.5 s.
- libstdc++ is linked statically and nothing of the C++ is exported: the layer's `NEEDED` list is
  unchanged (`libgcc_s`, `libm`, `libc`, `ld-linux`), its dynamic symbols too. volk is compiled as C++
  in its own namespace (`VOLK_NAMESPACE`): as C its `vkGetInstanceProcAddr` and friends clashed with
  the layer's exported entry points. The layer grew from 2.0 MB to 8.9 MB (5.5 MB of it PTX). It now
  needs glibc 2.38 (GCC 15's libstdc++ and the vendored objects use `__isoc23_strtol`).
- The 32-bit layer does not link the native crate (`[target.'cfg(target_arch = "x86_64")']`); see 2.4.
- `crates/native/tests/rig.rs` (runs with `NEURAL_FORGE_NATIVE_RIG=<dlss5vk dump>`): a device made
  with the layer's additions, the network loaded on a compute-only family's queue and executed from
  a graphics queue, the head compared with dlss5vk's for GTA frame d1: **bit-exact**, three runs
  identical, no chain timeouts, 5.51 ms back to back (dlss5vk: 5.50 ms). The recorded secondary costs
  nothing against recording the graph straight into the primary (5.51 vs 5.60 ms).

### 1.2 Device setup

`NeuralForgeInstanceHooks::create_device` (`crates/layer/src/lib.rs`), on an NVIDIA device with the
pre-upscaler path on and `NEURAL_FORGE_BACKEND` native: `nf_native_device_extend` checks every
requirement and merges the network's features into the application's own chain. A flag whose Vulkan
1.1/1.2/1.3 aggregate structure the application chains is set there (and put back after the call);
otherwise the feature's own structure is prepended to a copy, and the extension added. Extensions
added: `VK_NV_cuda_kernel_launch`, `VK_KHR_cooperative_matrix`, `VK_NV_cooperative_matrix2`,
`VK_EXT_shader_float8`, and the promoted ones the device lists. The three tooling extensions
upstream enables (pipeline executable properties, shader clock, SM built-ins) are not: no kernel
uses them. robustBufferAccess is left as the game asked. A device that lacks a requirement, or a
request the driver refuses, is created exactly as the game asked, and the log names the first
missing requirement. An instance the application created for Vulkan 1.2 or older (its
`VkApplicationInfo::apiVersion`, which the layer keeps from `vkCreateInstance`) is refused the same
way: a device's API version is the lower of its instance's and the GPU's, and below 1.3 neither the
kernels' SPIR-V 1.6 nor the 1.3 core commands the vendored code calls are there (DXVK and
vkd3d-proton create 1.3 instances).

### 1.3 The game's device, and which queue does what

- **Loading** (the model, the weights' device copies, the kernels, the first run that makes the
  driver compile the PTX, the graph's recording): a queue the layer adds in a compute family without
  graphics (family 2 on the RTX 5070), used by the network's loader thread only. Buffers are
  `CONCURRENT` over that family and the game's graphics family. The first version used a queue of
  the game's graphics family and faulted the game's channel (Xid 32, device lost) while GTA rendered;
  the layer had already met this with its side queue (Xid 69, Crimson Desert). Nothing else uses the
  loader's queue, so no lock is needed there; every wait on it is bounded (5 s).
- **Every frame**: the game's own queue, inside the game's own DLSS submit, which the layer already
  splits (`preupscale::submit_around`, under the game's external synchronization of that queue: the
  layer is inside the game's `vkQueueSubmit` call). Order: the capture `C` (exposure, encode, the
  motion vectors' copy), `N[parity]` (preprocess, the recorded graph, composite), the write-back `W`
  (decode over the colour input), then DLSS. Each opens with a barrier from `ALL_COMMANDS/MEMORY_WRITE`
  to what it reads; the ordering argument is the helper hold's, minus the host round trip. No
  semaphores, and no CPU wait in the frame: the only wait is the next hold's bounded wait for the
  previous hold's `W` fence (which covers `C` and `N`, submitted before it on the same queue).
- **One network frame in flight**: activations, chain counters and the status word are single
  instances; frames on one queue in submission order never overlap, and the previous hold's work is
  complete before parameters for the same parity are written. Inside DLSS's command buffer (3.8.1) the
  hold is recorded into that buffer instead, the parameters with it (`vkCmdUpdateBuffer`), so buffers
  recorded ahead each carry their own; the network's graph is recorded straight into the buffer with
  descriptor sets from that buffer's slot (`nf_native_record_graph_at`), and the build is not rebuilt
  while a buffer recorded with it may still run (PRE_UPSCALER_DESIGN.md, "The hold inside DLSS's
  command buffer").
- **The network's functions** are loaded through the next layer's `vkGetInstanceProcAddr`, so its calls
  never pass through this layer; its queue and command buffers get the loader's dispatch pointer
  (`loader_data::initialize_object`).
- **Lazily**: the model is loaded on the first hold of the device DLSS runs on (GTA creates a dozen
  devices at start; loading on each cost 0.5 s and VRAM). Load 0.53-0.66 s with hash verification,
  build for 1485x836 0.73-1.15 s.

### 1.4 The frame path

`crates/layer/src/preupscale/native.rs`, shaders `native_preprocess.comp` and `native_composite.comp`
(ported from OpenDLSS-NR's demo shaders: lane layout, half roundings, noise hash, Catmull-Rom filter
and composite bit for bit; ATTRIBUTION.md).

- **Proxy**: the layer's existing encode (`preupscale_encode.comp`, `hdr.rs`): one implementation.
- **History rule**: the helper's (`history.rs`), moved into `neural-forge-protocol` and made generic,
  used by both: a reset after a frame that went to DLSS untouched, after 500 ms without a frame, or
  on another extent or identification. Plus per pixel: no history where the previous position is
  outside the frame, and none after a frame whose exposure was unusable (a GPU flag the composite
  writes). Since 3.7.0 also on a scene cut (`preupscale::scene_cut`, `Stale::SceneCut`): the 1.x
  helper's detector (an 8-pixel-step luma thumbnail of the encoded capture, a mean absolute difference
  of 40 of 255 from the previous hold's) on the GPU, two dispatches in `C` after the encode, whether
  motion vectors are on or not. Its decision is the state buffer's third word (`cut`, beside `ok[2]`),
  which both frame shaders read as no history on that same frame, so every pass (`MorePasses` too) starts
  afresh with seed 0. The host reads the 16-byte result at the next hold, after the wait it does anyway:
  a cut on a network frame logs `[native] resetting the history (scene cut: ...)`, is counted (SHM v20
  `scene_cuts`) and restarts the CPU's seed (`restart_seed`) so the next frame's is 1, as after a reset;
  a cut on a cached hold (no network ran on it) marks `HistoryGap::scene_cut`, so the next network frame
  resets (and is logged and counted then), and drops the edit cache's stored edit so that frame
  refreshes. `NEURAL_FORGE_SCENE_CUT=off|<threshold>` is the test override. The game's own reset of DLSS's
  history, where DLSS's input kernel carries it (310.x `hiluma_engine_input*`, word 4), resets the same way
  (`HistoryGap::game_reset`, `Stale::GameReset`; DLSSNR_PARAMETERS.md, "History reset");
  `NEURAL_FORGE_GAME_RESET=off` ignores it. An exposure jump (more than a stop between two network
  frames' encodes; the state buffer's `exposure[2]`) takes the history in both frame shaders on that frame,
  as a cut does; `NEURAL_FORGE_EXPOSURE_JUMP=off|<stops>` (DLSSNR_PARAMETERS.md, "History reset").
- **Motion vectors** (measured on consecutive GTA V frames, `NEURAL_FORGE_PREUPSCALE_DUMP_FRAMES`):
  DLSS's are in render pixels, y down, current to previous (`prev = x + mv`, scale +1 on both axes
  by a 7x7 search). They exclude the camera jitter: the warp error falls a further 20% with a global
  sub-pixel offset that changes every frame. The jitter DLSS is given is word 3 of the 310.x input
  kernel's parameters (x low, y high; found with `NEURAL_FORGE_PROBE_PARAMS=1`): a 23-frame Halton
  (2,3) sequence in ±0.5 px. Three consecutive pairs fit only `prev = x + mv + (jitter[t-1] -
  jitter[t])`, measured (-0.25, 0.31), (0.44, -0.50), (-0.94, 0.38) against (-0.25, 0.33), (0.50,
  -0.56), (-0.91, 0.33). Other DLSS versions' input kernels have no known jitter word: they get
  `jitter = 0` (history off by up to a pixel, which the network's blend weight then has to absorb).
  Motion vectors at the output's extent (Hogwarts Legacy's `mvhi` ones) are in output pixels: the
  hold blits them down to the colour input's extent and both shaders multiply them by render over
  output per axis (`Params.more.yz`; PRE_UPSCALER_DESIGN.md, "High-resolution motion vectors").
- **Seed**: 0 on a frame without history, then counting, so the first frame after a reset is NGX's
  exactly (0.6).
- **Settings**: Phase 1 runs the defaults (style 0, tone 1, structure 1, skin -1, auto-mask, intensity
  1), the values the maintainer runs. The Model tab's mapping is 2.2.
- **Cost per frame** in GTA V at 1485x836: the hold's CPU time 0.08 ms (the helper path: about
  10 ms, of which 3.6-4.4 ms draining the game's queue); `W` on the GPU 0.11-0.12 ms; the network
  frame `N` (preprocess, network, composite) **6.46-6.66 ms** on the GPU (median per 300 holds, the
  `network_gpu_ms` field of the `[preupscale]` summary, `nat-3`), against 5.50 ms for the network alone
  on the idle GPU: sharing the GPU with the game costs about 1 ms, as the handoff expected.

### 1.5 The switch

`NEURAL_FORGE_BACKEND=native` (the default on this branch) or `helper`. With `helper` nothing of the
native path is reachable: no extensions added, no loader, the helper hold exactly as on main. For
A/B runs only; Phase 5 deletes it.

### 1.6 Failure paths, tested in GTA V

| Case | How | What happened |
|---|---|---|
| Network not ready | first frames | frames to DLSS untouched ("the native network is still loading"), one frame in the first run |
| Build fails | `NEURAL_FORGE_FAIL_CREATE=3` | retried after 0.5, 1, 2 s (the helper's schedule, now shared), the 4th attempt closed and reopened the network, built, "up again after 3 failed attempt(s)"; frames untouched meanwhile; no Xid |
| Chain watchdog | `NEURAL_FORGE_NATIVE_FAIL=chain` | the timeout read at the next hold, the graph rebuilt with barriers in 56 ms (`chained false`), the history reset, frames untouched for that time; no Xid |
| Chain watchdog before a rebuild | rig: `a_chain_timeout_left_from_the_frames_does_not_fail_the_next_builds`, `a_warm_up_chain_timeout_falls_back_to_barriers` | a count the frames left that no hold read before a rebuild for another size, or a warm-up's own, switches that build to barriers (`chained 0`); each warm-up starts from a count of 0, so the count never fails a later build |
| Model missing | model directory moved aside for a run | frames untouched all run; status "native network not running: no model at …: extract it in the Setup tab (neural-forge-cli extract-model)"; retried 0.5, 1, 2 s, then every 30 s; directory put back |
| Hash mismatch | not run in game: `load_check` refuses a stage whose digest differs (0.4), and the loader logs and retries like a missing model | |

The Status tab's pre-upscaler row now ends with the layer's status line (`layer_reason`): "native
network running", or "native network not running: <why>". `shmctl status` prints it.

### First numbers (not the Phase 3 measurement)

GTA V Enhanced benchmark, 1440p DLSS Balanced, script mods off, pass 4:

| Run | Real fps | GPU | Power | Notes |
|---|---|---|---|---|
| helper (`hlp-cap-1`) | 68.3 | 93% | 185 W | same day, same settings |
| native (`nat-2`) | 70.4 | 96% | 218 W | |
| native (`nat-cap-1`) | 70.2 | 96% | 218 W | a build ran on the CPU during passes 2-3 |
| native, after the fallback to barriers, frame generation 4x (`fail-1`) | 49.2 real, 197 shown | 96% | 215 W | |
| effect off (no model, `nomodel-1`), frame generation 4x | 74.6 real, 301 shown | 95% | 200 W | |
| native, chained, frame generation 4x (`nat-3`) | 50.2 real, 201 shown | 98% | 218 W | network frame 6.5 ms on the GPU |

The 2 fps between helper and native is inside the run-to-run spread (about 3 fps): not a result
yet. Frame generation engaged only in `fail-1`; the others ran at 1.0x, which the benchmark does in
about half its launches.

### Open items from Phase 1

- **The same moment, native and helper**: captures at fixed seconds after launch were seconds apart
  (the loading time varies), so in-game pictures could not be diffed; both look alike. Phase 3 needs
  captures keyed to the game's frame count.
- **The temporal path is not compared with NGX's.** NGX reprojects with the helper's optical flow;
  the native path with DLSS's motion vectors and the jitter. Watch for ghosting or shimmer in Phase 3
  and in the maintainer's play.
- **One frame of the layer's work in flight**: each hold waits (bounded) for the previous hold's
  write-back fence before recording, as the helper hold does. With the CPU no longer waiting on the
  GPU inside the hold, this is now the one place the game's CPU can wait for its own GPU work.
  Double-buffering `C`/`W` would remove it; measure in Phase 3 first.
- **Inside DLSS's command buffer** (Crimson Desert, Cyberpunk 2077's `inline` hold): ported after Phase 4
  ("Phase 4b").

## Phase 2: the rest of the app on the native path

### 2.1 After the upscaler

Games without DLSS Super Resolution keep the after-the-upscaler path: the 8-bit swapchain capture into slot
0/1's proxy region and the composition from the answer region, both unchanged. What answers the requests is
new: `preupscale::native_post::PostServer`, a thread in the game's process that does what the helper's
request loop did (`process_request`), minus NGX. Per slot, a new `seq_req` with an 8-bit frame the model is
wanted for runs through `native_post_preprocess.comp` (the 16 lanes from the RGBA8/BGRA8 proxy), the network
(its graph recorded a second time, for the layer's compute family) and `native_post_composite.comp` (the
residual, style operator and intensity, 8 bits out in the proxy's channel order), on a second compute queue
of the layer's own, waited for (bounded). Anything else is echoed, as the helper fails open. Then
`answered_w/h`, `seq_eval`, the helper's stage times, `helper_busy_us` and `seq_resp`, in the helper's order;
the heartbeat and `helper_state` keep the layer's `helper_alive` true. The regions are imported as host
memory where the device allows (staged copies otherwise).

- **History**: there are no motion vectors after the upscaler. By default (`NEURAL_FORGE_POST_MOTION=zero`,
  since 3.14.0) each frame blends toward the previous output at the same pixel; `flow` reprojects it by the GPU's
  optical flow (as the helper's NGX had), and `none` makes every frame a first frame with a fixed seed: "History
  after the upscaler" below.
- **Never both paths at once**: the pre-upscaler hold and this server share the network's frame state; each
  refuses for a second after the other used it (`Loader::claim_pre`, `claim_post`).
- **A helper process that is running wins**: the server does not start if the helper's heartbeat moves.
- The loader is now created on every NVIDIA device with the network's additions, not only on devices with
  DLSS's tracking: a game without DLSS has no `VK_NVX_image_view_handle`.

Tested with the `pan` reproducer (2492x1370 window, no DLSS, helper stopped): the server answered every
request, the network built for 2492x1370 in 1.3 s, 67-68 fps with every frame composited, the composited
picture the original with the model's edit (mean 3.7/255, no channel swap). The same run through the
helper: 75-79 fps. The answer takes 15.7 ms native against 11.1 ms through the helper (NGX's evaluate 10.8
ms): **NVIDIA's network is about 20% faster than OpenDLSS-NR's at the same size on this GPU** (also at
1485x836: about 4.8 ms in game against 5.5 ms idle), presumably its kernels built for Blackwell against
upstream's sm_89 PTX that the driver compiles here. On the pre-upscaler path the native backend still comes
out even or ahead because the hold's round trip is gone; after the upscaler, where the helper already ran
off the game's queue, it costs about 12% of the frame rate in `pan`.

Measured again on 2026-10-22, with the network as it runs now and without the helper in the way (3.8.x, 1486x836,
the rig's back-to-back timing): 5.35 ms for the full network against NGX's 5.1 ms (the helper's busy time, an
upper bound), and 3.15 ms for the small one against 3.6 ms. Generating the PTX for `sm_120` instead of `sm_89`
changes nothing (5.383-5.387 against 5.386-5.408 ms median, bit-exact), so the target was not the cause; where
the time goes is in DLSS_KERNEL_CATALOGUE.md, "Row tiles, the PTX target and where the time goes".

### 2.2 The Model tab on the network

What each control does with NGX (the helper) and natively. "Checked" is the same frame (GTA frame d1, the
first after a history reset) through the helper with the setting changed, against dlss5vk with the same
setting: bit-exact, or within one half-float step where the native side applies a post-network operator
(the 0.0005 maximum is the numpy port used for the check, not the shader).

| Control | With NGX (helper) | Native | Checked |
|---|---|---|---|
| Style (Default, Natural, Cinematic) | `DLSSNR.Style` | lane 10 (`style / 128`) **and** the Natural/Cinematic operator after the network (exposure, contrast, saturation in HSL, scaled by local tone; OpenDLSS-NR's `nrStyle`), in `native_composite.comp` | style 1 and 2: NGX = network + operator, within one half step; the network alone differs (max 0.12) |
| Intensity | `DLSSNR.Intensity` | `proxy + intensity * (styled - proxy)`, truncated to half, in the composite | 0.5: within one half step; the network alone differs (max 0.13). Above 1 the two part: NGX 310.9.16 gives 1.0's bytes for 1.001, 1.3 and 1.5, while the native blend extrapolates (1.3 and 1.5 change the frame 1.30 and 1.50 times as much; LESSONS.md, November 23) |
| Local tone | `DLSSNR.LocalToneStrength` | lane 11 (and the style operator's strength) | 0.5: bit-exact |
| Local structure | `DLSSNR.LocalStructureStrength` | lanes 12-14 | 0.5 with skin 2: bit-exact |
| Skin structure (-1 follows structure) | `DLSSNR.SkinStructureStrength` | lane 13 | as above |
| Auto mask | `DLSSNR.UseAutoMask` | lanes 12-14 (off: structure, -1, -1) | off: bit-exact |
| Preset | `DLSSNR.Hint.Render.Preset` | none | preset 1 gives NGX's preset-0 answer byte for byte: it does nothing on 310.8.0, with either backend. **Removed (SHM v12); the helper always sends 0.** |
| Sharpness | `Sharpness`, which the 310.8 feature never reads (DLSSNR_PARAMETERS.md) | none | No effect on either backend. **Removed (SHM v12).** |
| Passes, per-pass settings | the helper chained one NGX feature per pass | the network runs `passes` times per network frame (1 to 10, SHM v19), each pass after the first on the previous pass's answer and with its own parameters (the Model tab's values with that pass's overrides) | Back in 3.6.0 at the maintainer's request (2026-10-19), after 3.0.0 removed them with the helper. Before the upscaler (`native::MorePasses`) the answer is copied over the encoded capture between passes, and the capture put back for the write-back; after it (`native_post`) each pass reads the previous answer from a scratch buffer. Each later pass has its own history (`MorePasses::history`, built when the pass count first reaches it; a pass reads it only if it ran on the previous frame). GTA V Enhanced, 1440p, FG 4x, mods off: small 74.3 / 64.0 / 58.1 real fps at 1 / 2 / 3 passes, full 65.6 / 51.2 at 1 / 2 (HARDWARE_VALIDATION.md, 2026-10-19). |
| Motion: estimate motion vectors, units, quality | the helper's optical flow feeds NGX's `MVec` | none: DLSS's own motion vectors and jitter | **The maintainer (2026-10-07): helper only.** The Motion tab is shown only while a game runs on the helper. |

Every other Model and Composition control (model interval, working scale, detail strength, colour
strength, highlight guard, white point, transfer mode, compare, debug) belongs to the after-the-upscaler
composition, which is unchanged, and has no network-side meaning.

The native hold reads the Model tab's settings and every pass's overrides from the header every frame (`ShmClient::pass_tunings`),
with the helper's clamps, so a change applies at the next frame (the helper rebuilt its feature after a
settle delay instead).

### 2.3 The Setup tab

The NGX import group, the runner picker and the Status page's "NGX binaries" row are gone, and with them
`crates/gui/src/binaries.rs`. In their place one group, "Neural rendering model": a row saying "present,
from build 310.8.0.0" or "missing", and "Extract…", which asks for `nvngx_dlssnr.dll` and runs the same
extractor as `neural-forge-cli extract-model` on a worker thread (since 3.1.0 a different network is refused
with the shape report: its summary line in a toast, all of it on stderr; an unverified build is marked so in the
row). The first-run banner now fires on a missing model. The Status page shows the model's state. The
helper's runner stays in `config.ini` (and `neural-forge-cli`) for the A/B runs on this branch.

### 2.4 The 32-bit layer

**The native path cannot run there as built.** A 32-bit process on driver 615.71.09 gets
`VK_KHR_cooperative_matrix`, `VK_NV_cooperative_matrix2`, `VK_EXT_shader_float8` and
`VK_KHR_buffer_device_address`, but **not `VK_NV_cuda_kernel_launch`** (checked with a 32-bit extension
query on the RTX 5070), so none of the PTX kernels can launch. What it would take:

- the GLSL route only (every `NEURAL_FORGE_NR_PTX_*` family off, no counter chaining): 7.56 ms at 1485x836 and
  19.7 ms at 2560x1440 on the idle GPU (+37% and +48% against PTX). The fully unfused reference route is
  77 ms and 220 ms: not usable;
- an i686 build of the vendored C++ (the `cc` target, a 32-bit static libstdc++) and a requirement list
  without `VK_NV_cuda_kernel_launch`;
- a smaller staging window (256 MiB mapped in a 32-bit address space is too much) and the model's host
  copy dropped after upload (141 MiB).

Not built, as the handoff asks.

## Phase 3: measurements (cut short)

GTA V Enhanced benchmark, pass 4 (116 s), script mods off, real fps from GTA's frame times. The maintainer stopped the
matrix as too long once the answer was clear; what was measured:

| Configuration | Driver | Native | Helper |
|---|---|---|---|
| 2560x1440, DLSS Balanced, frame generation off | 615.71.09 | 70.7, 71.5, 71.6 (GPU 96%, 218 W) | 65.4, 69.9, 69.3 (GPU 88-95%, 185 W) |
| same | 615.78.08 | 70.9, 71.8 (one launch exited early) | 69.8, 69.8, 69.5 |
| 2560x1440, DLSS Balanced, frame generation 4x (engaged) | 615.78.08 | 49.7 real, 199.5 shown | 50.1 real, 200.4 shown |
| same settings, frame generation did not engage | 615.78.08 | 70.2, 70.5 | 68.6, 68.3 |
| 3840x2160, DLSS Balanced, frame generation off | 615.78.08 | 21.9 (GPU 99% at only 157 W) | not measured |

- **1440p**: native 71.3 against helper 68.2 on the old driver, 71.4 against 69.7 on the new. About 2-3 fps,
  at the edge of the run-to-run spread (about 3 fps): equal or slightly ahead, not a demonstrated gain.
  With frame generation 4x they are level (49.7 against 50.1, one run each).
- **4K: native is probably worse.** One run, 21.9 fps. The network frame took 18.8-19.5 ms on the GPU in game
  (10.7 ms on the idle GPU; 6.5 against 5.5 at 1440p), and the GPU ran at 99% busy but only 157 W: it is
  waiting on memory, most likely VRAM (12 GB) with 4K, ray tracing and the network's 1.5 GB at this size.
  The network was also built for 3840x2160 (3.4 GB) on the menus before DLSS started (the after-the-upscaler
  path) and rebuilt smaller after. NGX's evaluate at 4K Balanced was 10.7-11 ms through the helper
  (ARCHITECTURE.md 4.8). A helper run at 4K was not taken.
- Not done: the 30-minute session, chaining off in game, the matched native/helper/off captures (the
  frame-keyed trigger works now: `NEURAL_FORGE_CAPTURE_AT=5:20000` captured a 4K frame), more frame
  generation launches. No Xid, no watchdog timeout, no hang in any native run of the day (about 15 runs),
  including the injected failures.

## Phase 4: report

### What works

- The network runs inside the layer, on the game's device, in the game's DLSS submit: no helper, no Wine, no
  shared-memory round trip, no NGX DLL at run time, no spoof on the native path. Bit-exact with NGX's own
  answer for the same input frame (0.6), also through the layer's C API and on driver 615.78.08.
- Every Model-tab setting that does something with NGX does the same natively (2.2), checked against NGX.
- The after-the-upscaler path runs on it too (2.1), the Setup tab is one extract step (2.3).
- Failure paths: a missing model, failed builds, a chain timeout: frames go to DLSS untouched and the Status
  tab says why; nothing hung or crashed once the loading moved off the game's graphics queue family.

### What did not carry over, or is worse

- **4K is probably slower** (above). Likely VRAM; needs a look before 3.0 if 4K matters.
- **After the upscaler: about 12% fewer fps** in `pan` (67 against 77): NVIDIA's network is about 20%
  faster than OpenDLSS-NR's on this GPU at the same size, and the helper already ran off the game's queue there. (Measured
  again on 2026-10-22: the full network about 0.25 ms behind NGX at 1486x836, the small one ahead; 2.1.)
  And that path has **no history** (no motion vectors), where NGX had the helper's optical flow.
- **The temporal path differs from NGX's**: DLSS's motion vectors plus the jitter instead of optical flow. Not
  compared in game; whether DLSS's motion vectors are read one frame stale is open (inconclusive on a still
  scene).
- **Games held inside DLSS's command buffer** (Crimson Desert, Cyberpunk 2077): native since Phase 4b.
- **32-bit**: not possible as built (no `VK_NV_cuda_kernel_launch` in a 32-bit process).
- **The motion controls**: helper only, hidden in the GUI while native runs (SHM v13). Preset and
  sharpness did nothing on either backend and are removed (SHM v12). Passes and per-pass settings run
  natively since 3.6.0.
- The layer grew to 8.9 MB and needs glibc 2.38.

### Recommendation

Not 3.0 yet. At 1440p, the configuration the maintainer plays, native is at least as fast as the helper with a
bit-exact picture and a much simpler setup, which is what the plan asked for. But 4K looks worse, the
after-the-upscaler path is slower and loses its history, and two game families still need the helper, so
removing the helper (Phase 5) now would make those cases worse. Suggested next steps, smallest first: one
4K helper run to confirm the 4K gap; if VRAM is the cause, don't build the network at output size on the
menus and drop the model's host and raw copies after upload; then decide whether the inline hold and the
post path are worth porting or whether 3.0 keeps the helper for them. The maintainer should also play GTA V on this
branch once to judge the temporal look (ghosting, shimmer) against the helper.

**The maintainer's answer (2026-10-07):** 4K and the after-the-upscaler path don't matter. He plays at 1440p, 288 Hz,
VRR, HDR, and the games he plays now and later have an upscaler. Passes and the motion controls are not
wanted on native (2.2). The games held inside DLSS's command buffer (Crimson Desert, Cyberpunk 2077) still
need the helper, so whether Phase 5 removes it is still his call. Then: "port the mode now, all games
should work on the native backend when everything is said and done" (Phase 4b).

## Phase 4b: the hold inside DLSS's command buffer

> Since 3.8.1 the hold inside DLSS's buffer no longer waits on an event the host sets, and no longer
> runs on a queue of the layer's: the whole hold, the network's graph included, is recorded into DLSS's
> buffer as it is recorded, on the game's graphics family (PRE_UPSCALER_DESIGN.md, "The hold inside
> DLSS's command buffer"). What follows is the 3.0 design it replaced, kept for its measurements.

Games that render their frame in DLSS's own command buffer (Crimson Desert, Cyberpunk 2077, Black Myth:
Wukong) are held inside that buffer (PRE_UPSCALER_DESIGN.md, "Inside DLSS's command buffer"): the buffer
copies the colour input to a staging image and waits on an event while the layer's worker runs the hold
on the layer's side queue. That hold now runs the native network instead of asking the helper:

- **Queue and graph.** The side queue is in the network's compute family (the loader's), so the frames
  use the graph recorded for that family (`Built::graph_own`, as the after-the-upscaler path does);
  `run_native_hold` picks the graph by the hold's queue family and refuses any other family.
- **Motion vectors.** The buffer also copies DLSS's RG16F motion vectors (from `GENERAL`,
  `TRANSFER_SRC_OPTIMAL`, `SHADER_READ_ONLY_OPTIMAL` or `COLOR_ATTACHMENT_OPTIMAL`, moved to the
  transfer layout and back when needed) into a slot image of their own, shared with the side queue's
  family; the native capture reads that copy. Without it (another format, an unknown layout) the
  network runs with no history.
- **Jitter.** The launch's parameters are read at record time; the job takes the jitter at the submit.
- **Waiting.** The worker waits for the write-back as before, then releases the buffer: the network's
  frame is inside the time the game's GPU waits at the hold.
- No helper, no slot 0: the slot-0 gates are skipped in native mode, as in the split hold.
- **The post path stays off.** The worker needs the device's state, which the after-the-upscaler path
  holds while its frame waits on the GPU, and the GPU is parked at the hold. The first in-game run
  (`cdn-5`): the network was still loading at the first holds, so the device never engaged, the post
  path took over, and every hold after that gave up on the lock (139 every 5 s, 27 fps). Now each job
  keeps the post path off (`preupscale::keep_post_off`) and the loader's pre-upscaler claim fresh before
  taking the lock (`Loader::note_pre`). A line every 5 s counts what the hold did with its jobs.

### Result (Crimson Desert, 2026-10-07)

One run (`cdn-7`, title screen, E, 60 s in game, Ray Reconstruction on, settings as found), driver
615.78.08:

- Held inside DLSS's buffer at 52/s, every real frame (52.0 fps presented), 0 misses, no fence timeout,
  no Xid. Network 5.88 ms on the GPU at 1516x852, hold 7.0 ms (the worker's time, inside the GPU's wait).
- Motion vectors copied (RG16F, in `GENERAL` there).
- **No jitter**: the game runs DLSS Ray Reconstruction (`rr2_*` kernels); the jitter word is only known
  for the 310.x Super Resolution input kernel (`hiluma_engine_input*`, word 3). The history is
  reprojected with the motion vectors alone, so off by the jitter difference (under a pixel). Found
  later (below). Since 3.1.4 Ray Reconstruction's input is not held at all (PRE_UPSCALER_DESIGN.md,
  "DLSS Ray Reconstruction"): with it on, Crimson Desert gets the model after the upscaler.

### Against the helper (2026-10-07, released 2.0.10 against this branch)

One run per game and backend through the same direct launch, 60 s measured, settings as found (Cyberpunk 2077
is out of scope).

| | Native | Helper (2.0.10) |
|---|---|---|
| Crimson Desert in game (Nas River, `ig-cd-*`) | 148.5 fps presented, 24.7 held/s, 0 misses | 146.3 fps presented, 24.3 held/s, 0 misses |
| Wukong benchmark, results screen | 107 fps presented = 54 real, every one held; frame generation 2x | 164 fps presented = about 82 real, 32 held/s (39%); frame generation 2x |
| Wukong benchmark, first half / second half | 66-76 / 63-81 fps presented | 64-73 / 86-115 fps presented |

- **Crimson Desert: parity.** Frame generation works with both (about 6 presented frames per held one). The
  pictures (captures 20 s apart at the same spot) match in tone, contrast and detail; the mean colour differs
  by 1-3 levels in 255 with the camera drift between captures; no ghosting on the falcon's wings or the
  character. An earlier set of runs (`ab-cd-*`, `cd-*-off*`, `cd-nat-fixed`) never left the title screen
  (the E key was not taken) and showed no frame generation there with either backend: not a driver problem.
- **Wukong: the helper skips frames there, native does not.** The helper's hold inside DLSS's buffer gives a
  frame up silently whenever slot 0 is still busy, so the game runs faster with the model on only some of its
  frames. Native runs the model on every frame and the game's GPU waits for it inside the frame.
- **Jitter.** Found with `NEURAL_FORGE_PROBE_KERNEL` (a dump of a named kernel's parameters): Wukong's
  `cuda_engine_input_kernel*` keeps it in bytes 80-87, Crimson Desert's Ray Reconstruction encoder
  `rr2_enc0_kernel` in bytes 400-407 (the previous frame's in 392-399); both a Halton(2,3) sequence minus 0.5 in
  render pixels. Both holds then ran with it. Since 3.1.4 Ray Reconstruction is never held, so the
  `rr2_enc0_kernel` word is no longer read.
  With Ray Reconstruction off, Crimson Desert's Super Resolution (`rrlite_*`) keeps it in
  `rrlite_enc0_*`'s bytes 168-175 (the previous frame's in 176-183), the same encoding (3000
  launches probed, 2026-10-09).
  - **Read too late since the hold moved inside DLSS's buffer (found 2026-10-22, fixed in 3.8.10).** The hold
    goes right before the buffer's first launch that reads the colour input, which in Crimson Desert is NGX's
    `cuda_dldn_engine_luma_convert_kernel` (then three `_reduce_sum_`, `_auto_exposure_copy_`), five launches
    before `rrlite_enc0_4x4_mvlo_hdr` carries the frame's jitter (`NEURAL_FORGE_PROBE_RR=1`). Every hold there
    logged "held without the jitter" (in every log kept, 3.8.2 to 3.8.9), so the network's history was blended as if the camera
    never moved by a fraction of a pixel. `Tracker::jitter_for_hold` now predicts it: every launch that carries a
    jitter teaches the sequence (the jitter seen before is followed by this one), a hold before that launch gets
    the jitter that followed the last one seen, and the launch checks it when it comes. A new cycle costs one
    wrong frame and is learnt as it goes round; with 8 wrong and more than one in nine wrong
    (`JITTER_WRONG_MAX`) the device's holds go without again. The log says when prediction starts, after 1000
    checks how many were right, and when it stops.
  - **GTA San Andreas - The Definitive Edition (fixed in 3.8.12, 2026-10-23).** Unreal Engine 4's DLSS plugin launches
    plain `cuda_engine_input_kernel`, which keeps the jitter in bytes 72-79 (bytes 80-87, the family's word for
    Wukong's `cuda_engine_input_kernel_rel_*`, hold 0). Read there, every hold got a jitter of 0, and on every other
    frame, where NGX's `cuda_luma_convert_kernel` reads the colour input first, none: a constant 0 gives the prediction
    no sequence to learn. With word 9 for the plain name: every hold with the jitter, predicted right 1000 times in
    1000. The game did not switch its output to HDR under Proton-GE with `PROTON_ENABLE_WAYLAND=1` and
    `PROTON_ENABLE_HDR=1` (its HDR option on, `bUseHDRDisplayOutput=True`, the desktop in bt2100): the swapchain stays
    A2B10G10R10 in the sRGB colour space. The layer does not touch surface formats; the model before the upscaler is
    the same with 8-bit and 10-bit output (a change of 12 of 255, detail x1.14).
  - **Cyberpunk 2077 (issue #49, 2026-11-10).** On every second frame NGX's auto-exposure (`cuda_luma_convert_kernel`,
    three `cuda_reduce_sum_kernel`, `cuda_auto_exposure_copy_kernel`) reads the colour input before
    `hiluma_engine_input_*` carries the jitter, and Cyberpunk's jitter never repeats (3000 launches probed, 3000
    different values), so nothing can be predicted: half the holds logged "held without the jitter", which also cost
    the next frame its jitter step (no previous jitter) and broke the edit cache's chain on each. Where a hold would
    come before the launch carrying the jitter and none can be predicted, it now goes at that input launch
    (`LaunchRefs::hold_deferred`; logged once, "the camera jitter does not repeat"). DLSS's auto-exposure then reads
    the frame before the model, as a game's own exposure always is. Where prediction works (Crimson Desert) the hold
    stays at the first launch reading the colour input. Measured: every hold with its jitter (no "held without the
    jitter" in a benchmark run, it was 106 of 212 in 5 s).
- **Fixed on the way:**
  - The after-the-upscaler path kept its claim on the network when the network was not built at its size,
    so the paths fought over the build. The claim is now always released.
  - `keep_post_off` shared the post path's "off until" with the session, which rewrote it at every present:
    the post path still started before the first holds. It has its own slot now.
  - The native hold ignored the on/off toggle (F11, the GUI, `apply_model`): it now goes to DLSS untouched
    when the model is off, as the helper's does (checked in Crimson Desert).
- **Open: an intermittent GPU fault in Wukong.** Xid 13 (`Subchannel Mismatch`, class `cec0`, a compute
  channel of the game) then Xid 32, in the first frames the hold inside DLSS's buffer runs the network (a frame
  is submitted and never completes; timestamped with `NEURAL_FORGE_LOG_TIME`). Never in Crimson Desert, never
  with the helper. Short runs (`ab.sh wks`, two minutes each):

  | Variant (counter chaining kept, `NEURAL_FORGE_NATIVE_INLINE_CHAIN=1`, to make it frequent) | Faults |
  |---|---|
  | as is | 5 of 8 |
  | frame generation off in the game | 0 of 4 |
  | the network's launches skipped (`NEURAL_FORGE_NATIVE_SKIP_GRAPH=1`) | 0 of 6 |
  | the network waits for Frame Generation's compute submits made before it (timeline) | 4 of 6 |
  | ... and those submits wait while the network runs (mutual exclusion) | 3 of 6 |
  | ... for every submit outside the graphics family | 3 of 6 |
  | the network's input cleared of NaN and clamped | 2 of 6 |

  With barriers between the network's launches (the default now) 1 of 5 full runs faulted, and 4 later ones
  did not. Frame generation on also makes DLSS's input alternate every frame between an RGBA16F and an
  R11G11B10 image (only R11G11B10 with it off). Not overlap with Frame Generation's GPU work (the exclusion
  rows), not a queue collision (the game only takes its own queues: `[queues]` lines), not bad input. The
  ordering code is not kept; the diagnostics are. Next: what in the network's own work differs on the
  alternating frames, and whether it reproduces on the previous driver (615.71.09).
- **Wukong's motion vectors are not copied** (the image is not readable for the copy at the hold, although
  `TRANSFER_SRC` is now added to RG16F images when the native backend is on), so the network runs there
  without history. The history no longer resets when the colour input alternates (keyed on the extent only).

## Phase 5: the helper removed (3.0.0, 2026-10-07)

The maintainer (2026-10-07), after the game comparison above: "push for the 3.0.0 release, where you remove the
helper and everything associated with it". Done on `release-3.0`:

- **Gone:** `crates/helper` and its scripts (`helper-test.sh`, `rig-test.sh`), the supervisor's
  process, runner, provisioning, install-dir and GPU-detection modules, the CLI's `setup`, `start`,
  `stop`, `restart`, `runners` and `detect-gpu`, the GUI's helper start/stop, the Windows target in the
  AppImage build and CI, `NEURAL_FORGE_BACKEND` (native is the only model mode), the helper hold's
  round trip, circuit breaker and slot-0 gates in `preupscale.rs`, and the examples that drove the
  helper.
- **Gone with it:** the 32-bit layer (2.4: without the helper it only passed frames through), its
  manifest, build and CI test step.
- **Settings:** passes, per-pass settings, the pass limit, rebuild spacing and the motion controls
  (2.2) are removed, not hidden. The channel is SHM v15: those fields, the helper's VRAM, feature
  counts, reason string and the DMA-BUF exchange removed; what the in-process model server writes
  renamed `server_*` (`server_state`, `server_heartbeat`, `server_busy_us`, ...).
- **Kept:** the shared-memory channel (settings, status, and the after-the-upscaler request slots,
  answered by `native_post::PostServer`); the extractor; `binaries=` in `config.ini` (where an
  imported DLL lives). `config.ini` keeps only `binaries=`, `shm=` and the `set_` settings, and the
  layer applies the saved settings itself when it creates the channel. The maintainer's machines get their old
  keys removed by hand; there is no migration code.
- **Smoke test of the 3.0.0 AppImage** (installed on the test machine, driver 615.78.08, one run each):
  GTA V benchmark pass 4 69.1 fps, every frame held (native before: 70.9-71.8; spread about 3 fps);
  Crimson Desert in game 151.6 fps presented, 25.9 held/s inside DLSS's buffer, 0 misses (the first run
  after the update compiled the game's shaders and stayed on its title screen: 50.5 held/s, 0 misses);
  Lords of the Fallen (Unreal Engine 5, first launch, its privacy-policy screen: not accepted for the maintainer)
  held inside DLSS's buffer at 109.4/s, R11G11B10 input at 1488x836, network 6.19 ms, 0 misses. No Xid,
  no fence timeout in any run.
- **Checks:** every crate builds without warnings, `cargo test` (layer on lavapipe) passes, as do
  `test_install.py`, `check_shaders.py` and `check_namespace.py` (that release's Python scripts, long gone: the
  shader and namespace checks are now `cargo xtask check-shaders` and `cargo xtask check-namespace`).

## The small network (3.5.0, 2026-10-16)

Build 310.9.16.0 of `nvngx_dlssnr.dll` (266 MB, from a game update the maintainer received) carries a second
weights resource next to `WEIGHTS_HT`: `RT_RCDATA "WEIGHTS_CC_SMALL_FP8"`, 113,893,343 bytes, in the same record
framing (0.4). Its `WEIGHTS_HT` is byte-identical to 310.8.0's (the eleven stage files have the same SHA-256).
As in 0.4, only the PE headers, the resource directory and the records were read; no code in the DLL.

**What it is, from the records alone.** 77 tensors, blocks 0-30, 113,887,490 bytes, `block30.layer0.blend_scale`
last but one. Every block has exactly the names and byte lengths of a block type of the full network, in the
same order of types, with fewer repeats per stage:

| Stage | Full (blocks) | Small (blocks) |
|---|---|---|
| pre (block 0), encoder 32 | 0, 1-4 | 0, 1-2 |
| encoder 64 / 128 / 256 | 5-8 / 9-14 / 15-22 | 3-4 / 5-6 / 7-8 |
| encoder 512 (split blocks) | 23-30 | 9-10 |
| ViT | 31-38 | 11-18 |
| decoder 512 (transition, split blocks) | 39, 40-47 | 19, 20-21 |
| decoder 256 / 128 / 64 / 32 | 48-55 / 56-61 / 62-65 / 66-69 | 22-23 / 24-25 / 26-27 / 28-29 |
| post | 70 | 30 |

The first and last block of each stage carry the same transition weights as the full network's (block 2 is
block 4's 22,720 bytes, block 10 has block 30's ViT projection, block 19 is block 39's 525,312, and so on).
`model_shape::EXPECTED_SMALL` is the table; a unit test checks that every small block has a full block's shape.

**The graph.** `patches/0009` (UPSTREAM.md, 9) takes the block ranges from `nr::Topology`, chosen by the
model's block count. Nothing else changes: the same kernels, layouts and chaining. The window phase advances
per block at each level as in the full network, so the small network's encoder stages use phases 0-1 and its
decoder stages continue from 2. That rule is upstream's, found for the full network; for the small one it is
the graph's assumption, checked only by the picture below. The extractor (`model.rs`) takes `Network::Full`
or `Network::Small` (`extract-model DIR --network small`, the Setup tab's Network row) and records it in the
manifest (`network`); `nf_native.cpp` reads `blend_scale` from the last block.

**Both networks, chosen live (3.7.0).** `extract-model` (and the Setup tab's Extract button) writes every
network the DLL carries into its own directory, `model/full` and `model/small` (`model::extract_all`;
`--network` writes one and leaves the other). The `network` setting (SHM v20, `enums::network`, the
Setup tab's Network row, persisted like the other settings) chooses which one the layer loads, the full
one by default; when the chosen one is not extracted the other is loaded and the log says so. A change
reaches the running game at its next hold: `Loader::ready` hands out no build of another network, the
loader thread closes the open network and opens the chosen one (drained first, as for a
re-initialisation), and the first frame of the new network starts the history afresh (`note_network`).

**Checks** (`dlss5vk` built from the pinned commit with the same change, the 0.6 fixtures, RTX 5070):

- The full network through the changed graph: bit-exact against NGX's answer on frame d1w (as in 0.6).
- The small network on frames d1w, d4w-d8w (1486x836): no non-finite value, the same answer over three
  production submissions, and the same answer with barriers instead of chaining, on every frame.
- Against the full network on d1w (both composed as in 0.6): PSNR 36.19 dB, mean difference 0.0109 on 0..1.
  Against the input, the full network's answer is at 30.29 dB and the small one's at 32.97 dB: the small
  network changes the frame less. Side by side, the small network's picture is coherent and follows the full
  one's (no blocking, seams or colour shift).
- GPU time (`dlss5vk bench`, 200 frames at GTA's DLSS input 1707x960, median): full 7.03 ms over 249
  dispatches, small 3.81 ms over 125.
- Against NVIDIA's runtime: see "Against NGX (3.5.2)" below.

**In GTA V Enhanced** (3.5.0 on the test machine, `cargo xtask gta-bench`, 1440p, the maintainer's settings with
frame generation 4x, one run each, pass 4):

| Model | Real fps | Shown fps | Network (`server`, median) | Weights on the GPU |
|---|---|---|---|---|
| Full network, 3.4.1 (same day) | 58.6 | 234.9 | 16.1 ms | 140 MiB |
| Full network, 3.5.0 | 56.8 | 228.1 | 16.0 ms | 140 MiB |
| Small network, 3.5.0 | 63.7 | 256.2 | 9.95 ms | 108 MiB |

The full network's time is unchanged by the graph change; the earlier 3.4.x runs on 2026-10-13 gave 56.3 and
57.6 real fps. The small network held 64.1 frames/s before the upscaler with no misses logged.

### Against NGX (3.5.2, 2026-10-17)

The released 2.0.10 helper, NGX with build 310.9.16 of the DLL, in its own XDG directories and channel, no
game running, driven by `trigger_helper_roundtrip` as in 0.6 (frame d1w: 32 requests, 2 s, one more, so
the answer is NGX's first frame after a reset). Only the parameter object the helper hands NGX was
watched; no code in the DLL was read. The DLL reads no new key that selects a network; three keys it
reads and the helper never sets are new against 310.8 (`DLSSNR.MaskBlendMode`, `DLSSNR.UICorrection`,
`DLSS.Indicator.Invert.X/Y.Axis`). `DLSSNR.Hint.Render.Preset` picks the network:

| Preset | First answer after a reset | `dlss5vk parity`, small network | `dlss5vk parity`, full network | Helper busy (1486x836, median of 40) |
|---|---|---|---|---|
| 0 (the default; 2 and 4 give the same first frame) | one answer | **bit-exact (3726888)** | 99.3% differ | 3.6 ms |
| 1 | 310.8.0's full answer, byte for byte | 99.3% differ | **bit-exact (3726888)** | 5.1 ms |

So NGX runs the small network at its default preset from build 310.9.16, and the native small network
computes it identically (the window phases of patch 0009 included). 3.5.2 marks the small and full
networks of 310.9.16 verified and makes the small one the default extraction where the DLL has it.
Presets 2 and 4 give different answers from 0 over a run with history; not followed further.

GTA V Enhanced on the helper with that model (2.0.10 installed, preset 0, `cargo xtask gta-bench`, the maintainer's
settings with frame generation 4x and FG Preset C, one run, pass 4): 63.5 real fps, the model held
before the upscaler at 1486x836, 61 holds/s, 0 misses, helper busy 4.2 ms.

## The control mask (3.7.0, 2026-10-19)

A per-pixel control of the network's edit before the upscaler, after NVIDIA's `DLSSNR.ControlMask`. The
native backend reimplements the network, so it implements the mask's semantics directly instead of an NGX
parameter. The semantics follow GrimsVerk's static analysis of both runtimes and their working ControlMask
implementation (https://grimsverk.github.io/nr-runtime-research/static.html and controlmask.html; ideas
only, no code):

| Channel | Acts on | Here |
|---|---|---|
| r | the final blend: `out = orig + intensity x r x (NR - orig)` | `native_composite.comp` (NGX saturates `intensity x r`; here the product is used as it is, so an intensity above 1 still extrapolates and an all-ones mask is exactly no mask) |
| g | network input channel 11 = local tone x g (the Style grade is not scaled) | `native_preprocess.comp` |
| b | auto mask off: channel 12 = structure x b; on: NVIDIA's skin and structure channels (13, 14) take min(channel, structure x b), ControlMask's blend mode 2, the only one here, so NVIDIA's skin handling is kept and the mask only lowers structure | `native_preprocess.comp` (a b of 1 leaves every channel as it was) |
| a | unused | |

`native_mask.comp` builds it every network frame at the model's working size (one RGBA8 texel per pixel of
DLSS's input), in pass 1's `N` before the preprocess, from a neutral 1, 1, 1 by these rules in order, each
only lowering a value:

- **Keep the game's sky** (`mask_sky`, on by default): r = 0 where the depth is within `mask_sky_margin`
  (default 0.00001, the sky only; 0.001 takes in distant scenery) of the far plane, back to 1 at twice the
  margin, averaged over the 5x5 depth texels around the pixel so silhouettes do not flicker. It reads the edit
  cache's depth copy, in the convention the cache decides from its first holds (`infer_reverse_z`; GTA V
  Enhanced is reversed-Z, the cache's verdict), so it is off until then and without the edit cache
  (`NEURAL_FORGE_EDIT_CACHE=off` copies no depth). After the upscaler there is no depth: the mask is before
  the upscaler only.
- **Dark areas** (`mask_dark`, off): below the brightness `mask_dark_threshold` (luma of the encoded capture,
  0-1), r and b fade toward `mask_dark_intensity` and `mask_dark_structure`, fully at black.
- **Fast motion** (`mask_motion`, off): above `mask_motion_threshold` render pixels per frame (the motion the
  network's history reads), r and b fade toward `mask_motion_intensity` and `mask_motion_structure`, fully at
  twice the threshold.

With no rule on, the mask pass writes nothing and no shader reads it: the frame is bit for bit as without the
mask (`the_control_mask_keeps_the_sky_lowers_structure_and_changes_nothing_when_all_ones` also checks an
all-ones mask against none). Every pass of a multi-pass frame reads the same mask, built from the original
frame, unless the passes run at different model resolutions: then the first pass at each resolution builds
that resolution's mask from its own input ("Model resolution before the upscaler").

## Pass feedback (3.7.0, 2026-10-19)

`pass_feedback` (0 to 1, default 1) sets the next pass's colour input to the previous pass's input moved
toward its answer: input + feedback x (answer - input), the idea of janblade/OptiScaler-F5-DLSSNR-Multipass's
`DlssNr.PassFeedback` (v0.1.18 notes, ideas only). At 1 the copy between passes stays as it was (bit for
bit); below 1 `native_feedback.comp` blends in place in the encoded image before the upscaler (`X`, `Y`), and
`native_post_feedback.comp` into the scratch after it (from the frame for pass 2, in place after).

GTA V Enhanced, 1440p, FG 4x, the small network, the still shot after its cut (one run each; flicker and
added detail with bench-iq's functions on a window placed 40 presented frames after each series' own cut,
against the effect off at 0.931%):

| Passes | Feedback 1.0 | 0.7 | 0.5 | 0.3 |
|---|---|---|---|---|
| 2 | 0.78%, x2.05 | 0.77%, x1.92 | 0.80%, x1.87 | 1.50%, x1.37 |
| 3 | 0.92%, x2.51 | 1.01%, x2.12 | 0.89%, x1.97 | 0.67%, x1.90 |

(One pass: 1.27%, x1.32.) Lower feedback lowers the added detail steadily (the over-processing of extra
passes); flicker does not move beyond the run-to-run noise. No value is clearly better, so 1 stays the
default.

## History after the upscaler (2026-10-19; `zero` the default since 3.14.0)

Without a history every frame after the upscaler is a first frame, which costs temporal stability: the
network's answer to a grainy or noisy frame changes from frame to frame in large soft patches (issue #49,
Cyberpunk 2077 with the model at present). `NEURAL_FORGE_POST_MOTION` selects the history (read once, logged
once). `zero` is the default since 3.14.0 ("Measured again" below); 3.8.0 to 3.13.0 shipped `none` on a
measurement that scored the wrong quantity ("Measured" below):

| Value | History |
|---|---|
| `none` | None: lanes 7-9 copy the proxy, seed 0, no blend. Bit for bit as 3.7.0 (`the_shipped_frame_stays_bit_for_bit` pins the answers and lanes from 3.7.0's shaders). |
| `zero` (default) | Each pass's previous output at the same pixel. |
| `flow` | Each pass's previous output where the GPU's optical flow (`VK_NV_optical_flow`) says the pixel was, read with the pre-upscaler preprocess's five-tap Catmull-Rom filter. `zero` where the device has no optical flow (logged once, with the reason). |

With a history the after-the-upscaler shaders do what the pre-upscaler ones do with theirs:
`native_post_preprocess.comp` puts the centred previous output into lanes 7-9 and the noise seed counts frames
since the last reset; `native_post_composite.comp` blends toward it by sigmoid(head logit) x blend scale and
keeps the result (before the style and intensity, as half floats) as the pass's next history. Every pass of a
multi-pass frame has its own history buffer; a pass that did not run on the previous frame (the Passes setting
grew) starts afresh. What gets no history:

- **Per pixel**: where the frame changed there by more than `NEURAL_FORGE_POST_HISTORY_REJECT` (0 to 1,
  default 0.12) since the previous frame (the largest channel difference of the 8-bit proxies, in the
  encoded 0-1 scale; with the flow against the previous frame where the pixel was, bilinear), or where the
  previous position is off screen. The idea is uzbekunknown/dlss-nr-on-intel's (Apache-2.0,
  `notes/phase72-preset-b.md` "Flicker", the daemon's `History` with `STALE = 0.12`; ideas only).
- **The whole frame** (`post_history::SlotHistory`): a scene cut (the pre-upscaler detector's rule on the
  CPU: a luma thumbnail of the proxy in 8-pixel blocks, a cut at a mean difference of 40 of 255 after a
  frame under it;
  `NEURAL_FORGE_SCENE_CUT` applies here too), another size or format, a request that did not reach the
  network (the effect off, the model not ready, a failed frame), more than 500 ms since the previous frame,
  another network build. Each reset is logged (`[native] after the upscaler: resetting the history (...)`).

**The optical flow** (`post_flow`). With `flow` selected, `create_device` adds the extension, its
`opticalFlow` feature and one queue of the family flagged `QUEUE_OPTICAL_FLOW_BIT_NV` (family 5 on the RTX
5070, its only queue), where the device has all three and the application does not use that family itself;
a request with them that the driver refuses is made again without. That is every NVIDIA device the native
backend extends, also in a game whose model runs only before the upscaler (which pass will run is not known when
the device is created), and that is why `flow` is not the default: GTA V Enhanced hung at the start of its
benchmark with them added to the devices its frame generation creates (2026-11-10; 3 of 3 launches, the same build
with `zero` ran at 62.1 / 250.0 fps). Each device creation logs one `[native]` line on
it: added (with the family), not added and why (no extension, feature or family; the application uses that
family itself; the application chains its own optical-flow features), or refused and created without. The RTX 5070's driver offers output grids
of 1x1, 2x2 and 4x4 for 32x32 to 8192x8192, inputs `B8G8R8A8_UNORM`, `R8_UNORM` and NV12, vectors
`R16G16_S10_5_NV` (queried 2026-10-19). Per slot and frame size a session at the proxy's size with the 4x4
grid, performance level fast: two input images used in turn (the proxy's four bytes copied in as they are,
RGBA or BGRA: both frames are the same) and one flow image. The frame's proxy is the input and the previous
frame's the reference, so a vector points from where a pixel is to where it was. A frame with a history is
three submits: the proxy into the session on the compute queue (signalling a semaphore), the flow on the
optical-flow queue (waiting for it, signalling another), and the frame, which waits for that one at its
transfer stage, copies the vectors into a host-visible buffer the preprocess reads (interpolated between the
grid cells' centres) and is waited for by the server thread, as every frame is. A submit of the flow's that
fails gives it up (both queues drain; `zero` from then on). The entry points are resolved by hand and checked.

**Tests**: lavapipe has no optical flow, so the tests feed the same shader path a synthetic flow field (`the_flow_reprojects_the_history`: a 3-pixel pan with the matching flow reads the first
frame's output 3 pixels back) and check the fallback (`flow_without_the_extension_runs_as_zero_motion`). The
flow's direction (input to reference) is the extension's documented meaning.

**The GPU work it adds** (per slot, at W x H; nothing with `none`):

| | `zero` | `flow` (on top of `zero`) |
|---|---|---|
| Buffers | previous proxy 4 B/px, reprojected history 8 B/px, one history per pass 8 B/px (1440p, one pass: 74 MB) | two input images 4 B/px, the flow image and its host-visible copy 4 B per 4x4 cell (1440p: 30 MB + 2 x 0.9 MB) |
| Per pass | the preprocess reads 8 B (history) + 8 B (two proxies) and writes 8 B per pixel; the composite reads and writes 8 B per pixel; same dispatches as before | the preprocess's history read is the five-tap filter (up to 20 texel reads) and four flow reads |
| Per frame | one buffer copy of the proxy (4 B/px); the cut thumbnail on the CPU (1/64 of the pixels) | one buffer-to-image copy of the proxy, the optical flow at the proxy's size, one image-to-buffer copy of the vectors, two more submits and their semaphores |

**Measured** (RTX 5070, 2026-10-19; `pan` at 2492x1370, a 60-frame series each; the number is the edit's mean
change between frames over its mean size, motion-compensated, so lower is steadier):

| Case | `none` | `zero` | `flow` |
|---|---|---|---|
| Pan, 6 px/frame | 0.314 | 0.355 | 0.324 |
| Still | 0.249 | 0.296 | |

The model server took 17.1 ms with `none`, 17.5 with `zero` and 19.5 with `flow`. The optical flow ran on the
RTX 5070 (queue 0 of family 5, 623x343 vectors for the 4x4 grid) with no fault, and the reprojection follows
the pan (`flow` is close to `none` while moving, where `zero` is worse). Neither history makes the edit
steadier than none, even on a still frame, where `zero` is the exact previous output: the network's answer
blended toward its own previous answer changes more from frame to frame, not less. The default stays `none`
and both histories stay a testing aid.

**Measured again** (RTX 5070, 2026-11-10, issue #49; `pan` at 2048x1536 with film grain 0.3, still and at 6 px/frame,
24-frame series with the reporter's settings: placement At present, style 1, working scale 0.5 or 1). The 2026-10-19
number is the *edit's* change between frames. On a grainy frame a steadier picture has to change its edit more (the
edit cancels part of the grain), so that number rewards an edit that follows the noise. What a viewer sees is the
*picture's* change. Here: the motion-compensated frame-to-frame change of 32x32-pixel block means of the composited
frame, minus the original's (the flicker the model adds in large patches; 0.284-0.287 of 255 is the grain's own):

| Case | `none` | `zero` | `flow` |
|---|---|---|---|
| Still, working scale 1 | +0.082 | -0.049 | |
| Still, working scale 0.5 | +0.118 | -0.020 | +0.034 |
| 6 px/frame, working scale 1 | +0.214 | +0.070 | **+0.022** |
| 6 px/frame, working scale 0.5 | +0.256 | +0.197 | +0.150 |

`flow` adds a tenth of `none`'s patch flicker in motion and none on a still frame; the edit stays as large (13.05
against 13.29 of 255 at scale 1, moving) and moving edges show no trail. Per pixel, the grain dominates: the
composited frame changes 3-7% more than the original with every setting. A fixed seed with a history (tried: the
seed counting frames is the one difference from `none`'s noise) changed nothing. A lower working scale doubles
the flicker with every history. `flow` was made the default first; it hung GTA V Enhanced (the optical flow's
extension and queue added to the game's devices, "The optical flow" above), and in Cyberpunk 2077 and Red Dead
Redemption 2 the game uses the optical-flow family itself, so they ran `zero` anyway. So `zero` is the default from
3.14.0: a third of `none`'s added flicker in motion, none on a still frame, nothing added to the game's devices.

## Model resolution before the upscaler (3.8.0, 2026-10-19)

The Model tab's **Model resolution** (`preupscale_scale`) sets the size the network runs at before the
upscaler, as a scale of DLSS's input size: **Full** 1 (the default), **Quality** 0.667, **Balanced** 0.58,
**Performance** 0.5, **Ultra Performance** 0.333 (`enums::model_scale`; `shmctl set` takes any value from
0.25 to 1). Each pass can override it (`pass<N>_scale` with the `SCALE` override bit, the per-pass dialog's
Model resolution). Each side is rounded and kept at 8 texels or more (`native::model_extent`).

**Full is the frame as it was, bit for bit.** At 1 nothing of the following is built or recorded: one
graph at the render extent, the same `N` buffers, the same parameters
(`at_full_model_resolution_the_frame_is_bit_for_bit_as_before` runs two passes and three frames against a
pass built the old way). The default is not lowered: the 3.3 attempt at a reduced resolution before the
upscaler kept 12% (75%) to 28% (50%) of the added detail on a static facade at 4K and showed soft diagonal
streaks on flat lit surfaces at 50% (LESSONS.md, "3.3 edit cache: reduced model resolution before the
upscaler (built, removed)"), and lowering it by default needs the picture not to suffer. Below Full the
setting is the user's choice of speed over detail.

A pass below the render extent runs inside its own `N` buffer, around the network:

- **Reduce** (`native_reduce.comp`, first): the pass's input at its extent, each texel the area (box)
  average of the render pixels it covers, taken in the encoded domain the network reads (the encode's
  picture, or the previous pass's answer), so the picture keeps its look and only loses pixels. The
  motion (the accumulated field, or DLSS's packed vectors with the edit cache off) and the depth copy (as
  f32 device depth) are taken at the render pixel under each texel's centre.
- **The network** at that extent, with its own history images there. The vectors keep their units; the
  pass's parameters scale the vectors' scale, the jitter's step and the control mask's motion threshold by
  the extent's ratio to the render extent, so the history reprojects in the pass's own pixels.
- **Enlarge** (`native_enlarge.comp`, last): the network's **edit**, its answer minus its input at its
  extent in the encoded domain, is brought to the render extent by a joint bilateral upsample guided by the
  full-resolution input, and added to that input: each render pixel takes the four texels around it, each
  by its bilinear weight times `exp(-|guide - input|^2 / 0.08^2)` over the three encoded channels
  (`GUIDE_SIGMA`, upstream's JBU sigma), never below 1e-6 of the bilinear weight. The full-resolution
  frame's own detail is kept as it is; only the change is enlarged, and an edge in the frame keeps each
  side's edit. The result is written to the answer buffer at the render extent, where the write-back
  decodes it and the next pass reads it as before.

Everything after the passes is at the render extent: the decode and its clamped-highlight rule, the edit
cache (which captures the full-size edit, so its cached holds are unchanged; its buffers live in pass 1's
input features when they fit, else in a buffer of the native pass's own of the same layout, 56 bytes a
render pixel), the copies between passes and pass feedback, a cache dump. The control mask is built at each
extent by the first pass there. The scene-cut word is shared by every pass.

**Per pass**: every pass downsamples its own input, the previous pass's full-size answer, to its own
extent, and enlarges its edit back; passes at the same extent share one graph and one lane (input,
motion, depth, mask and answer buffers at that extent). `each_pass_runs_at_its_own_model_resolution`
checks pass 1 at full size and pass 2 at half: pass 2's input lanes are the 2x2 means of pass 1's answer.

**The network for several sizes**: the loader builds one graph per distinct extent the passes run at, pass
1's first, together (`nn::Network::build_sizes`, `nf_native_build_sizes`: a warm-up each, the largest
first so the split-K scratch is sized for it, then every recording in descriptor pool 1). The graphs share
the weights and kernels and run one after another, never at once. Every build of a set carries one
generation. VRAM goes with the field: the network's activations are about 364 bytes a field texel, so a
pass at 0.5 needs about a quarter of Full's, and each further size adds its own. Build time is one warm-up
per size.

**Changing it**: a change of any pass's model resolution builds the native pass again (its extents are
fixed for its life, `take_other_extents`), so every history starts afresh at its new extent, the edit cache
refreshes, and the loader builds the new set of sizes while the frames go to DLSS untouched (a moment, as
for a switch of the network). `another_model_resolution_starts_the_history_afresh` checks it.
`at_half_model_resolution_the_edit_comes_back_at_full_size_without_crossing_an_edge` checks the reduce
(the network's input is the area average) and the enlarge (a constant edit comes back with its own
magnitude on every pixel; opposite edits on either side of a hard edge stay on their sides, where plain
bilinear gives the pixel next to the edge half the other side's). The rig test
`two_sizes_built_together_each_give_the_head_of_their_size_alone` (`NEURAL_FORGE_NATIVE_RIG`, an NVIDIA
GPU) checks two sizes built together against one built alone.

**Measured** (RTX 5070, 1440p, 2026-10-19; HARDWARE_VALIDATION.md, "3.8.0"):

- **Before the upscaler, GTA V Enhanced** (frame generation off; DLSS's input 1486x836; the added detail on
  the still shot's facade box, windows 10 and 14 frames after its cut, against the model off): Full 77.1
  real fps and x1.28-1.32 (3.7.0: 76.6, x1.24-1.26), Quality 84.4 and x1.01, Performance 85.2 and
  x0.97-0.98, Ultra Performance 86.8 and x1.10; the model off 90.3. The network 6.05 / 3.20 / 3.04 / 2.65 ms.
  At DLSS's small input the reduced sizes keep little of the added detail, as the 3.3 attempt found at 4K.
- **After DLSS, Crimson Desert with Ray Reconstruction** (frame generation on, the model at the 2560x1440
  output): shown fps Full 118-120, Quality 143.4, Performance 150-153, Ultra Performance 160.9 against 183.2
  with the model off; the network 15.8 / 8.25 / 5.42 / 3.79 ms. At the output size Performance runs the
  network at 1280x720, close to what Full runs at before the upscaler in GTA, and keeps most of the added
  detail.

Full stays the default.

## Brightness before the upscaler (3.8.10, 2026-10-22)

The network treats its input as a display-referred 0-1 picture, so the HDR encode (`preupscale_encode.comp`)
multiplies DLSS's scene-linear colour by an exposure and divides it by the paper white (3) before the shoulder
and the sRGB curve. The paper white was tuned on GTA V, whose own exposure puts the exposed median at 0.47-0.76.
Crimson Desert's daytime exposure puts it at 0.05: its encoded luma has a median of 0.135 (p10 0.065, p90 0.197;
holds 0, 8 and 15 of a 16-hold dump at 1516x852, game exposure 47.1). The network darkens such a picture further
where it lifts GTA V's: in the dump it took the darkest quarter down by 16%, where it lifts GTA V's by 33-40%.
Alex saw the whole picture get darker with the model on, worst with the full network.

Two Model tab settings (SHM v22, live) change what the network sees and nothing else, because the decode is the
encode's exact inverse:

- **Model brightness** (`preupscale_exposure`, `enums::exposure_source`): `game` (0, the default) the game's
  exposure for DLSS; `auto` (1) the auto-exposure (`preupscale_exposure.comp`, key 0.6) measured from the frame,
  kept within 0.5x-16x of the game's exposure where the game gives one (`hdr::LIFT_LO`, `hdr::LIFT_HI`; the
  `relative` resolve: the capture copies the game's texel in as usual, the resolve bounds the adapted e by it and
  keeps the game's own e in the exposure word's high half for `Session::check_exposure`). A game without an
  exposure gets the auto-exposure as before.
  - Without the bound, the first try took a night scene in Crimson Desert (encoded median 0.012 with the game's
    exposure) to e 12,008, 255x the game's 47.1: the network saw day, and the noise the lift amplified moved
    the scene-cut detector's point-sampled thumbnail by 28-34 of 255 between holds of a still scene, so it cut
    about once a second (39 history resets in a minute). Bounded at 16x the same frames differ by 9-11 point-
    sampled and 3-5 in the block means the detector takes since (above).
  - In daytime (the dump above) the auto-exposure asks for 13.2x (e 622-625): encoded median 0.503 (p10 0.295,
    p90 0.684), 4.2% of pixels on the shoulder and 1.72% clamped (the decode keeps the game's value there),
    against E1b's target of an exposed median at 0.16-0.25 of the paper white with under 1% clamped.
- **Model brightness scale** (`preupscale_brightness`, 0.25-4, default 1): the paper white is divided by it
  (the exposure multiplied), on top of either. On the daytime dump, `auto` at 0.5 gives a median of 0.363 with
  0.08% clamped.

What the network then does with the picture's brightness, as the decoded answer over the colour input (scene-
linear luma, 8-hold dumps of one spot in Crimson Desert, the full network):

| Dump | e | Whole frame | Darkest quarter | Brightest quarter |
|---|---|---|---|---|
| Day, `game` | 47 | +1.6% | -16% | +8% |
| Night, `game` | 47 | -0.3% | +63% | -2% |
| Night, `auto` (16x, the bound) | 754 | +7% | -24% | +13% |

So the brightness the network sees moves how it treats the shadows, but not in one direction: at night `auto`
gives more contrast where `game` lifted the shadows, and in GTA V, whose encoded median is like `auto`'s, the
network lifts the darkest quarter by 33-40%. The default stays `game` until the setting has been compared in
the game in daylight, where the darkening was seen.

`Session::view` reads both for each hold and logs a change (`what the network sees: brightness ...`). The
defaults leave the frame bit for bit as before (`the_auto_brightness_lifts_the_game_s_exposure_within_its_bounds`
checks the bound on the GPU: e 16 for a dark frame, 0.5 for a bright one, the measured e between). The status's
`swapchain_hdr` line says whether the game presents HDR (`hdr_detected`, written by the layer at each present
since 3.8.10; nothing wrote it before).

## The colour of the edit (3.8.0, 2026-10-19)

Controls that act on the network's **change** to the frame rather than on the frame: the edit e = answer -
input of a pass, in the domain the pass works in (before the upscaler the encoded picture,
`preupscale_encode.comp`'s per-channel shoulder and sRGB curve of the scene-linear input; after it the 8-bit
proxy's own values). The idea of shaping the change, per pass or for the whole stack, with an adaptive look-up
table on top, comes from another DLSS-NR app's feature list; the design here is this project's own.

| Control | Setting (default) | Step |
|---|---|---|
| Detail | `edit_detail` (1) | e = low + detail x (e - low), low the edit's 3x3 binomial blur ([1 2 1] squared / 16, edges clamped) |
| Saturation | `edit_saturation` (1) | l = BT.709 luma of e (0.2126, 0.7152, 0.0722; on the encoded values), e = contrast x l + saturation x (e - l): the grey part scaled by contrast, the part of no luma by saturation |
| Contrast | `edit_contrast` (1) | (the same line) |
| Look-up table | `edit_lut_strength` (0, off), `edit_lut_adapt` (0.05); the file is `edit_lut` in `config.ini` | on the last pass's result r: r = mix(r, LUT(r), strength x min(1, max channel abs(r - input) / adapt)), trilinear in a 3D `.cube` table (2 to 65 points, `DOMAIN_MIN`/`MAX` honoured; a table whose domain span in a channel is below 1e-6 or gives no finite grid is refused when the file is read, in the layer, the GUI and the CLI alike) |
| Protections | `edit_hue_protection`, `edit_neutral_protection`, `edit_shadow_protection`, `edit_highlight_protection` (0, off; to 1) | on the pass's result r against its input i, both read as sRGB-encoded and taken to Oklab (Ottosson): hue, the result's (a, b) turned toward the input's by the angle between them times the strength, fading out where the input's chroma is below 0.04 (none below 0.01: a grey has no hue); grey, the result's (a, b) moved toward the input's where its chroma is below 0.04 (full below 0.01); shadow, where L(r) < L(i), L(r) moved toward L(i), full at L(i) 0.3 and below, none from 0.5; highlight, where L(r) > L(i), likewise, none up to L(i) 0.75, full from 0.92. Back to sRGB with the curve extended past 0 and 1, so the gamut guard still shortens a change that leaves the range |
| Gamut guard | `edit_gamut_guard` (on) | where input + e leaves 0-1 in a channel, e is shortened along itself (r = input + t x e, the largest t <= 1 that fits); without it each channel clamps |
| Dither | `edit_dither` (off) | after the upscaler only: an 8x8 Bayer offset in (-0.5, 0.5) of the 8-bit step added before the answer is rounded |

The order is detail, saturation and contrast, the protections, the table, the guard, then the clamp to 0-1 and the half-float
truncation (before the upscaler) or the 8-bit rounding (after it). The three scales apply to every pass (the
Model tab's value, "the whole stack"), and a pass may override any of them in the per-pass dialog
(`pass<N>_edit_saturation`, `_contrast`, `_detail`, override bits 128, 256 and 512 of `pass<N>_overrides`);
the guard and the dither apply to every pass that has a step, the protections to every pass the frame runs
(each against that pass's own input), the table to the last pass of the frame only, so it grades the stack's
result once. The protections' idea (keeping the network's result close to the input in a perceptual colour space)
comes from Veyra-NRVideo's NR correction stage and Magpie Experimental, which it credits; the rules and
thresholds here are this project's own. After the upscaler the four values travel in the composite's push block
(`colour.w` and `hud.yzw`), which is at the 128 bytes every device takes.

**Measured in GTA V Enhanced** (2026-11-07; 1440p, DLSS Balanced, FG 4x, the benchmark's still shot, 9 frames
averaged per run, Oklab against the model-off run on the pixels static in every run): the model alone turns the hue
of colourful pixels by 4.5 degrees on average and lifts shadow lightness by 0.034 (Alex's settings brighten);
with hue and shadow protection at 1, 3.6 degrees and 0.038. The hue protection works on the model's render-size
change, and DLSS and the game's post-processing after it keep part of the shift. Shadow protection holds back
*darkening* only, and in mid-dark textures that darkening is the model's added local contrast: added detail fell
from x1.075 to x0.907 (bench-iq, against the model off). Use it to keep shadows open, not as a free extra.

**Why the guard is on by default.** The encode maps scene-linear 0 to 0 in each channel and the shoulder's top to
1, so an encoded channel below 0 is a colour outside BT.709's primaries in linear terms and one above 1 cannot be
written back; clamping one channel turns the hue (the decode clamps per channel too). Shortening the whole change
keeps its direction. In range, t is 1 and the guard does nothing (the test compares a guarded and an unguarded
in-range pixel bit for bit); with the scales at 1 the network's own answer is already clamped by the composite
and the stage is not recorded at all, so the guard on changes no default picture. On the test's red pixel at
saturation 2, the clamp turns the change's green-to-red ratio from -0.26 to -0.52 and the guard keeps it within
0.01.

**Where it runs.** Before the upscaler, `native_colour.comp` runs after each pass's composite in that pass's
`N`, in two dispatches (phase 0 the edit's low-pass into its own buffer, phase 1 the steps in place in the
answer), sharing the frame shaders' set layout (bindings 12, the low-pass, and 13, the table) and `Params` (four
vec4s appended). The history (`u_next`) is written by the composite before it, so it stays the network's own
answer and the next frame reprojects what the network made, never the reshaped picture; the edit cache captures
the reshaped answer, so the frames in between carry it. The stage is recorded only while some pass of the frame
reshapes its edit or the table applies (`colour::wanted`; the buffers are recorded again when that changes), and
a pass whose values are neutral returns at once: its answer is untouched, bit for bit. After the upscaler the
steps are inline in `native_post_composite.comp` (the detail's low-pass computes the eight neighbours' answers
there, so it costs about nine times the composite while detail is not 1); with no bit set the shader takes the
path it took before.

**The look-up table.** It is not in the shared memory: a 65-point table is 4.4 MB and the header is 64 KiB of
settings. `edit_lut` in `config.ini` names the file (the GUI's Colour group and `neural-forge-cli shmctl lut
FILE|none` set it, after checking it parses, and bump `edit_lut_seq`); the layer reads it on a thread of its own
(`preupscale::colour::current`, through `persist::read_config`) when `edit_lut_seq` moves on while the strength
is above 0, and the previous table (or none) stays in use until it is read. Each path uploads it into a
host-visible buffer of its own. The table's strength adapts to the edit: a pixel the network left alone keeps
its colour at any strength, and the full strength is reached at an edit of `edit_lut_adapt`.

Tests on lavapipe (`the_colour_of_the_edit_reshapes_the_answer_and_leaves_the_history`,
`the_colour_of_the_edit_after_the_upscaler_reshapes_and_dithers_the_8_bit_answer`, and the settings' own):
neutral values give the answer bit for bit with the stage recorded or not, and the history lane is the network's
answer; saturation 0 leaves a grey change of the edit's luma, contrast 0 one of no luma; detail 0 removes a
checkerboard and keeps the broad change; the guard as above; the table at strength 0 changes nothing, at full
strength it is the table where the edit is large and nothing where there is none; the dither gives each pixel the
level below or above its value and averages to it. Each fails with its step taken out of the shader (checked
once).

Not measured in a game yet: what the controls cost on the RTX 5070 (the low-pass and the steps are two
full-frame dispatches per pass that has a step) and how they look.

## Where the model runs (3.8.0, 2026-10-19)

The network can run at three stages of a frame (`preupscale::placement`), in the frame's order:

| Stage | Where | Size | Picture |
|---|---|---|---|
| Before the upscaler | the hold inside DLSS's command buffer, or the split in front of it (Phase 4b, PRE_UPSCALER_DESIGN.md) | DLSS's input (render) size | the scene in HDR, no HUD |
| After DLSS | the hold right after DLSS's output kernel, inside DLSS's command buffer | the output size | DLSS's upscaled (and with Ray Reconstruction denoised) frame, before the game's post-processing and HUD |
| At present | the after-the-upscaler path (2.1), `native_post` | the presented size | the 8-bit proxy of the finished frame, HUD included |

**The setting.** `placement` (Model tab, Placement; `shmctl set placement auto|before|upscaled|present`) picks
the stage, and a pass can have its own (`pass<N>_placement` with override bit `PLACEMENT`, 1024, the per-pass
dialog's Placement). Each pass's setting resolves for what the frame offers (`placement::stage_of`): Ray
Reconstruction running, DLSS's output learnt, and DLSS's input identified (the hook before the upscaler):

| Setting | Super Resolution, output learnt | Super Resolution, no output | Ray Reconstruction, output learnt | Ray Reconstruction, no output | No hook (no DLSS, no NVX) |
|---|---|---|---|---|---|
| `auto` (default) | before | before | after DLSS | at present | at present |
| `before` | before | before | at present | at present | at present |
| `upscaled` | after DLSS | before (as `auto`, logged) | after DLSS | at present (as `auto`, logged) | at present |
| `present` | at present | at present | at present | at present | at present |

`auto` is the default and keeps every game where it was: before the upscaler, after DLSS while Ray
Reconstruction runs (whose input is the noisy frame, never held), at present where neither hold exists.
`before` with Ray Reconstruction is 3.7.0's behaviour: its frames go to the after-the-upscaler path. DLSS's
output is learnt when eight submitted DLSS buffers in a row name the same output kernel and image ("DLSS's
output:" in the log); it counts as not learnable once eight holds after it in a row are refused (its
format, usage or layout, a buffer that cannot carry a hold; not a buffer that already holds one or busy
staging slots, which pass), logged once, and is tried again 5 s later, so `upscaled` runs where `auto` would
meanwhile instead of not at all. A hold recorded starts the count over. (A first version kept the refusal
for as long as DLSS kept that output: in Crimson Desert with Ray Reconstruction on, the misses while the game
loads were enough to send every frame of the session to the after-the-upscaler path.)

**Per pass.** Passes run in order, and each pass whose placement resolves to a stage runs there
(`placement::Plan`). Two rules keep the plan sound, each move logged once (`[placement]`):

- A pass never runs at an earlier stage than the pass before it: it moves to that pass's stage (pass 2
  `before` after pass 1 `upscaled` runs after DLSS).
- The present stage does not share a frame with the holds: passes at present after held passes move to the
  last hold's stage (after DLSS where the output is learnt, else before the upscaler). A pass 1 at present
  takes every pass with it. The two paths cannot run one frame together: the network is built for one set of
  sizes at a time and the after-the-upscaler path takes it only once no hold has used it for a second
  (`Loader::claim_post`, `PATH_SWITCH_MS`), and its 8-bit proxy is made after the held frame is presented,
  so a mixed frame would have the paths take the network from each other every frame.

So a frame runs one contiguous group of passes before the upscaler and the next after DLSS, or every pass
at present. Each stage's group is a `Passes` of its own (`Passes::stage`): its pass 1 is the frame's first
pass at that stage, with that pass's settings, model resolution and colour; pass feedback acts within the
group; the look-up table grades only the stack's last pass. Each hold carries its stage and both groups'
ranges from the moment it is recorded (`placement::Hold`, in `InlinePoint::hold`; the split hold takes its
plan at the submit, `Tracking::split_hold`), so the two holds of one buffer always split the passes the
same way.

**The After DLSS / finished frame group** (#73; header v30: `after_passes`, `after_scale`, `after_overrides` and
`after_<field>`). The passes after DLSS and at present take the group's values: `ShmHeader::pass_tunings` gives both
sets (`PassTunings::after`, each pass's own overrides applied on top of the group's, as on the Model tab's), the hold
after DLSS takes them in `native::stage_passes` (`Passes::after_dlss`; `None` while the group sets nothing, so the
default path is the one it was), and the after-the-upscaler path in `native_post` (`PassTunings::after_dlss`). The
pass count follows pass 1's stage (`placement::plan_for`): before the upscaler the Passes setting's, else
`after_passes` (0: the Passes setting). Since passes never run earlier than pass 1, pass 1's stage is the same with
either count. `after_scale` (0: `preupscale_scale`) is the model resolution after DLSS; at present `working_scale`
stays the size. The layer writes the group of the plan it made last (`settings_group`, the current placement's) for
the Status tab. A switch between the groups is a change of stage (or, after DLSS, of size and count), which the holds
and the network's build already follow: nothing new is built or freed for it.

**Two holds in one buffer.** A command buffer can carry the hold before the upscaler and the hold after
DLSS's output (`inline::Slots::by_cb` holds a list): each has its own staging slot and events, the jobs
are handed to the worker in the order recorded, and the worker runs them one after the other, waiting for
each hold's work before it releases the buffer, which is the order the GPU reaches them. A buffer carrying
only the hold after DLSS is still split in front of where the split applies (GTA V), and the split's work
on the game's queue is done before DLSS's buffer reaches the event the hold after DLSS waits for. The hold
after DLSS records the next layer's launch first, then the hold behind it. Its jitter is zero: DLSS's output
is not jittered (the edit cache keeps its interval there).

**Each stage has its own resources** (`Session::res` before the upscaler, `Session::res_after` after
DLSS): the HDR encode, the native pass with each pass's history, the edit cache, the scene-cut detector and
the control mask, each at its stage's size, so the two groups never share a history or a cut decision.

**Sizes.** The hold after DLSS's native pass is built at the output size, and the model resolution
(`preupscale_scale`, `pass<N>_scale`) applies there too, as a scale of the output size. Both holds of a frame
ask the network for the same set of sizes (`native::frame_sizes`: the group before the upscaler's sizes at
the render size, then the group after DLSS's at the output size, each once), so neither rebuilds it for the
other: one build of several sizes (`nf_native_build_sizes`), whose graphs share the weights, kernels and
split-K scratch and run one after another on one queue. With every pass before the upscaler the set is the
one size it always was. Each size adds its own activations (about 364 bytes a field texel): at 1440p a pass
after DLSS at Full is about 1.3 GB, with a group before the upscaler at DLSS Quality another 0.6 GB.

**After DLSS there is no depth at the output size** (`after_point` gives none): the control mask's sky rule
is dropped there (`Mask::for_frame` drops it without a depth copy), so `mask_sky` keeps no sky after DLSS;
the dark and motion rules work (the motion vectors are resampled to the output size), the edit cache runs
without its depth tests, and the scene-cut detector is the stage's own. The stage runs before the game's HUD,
so it needs no HUD handling.

**The after-the-upscaler path** serves a held game's frames only while every pass of the plan runs at
present (`post_serves`): `present`, or `auto`/`before`/`upscaled` resolving there (Ray Reconstruction without
a hold after DLSS recorded within a second, which is 3.7.0's hand-off). Then the holds stand down (no hold is
recorded or split, the frames go to DLSS untouched) and the post path runs as in any game without DLSS.

Tests on lavapipe: `each_placement_resolves_to_its_stage_for_what_the_frame_offers` (the table above),
`passes_split_into_contiguous_groups_in_the_frames_order` (the two rules),
`each_stage_records_only_its_own_passes` (two passes, before and after DLSS: each stage's pass runs alone
with its own intensity at its own size, and both holds ask for the same two sizes),
`the_post_path_serves_only_frames_whose_passes_all_run_at_present`,
`a_hold_after_dlss_that_keeps_missing_gives_its_passes_back`, and the settings' own.

Measured in Crimson Desert (RTX 5070, 1440p, frame generation on; HARDWARE_VALIDATION.md, "3.8.0"): with
Ray Reconstruction on at `auto` (the hold after DLSS) 118-120 fps shown with the full network, 140 with the
small one, against 36 on the after-the-upscaler path and 183 with the model off, with no misses; with it off
at `upscaled` (Super Resolution, the network at the output size) 133 fps, and at `present` 41. Not measured:
two passes split across the two holds. Hogwarts Legacy ran Super Resolution with its Ray Reconstruction
setting on, so it did not exercise the hold after DLSS.

## The HUD at present (3.8.0, 2026-10-19)

The presented frame carries the game's HUD, which the network's edit smears (text and icons gain the
network's texture and lose their edges). Two things keep the edit off it on the after-the-upscaler path
(`native_post`, `native_post_hud.comp`); the stages before the upscaler and after DLSS run before the HUD is
drawn and need neither.

**Regions** (`hud_regions` in `config.ini`, `set_hud_regions=x,y,w,h[,keep|soften[,strength]];...` in 0-1 of
the frame; the Model tab's HUD group; `shmctl set hud_regions "..."`): up to eight rectangles, each `keep` (no
edit inside) or `soften` (the edit times its strength, 0-1, default 0.5). Outside a rectangle the edit comes
back linearly over a feather of `height / 360` pixels (4 at 1440 lines, at least 2), so there is no seam.
The header holds them as numbers (`hud_region_count`, `hud_region[8]`); `config.ini` holds the text, the one
setting that is not a number (`persist::HUD_REGIONS`).

**Detection** (`hud_detect`, on by default): per pixel, a confidence (0-1) kept from frame to frame. On a
frame where the scene moves as a whole (at least 30% of the frame's 8-pixel thumbnail cells changed by 4 of
255 or more since the last frame, measured on the CPU from the proxy the request carries), a pixel whose
colour changed by 2/255 or less (largest channel) against the previous frame's proxy and whose neighbourhood
(nine taps two pixels apart) spans 0.15 of luma or more gains 1/16; every other pixel loses 1/4. Above 0.5 a
pixel is HUD, and the edit is kept off it and fades back over two pixels around it (1, 2/3, 1/3). On a still
frame nothing is dispatched: every confidence holds, so a still scene (a paused game, a menu) never grows a
mask, and a HUD found while moving stays found. The previous proxy is the history's own copy while the
history is on (`NEURAL_FORGE_POST_MOTION`), else the HUD's, copied at the end of each frame.

**Why on by default.** A new confidence starts at 0 for every pixel (the buffer is zeroed on its first
frame), and nine moving frames in a row are the least that make a pixel HUD, so the first frames after it is
made detect nothing, and where nothing is detected the frame is exactly what it was without the detection
(the scale is 1 everywhere and the composite takes its old path; `the_shipped_frame_stays_bit_for_bit` runs
with it on). Static, sharp, while the scene moves is the HUD's signature; the scene itself moves with the
camera.

**How it is applied.** Before the passes, phase 0 (the detection, on moving frames), phases 1 and 2 (the
scale of the edit per pixel: the detection's, feathered by the distance to the nearest confident pixel, and
each region's, the smallest) write a float a pixel. The
last pass's composite moves its answer back toward the frame's own proxy by that scale, after the colour of
the edit and the dither, so the whole stack's edit is scaled and a `keep` pixel is the frame's texel exactly.
With the history on, the preprocess also rejects the history wherever the scale is below 1 (as the per-pixel
change rule does), so HUD text that changes never ghosts.

**Cost.** Three dispatches of 8x8 groups over the frame, (2560 / 8) x (1440 / 8) = 57,600 groups each at
1440p: phase 0 (the detection, only on moving frames) reads nine proxy texels two pixels apart, the previous
texel and the confidence and writes the confidence; phase 1 (only with the detection on) reads five
confidences along the row and writes a distance; phase 2 reads five distances down the column and the
regions and writes the scale. The 5x5 feather in one pass (25 taps) cost five times as much on lavapipe, and
a shared-memory tile of the taps more still there, so the distance is found in two passes. The buffers are
4 bytes a pixel each (confidence, distance, scale, and the own previous proxy without the history: 59 MB at
1440p). Measured on lavapipe (CPU) at 2560x1440, median of seven: phase 0 8.9 ms, phase 1 4.1 ms, phase 2
7.0 ms (two regions), against 8.8 ms for one pass's composite there; on the RTX 5070 each is a few tens of
megabytes of memory traffic, about 0.05 to 0.1 ms (an estimate, not measured).

Tests on lavapipe: `hud_regions_keep_the_edit_off_or_scale_it_and_leave_the_rest` (the frame's texel exactly
inside a keep rectangle, half the edit within a 1/255 step in a soften one at 0.5, the answer without regions
bit for bit outside the feather, no history under a region), and
`the_hud_detection_finds_static_text_over_a_moving_scene_and_not_in_a_still_one` (a block of 2-pixel cells over
a scene that changes everywhere: nothing for nine frames, then no edit on the block and the scene bit for bit as
without the detection; twenty still frames grow nothing).

Measured in Crimson Desert at `present` (2026-10-19): the detection kept the minimap ring, the compass and
the HUD text untouched (by eye on a capture). Still to see: GTA V at `present` with the HUD on screen while
driving and while standing: whether the minimap, the weapon wheel and the money text are found while moving and stay
clean, what a first-person weapon model or a third-person character that stays in place does (it can be found
as HUD while the camera turns), and what the detection costs on the RTX 5070.

## HDR on the finished frame (3.10.0)

Before 3.10.0 an HDR swapchain on the finished frame was presented untouched: the composition and the
network only took 8-bit SDR frames. HDR10 swapchains (`A2B10G10R10_UNORM_PACK32` or `A2R10G10B10_UNORM_PACK32`
in the `HDR10_ST2084_EXT` colour space, `swapchain::detect_hdr_kind`'s PQ10) now take the network too. The idea
of running the network on an SDR-mapped copy of the HDR frame and restoring its change onto the untouched HDR
frame comes from Veyra-NRVideo (`HdrProxy`/`HdrRestore`; ATTRIBUTION.md); the maths here is this project's own,
on SMPTE ST 2084 and the BT.2020/BT.709 matrices of ITU-R BT.2087 (`crate::hdr_present`, with its CPU reference).

- **Admission** (`swapchain::is_supported_format(format, colour_space)`): the two 10-bit formats with the
  HDR10 colour space; the same `TRANSFER_SRC|TRANSFER_DST` usage as an 8-bit swapchain. The same formats in
  `SRGB_NONLINEAR` are 10-bit SDR (4.2.0, below). Float16 (scRGB, `R16G16B16A16_SFLOAT`) ones still present
  untouched: a float16 frame is 8 bytes a pixel, where the shared regions and the composition hold 4.
- **10-bit SDR (4.2.0, #51)**: a 10-bit swapchain in `SRGB_NONLINEAR` (DXVK and vkd3d-proton give one for a game's
  `R10G10B10A2` swapchain; Stellar Blade under gamescope) takes the same raw path as `proxy_format::SDR10_RGB`/
  `SDR10_BGR`, with the shaders' `transfer` push constant 1 (`hdr_present::Transfer::Srgb`): the network's picture is
  each 10-bit sRGB code taken to 8 bits (`sdr10_word`, exact), and `compose_hdr.comp` puts the change back in linear
  light, out = sRGB(EOTF(base) + EOTF(answer) - EOTF(picture)) at 10 bits, the frame's word where the answer equals
  the picture, no shoulder or highlight rules (nothing was compressed). The same size, pipelined and pass-through
  rules as HDR10 apply; `NEURAL_FORGE_HDR_PRESENT=off` does not affect it. Sharpening takes BT.709 luma for it
  (BT.2020 only for HDR10). Known limitation: PQ code in a swapchain declared sRGB is taken as SDR (it already shows wrong). A pass-through HDR10 swapchain (one the
  layer could not admit) is never composed onto from its render source. `NEURAL_FORGE_HDR_PRESENT=off` leaves
  HDR10 out, as before (a testing aid).
- **Capture** (`capture::run`): the frame is copied raw (one packed word a pixel) into the proxy region as
  `proxy_format::PQ10_RGB` (R in bits 0-9) or `PQ10_BGR` (B there), by the direct or the staging copy, at the
  frame's own size only. A model resolution below 100%, the model pixel cap or an odd size (all of which need the
  8-bit scaled scratch) and `NEURAL_FORGE_PIPELINED` present it untouched, logged once. The white meter skips HDR10
  frames, and captures of them (8-bit PNGs) are refused with "unsupported format".
- **Server** (`native_post::evaluate`, `convert_hdr10`): `shaders/native_post_hdr.comp` turns the raw frame into
  an 8-bit SDR picture in a host-visible buffer of the slot's (`SlotBuffers::sdr`), in a submit of its own that
  is waited for, so the thumbnail (HUD detection, the history's cut test) reads the picture. Per pixel: PQ decode
  to nits (BT.2020), to BT.709, negatives 0, divided by the reference white (203 nits, BT.2408's HDR reference
  white; `NEURAL_FORGE_HDR_REFERENCE_NITS`, clamped to 80-1000), the pre-upscaler encode's per-channel shoulder
  (knee 0.75, K = 5.770780), the sRGB OETF, RGBA8 with alpha 255. Every pass, the history, the previous proxy,
  the HUD and the flow read that picture in place of the proxy; the answer region gets the 8-bit SDR answer as for
  an 8-bit frame. A frame the network did not run on is echoed raw, and the layer composes only an answer
  `seq_eval` names (`ShmClient::answer_evaluated`), so an echo is never read as an SDR answer.
- **Composition** (`composition::gpu`, `shaders/compose_hdr.comp`, through compose.comp's descriptor set and
  pipeline layout): the R8G8B8A8 storage images carry the raw words (`packUnorm4x8` of a load gives a word back
  exactly). With S the frame-the-network-saw's SDR picture recomputed in 8 bits (the same functions as the
  server's, `precise`) and S⁻¹ the sRGB EOTF and the shoulder's inverse, per pixel: where the answer equals S in
  all three channels, the frame's word bit for bit; where S's peak is at the shoulder's top (8-bit 255), the
  frame's word; else `out = PQ(lin(base) + M709→2020 · R · (S⁻¹(answer) - S⁻¹(S)) · (1 - smoothstep(0.954, 0.999,
  peak)))`, alpha bits kept, the result copied into the swapchain image. The base is the frame presented now, so
  a carried answer (model interval, frame hold) puts the older frame's change onto the newer one, as the 8-bit
  delta does; the zero-copy inputs work too. A scaled answer is refused (the frame presented untouched). None of
  the Composition tab's settings, the compare views or the debug views apply to it.
  `NEURAL_FORGE_PREUPSCALE_HIGHLIGHTS=off` turns the two highlight rules off here too.
- **Status:** `swapchain_hdr` says "HDR10, PQ: the network runs on an SDR-mapped copy" while an HDR10 swapchain
  takes this path (`hdr_active`, otherwise "presented untouched"), the layer logs it once per process, and the
  `[sync]` timing line carries `HDR10`.

The caveat is the shoulder: an SDR value above the knee stands for more and more light, so the change the network
makes there is faded out from 0.954 (about 185 nits in the pixel's brightest BT.709 channel at the default
reference white) and dropped at the top (about 295 nits, where S⁻¹ cannot bring a clamped value back). Brighter
highlights keep their HDR values; a higher reference white moves both points up and shows the network a darker
picture. Float differences: the conversion matches the double-precision reference within a code, except where
the BT.2020 to BT.709 matrix subtracts two very bright channels to give a dark one (saturated wide-gamut
colours), where the PQ decode's float error is amplified (`an_hdr10_frame_runs_as_its_sdr_picture` bounds it).
Tested on lavapipe only (`hdr_present::tests`, `composition::gpu::tests::hdr10_*`,
`native_post::tests::an_hdr10_frame_runs_as_its_sdr_picture`,
`capture::tests::an_hdr10_present_composes_the_sdr_answer_in_linear_light`). In a game (2026-11-07, RTX 5070):
Crimson Desert on Proton-GE with `PROTON_ENABLE_WAYLAND=1 PROTON_ENABLE_HDR=1` (its own HDR option on), GNOME in
HDR, placement Finished frame: the swapchain is A2B10G10R10 in HDR10_ST2084, the path engages, `[sync] 2560x1440
HDR10: total 24.2 ms` (server 21.6 ms, the HDR compose 1.6 ms GPU), 33 frames a second composited, no fence
timeout or Xid; the title screen and an in-game loading scene with bright highlights look right (no shift, no
banding, highlights kept). The finished frame waits for the network every frame, so it is slow at 1440p whatever
the format.

## Activation memory (2026-10-22)

Each of a build's 81-82 activations had its own allocation, alive for the whole build: 816 MiB at 1280x720, about
2.9 GB at 3840x2160, and every size the layer builds (the output's and DLSS's render size) had its own set. Traced
over one recording at 1486x836 (every buffer a launch binds or takes the address of, and every barrier):

- 15 activations, 161 MiB, are never touched: allocated for routes the build does not take (`raw FP16 block0`, 84 MiB
  here and about 510 MiB at 4K, `raw FP16 block4`, `decoder 32 raw skip merge`, the FFN narrow buffers, the split
  blocks' QKV, middle and normalized buffers).
- The 67 used ones total 327 MiB, but no more than 150 MiB of them is ever alive between two barriers.

Since then (`NfNative::shareActivations`, after every size's warm-up, before the frame recordings): the warm-up
recording notes each activation's first and last barrier interval (`Graph::trackLifetimes`, from `vk::Context`'s use
tracker); the untouched ones get a 16-byte buffer; the used ones are placed in one block, largest first at the lowest
offset clear of every placed one whose interval overlaps theirs. A barrier orders every launch before it against
every one after it, chained or not, so two activations share bytes only across one. Every size built together shares
the same block, as they share the split-K scratch: they never run at the same time. The features and the head stay
their own (the layer writes and reads them outside the graph), and so do a graph's captures (the copies of its
outputs a test asks for, `nf_native_set_captures`), read after the run. A recording uses buffers only through
`vk::Context`, transfers included (`cmdCopyBuffer`, `cmdFillZero`), so the tracker sees every use: a capture's copy
keeps its source alive until it has read it, and a use the tracker did not see would leave its buffer taken for
unused (16 bytes) or for dead too early (2026-10-27; the rig's `captures_with_shared_activations_match_own_allocations`
compares the captures and the head with and without sharing, byte for byte). The block starts zeroed, as the
activations did. `NEURAL_FORGE_NATIVE_SHARED_ACTIVATIONS=0` keeps one allocation per activation.

**Measured** (rig, `shared_activations_take_less_memory`, device-local use of the build):

| Sizes built | One allocation each | Shared |
|---|---|---|
| 2560x1440 + 1708x960 | 1,905 MiB | 658 MiB |
| 3840x2160 + 2560x1440 | 4,315 MiB | 1,506 MiB |

The heads at every size the layer builds are byte-identical to the build before, for both networks, with counter
chaining and with barriers; dlss5vk parity holds; the network's time is the same (5.357-5.364 ms median shared against
5.359-5.363 one each, three rounds). A build switched ten times between two sizes keeps its memory flat
(`rebuilds_at_other_sizes_return_their_memory`). In GTA V Enhanced (frame generation 4x): at 1440p the 2560x1440
build took 733 MiB (2924 to 3653) where 3.8.6's took 1,536 MiB, 65.9 real fps; at 4K the 3840x2160 build 1,416 MiB
where 3.8.7's took 3,200 MiB, 37.2 real fps (149 shown) and 41.0 (165) with the small network. GTA fills what is left
of the budget in both: the headroom is the game's.

**Without the build's own peak (3.9.7, 2026-10-30).** Until then each activation still got its own allocation for the
warm-up (the recording whose lifetimes were noted), so a build briefly held the unshared total. Now each size's graph
is first recorded only to note the lifetimes, never run, with every activation bound to the start of a scratch block they
all share (`nr::Graph::setAliasing`; a block per new largest size, not zeroed); the scratch blocks are freed
(`releaseScratch`), the used activations placed in the shared block, the untouched ones given 16 bytes, the head and
the captures their own buffers, and only then is the warm-up recorded and run on them. The rig's
`a_build_holds_little_more_than_it_keeps` samples the device-local use every millisecond during a build: above the
use before it, 1486x836 peaks at 193 MiB and keeps 178 (472 before), 2228x1253 417 and 408, 3840x2160 1,311 and 1,217.
The heads and dlss5vk parity are unchanged (all rig tests, with counter chaining and with barriers).

The idea of placing activations by lifetime is mochizuki0323's DLSSNR-AMD ("Arena reuse, by lifetime", MIT); the code
is this project's.

## Metro Last Light Redux and NVIDIA's own NR (3.8.11, 2026-10-23)

Metro Last Light Redux (Steam 287390, 4A Engine, DX12 through vkd3d-proton, NGX 310.9.16) ships NVIDIA's DLSS 5 NR
itself: `nvngx_dlssnr.dll` is the very file the extracted network comes from (SHA-256 `2BC19BC0...789F`, the model
manifest's source), and `user.cfg` (Steam cloud, `userdata/<id>/287390/remote/`) switches it with `r_dlss_nr`, next to
`r_nr_preset 0` (the small network), `r_nr_style`, `r_nr_automask` and `r_nr_tonemap`. It is the first reference for
what NVIDIA's integration hands the network.

**What the game needed** (all three found here, all fixed):

- **Its inputs.** DLSS's input kernel (`hiluma_engine_input_depthreg_mvlo_hdr_v2_rel`) names the colour as an RGBA16F
  render target without storage use, the motion vectors as an RGBA16F storage image (x and y in the first two
  channels; NVIDIA's NR reads the same image) and the depth as R32F. No two-channel motion vectors, so nothing was
  identified. `four_channel_inputs` reads exactly that shape (one such render target, one such storage image, one
  depth-like image at one extent), and the hold inside DLSS's buffer blits motion vectors of another format than
  RG16F into its staging image (`MVEC_HOLD_FORMATS`: RGBA16F and RG32F; Vulkan requires those blits).
- **Its devices.** The game creates three Vulkan devices. The after-the-upscaler path opened the network for the intro
  video on the one that presents, and DLSS ran on another, whose loader was refused it for good (one network per
  process). A refused loader now asks the owner to lend it (`Loader::lend`): the owner closes its network when
  neither of its paths uses it (no hold in DLSS's buffers may run, nothing in flight, neither path ran for a path
  switch), and opens it again only when one of its paths asks for a build. In the game it moved within 4 s.
- **Its exposure.** The 1x1 R16F the game names for DLSS holds 0 on every frame. The encode had no usable exposure,
  so the decode wrote nothing back: before the upscaler the model never showed. After 8 such holds in a row
  (`EXPOSURE_UNUSABLE_HOLDS`) the exposure is measured from the frame, as for an implausible one.
- The status read "waiting for DLSS input" while the model ran (the presenting device published its own state); the
  process's latest hold is published by a device that does not hold.

**Where NVIDIA runs it.** `NEURAL_FORGE_PROBE_RR=1` shows the order in one buffer: SR's input kernel, SR's transformer
(`dltss_pwin_*`), SR's output kernel, `cuda_copy_exposure_kernel`, then NR's kernels (`cc_tinlayout_fused_*`,
`cc_split_swin_*`, `cc_vit_1d_*`, the FP8 PTX this backend ports) and `cg2r_copy_kernel`, split over two command
buffers. NR runs after DLSS, at 2560x1440, on an image the game prepares between the two (with `r_nr_tonemap 1`, its
tone mapping): `NEURAL_FORGE_PROBE_IMAGE` caught SR's output (luma median 0.071, p99 0.60, max 1.72), NR's input
(0.077, 0.67, max 0.90: linear, the highlights compressed) and NR's output (0.081, 0.63, max 0.86). NGX reads float
input as given (the 0.6 parity was on float proxies encoded as the layer does, bit-exact), so NVIDIA's network sees
linear display values, ours the sRGB-encoded ones the HDR encode makes. With `r_nr_tonemap 0` NR's input is the
untonemapped frame (p99 1.05, max 1.93) and its output is clamped at 1.0.

**Speed** (the title screen's 3D scene, 2560x1440, small network both, the game's frame generation off as found):

| | fps | network GPU ms |
|---|---|---|
| no NR | 97-118 | - |
| NVIDIA's NR (after DLSS, 2560x1440) | 60-67 | - |
| ours after DLSS (2560x1440) | 46-48 | 8.1 |
| ours before the upscaler (1485x835, the default) | 64-72 | 3.4 |

At the same place NVIDIA's NR costs about 6 ms a frame and ours about 12 (8.1 the network, the rest the capture,
encode, history and copies): the gap to close.

**The picture.** Screenshot A/Bs across launches were noise here (the scene's fog and figure move, and the title falls
back to its intro video; two shots of one state differed by 5.5 of 255), so each comparison is within one session:
NVIDIA's NR captured by the probe (its input and output of one frame), then ours switched on after DLSS and its holds
dumped seconds later (`shmctl dump-cache --holds 1`; longer dumps end at the first DLSS frame held only before the
upscaler). Each image is normalised to its input's median (0.18) and sRGB-encoded; the change per decile of input
brightness and the high-frequency energy (detail) out over in:

| | darkest decile | middle | brightest three | detail | mean |
|---|---|---|---|---|---|
| NVIDIA (8 sessions) | +6 to +9 | -5 to +5 | -4 to +3 | x1.13-1.29 | -1.0 to +3.0 |
| ours, sRGB, brightness 1 (default) | +3 | -0.5 to -4.6 | -7 to -9 | x1.12 | -2.0 |
| ours, sRGB, brightness 0.4 | +4 | +1.8 to +3.7 | -4 to -8 | x1.27 | -0.35 |
| ours, sRGB, brightness 0.25-0.3 | +4 | +1.5 to +3.9 | -5 to -10 | x1.29 | -0.5 to -0.9 |
| ours, local tone and structure 0.8 | +2 to +3.5 | -0.4 to +3.1 | -4 to -8 | x1.09-1.22 | -0.3 to -1.9 |
| ours, linear (`NEURAL_FORGE_PREUPSCALE_TRANSFER=linear`), brightness 0.3-0.4 | +11 to +12 | +0.1 to +9 | -3 to -6.5 | x1.07 | +2.8 to +4.0 |
| ours without history (`NEURAL_FORGE_NATIVE_NO_HISTORY=1`), brightness 1 | +3 | -2.8 to +3.5 | -6 to -7 | x1.13 | -0.6 |
| ours with the edit cache off (before the upscaler) | +4.6 | -1.1 to +1.8 | -3.4 to -7.4 | x1.10 | -0.6 |

NVIDIA's network lifts the shadows, leaves the middle and the highlights roughly alone and adds a quarter more
detail. Ours, as it is, lifts the shadows less and pulls the brighter half down: the darkening seen in Crimson Desert
happens here too and not with NVIDIA's own integration. A lower brightness (0.3-0.4, an input median like NVIDIA's,
about 0.08 linear) brings the detail to NVIDIA's and most of the middle back; the brighter half stays darker. Neither
the transfer (linear is worse overall), the history, the edit cache nor the local tone and structure explain it. In
each network's own domain the inputs are spread alike, so what remains is how the game's tone mapping shapes NVIDIA's
input against our exposure, shoulder and sRGB curve. The defaults are unchanged; the Model brightness scale at 0.4 is
the setting to compare in a game.

## Hogwarts Legacy with ray tracing: a GPU fault while loading, patches on the shoulder (3.8.13, 2026-10-23)

**The fault.** With ray tracing on (Ray Reconstruction on), loading the save from the menu killed the game: Xid 109
(`CTX SWITCH TIMEOUT`, the game's channel) in the same second as `building the network for 1708x964 failed: a submit
on the network's queue did not finish in time`, twice in two runs, never in a run with `NEURAL_FORGE_DISABLE=1`.
Every build runs the network once on the layer's own queue and waits for it (`buildGraphs`' warm-up); this load
(12 fps, just after the game's shader compile) brought two: the first build, then the rebuild with barriers the
hold inside DLSS's buffer asks for. The GPU could not switch away from the game's loading work in time.
- **No build while the game loads** (`swapchain::loading_now`, `Loader::work`): a process that has presented waits
  while its frames are over 66 ms (under about 15 fps), have been shorter for under 2 s, or stopped for a second.
  At most a minute, for a game that renders that slowly all along; logged when it waits and when it gives up.
- **Barriers from the start** where the holds run inside DLSS's buffer (`Loader::start`'s `chain`): no chained build
  to be built again. In the game: `the game is loading`, then one build (`chained false`) once it rendered, no
  rebuild, no fault, the model on every frame (12,000 holds, no miss).

**The patches.** After DLSS (Ray Reconstruction on), the exposure measured from a dark cave put a lit forehead on the
shoulder's top: flat, brighter patches in 4 of 6 screenshots, in the dumped answer itself. There the shoulder's inverse
turns a step of the answer into 17 of the scene (at 0.99; 1.7 at 0.9), and the network's answer saturated. The decode
now fades its result into the original pixel from the shoulder's 0.9 (encoded 0.954) up to the clamped 0.999
(`preupscale_decode.comp`, smoothstep), and the edit cache's capture, which decodes for itself to carry the edit to the
cached holds, does the same (`preupscale_cache_capture.comp`): with only the decode changed the dumped holds were
clean and the screenshots were not. With both, 0 of 6.

**What the model does with Ray Reconstruction here**, the same spot of the same save (full network, the game's settings
otherwise as Alex has them, HDR on): before the upscaler (RR off) a change of 7.6-9.2 of 255, shadows +7 to +11, the
brightest quarter -8 to -17, detail x0.8-1.06; after DLSS (RR on) 11-13 of 255, the middle +6 to +13, the brightest
quarter -4 to -8, detail x1.28-1.31, 15.5 ms on the GPU at 2560x1440 (145 fps shown with frame generation 4x). Not
Crimson Desert's weak change after DLSS (7 of 255, NATIVE_BACKEND's Crimson Desert notes).

**HDR under Proton.** The game rewrites `bUseHDRDisplayOutput=False` at every start under Proton-GE (with
`PROTON_ENABLE_WAYLAND=1 PROTON_ENABLE_HDR=1`); its menu switch works while it runs. `Engine.ini`'s `[SystemSettings]`
`r.HDR.EnableHDROutput=1`, `r.HDR.Display.OutputDevice=4` (ST 2084, 2000 nits, the game's own `HDRDisplayOutputNits`)
and `r.HDR.Display.ColorGamut=2` start it in HDR10; against the menu's HDR the picture differs by less than two
screenshots of one state do.

## The model on a second GPU (#63, 2026-11-12)

`preupscale::offload`. With `NEURAL_FORGE_OFFLOAD_GPU` set and Placement `present` for every pass, the
after-the-upscaler server (`native_post::PostServer::start_offload`) runs on a device of another GPU. The device is made
inside the game's `vkCreateDevice` (`offload::make_for`, for a device that asks for swapchains) and destroyed inside its
`vkDestroyDevice` (`offload::destroy_for`), through the loader's `VK_LOADER_LAYER_CREATE_DEVICE_CALLBACK`: the loader's
callbacks change its device lists without taking its lock, which its trampoline holds only inside those two calls (Vulkan-Loader
1.4.341, `loader_layer_create_device`). The layers below this one see it as their own device; the layer's own
`vkCreateDevice` hook passes it through (`offload::making`). It has a compute family's two queues (loading, frames),
the network's extensions and features (`neural_forge_native::device_extend`) and `VK_EXT_external_memory_host`. Its
loader is a second `native::Loader` (the process's one network moves to it through the existing lend), opened when
the server first needs it; objects from below the loader get their dispatch pointer through the game's request's
loader callback. A loss of that device marks neither the game's devices nor the session lost (`note_secondary_device`).

**Transfer.** The finished-frame path already crosses system memory (the proxy and answer regions), so nothing new
is shared between the devices: the other GPU imports both regions as host memory (no CPU copy) and stages them where
it cannot. dma-buf sharing between the two devices would save the game GPU's capture into host memory, but the
shared memory is where the request protocol already lives and both GPUs read it over PCIe either way; not built.

**One frame late (`capture::delayed_present`).** Waiting for each frame's own answer, as the synchronous present
does, would leave the game's GPU idle for the whole round trip and save nothing. Instead the present composes the
answer to the frame the last present kept and posted, onto that frame as it was kept (`GpuCompose::keep_delayed`:
the image before anything is written into it, and the proxy it was sent as), and that replaces the live image; then
it keeps and posts this frame, in the other of two pairs. Every frame is shown one present late with exactly its own
composition (no ghosting, unlike `NEURAL_FORGE_PIPELINED`, which carries an older answer onto the live frame). A frame
whose answer does not come within the present's budget (the frame then is not sent either: the server still reads the
proxy region), or that was not captured, is shown as it was kept in its turn (`GpuCompose::show_kept`), so no frame is
dropped or repeated. The present waits for the answer, so the frame rate is bounded by the other GPU's time per frame.
Where the delay starts (the first present, and after a stall: a frame kept more than 250 ms before the next present
is not shown, and this present's frame is kept and sent as a first one's) that present shows its own frame and the
next shows it again, composed: one repeat, inherent to starting a delay. A frame that could be captured but was not
is kept as it is and shown in its turn (`keeps_frame`), so an isolated failure costs that frame its edit and nothing
else; after 3 in a row the synchronous present has the frames for 30 presents before the delayed one tries again, so a
capture that keeps failing never leaves the stream late without the model. The late rule's first 10 frames after a
start or a change of size count for nothing (the network is built then). Leaving the path (the model back on this GPU, frame hold, the effect off) drops the kept frame (the stream steps
over one frame, as a flush of it would, since the frame it replaced is then not shown) and frees the pairs. Every
present the keep writes to is ordered before the present: the compose or the show that follows it signals the present
semaphore, or the keep itself does, or its fence is waited. The keeps and the show are in the compose's waits at
teardown (`wait_in_flight`). With the zero-copy pair (direct capture at the frame's size, the answer region
imported) everything stays on the GPU. Without it (the Model resolution below Full: the proxy is the scaled model scratch;
an odd frame size; no host-memory import) `delayed_present_cpu` does the same with CPU pairs (`Inflight::kept_cpu`: the
frame and its small proxy, swapped out of the capture's scratches) and the compose's held frame (as frame hold), the
answer read into memory (`Inflight::answer_cpu`) before the next request, and composed with the white point and
reversible mode its proxy was encoded with (`DelayedRequest::white_point`: the meter may have moved the setting by
then). A frame without its answer is shown as itself (`show_kept_cpu`: the frame as its own answer at full size, so a
Replace mode gives it back too, never the enlarged small proxy). A frame that cannot be captured (the answer before it
still out, or a failed capture) is kept as a raw frame on the GPU and shown in its turn, as on the zero-copy path. A
late answer is judged against the game's interval before the wait, never as a stall. A capture series pairs each
delayed present with the previous present's original (`capture::presented_previous_frame`), so its pairs are the frame
and its own composite; the first delayed present of a capture has no previous original and is left out. Found in #63: 007 First
Light at 2048x1536 with the Model resolution at Half fell back to the synchronous present, every frame waiting about 12
ms for its own answer from the RTX 5080 (40-50 fps against 75 without the model), and the summary line was only
written on the delayed path. HDR10 frames below Full are not composed at all, with or without the second GPU (an HDR10 frame
composes only a full-size answer). The `[offload]` summary every 600 presents counts both paths. The model interval's carried frames are off while
offloaded. The white meter reads the proxy region after each capture, as the synchronous present's does.

**Fall-back.** To the game's GPU for the session (`Status::Unavailable`, `offload::State::FellBack`) when: the device
cannot be made or lacks a requirement; the server's pipelines cannot be built there; the network has not run there
for 30 s while frames came (`ServerRule::missed`: a build that fails, the VRAM guard's pause); a frame takes over a
second (`ServerRule::ran`, after the first 10 frames of a build); or more than 30 of the last 120 sent frames come back
later than both three present intervals and 100 ms, or 5 in a row get no answer within the present's budget
(`LateRule`, judged at the present and decided as soon as that is so; not in the `same` test, where the other device
shares the game's GPU). The 100 ms floor: the present does not see what the network would cost the game's GPU, and a
second GPU at 40 ms a frame against a 120 fps game still beats running it after the game's frame on one GPU. The
give-up is for the process (`offload::given_up`): every device runs the network on its own GPU from then on. A frame that does not finish (`FENCE_WAIT_TIMEOUT`, or a lost device) ends serving with
`Status::Stalled`: the worker waits for it, and only once it finished (or the device is lost) frees the server, the
network and the shared regions' imports and turns `Unavailable`; asked to quit meanwhile it waits 5 s more and else
leaves the network and the device to the process's end (drain before free). While it waits the Status tab and
`doctor` say the second GPU stalled (`State::Stalled`). The state is on the Status tab's line
(`layer_reason`) and in `doctor` (`offload`). `NEURAL_FORGE_OFFLOAD_STANDIN=1` (tests only) runs a copy in and out of
the other GPU in place of the network, for a GPU that cannot run it; with it, `NEURAL_FORGE_OFFLOAD_TEST_STALL=<frame>`
makes that frame wait 8 s on the GPU for a host-set event (a stall that finishes), and
`NEURAL_FORGE_OFFLOAD_TEST_SLOW_MS=<ms>` adds that much to every frame (the late rule).

**Counter chaining is off on the offload device.** With chaining, a second device of the same GPU beside the
game's context never finished its first frame (2560x1440 on the RTX 5070, no answer in 20 s); with barriers 21 ms.
The offload loader is opened with `chain` false.

**Measured (RTX 5070, Intel UHD 770; `pan` at 2560x1440, Cyberpunk 2077 at 3840x2160 HDR):**

| Run | Frames shown | Network frame | Request to answer | Notes |
|---|---|---|---|---|
| `pan` 2560x1440, model on the game's device (synchronous) | 40 fps, every frame composed | 19.7 ms (server) | 19.7 ms | reference |
| `pan` 2560x1440, `same` (second device, same GPU) | 41 fps, 600 of 600 composed | 21.4 ms | 21.7 ms | every captured frame shown exactly one present late (60 of 60); its composite against the reference's for the same frame: mean 1.7/255, against an edit of 7.6/255 (the history and the network's own run-to-run differences) |
| `pan` 2560x1440, Intel UHD 770, stand-in copy | 367 of 600 presents with the answer once running | 6.5 ms on the iGPU | 8.3 ms | copies in 2.8 ms and back 2.8 ms (14.7 MB each way, imported host memory) |
| `pan` 3773x2091 (near 4K), `same`, stand-in copy | (synchronous: odd size, no zero-copy pair) | | 3.4-6 ms | the round trip through system memory on the RTX 5070: 31.5 MB in and back out, imported host memory |
| `pan` 3773x2091, Intel UHD 770, stand-in copy | (synchronous) | | 57 ms | the same round trip on the iGPU |
| Cyberpunk 2077, 4K HDR10, frame generation on, model on the game's device | 16.6 fps | 47-49 ms (server) | | |
| Cyberpunk 2077, 4K HDR10, `same` | 15.3-16.6 fps, 600 of 600 composed | 56-58 ms | 56-58 ms | captured frames (HDR, tone-mapped for viewing): each composite is the previous frame with the model's edit, none later; no tearing or mixed frames |

Video memory sat at 11.8 of 12 GB in both Cyberpunk runs (the second device holds its own network and activations).
On one GPU `same` saves nothing (both devices share it); the point of the path is a second GPU, which this machine
does not have. Not built: dma-buf sharing. The table's runs were taken before the fall-back rules and the shown-once
cadence above; the review's re-runs are below it.

Re-runs with the fall-back rules and the shown-once cadence (2026-11-12): `pan` at 2560x1440 with `same`: about 38 fps
against 34-38 on the game's device, every one of 60 captured frames shown exactly one present late, none repeated or
skipped, its composite against the game's device's for the same frame a mean 1.6/255 against an edit of 7.6/255. The
stand-in on the UHD 770 at 3200x1800: 7.7 ms a frame (copies 3.8 ms in, 3.7 ms back, 23 MB each way). The stall
switch: the frame waited 8 s, the server waited for it, then fell back and the network ran on the game's device. The
slow switch (40 ms a frame against `pan`'s few): every one of 120 frames late, back to the game's device. Cyberpunk
2077 at 4K HDR10 with `same`: 16.1 fps median, 55-58 ms a frame on the second device, 600 of 600 presents composed
per summary, video memory at 11.8 of 12 GB; in 24 captured frames each composite is the previous frame with the edit,
and after each stall the capture's own writing caused (2.7 s) one frame went out live and was then shown once more,
composed.

## The second GPU shows the frame (#63, 2026-11-14)

With the model on the finished frame, the setting `second_gpu_present` moves the present itself to the second
device: the game gets a swapchain the layer owns (plain images on its device), the real swapchain is created on the
second device, the game's present copies its image into one of three host-memory slots and returns, and a presenter
thread uploads the newest slot and presents it through this same finished-frame path, run on the second device by a
device record of its own (so the network's server is the local one there, never the round trip). Nothing comes back
to the game's GPU and the game never waits; frames that find no slot, or are overtaken, are skipped. The design, the
swapchain semantics and the fall-backs are in [SECOND_GPU_PRESENT_DESIGN.md](SECOND_GPU_PRESENT_DESIGN.md); the code
is `crates/layer/src/gpu2_present.rs` and the `gpu2_*` parts of `device.rs`.

## Finished-frame pacing: the relay and the wait on the GPU (4.7.0, 2026-11-13)

`composition::pace`, `capture::paced_present`, `GpuCompose::send_delayed`, `native_post`'s `Export`. The delayed
present above makes three waits on the game's thread: (a) for the capture of its frame to finish on the game's GPU
(so the request can be posted), (b) for the compose's read of the answer region (the server writes it next), and (c),
at the next present, for the answer. The first two are waits for work queued behind the game's whole frame: the
game's thread cannot record the next frame while its GPU renders this one. The third puts the other GPU's time in
series with the game's CPU time.

**The relay: (a) and (b).** Once `PACE_AFTER` (30) delayed presents in a row composed their answers, the present
hands its frames to a relay. It keeps the frame with its proxy copied off the image (`keep_delayed`,
`proxy_from_image`: on the zero-copy path the proxy is the frame itself), composes the frame before with its answer
as always, and copies the proxy from the kept pair into the proxy region behind that compose (`send_delayed`: the
direct capture's import of the region; one copy fewer than the capture and its second target). The frame's number
and that copy's fence go to the relay (`pace::Token`). Its thread waits for the fence (the game's GPU is done with
both regions for this frame), runs the white meter, posts the request on the channel's header (`shm::HeaderPort`:
the words `ShmClient::begin_async_request` writes) and polls for the answer within the frame's budget
(`SYNC_BUDGET`, 250 ms), then resolves the frame: answered and fitting (`capture::answer_fits`), or not. The late
rule and the round-trip counters are fed there. The channel's client starts no request on the slot meanwhile.

**The wait on the GPU: (c).** MAKO (github.com/eugeniosegala/MAKO at 81f1604bc7a2) lets the present's submission
wait on the GPU for a timeline semaphore its host signals. That form was built here first (a timeline on the game's
device signalled from the host when the answer is in, the compose's dispatch size read at execution so that a
missing answer passed the kept frame through) and the validation layer refuses it: the present waits on a binary
semaphore, and a binary semaphore's wait may only depend on signal operations already submitted
(VUID-vkQueueSubmit-pWaitSemaphores-03238, VUID-vkQueuePresentKHR-pWaitSemaphores-03268), which a host signal
that has not been made is not; also through the queue's order, with the present semaphore signalled by an ungated
submission behind the gated one. (The first before-DLSS version had the same end with a host-set event,
VUID-vkSetEvent-event-09543.)

What the rule allows is a wait on a signal that *is* submitted: the other device's own submission of the frame. It
is opt-in and experimental, with `NEURAL_FORGE_OFFLOAD_PACING=gpu` (`pace::gpu_wait_wanted`; the releaser below says
why it is not the default). Then, where both devices have `VK_KHR_external_semaphore_fd` with `SYNC_FD` (asked of
the driver, `pace::sync_fd_capable`: `vkGetPhysicalDeviceExternalSemaphoreProperties` says `SYNC_FD` semaphores are
exportable on the other GPU and importable on the game's, not just the extension's name; added to the offload device
and to the game's device by the layer's device hook, only with the GPU wait chosen and `NEURAL_FORGE_OFFLOAD_GPU`
set; `pace::has_semaphore_fd`), and the other device imports the regions (its frame writes the answer itself):

1. the server's last submission of a frame (`native_post::evaluate`: the network frame; an HDR10 frame's conversion
   comes before it) signals an exportable binary semaphore, and its sync fd, exported right after the submit, is
   published with the request's number, the size the answer is for and that it is evaluated (`pace::publish`). The
   export takes the signal, so the one semaphore serves every frame. An export may give -1 when the submission is
   already done: nothing is published (the export is not broken), and the relay resolves the frame on its answer;
2. the relay takes it for the request it posted (`Port::submitted`) and keeps it for the present;
3. the next present waits only until the frame before it is submitted there or resolved (`Pacer::wait_ready`).
   Submitted and fitting: the fd is duplicated, one is imported as a temporary payload into a semaphore of the
   compose's async slot and the compose's submission waits on it; the other into the pair's send semaphore, and
   this frame's copy into the proxy region waits on it (the server reads that region until then). Nothing else
   changes: the compose is the same compose, and it still signals the present semaphore itself.

Fall-backs to the wait on the game's thread: either device without the extension, staged regions on the other
device, an fd that cannot be exported (the semaphore is then not signalled again) or duplicated (the frame before
is composed only when the relay resolves it with a good answer, else it goes out as it was kept), an answer that
will not fit (never gated), and the pacing not set to `gpu` (unset or `relay`: the default). An import the game's
device refuses (`Paced::take_gate`) is said once in the log and ends the waits on the GPU for that compose
(`can_gate` is false from then on): that present's compose (or send) waits for the relay to resolve the frame and
composes it ungated, only with a good answer, and every later present waits on the game's thread. A submission
that fails after its import leaves the semaphore with a payload nothing consumes: it is replaced
(`Paced::renew`). A present that cannot keep its frame once it has the gate hands it back, and its own path waits
for that answer before it composes.
`NEURAL_FORGE_OFFLOAD_PACING=cpu` keeps all three waits on the game's thread. Only the zero-copy pair has any of
this (the CPU pairs of
`delayed_present_cpu` do not).

**The releaser.** Every wait of the relay's own is bounded; a frame whose copy does not finish or whose answer does
not come within its budget is resolved without one, the pacer is `lost`, frames already posted behind it are
resolved without being sent, the frame goes out as it was kept (still in its turn: the wait was the other GPU's
lateness, not a stall of the game), and the request that is still out becomes the channel client's
(`ShmClient::adopt_request`), whose own rules end it; the present makes its own waits again until 30 answers in a
row. The relay's end, a panic included, resolves everything posted (`ReleaseOnExit`). Leaving the delayed present
waits for the relay first (`leave_delayed`), and the compose's teardown ends it before the sends' fences go
(`release_paced`). A wait on the GPU cannot be released once submitted, so none is made for a signal that might not
come: an fd exists only for a submission that was made, and such a submission finishes or its device is lost,
which signals its fence too. What that leaves: a frame the server gives up on after its submit (a counter-chain
timeout, a lost device) is composed once with whatever is in the answer region, and a submission that hangs on the
other GPU holds the game's queue for as long: a hung or very slow other GPU freezes the game, where on the game's
thread the present waits `SYNC_BUDGET` and then lets the frame through (a hitch of a quarter of a second). Not seen
in any run, and on two different GPUs not run at all; that is why the wait on the GPU is opt-in
(`NEURAL_FORGE_OFFLOAD_PACING=gpu`) and the default is the relay with the answer waited for on the game's thread.

**What it changes.** With the relay alone the game's thread no longer waits for its own GPU at each present, and
waits for the answer only as long as the other GPU is behind the game. With the wait on the GPU it waits only until
the other GPU has *started* the frame before: the answer's time is no longer in series with the game's CPU time,
and the frame rate is bounded by the slowest of the game's CPU, the game's GPU and the other GPU, where it was the
other GPU plus the game's CPU. On one GPU (`same`) none of it shows: the second device's network takes four times
the game's frame, the pipeline is full, and the wait only moves.

**Measured (RTX 5070 alone, `same`; Cyberpunk 2077's benchmark at 2560x1440 HDR10, Placement set to Finished frame
while it ran, frame generation on; the `[offload]` summary's time of the game's thread in each delayed present;
2026-11-13):**

| Pacing | Game's thread, per present | Presented | On the second device | Notes |
|---|---|---|---|---|
| `NEURAL_FORGE_OFFLOAD_PACING=cpu` (all three waits on the game's thread) | 31.6-32.2 ms | 31.4-31.7 fps | 28-30 ms a frame | 600 of 600 presents with the answer |
| unset or `=relay`, the default (the copy's wait with the relay) | 32.3-32.9 ms (31.1-33.0 in a second run) | 29.2-30.8 fps (31.1) | 29.6-30.2 ms | 600 of 600 with the answer; 0 waited on the GPU |
| `=gpu` (the answer waited for on the GPU, sync fd) | 32.5-33.5 ms | 29.3-30.2 fps | 30.1-31.0 ms | 600 of 600 with the answer, 600 of 600 composes waiting on the GPU; no export or import refused |

One GPU cannot show the gain: the second device's network takes about 30 ms beside the game, four times the
game's own frame, so the pipeline is full whichever way it is paced, the game's thread waits a frame's worth of the
other device at every present (for the answer, or for the other device to take the next frame), and the three
kinds are within what two runs of one kind differ by (about 1.5 fps). What the runs do show is that each path works
in a game on the NVIDIA driver (the sync fd exported from one device of the GPU and imported on the other every
frame, 600 of 600), with the frames shown one present late: in each run's recording (12 s, `vw`) the picture is
clean, with one hitch of 120 to 230 ms at the benchmark's scene change in every kind. Not measured: two different
GPUs, where the other GPU can be faster than the game and the wait on the GPU is the only one left.

After the review fixes (the GPU wait opt-in; 2026-11-13, same benchmark and settings): the default (relay) ran 600 of
600 presents with the answer in every summary, none waiting on the GPU and no sync fd exported, 30.9-32.7 ms of the
game's thread a present, and its recording flags nothing (longest gap 92 ms). With `=gpu` 600 of 600 composes waited
on the GPU, except once: one answer came later than its budget (the relay gave up; 5 frames went out without their
edit, the presents took their waits back for 34 frames). Its recording shows that as a 242 ms stop and six frames
tinted by up to 7 levels against their neighbours (the frames without the edit). That is what the wait on the GPU
costs when the other GPU is late: the game's GPU holds until the other is done (on the relay the present waits up to
`SYNC_BUDGET` on the game's thread, then lets the frame through), and why it stays opt-in.


## Before DLSS on a second GPU (#63, 2026-11-12)

`preupscale::offload_pre` (the exchange and the hold's side), `preupscale::offload_server` (the network's frame on the
other device), `native::native_hold` (`offloaded`). With `NEURAL_FORGE_OFFLOAD_GPU` set, the hold before DLSS (the
split hold and the hold inside DLSS's buffer) sends its frame to the offload device and runs no network on the game's.

**Why not the finished frame's trick.** The hold is part of DLSS's command buffer and DLSS needs the edited colour
input before it runs: the other GPU cannot run the same frame's network without the game's GPU waiting for the whole
round trip. Delaying DLSS's whole input by a frame instead would mean holding every input a frame (colour, depth,
motion vectors, exposure) and NGX's jitter and reset with them (the wrapper delaying parameters, or the layer
rewriting kernel words, which AGENTS.md rules out), frame generation getting vectors of another frame, and a frame of
latency. So the **edit** is delayed, not the frame: hold N sends frame N out and carries the edit of frame N-1, which
the other GPU finished while the game's GPU rendered frame N, onto its own fresh frame, exactly as a cached hold of
the edit cache does (reprojected along DLSS's motion vectors, admitted by depth and fingerprint). DLSS gets frame N
with frame N's depth, vectors and jitter; frame generation and the present see no added latency. The cost: the edit
is always one frame old (on one GPU: fresh on every frame while the camera is still, on every second frame in
motion), so still scenes lose the part of the answer that follows each frame's jitter, and uncovered texels get no
edit for a frame (the cache's rejection).

**The hold (game's GPU), in order:**

1. *receive*, when the hold recorded right before sent a frame: the answer region copied into the HDR pass's answer
   image, the cache's `capture` pass run a hold late (`CachePass::record_capture_late`: against the sent frame, whose
   encode, exposure and depth are still in place because this runs before the hold's own capture; its colour from a
   kept copy, `HoldSide::record_snapshot`, since the write-back has written the colour input since; a second
   descriptor set of the cache, `bind_late`), then the gate (`preupscale_offload_gate.comp`): where the answer
   region's header does not name that frame's complete answer, `STAT_EDIT_STORED` is cleared and the cached
   write-back passes the frame through. The hold guard runs after it (inside DLSS's buffer), so a hold that does not
   follow the one recorded before it still drops the edit. The cached write-back was checked to leave what the late
   capture reads alone: it writes the colour input and the cache's own buffers only.
2. the capture `C` as always (the encode, the depth copy, the scene cut, the cache's motion pass with a fresh chain:
   the accumulated field is this hold's motion, back to the frame the edit is of).
3. *send*: the colour input copied for the next hold's capture; the encode (RGBA16F at the padded extent), the
   accumulated motion, the depth, the exposure and the native state's words (the scene cut) copied into the OUT
   region; `vkCmdSetEvent(sent)`.
4. the cached write-back when an answer was taken; nothing else (no decode: the frame goes to DLSS as it is).

On the CPU the cache's state machine is unchanged but for one flag: `State::late_refresh` notes the sent hold as a
refresh that went through, then `plan` makes this hold the cached one after it (`State::offloaded`: also in the
still regime, whose every-hold refresh has no network here). A hold with no answer to take stores nothing
(`drop_edit`), so an edit older than one hold is never carried with a field that does not reach back to it.

**Ordering the two GPUs.** `sent` is set by the game's GPU after the copies, so the worker (`Worker`, a thread
polling the event) starts in the order the GPU runs the holds, whatever order they were recorded in. Nothing on the
game's GPU waits: a command buffer may not wait on an event the host sets while it is pending
(VUID-vkSetEvent-event-09543; the first version did, passed on lavapipe, and the validation layer refused it). The
wait is the CPU's, at the submit of the next hold's buffer (`Exchange::at_submit`: the split hold is inside
`vkQueueSubmit` already; the hold inside DLSS's buffer gets it in `device.rs` beside its layout check,
`inline::Meta::offload`): 100 ms at most, only for a frame whose buffer went to the driver in an earlier submit, and
it writes the answer region's header (whose answer, complete or not) for the gate. Everything the game submitted
before runs meanwhile, so the game's GPU goes idle only when the other GPU is slower than the game's frame: the frame
rate is bounded by the other GPU, as on the finished frame. A frame not answered within the budget is abandoned (its
answer never taken; the server's history starts afresh). What does not overlap: work recorded in front of DLSS in the
same buffer or the same submit (Cyberpunk 2077 and Crimson Desert record a few passes there).

**The other device (`PreRunner`).** The device and second loader the finished-frame offload makes (barriers, never
counter chaining), a `NativePass`, an `HdrPass` (for its encoded image and exposure buffer) and a depth buffer of its
own for the frame's extent; the regions imported as host memory or staged; one frame as the split hold submits it
(the copies in, `N[parity]`, the answer's copy out), waited for. The history's rule is the hold's
(`NativePass::begin_frame`); what the CPU decides per frame comes in a queue keyed by the frame's sequence number
(`FrameMeta`). Every pass of the stage runs there, as on the game's device: the later passes' buffers
(`NativePass::ensure_more`) are built on the other device, the game's device builds none for an offloaded hold, and
the runner records the copies between the passes every frame as the split hold does (`NativePass::record_later`:
`record_copies`, with the pass feedback) and submits `X`, pass 2, `Y` and each further pass, `R` between pass 1 and
the answer's copy out (`NativePass::later_sequence`; the test `the_other_gpus_later_passes_match_the_split_holds`
compares its answer with the split hold's for two and three passes at a feedback of 1 and 0.5); the game's device
builds pass 1's lanes only; the log says "all N passes of the stage run on the other GPU" once per count. Before
4.7.0 only the stage's first pass ran there and the others were dropped (#63: three passes after DLSS took 34 ms on the
other device, as one does). One `HoldSide` (exchange, worker, runner, loader) per hold
resources: a change of render extent loads the network again on the other device.

**The measured trial** (`offload_trial`, #63, #70). The submit waits for the answer to the frame before
(`Progress::settle`), so a second GPU slower than the game's frame sets the frame rate, and `LateRule` never sees it:
the frames slow down to the answers, none is late. The submits' waits are summed (`Progress::waited_us`); each
600-hold summary logs the hold interval (the mean of the intervals with the lowest and highest tenth left out, pauses
over 250 ms dropped: with the edit cache the local frames are two kinds, which a median would pick one of) and the mean
wait per hold. From the second window on (the first has the network loading on the other GPU), two windows in a row of
the same key (the hold's extent and the pass count) whose frame times agree within 10% and whose mean wait is 2 ms or
more and a tenth of the frame start the trial (`Trial::offloaded`). Every 200 holds a short window is taken too
(`Trial::short_window`): where 90% of its holds took the answer, the short window before it (same key) did too, and
the mean wait is 60% of the frame or more, that window alone starts the trial (#63: Cyberpunk 2077 with Ray
Reconstruction waited 24.1 ms of 27.5 ms frames, and the two-window rule started the trial 75 s in). Until it starts,
a window that showed the wait adds "the game waits for it: measuring whether the game's GPU is faster" to the
offload's Status line (`offload_trial::pending_note`). Either way the worker stops serving (its give-up callback
sets `State::Off`, not `FellBack`: the trial is not a fall-back, and the finished-frame offload stays available) and
`offload_pre::wanted` is false while `offload_trial::keeps_local`. Every hold while it runs goes through
`Session::note` to `offload_trial::local_hold`: after 60 holds that ran the model here, the frame time of at least 300
intervals, extended up to 900 while the window's halves disagree by more than 10%, is compared: 10% shorter keeps the
model here until the game restarts; otherwise the next hold builds its side again (a side whose worker no longer serves
counts as released). The game's GPU that cannot run the model (not built within 15 s of holds that keep coming, or 30
misses in a row once it ran) or cannot be measured (30 frame times over 250 ms, or 1860 holds that ran without a
window; an interval counts only between two holds that both ran the model) sends the frames back; a hold of another key aborts (a later pair of windows may try
again, three times at most). The verdict is per stage — the hold before DLSS, the hold after DLSS, the finished frame
(`placement::active_stage`): a stage a verdict was measured for uses it at once and is never tried again
(`stage_window`); a stage no verdict is for leaves the other stages' verdicts and starts as the game's start does. The
same stage with an extent within [`SIZE_MIN`]..=`[`SIZE_MAX`] of the pixels measured for it (dynamic resolution inside
the band) is the same measurement; a stage change, or a size beyond the band, is a new one, and ends a running trial
cleanly: the frames go where the new stage says, the game's GPU's server ends by the give-back path (`take_back`), as
after a lost trial, and the aborted trial is no verdict. At most [`MAX_TRIALS`] trials over all stages and sizes for the
process; then each stage's verdict (or the other GPU) stays. A second GPU given up for the session or stalled stays so
across stage changes (`offload_pre` notes `State::Off` only from `State::Active`). The Status line is the native line's
(`native::running_line`'s `trial`): "second GPU: trying the game's GPU for a few seconds: the faster one keeps the
model", then "second GPU: not used: the game's GPU is faster for the hold after DLSS (18.6 ms vs 22.8 ms a frame)". `NEURAL_FORGE_OFFLOAD_TRIAL=off` (`0`, `false`) never tries; with `same` it is off
unless `on`; `NEURAL_FORGE_OFFLOAD_TRIAL_VERDICT=offload` (tests) forces the way back. The #63 reporter's numbers (RTX
4090 with an RTX 5080, the frames crossing system memory at about 3.5 GB/s): Cyberpunk 2077 with Ray Reconstruction
after DLSS at 2048x1536, 72 MB a frame, 28.6 ms a frame on the 5080 and 27-36 fps, against its 75 fps cap with the
network on the 4090 (7.2 ms, one pass); Red Dead Redemption 2 (Vulkan) before DLSS at 1365x1024, 37 MB a frame, 15.1 ms
and 48.5 fps.

**Fall-back** as on the finished frame (`ServerRule`, `LateRule` on the answers, `State::FellBack` for the process),
and when 30 holds in a row, over at least a second of holds that keep coming (a pause of more than 250 ms between two
of them starts the row again), cannot send their frame (no motion vectors, motion vectors whose layout the layer never saw set, no jitter, no
room for the chained cache, `native::unsendable`: nothing could carry the edit, and the model would not run at all;
the log line and the Status tab name the reason, "given up (after DLSS: its frames cannot be sent: the motion
vectors' layout is unknown)" in the #63 reporter's session, where the hold after DLSS found DLSS's motion vectors in
no known layout with a single pass): the worker stops running frames (every send is
finished at once without an answer) and the runner frees its frame resources and closes its loader and with it the
network (`PreRunner::gave_up`; retiring the loader alone leaves the network open there, and the game's loader then
finds it open elsewhere for good), so the next holds load and run the network on the game's device. The hold's side is
destroyed once nothing recorded with it may still run. `NEURAL_FORGE_OFFLOAD_TEST_FAIL=<frame>` (tests) fails that
frame on the other GPU. A second set of hold resources on the same device while the offload device is taken waits (its
frames go to DLSS as they are) until the set that has it had no hold for 3 seconds, whose worker is then ended for it
(`release_idle`; that set's side is built again at its next hold); it is not a fall-back. After a frame that never
finished there (the 5 s fence wait) nothing is closed or taken back: the state is `Stalled` and the model is off for
the rest of the session, said once. That is for the life of the game's device: the offload device is marked busy
(`offload::is_busy`, kept through any later hand-back), `offload::take` refuses it, no new hold's side is built, no
offload device is made for a later game device while `Stalled`, `Stalled` is never replaced by the offload starting or
running again, and the device is not destroyed with the game's. A frame whose OUT region was written again while it
ran (two offloaded holds in one submit, or after an abandoned frame) is not answered and the runner's history starts
afresh (`serve`: OUT's sequence number and `sent` read again after the run). The workers of a device end inside its
`vkDestroyDevice` before the offload device is destroyed (`offload_pre::stop_for`).

**The game's network beside the offloaded holds (#63, 2026-11-13).** The game's own loader can have the process's one
network open while the holds send their frames to the other GPU: the after-the-upscaler path takes it after 30 s
without a held frame while DLSS still runs (a game's settings menu), and the offload loader lends it to that path
(it is idle there). A change of DLSS's render size then builds a new hold's side, whose loader on the other device
asks for the network back. The game's loader used to refuse it for as long as the holds came: every offloaded hold
stamped its `last_pre` (which keeps the after-the-upscaler path off) and counted among its outstanding holds, so the
network looked in use, the other GPU answered no frame (599 of 599 unanswered in the Cyberpunk 2077 reproduction) and
the model was off until `ServerRule` fell back to the game's GPU 30 s later (the reporter: "the effect disappears
when I change the DLSS resolution"). Holds whose model runs on the other GPU record nothing of the game's network
(no build, no graph): `inline::Inline` keeps a second count beside the outstanding one, of the holds that may record
the network (`HoldCounts::local`: each hold from before it asks for the network, let go once recorded when it recorded
nothing of it, `Meta::remote`, else when it can no longer run; one load, never an undercount), and the loader's use of
the network is that count (`Claims::network_holds`) and the last time a path took a build (`Claims::last_local`,
stamped in `ready_sizes`), not the hold's stamp: the network is lent back within a retry or two. A refusal because
another device has the network is not counted toward the retry streak, whose fourth wait (30 s) came after the second
GPU's own 30 s rule: it is asked again every second while that device closes it, and while it uses it every second the
first 5 times in a row, then every 5 s (each ask runs its lend check), said once per run of the same answer
(`BuildRetry::wait_for_owner`; a run ends when the network opens, at a real failure, or with a refusal more than 10 s
after the last one). That rule (`ServerRule`) adds up the time frames not run keep coming: an interval of
more than a second between two misses (a menu, a loading screen) adds nothing, and only a frame that ran starts it
over, so bursts of misses between pauses still fall back. `NEURAL_FORGE_TEST_REBUILD_AT=<launch>:<seconds>`
(tests) keeps the holds off for that long from that DLSS launch and then builds the hold's resources again, as a
change of render size does (the Cyberpunk 2077 benchmark with `NEURAL_FORGE_OFFLOAD_GPU=same` and `60:40`: before the
fix the offload never answered after the rebuild; with it, 600 of 600 holds carried the other GPU's edit).

**Measured (RTX 5070 alone, `same`: a second device of the game's GPU; the game sweep with
`env = ["NEURAL_FORGE_OFFLOAD_GPU=same"]`; 2560x1440, render 1485x835, frame generation on; 2026-11-12):**

| Run | Holds per second | Network frame | On the game's GPU | Notes |
|---|---|---|---|---|
| Cyberpunk 2077 (HDR10, hold inside DLSS's buffer), model on the game's device | 43 (about 125 fps shown) | 7.6 ms (median) | capture 1.0 ms | every second hold a refresh in motion; sweep passes |
| Cyberpunk 2077, `same` | 33 (about 100 fps shown) | 17.7-18.0 ms on the second device, copies included; 18.0 ms from send to answer (21.0 ms before both devices imported the regions) | capture 2.7-3.0 ms | 600 of 600 frames answered in time and 600 of 600 holds carried the edit in every summary once the network ran; cache rejection 0.4-8%; no misses, no faults; sweep passes, recording clean |
| GTA V Enhanced (split hold), model on the game's device | about 60 in the benchmark's long pass | 7.8 ms | write-back 0.5 ms | sweep's run |
| GTA V Enhanced, `same` | about 42 in the long pass | 18.3-18.8 ms on the second device; 18.3-18.9 ms from send to answer | the submit waits 5.3 ms (median) for the answer; cache passes 2.4 ms | 601 split holds, 600 of 600 answered and carried in the summaries (1 of the first 599 not answered); no misses |

On one GPU the path saves nothing, as on the finished frame: the second device's network shares the GPU with the
game (barriers, another context), so its frame takes more than twice the game's own and the frame rate falls by
about a quarter. What the game's GPU pays per frame is the capture's extra 2 ms in Cyberpunk (the kept colour, 23.7
MB out, the late capture and the gate) and the 9.5 MB answer in. The worker's thread: 1.3% of a core with the regions
imported on both devices, 11% with staged copies (it polls every 50 us while frames come).

**The picture.** Against the model on the game's device, fine detail was compared over the views two recordings of
Cyberpunk's benchmark share (35 s each, `NF_SWEEP_RECORD_SECONDS=35`; frames at 5 fps paired by view, 114 to 166 pairs
a comparison; the mean absolute Laplacian of the luma, B over A per pair): offloaded over local, median 0.966 and
0.994 in two runs; offloaded over offloaded, two runs, 0.969. So the offloaded picture has no loss of fine detail
beyond what two runs of the same build differ by (about 3%); a first comparison over one second of poorly matched
views had said 16% less and was wrong. Tried for it and not kept: the carried edit read with a Catmull-Rom filter at
the exact position in place of the strongest tap (local over that 0.987, offloaded over that 1.010: nothing
measurable). The history read already applies the jitter step and takes the strongest depth-admitted tap. Not
measured: two different GPUs (this machine has one), a still scene's picture (the benchmarks have none), GTA V's
picture against local.

GTA V note: its `settings.xml` names the CPU (`CPUDescription`); with another CPU in the machine the game resets every
graphics setting at each launch (DLSS and frame generation off, so no DLSS evaluate and no hold). The runs above set
that line for the run only.

## After DLSS on a second GPU (Ray Reconstruction, 4.7.0, 2026-11-13)

With `NEURAL_FORGE_OFFLOAD_GPU` set, the hold after DLSS's output (`Stage::Upscaled`: the placement with Ray
Reconstruction, or every pass set there) sends its frames to the offload device too, through the before-DLSS path
as it is: `HoldSide` (exchange, cadence, worker, the kept colour), `PreRunner`, the gate, the wait at the submit,
the fall-back rules. `offload_pre::Where` tells the side which hold it serves (the regions' sizes, the log's and the
Status tab's words: "second GPU: the model runs on <gpu> after DLSS, its edit applied one frame later").

**What is different there, and why the design still holds.**

- The hold is the same code (`native::native_hold` with the inline `Ctx`, its own `Session::res_after`); one gate
  kept it on the game's GPU. Nothing in the path reads Ray Reconstruction: it is taken by the hold's stage and plan
  (`placement::Hold::offload_takes`: a frame with no pass before DLSS), so any denoiser whose output is held there
  goes the same way.
- DLSS's output is not jittered (`Tracking::frame_after`: a jitter of zero, known), so the edit cache's rules hold
  and the before-DLSS offload's loss on still scenes (the part of the answer that follows each frame's jitter is not
  carried) does not exist: a one-frame-old edit of a still frame lands on the same texels.
- The motion vectors are DLSS's own, resampled to the output size and scaled to its pixels (`after_point`), as the
  cached holds on one GPU use them.
- There is no depth at the output size: the cache admits by fingerprint alone, on one GPU and offloaded alike, and
  the regions have no depth section (`Sizes::of`).
- Delaying DLSS's output by a frame instead (the finished frame's trick) would hand the game's post-processing, HUD
  and frame generation frame N-1's colour with frame N's depth and vectors, and add a frame of latency. Waiting in
  the hold for the frame's own answer idles the game's GPU for the round trip. So the edit is delayed, as before
  DLSS: no latency added, the edit one frame old on every hold.

**Both holds of a frame (4.7.0).** The process has one network (`nf_native.cpp`, `g_live`) and the game's device one
offload device. In a frame with passes before DLSS and after its output each hold has a side of its own (`HoldSide`:
its exchange at its own size, its worker, its runner with its own regions' imports and its own pass on the other
device), and both runners take a seat on one core there (`offload_server::Core` through `offload_pre::Seats`: the
device, its loader with the network, the queue, the command buffers and the fence a frame is submitted with). A
runner locks the core for the whole of a frame and waits for the frame before it lets go, so the two holds' frames
run one after the other and nothing of the device or the network is rebuilt or freed under a frame that runs. Both
holds ask the network for the same set of sizes (`native::frame_sizes`: the render size and the output size), so
neither's frame rebuilds it (`frame_sizes` takes every pass's extent of both stages, so the later passes' sizes are
built too). Every pass of each hold's stage runs there (`NativePass::record_later`, as for one hold): each runner's
own `NativePass` holds its later passes' buffers, lanes and histories, so the two holds may run different pass counts
at different per-pass extents and share only the network's buffers of a size, used one frame after the other (the
test `two_holds_on_one_core_run_every_pass_as_each_does_alone`, which runs the runner's sequence at the `NativePass` level: 2 passes before DLSS and 3 after it, frames of the two
holds alternating on one queue, every answer bit for bit the hold's own alone). Each submit waits for its own hold's
answer (`Exchange::at_submit`, by the resources' id), 100 ms at most each.

Ownership: the first runner of a game's device takes the offload device (`offload::take`) and the last to leave gives
it back, both under the seats' lock, so a runner that asks meanwhile waits and then makes a new core from what was
given back. A frame that never finishes marks the core: no runner submits to it again (the other hold's next frame is
refused there, as a stall, not a fall-back), none joins it, nothing on the device is freed by either, and the device
goes back busy (the sticky rule above). A give-up is the process's: the worker that gives up closes the network for
both, the other's next frame is refused, and it is said once. A second set of hold resources at the *same* hold (a
change of render size) still waits for the first to be idle for 3 seconds (`release_idle`, per hold now). A side whose
hold stopped coming while the other hold's holds keep coming (the frame no longer has passes there) is released after
3 seconds, measured against the other side's last hold and not against now, so a pause of both (a menu) releases
neither (`Worker::touch`). The Status line names the holds served (`offload_pre::serving`): "before DLSS", "after
DLSS", or "before and after DLSS, its edits applied one frame later"; each side's summary line has its own time on
the other GPU. An earlier, unreleased build kept such a frame on the game's GPU: with one hold there and one here, the hold here found the
network open elsewhere on every frame and never ran.

Measured (RTX 5070 alone, `same`; Cyberpunk 2077's benchmark, Super Resolution, pass 1 before the upscaler and pass 2
set to After DLSS while it ran, 2560x1440 HDR10, frame generation on; 2026-11-13): on the game's GPU 27 rendered
frames a second (54 holds, about 81 fps shown); with `same` 17 (34 holds, about 51 shown), 18.4 ms a frame on the
second device for the hold before DLSS and 37.4 ms for the hold after it (39.8 ms from send to answer there: it waits
for the other hold's frame), 600 of 600 frames answered in time and 600 of 600 holds carrying the edit at each hold in
every summary once the network ran, no misses, video memory 10.5 of 12 GB. As everywhere on one GPU, `same` saves
nothing; it shows that both holds are served. With every pass of each hold there (with the earlier build's fixes merged; same
benchmark, 3 passes, pass 1 before the upscaler and passes 2 and 3 set to After DLSS): "after DLSS: all 2 passes of the
stage run on the other GPU", 16.8 ms a frame there before DLSS and 54.7 ms after it (two passes at 2560x1440), 473 and
471 of 598 frames answered in time and carried (the one GPU is saturated by the three passes and the game: the
others go without the edit, as the budget rule says), the Status "before and after DLSS", the recording clean.

**What crosses, per hold** (imported host memory on both devices): the encode and the answer at the padded output
extent (RGBA16F) and the accumulated motion, packed to two halves a texel since 4.7.0 (below): 42.2 MB out and 28.1
MB back at 2560x1440, about 100 MB and 66 MB at 3840x2160 (before DLSS at 1485x835: 19.0 MB and 9.5 MB). With the
motion as 2 x f32 a texel (`NEURAL_FORGE_OFFLOAD_MOTION=float`, and before 4.7.0): 56.3 MB, 133 MB and 23.7 MB out. The copies are recorded in DLSS's buffer,
so they are the game GPU's frame time: the capture went from 2.4 ms to 6.7 ms in the run below (on one shared GPU).

**The motion as packed halves (4.7.0).** The accumulated field (`preupscale_cache_motion.comp`) is f32 x and y a
texel in the vectors' own units, NaN where the chain leaves the frame or the hold has no vectors. A hold that sends
its frame runs the motion pass with a fresh chain, so the field is DLSS's own vectors, which are halves (the hold's
RG16F copy), times the vectors' scale and divided by it again: one f32 rounding step from the half it came from. The
send packs it on the game's GPU (`preupscale_offload_pack.comp`, in `Exchange::record_send`: one dispatch, 64 texels
a group, rows of 65536 texels) into a buffer of 4 bytes a texel and copies that; the other device copies it into the
pass's `mvec` buffer and its frame shaders read it as they read DLSS's packed vectors (`MOTION_HALF`, the path the
edit cache being off has always used; `FrameMeta::motion_half`). A texel with a NaN in either component is written
as `0x7e007e00` (a half NaN in both), the one pattern the pack writes that is not a number; everything else is
clamped to the half's finite range first, as the cache's own read of DLSS's vectors is (`half_vector`).
`the_pack_gives_dlss_s_halves_back_exactly_and_keeps_the_nan_marker` runs the pack over every finite half, through
four scales (1, 1485, 835, 0.0006734): each texel comes back as exactly the half it started as, so what the other GPU
reads is DLSS's vectors bit for bit, where the f32 path read them one rounding step off. That is proven on the test
driver (lavapipe), which rounds `packHalf2x16` to nearest; Vulkan does not require round-to-nearest there, so a
driver that rounds otherwise may give the neighbouring half for some texels (a step of 1/2048 of the value). A field
accumulated over
more than one hold (none is sent today) would be rounded to the half's 11 bits: 1/64 px at a motion of 16 to 32 px,
1/16 px at 64 to 128.

In the game (RTX 5070 alone, `same`, Cyberpunk 2077's benchmark at 2560x1440 HDR10, frame generation on; 2026-11-13):
after DLSS with Ray Reconstruction, halves against floats (`NEURAL_FORGE_OFFLOAD_MOTION=float`): 42.2 MB out a hold
against 56.3, 32.7-34.1 ms a frame on the second device against 33.4-35.0, 22.3 holds a second against 21.9, 601 of
601 frames answered and carried in both, both runs passing the sweep with their recordings; fine detail over the
views the two 35 s recordings share (173 pairs, the method above): halves over floats a median 1.011 and a mean
1.018, inside what two runs of one build differ by. Before DLSS (Super Resolution): 18.9 MB out against 23.7, 16.7 ms
on the second device (17.7-18.0 in 4.2.0's run), 33.7 holds a second, 600 of 600 answered and carried, the sweep
passing.

**The frame rate is bounded by the second GPU at the output size.** The network there takes three to four times
what it does at DLSS's render size, and the submit waits for the answer to the frame before (100 ms at most). The
finished-frame placement has the same bound for the same reason, and pays it on every presented frame, where this
hold pays it once per rendered frame (frame generation's frames come after it). Lifting the bound means not waiting:
sending when the other GPU is free and carrying the edit over more than one hold (a kept encode per sent frame and
a second accumulated field); not built.

**Measured (RTX 5070 alone, `same`; Cyberpunk 2077's benchmark, path tracing with Ray Reconstruction, 2560x1440
HDR10, frame generation x3; the game sweep's `cyberpunk-rr` run with and without
`env = ["NEURAL_FORGE_OFFLOAD_GPU=same"]`; 2026-11-13):**

| Run | Holds per second | Shown | Network frame | On the game's GPU | Notes |
|---|---|---|---|---|---|
| model on the game's device | 32-33 | 95-100 fps | 17.7 ms (median), every second hold | capture 2.4 ms, write-back 1.3 ms | cache rejection 1-5%; sweep passes |
| `same` | 21-22 | 62-67 fps | 34.0-34.3 ms on the second device, copies included; 34.3 ms from send to answer | capture 6.7 ms, write-back 2.6 ms | 600 of 600 frames answered in time and 600 of 600 holds carried the edit in every summary once the network ran; cache rejection 7-14% (more motion per hold at the lower rate); no misses; sweep passes, recording clean |

The same hold without Ray Reconstruction (Super Resolution, Placement set to After DLSS while the benchmark ran,
`same`): 21-22 holds per second, 63-65 fps shown, 37.0 ms on the second device, 600 of 600 answered and carried, cache
rejection 4-12%, no misses. So the placement is offloaded for any game whose passes all run there, once per rendered
frame and before frame generation, where the finished-frame placement runs the network on every presented frame.

As before DLSS, `same` saves nothing (both devices share the GPU, and the second device's network takes twice the
time beside the game); the numbers show the path works and what it adds. The picture: fine detail over the views
two 35 s recordings share (143 pairs, the method of the section above), offloaded over local a median 0.964, inside
what two runs of one build differ by. With 3 passes (one comparison, Cyberpunk 2077 with Ray Reconstruction, 120 pairs)
it is a median 0.919, against 0.964 with one pass. Frames looked at where the camera moves past pillars, railings and walking
people: no edit trailing behind an edge. Not measured: two different GPUs, 3840x2160 (the 12 GB card cannot hold a
second network at that size beside path tracing), a still scene.

## Decided before Phase 1

1. **The extractor in a public repository.** `extract-model` reads NVIDIA's weights out of the DLL
   so they can run outside NGX. It reads only resource data (no code, nothing decrypted, no check
   bypassed). But running the weights outside NVIDIA's runtime is a different use than reading
   them, and the NGX licence's terms on it are yours to judge. Nothing has been pushed;
   the commit is on the local `native-backend` branch only.
   *the maintainer said move on to Phase 1 (2026-10-07). Still nothing pushed: pushing is Phase 4.*
2. **The 1440p margin.** The network alone is about 0.7 ms slower than the helper's evaluate at
   1485x836 on an idle GPU. Phase 3 will say whether the removed hand-off costs make up for it in
   game; if they do not, success criterion 2 fails at 1440p and passes at 4K.

## Attempt log

| Date | What | Result |
|---|---|---|
| 2026-10-07 | `apt install -y python3-pefile` on the test machine | Refused: the SSH session is a non-root user, not root (the handoff assumed root). Used a venv in `~/scratch/venv` instead. |
| 2026-10-07 | tmux for long jobs | Not installed on the test machine; `setsid nohup` and `screen` used instead. |
| 2026-10-07 | Record walk with the kind as a u8 and the tensor at +25 | Wrong: every tensor came out three bytes early (each started `00 00 00`, each trailer started with three data bytes). Lengths still matched the layouts, so the length check alone did not catch it. The kind is a u32; the tensor starts at +28. |
| 2026-10-07 | Stage hashes in lower-case hex | `nr::Model` refused them (`stage SHA-256 mismatch`): its `sha256.h` prints upper case and compares strings. Changed to upper case. |
| 2026-10-07 | `hdr_encode.py encode` output sent straight to the helper | Refused: the script crops to 1485 columns; the layer pads to 1486. Added the padding step. |
| 2026-10-07 | Comparison at 1485 columns | 50.7 dB, not bit-exact; at 1486 (NGX's bytes) bit-exact. See 0.6. |
| 2026-10-07 | The network's loading queue in the game's graphics family (queue 5 of family 0) | Xid 32 on GTA's channel and device lost during the load, GTA exited. Moved to a compute-only family's queue with `CONCURRENT` buffers: no Xid since. |
| 2026-10-07 | The model loaded at every device creation | GTA creates a dozen devices at start; each loaded the model. Now loaded on the first hold. |
| 2026-10-07 | The graph's head buffer on binding 3 of the composite, the features' binding in the preprocess | One set per parity cannot bind both; the head moved to binding 9. |
| 2026-10-07 | The native composite's `.spv` not rebuilt after an edit | The first committed layer had the old binding; `check_shaders.py` caught it. Rebuilt. |
| 2026-10-07 | The layer's GPU tests in parallel on the test machine | 10 fail on main and 16 on the branch with `ERROR_OUT_OF_DEVICE_MEMORY` or "failed to create the test's own target image"; the 6 extra pass one at a time (`--test-threads=1`). A machine limit, not a regression. |
| 2026-10-07 | In-game captures at fixed seconds after launch, native and helper | The moments were seconds apart (loading time varies): not comparable pixel by pixel. |
| 2026-10-07 | Driver 615.71.09 -> 615.78.08 (the maintainer's request, installed with a separate driver install script, rebooted) between the first and the second Phase 3 pass | Same capabilities (32-bit still has no `VK_NV_cuda_kernel_launch`); the rig test still bit-exact; network time unchanged (1485x836 5.505 ms, 2228x1253 10.672, 2560x1440 13.349, 3840x2160 30.018; chaining off 5.947, 10.939, 13.731, 30.118). Phase 3 runs again in full on 615.78.08; the 615.71.09 pass of 1440p without frame generation is kept as a reference. |
| 2026-10-07 | `NEURAL_FORGE_CAPTURE_AT=5:20000` in the first Phase 3 runs | Nothing captured: the trigger never fired. Resumes are now logged when it is set; the captures move to dedicated runs. |
| 2026-10-07 | Stale motion vectors? (DLSS's buffer synchronizes them before its launch) | Consecutive dumps 393-396: inconclusive, the scene barely moves (median 0.33 px). Open. |
| 2026-11-09 | Driver 615.78.08 -> 620.70.06 (installed 2026-11-07) | Rig suite 17 of 17; the C API's head against dlss5vk 0 values different; 1485x836 graph 5.26 ms GPU (5.33 median back to back); fresh open and build full/small 729/683 MiB at 2560x1440 (`what_each_network_takes_at_the_tables_sizes`). GTA V Enhanced 1440p frame generation 4x, Preset C, `FrameLimit` 120 (3.10.0): 61.4 real / 247.4 shown, frame generation engaged, no NVRM or Xid. The release notes' `VK_NV_low_latency2` frame-limit fix changed nothing visible here. |

## Checklist

- [x] 0.1 driver capabilities recorded
- [x] 0.2 other repo read, contracts summarized, commit SHA recorded
- [x] 0.3 dlss5vk builds on Ubuntu 26.04
- [x] 0.4 model directory extracted, loads with hash verification
- [x] 0.5 bench numbers on the rig at four sizes
- [x] 0.6 output compared against the helper
- [x] Phase 0 report written, go or no-go stated, stopped for the maintainer
- [x] 1.1 sources vendored, built from build.rs
- [x] 1.2 device extensions and features added in the layer
- [x] 1.3 game device adopted, queue use documented
- [x] 1.4 native frame path before the upscaler works in GTA V
- [x] 1.5 backend switch in place
- [x] 1.6 failure paths tested (missing model, watchdog, allocation failure)
- [x] 2.1 after-the-upscaler path native
- [x] 2.2 settings mapping table written, unmapped controls listed
- [x] 2.3 Setup tab reduced to extract-model
- [x] 2.4 32-bit layer answer recorded
- [x] Phase 3 benchmarks (cut short on the maintainer's request; long session not run)
- [x] Phase 4 report written, branch pushed, stopped for the maintainer
- [x] Phase 4b hold inside DLSS's command buffer native
- [x] Phase 5 helper removed (3.0.0)

Open: Lords of the Fallen in play (its privacy policy needs accepting first) and Remnant II (installing);
the Wukong startup fault (Unreal Engine 5, frame generation on), Wukong's motion vectors not
copyable, Spider-Man and Shadow Warrior 3 measured in play (menus only so far).
