# How Neural Forge works

Neural Forge runs a Rust implementation of the DLSS 5 Neural Rendering network inside a game's
Vulkan process. The layer borrows the game's device and loader functions. The GUI and CLI configure
it through shared memory; neither is a model server and neither needs to stay open while playing.
NVIDIA's DLL supplies weights during explicit model extraction. It is never loaded by the network.

## Processes and source owners

```mermaid
flowchart LR
    gui["Settings app / CLI"] <--> shm["Shared settings and status"]
    subgraph game["Native game or Proton process"]
        app["Game / DXVK / vkd3d-proton"] --> layer["Neural Forge Vulkan layer"]
        layer --> owner["Rust network owner"]
        owner --> driver["NVIDIA / NVK / RADV"]
    end
    layer <--> shm
    weights["User-extracted model"] --> owner
```

| Owner | Source | Responsibility |
|---|---|---|
| Layer | `crates/layer` | Device admission, capture, DLSS holds, queues, frame lifetime, HDR encoding, composition, HUD, hotkey and captures |
| NVIDIA facade | `crates/native` | Production network API using next-loader tables, borrowed devices and queue callbacks |
| NVIDIA graph | `crates/network` | Device contract, weights, topology, activation arena, scheduler, launch interface, frame owners and kernels |
| PTX generators | `crates/ptx`, `crates/network/ptx` | Rust-generated NVIDIA kernels |
| AMD graph and owner | `crates/amd-network` | RDNA 4 graph, weights, shaders, frame recording and pipeline cache |
| Model extraction | `crates/model` | DLL resource shape validation and standard network weights |
| Shared setup | `crates/supervisor` | Install, model preparation, driver diagnosis, Steam and Proton management |
| Protocol | `crates/protocol` | Shared-memory layout, settings, frame requests and status |
| Window / CLI | `crates/gui`, `crates/cli` | Live controls, setup, diagnosis and reports |
| Edit-cache reference | `crates/cache-replay` | Offline replay and CPU reference for tests; not shipped |

The layer framework in `third_party/vk-layer-for-rust` supplies the loader ABI and generated hooks.
Its source generator uses committed Vulkan XML. Normal builds need neither Vulkan headers nor a
C++ compiler. Build and test commands are in [RUNNING_AND_MEASURING.md](RUNNING_AND_MEASURING.md).

## Device admission and kernel selection

The layer is enabled by `NEURAL_FORGE_ENABLE=1`. Target-process filtering happens before channel
ownership: `NEURAL_FORGE_TARGET_EXE` names eligible executables; without it, launchers and helpers
are excluded. The first eligible process presenting steadily takes a kernel file lease. The lease
survives swapchain recreation and is released on exit or after ten seconds without presenting.
[PHASE1.md](PHASE1.md) defines the namespace and installation contract.

Admission uses physical-device features and the successful device-create chain. Unsupported adapters
stay inert. Their failures belong to that device, so an unsupported second card cannot disable the
card running the game. The application's borrowed handles always use its next-loader function tables.

| Device route | Network | Frame entry |
|---|---|---|
| RTX 40 / RTX 50 with `VK_NV_cuda_kernel_launch` and the required shader features | NVIDIA Rust graph | DLSS input, DLSS output, or finished frame |
| Blackwell with `VK_NVX_binary_import` and the required features | Same NVIDIA graph, imported cubins | Finished frame on the tested NVK driver |
| RDNA 4 with the RADV feature contract | AMD Rust graph | Finished frame only |

`crates/network/src/launch.rs` is the NVIDIA launch border. CUDA launch takes priority when offered;
otherwise binary import uses source-keyed cubins. NVX does not create CUDA-route Float8 or cooperative
matrix GLSL programs. Graph planning uses offered shared-memory/workgroup limits to select the existing
`_m96` GEMM and split C256 variants. Weight layouts follow that kernel selection. Driver details and
stock Mesa limitations are in [NVK_DRIVER.md](NVK_DRIVER.md).

`preupscale/backend.rs` is the layer's owner border. AMD replaces the network call, keeping the layer's
capture, warm-up, memory guard, HUD, composition and controls. It uses no motion or depth, resets each
frame and fixes its seed. NVIDIA's history policy stays separate. AMD never enters the DLSS hold path.

## Setup and background preparation

Setup and `extract-model` call the same `model::extract_and_prepare` operation. Standard extraction
checks tensor names and byte lengths rather than a DLL version whitelist. The chosen topology follows
the model's block count: full has 71 blocks, small has 31. Unsupported network shapes are refused.

The same explicit DLL also supplies AMD packs. On a local admitted RDNA 4/RADV card, Setup builds
pipelines using the production runtime and saves the driver/device-keyed Vulkan cache. On a binary-import
device, Setup prepares kernels with the pinned ptxas archive, hash and flags. The compiler, its licence,
and caches live in Neural Forge's data directory, never in a game or the repository.

The layer prepares missing NVX kernels on its background loader too. Until preparation finishes,
frames pass through unchanged and Status says `Preparing the network for this driver`. AMD shader
building reports `Preparing AMD shaders: N of M`. Preparation failures reach the layer reason and
Diagnose. No download, compilation or pipeline building runs in the game's present call.

## Shared memory and settings

`/tmp/neural-forge-$UID/shm.bin` is shared by the layer, window and CLI. The `/tmp` location is visible
inside Steam's pressure-vessel container. Its fixed 64 KiB header contains append-only `AtomicU32`
fields with ABI assertions in `crates/protocol/src/header.rs`; `SHM_VERSION` is 31. The source defines
the exact offsets. Four sparse frame regions follow the header: proxy and answer for each of two slots.
Each region allows 7680 × 4320 × 8 bytes. Only touched pages occupy memory.

Settings use a sequence lock so presets and profiles are observed as one change. Game threads use a
bounded read and retain the last complete snapshot if another writer is stalled. Blocking settings
and capture-result writes are deferred to a worker. Saved per-game settings are merged over the global
settings when a game claims the channel. The GUI saves each edit with the scope in which it was made.

Shared memory carries request identities and status even when frames stay on the GPU. A resident frame
address identifies a leased Vulkan buffer; it is never a CPU frame pointer. Host transport remains for
frame hold, explicit pipelined mode and some offload routes.

## DLSS input and output on NVIDIA's driver

The Neural Forge Proton copy contains a Rust NGX wrapper. It forwards NVIDIA's NGX core and records the
named inputs, outputs, command buffer, motion scale, jitter, exposure and reset. The layer consumes those
records. The original Proton is untouched. [PROTON_NGX.md](PROTON_NGX.md) describes the record contract.

With Super Resolution and no Ray Reconstruction, the model normally runs on the smaller render frame
before DLSS. With Ray Reconstruction, it runs on DLSS's denoised output instead. The layer either splits
a submission or records inside the game's DLSS command buffer, restoring the compute state afterwards.
Work that cannot safely be held goes on untouched. Placement and per-pass settings select the allowed
entry; a pass cannot move backwards in frame order.

Colour encoding presents the network with its expected range, and decoding restores the game's
brightness. History uses the game's motion vectors and jitter. The edit cache reprojects a previous
change on intervening moving frames, checks depth and colour, and rejects stale regions. Camera cuts,
size or network changes and long gaps reset history. The layer can keep the sky and apply depth/motion
masks here because it has those inputs.

The DLSS path has no separate finished-frame compositor for its model answer: it writes back into the
held image. CAS and Clarity still run at presentation if enabled. Model resolution before/after DLSS
and the After DLSS settings group are distinct from model resolution at the finished frame.

## Finished frames on NVIDIA, NVK and AMD

Capture encodes the presented image into the common proxy representation. The network consumes the
encoded input and its answer feeds the common compositor. SDR, HDR10 and 10-bit SDR follow their
corresponding colour conversions. HDR10 applies the network's SDR change in linear light with highlight
protection; scRGB is presented untouched. HDR10 and 10-bit SDR require 100% model resolution.

Resident leases keep capture, network and composition buffers on the card, including reduced model
sizes. The scaled raster is computed from the model settings and its change is enlarged for composition.
AMD's byte-to-float conversion and HUD movement reduction are compute passes. The CPU reads only small
meter summaries. Pipelines, descriptor pools and frame storage are reused. AMD's owner output is already
a float picture; NVIDIA's residual is not applied to it a second time.

NVIDIA finished frames use zero-motion history by default, rejecting pixels that changed too much.
Optional optical flow requires the NVIDIA optical-flow extension. AMD ignores those controls and resets
every frame. Find the HUD and explicit HUD regions protect the presented HUD. Composition applies the
edit controls, comparison/debug view and any requested sharpening. Frame hold and explicit pipelined
mode use host transport and are slower on AMD.

### Queue ownership and completion

Device creation prefers any unused compute queue, including a family the application did not request.
Otherwise the network shares an application queue through the existing per-call lock. The lock covers
each Vulkan queue call, never a CPU wait for its completion.

On a shared presenting queue, capture, network and composition are submitted in order, then present.
An answer is published after submission; GPU ordering replaces a CPU wait. A worker handles completion,
timestamps and command-buffer reset. When all frame leases are busy, a try-poll leaves the new frame
untouched instead of waiting. Distinct queues use binary semaphores; on the same queue opening barriers
replace redundant resident waits. Unsupported shared-queue modes report a reason in Status.

Owners and buffers stay alive through both completion and reset/free of every command recording that
names them. A watchdog timeout preserves possibly pending resources. Swapchain resize retires leases
without changing buffer identity under a recording, including when sizes cross an allocation boundary.

### Captures and status

The Debug capture button, `shmctl capture` and series use the same request protocol. Shared-queue capture
copies are read after the frame fence by a worker; file writing never waits in present. A series skips
presents while its previous pair is being read or written. The pair is the original and composited
finished frame. Where the model already ran inside DLSS, the original presented frame already contains
that edit; the pair cannot reconstruct its input before DLSS. Ten-bit captures are refused.

`server_gpu_ms` is GPU timestamp time, `server_cpu_ms` worker thread CPU time, and `server_eval_ms` wall
time including queueing and waits. `server_frames` counts actual evaluations, not pass-through frames.
`layer_reason` carries preparation or failure text while the network cannot run. The Status tab, CLI
and reports read this shared state. Diagnose also queries physical support; support is not proof that
a game evaluated a frame. See [USER_GUIDE.md](USER_GUIDE.md) for exact texts and controls.

## Second GPU and failure handling

NVIDIA offload can create a separate network device on another selected card, keeping the game's
device borrowed. Its transport, pacing, trial and optional second-card presentation have additional
requirements. Spare transfer-only queues can move host staging bytes without tying up the present queue; a
replaceable upload lookahead overlaps the next upload with the current network evaluation. Images and layout
changes stay on their existing families; concurrent local buffers bridge the queues. They are described in [USER_GUIDE.md](USER_GUIDE.md#the-model-on-a-second-gpu) and
[SECOND_GPU_PRESENT_DESIGN.md](SECOND_GPU_PRESENT_DESIGN.md). AMD offload is not implemented.

A missing model, unsupported feature, unavailable slot or failed build leaves the frame unchanged.
Low-memory protection releases the network and resumes only after sustained room is available. A
device-loss latch stops work and reports the reason. The panic hook records the failure and breadcrumbs
before aborting. GPU work that might still run is retained rather than freed after a timeout.

Current game measurements are in [MEASURED_RESULTS.md](MEASURED_RESULTS.md). Dated experiments and the
former helper/backend designs are historical evidence, indexed in [README.md](README.md).
