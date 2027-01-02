# Native network backend

Neural Forge runs the network in Rust on the application's Vulkan device.
`crates/native` is the production API facade; `crates/network` owns device
negotiation, weights, the graph, activation arenas, launch records, frames,
profiling and boundary captures. The graph and numerical kernels derive from
OpenDLSS-NR through the accepted PengVIn Rust port at `33463871`.

The native facade uses the game's next-loader function tables and queue/loader
callbacks. It accepts copied device-create chains, including EXT buffer device
addresses, and keeps the application's device and queues borrowed. Queue work
is drained before replacing recordings; a genuine watchdog timeout latches the
owner and preserves pending resources. Target-process filtering and channel
ownership stay in the layer before any channel resize or write.

The native schedule uses device counters between dependent launches and barriers
at the original publication points. Activation lifetimes cover the whole interval
between actual barriers. Split MLP conversion keeps the original non-saturating
FP8 overflow semantics. Default model resolution, placement, still/moving cadence
and edit-cache behavior are unchanged. The same API supports the second GPU.

RDNA 4 with RADV selects the accepted AMD Owner on the finished frame only.
It resets history every frame, fixes its seed and uses no depth or motion;
inside the upscaler remains NVIDIA only. Full and reduced-resolution capture, network and
composition exchange device-local buffers with binary semaphore ordering.
Frame hold and explicit pipelined mode retain host
transport and are slower on AMD. `shmctl status` separates GPU timestamp time from
worker CPU time; the window reports initial pipeline preparation progress.

The NVIDIA kernel border prefers `VK_NV_cuda_kernel_launch`, otherwise
`VK_NVX_binary_import`. NVX uses source-keyed cubins prepared during Setup or in the background on first start,
the reference split-512 PTX weight layouts and device-limit choices for the
ViT GEMM tile and C256 route. The native CUDA schedule/layout stays unchanged.
NVX also supports a combined graphics/compute family, with the existing queue
lock when sharing is necessary. Missing driver features appear in Diagnose and
Status. Stock versus patched NVK capabilities and the exact card proof are
recorded in [NVK_DRIVER.md](NVK_DRIVER.md) and [the validation results](MEASURED_RESULTS.md).

## Build and development

Normal builds embed committed SPIR-V and generate PTX in Rust. They need no C++
compiler, volk, vendor Vulkan headers or shader-tool download. Shader changes use
`cargo xtask fetch-shader-tools` and `cargo xtask check-shaders --update` with the
pinned glslang and spirv-val. `cargo xtask gen-device-chain` uses ash's definitions
and preserves the measured newer-node layout receipt. The two newer feature
structures have fixed ABI assertions; the header comparison passed before removal.
The framework's loader ABI is frozen Rust with compile-time layout assertions;
its hook generator reads a committed XML Vulkan specification without libclang.

OpenDLSS-NR's original MIT notices remain in `crates/network` and `crates/ptx`.
The adapter and complete application remain AGPL-3.0-or-later. NVIDIA model
weights and the frozen external C++ oracle are never repository or release inputs.

## Migration evidence

The production native facade passed byte-exact head comparisons on the RTX 5070
against the frozen C++ oracle for both models, nine sizes, both activation layouts,
both synchronization modes and inline/secondary recording. Boundary captures
(79 full / 38 small) also matched. Paired timings stayed within the 2% requirement,
and tracked allocations and added heap returned to zero on close. The developer's
unfused intermediate diagnostic schedule is removed; boundary captures replace it.
Driver requirements and validation scope are in [NVK_DRIVER.md](NVK_DRIVER.md) and
[the measured results](MEASURED_RESULTS.md).

The [historical C++ engineering record](history/native-backend-cpp.md) preserves
prior design decisions and measurements; it does not describe the current build.

## Second GPU and viewer

The second-GPU path uses the same Rust native facade. Its placement trial keeps a
separate verdict for the hold before DLSS, the hold after DLSS and the finished
frame, and repeats only when the stage or pixel count leaves the measured size
band. Dynamic resolution within the band reuses the verdict. At most four trials
run per process; an aborted trial records no verdict. Only frames answered by the
model count toward a timing window, including carried and pipelined answers.

The [finished-frame viewer](FINISHED_FRAME_CONSUMER_DESIGN.md) exports the
presenter's images instead of presenting to a window. Its explicit device choice
is not taken away by the placement trial. It uses the NVIDIA offload route with
spare queues; it does not export images from the shared-queue or AMD card-resident
routes. See the [user guide](USER_GUIDE.md#trying-the-sink) for the probe consumer.
