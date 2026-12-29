# Rust network source

Imported from the accepted Rust reference, commit
`33463871a163d6d53eb818ddc096ff6c3dc62b2e`.
The accepted port derives from Neural Forge
`0ac89023d4800cf179a4d0c1850f2336573658af` and OpenDLSS-NR by maan,
`9d08f4184bbcb9d858e2fb7a7834ec0837a9d2f1`.

The graph, scheduler, activation lifetimes, arena planner, tensor transformations,
launch records and frame arithmetic are reused. The Vulkan ownership border is
adapted for the game's borrowed device, next-loader function tables, loader
callbacks, shared queues and bounded waits. NVIDIA's driver imports PTX through
`VK_NV_cuda_kernel_launch`; the reference uses setup-compiled NVX modules on NVK.
`device_contract.rs` transfers Neural Forge's C++ device negotiation, including
read-only input chains, promoted features and EXT buffer device addresses. The
chain-size table uses ash 0.38.0's registered types, with opaque copy sizes from
the pinned Khronos headers for newer nodes, preserving the C++ coverage without
a second binding. Truly unknown nodes retain the read-only-tail rule. The two required feature structures absent
from ash are defined in `features.rs` from the pinned Khronos headers and passed the one-time header ABI test before the C headers were retired. Loader-private node sizes come from the existing layer
framework. `cargo xtask gen-device-chain PATH-TO-ASH/src/vk/definitions.rs`
regenerates the committed size table. It preserves the measured newer-node layout receipt without a C compiler or vendor headers.
The frame shaders are preserved as source and committed SPIR-V, checked by
`cargo xtask check-shaders`. Normal crate builds generate PTX in Rust and need no
C++ or GLSL compiler.

OpenDLSS-NR's MIT licence is retained in `LICENSE-MIT` and its original notice in
`NOTICE`. Neural Forge model preparation and frame adaptation remain
AGPL-3.0-or-later. The combined crate is AGPL-3.0-or-later.

The application's native facade calls these Rust owners directly. Both networks,
all nine comparison sizes, both memory layouts and synchronization modes passed
byte-exact head checks against the frozen external C++ oracle. Block/transition
boundary captures also passed. See [the driver validation scope](../../docs/NVK_DRIVER.md) and
[game measurements](../../docs/MEASURED_RESULTS.md).

The Rust native shader catalogue reuses all 13 tensor `.comp` sources and their
three GLSL helpers verbatim from this project's OpenDLSS-NR tree. The current
native pass owner executes `gemm_mlp` and `ops`; the other assets preserve the
retained shader catalogue. The split MLP
keeps the native GLSL internal FP8 conversion semantics; a saturating PTX hidden
conversion changes heads on NVIDIA. Default native counter edges are ported in
`chaining.rs`; allocation lifetimes are coarsened to their actual barrier epochs.
The shader receipt includes local GLSL helpers so changes cannot silently keep
stale committed SPIR-V. The profiler and counter-status decoder preserve the
native API using per-device Vulkan resources. See the driver validation scope above for the limits of current proof.

The device-chain copier exposes the same owned-prefix/read-only-tail mechanism
for the AMD contract. NVIDIA's original requirement list and core bits remain
unchanged; AMD supplies its own admitted requirements and enabled snapshot.


The NV/NVX launch border chooses the offered extension, preferring
VK_NV_cuda_kernel_launch and otherwise VK_NVX_binary_import. NVX uses the
same typed launch scalars, dimensions and dynamic shared memory, and the
background-prepared source-keyed cache adapted from the reference. The native GLSL
programs are not created on that route. Both models and all nine sizes passed
frozen C++ head comparisons on the manager-authorized patched NVK driver,
with zero tracked/added heap after close; see the driver validation scope above.
NVX ownership and setup/compiler integration from PengVIn's Vulkan module owner
and setup kernel compiler retain GPL-3.0-or-later in LICENSE-GPL/NOTICE-PENGVIN. The
native numerical graph and kernels retain MIT. The normal build invokes no
compiler or network fetch; ptxas preparation happens in Setup or automatically
on the first-start background loader while frames pass through untouched.

The NVX device-limit choices follow the accepted PengVIn reference (29 December 2026):
`_m96` ViT GEMM when the 192-row tile exceeds offered shared memory, and the
existing split C256 route below 87,040 bytes or 1,024 invocations. Those choices
reach launch, binding, counter and arena planning together. The CUDA route
retains its frozen C++ schedule. NVX also reuses the reference split-512
permuted-W1/tiled-W2 layout; CUDA retains its native GLSL layout. No numerical
kernel source changed.
