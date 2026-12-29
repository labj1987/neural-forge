# RDNA 4 network source

DLSSNR-AMD `v0.1.2-alpha-hotfix`, commit
`abefa733b86ade1a494f1a1d333a01c81adf4720`, Copyright (c) 2026 mochizuki0323,
MIT (full text in LICENSE-MIT). The task's read-only checkout is the source;
no files come from the older December stub or PengVIn's 0.1.1 host.

- `shaders/rdna4/`: unchanged Linux GLSL, includes and all three pipeline JSON tables.
- `shaders/passes/`: unchanged runtime_alpha, runtime_depth, runtime_blit,
  motion_luma and motion_estimate shaders. No UI, ReShade or RenoDX pass is imported.
- `tables/{full,small}.txt`: lossless textual conversion of
  `linux/src/core/nr_native_plan_data_cc_{silver_aardwold,small_fp8}.hpp`.
  These describe structure only; they contain no weights.
- `src/plan.rs`: Rust translation of `nr_native_plan.cpp` and its row layout.
- `src/pipelines.rs` and the `check-amd-shaders` xtask: Rust translation of
  `linux/build/build_network.py`, including overlays, routes, markers, temporal,
  grade and motion variants. Compilation uses the same command options and define order.
- `src/pack.rs`: the AMD `NRMODEL1` container and `NRXDIFF1` application from
  `pack_model.py`/`delta_weights.py`, with checked offsets, duplicate/overlap
  rejection and a caller-supplied output size bound. It is not a DLL extractor.
- `src/weights.rs`: load-time byte transforms from `tinlayout.hpp` and
  `nr_graph.cpp`: FP8 requantization identity table, 16x16 tiling, N-pair packing,
  position-bias order, pre-block input lift, ViT QKV and split-Swin FFWD records.
- `src/device.rs`, `memory.rs`, `commands.rs` and `kernel.rs`: Rust Vulkan host
  primitives following Linux `nrvk.hpp`, with ash, independent enabled-feature
  admission, explicit allocation limits/budget queries and RAII cleanup. The
  clamped linear temporal sampler follows `nr_runtime.cpp`.
- `src/features.rs`: re-exports the canonical EXT float8 ABI from Neural Forge's Rust NVIDIA
  network, which passed the pinned-header comparison before their retirement. No NV matrix2 requirement.
- `src/pipeline_cache.rs`: the explicit Vulkan cache lifecycle from Linux
  `nrvk.hpp`, with a size cap, matching-device/UUID preflight and Neural Forge's
  atomic file publisher. Group/pair compilation and model preparation reuse
  Rayon. `runtime.rs` is Neural Forge's Rust per-feature lifecycle facade.
- `src/preparation.rs`: the five Linux `package/model-tools/unpack_*.py`
  unpacking maps, using Neural Forge's shared model parser. `model-data/` holds
  unchanged model file lists/checksums and only the two RDNA4 optimized XOR
  differences/checksums. No original model weights are included.
- `src/geometry.rs`: `nr_graph.cpp`'s family shapes, all host-boundary slot
  sizes/zero tails, source/residual edges and ViT padding decisions.
- `src/arena.rs`: its recorded-access arena probe, dead/unsized aliases,
  persistent ping-pong, joined stretches, cold blocks and both placement orders.
- `src/persistent.rs`: its inverted window dependency map, straggler tables,
  workgroup choice and sync-region sizes for the pinned product configuration.
- `src/blob.rs`: its sparse 4 MiB WeightBlob and resize compatibility key, with
  an explicit logical byte bound. Materialized host storage rounds to chunks.
- `src/push.rs`: its scalar push/record declarations, serialized with bytemuck,
  the same established crate used by the NVIDIA Rust job.
- `src/materialize.rs`: the graph's complete weight-prefix construction for
  the pinned Linux FP8 configuration: Swin bias baking, residual diagonals,
  skip/main/upsample gains, grouped FFWD, QKV normalization scales and layout-3
  matrix packing, retaining original allocation order (including unused slabs).
  `tables/activation-lut.bin` is the unchanged 4096-byte activation table from
  `linux/src/core/nr_activation_lut.hpp`, SHA-256
  `71eed43d50e6447a80db431d73f7d8000f0829b63c9f795f5019a037755558d5`.
  FP16 conversion reuses `half` 2.7.1, also used by the NVIDIA Rust network job;
  its NaN normalization follows the original host.
- `src/lowering.rs`: the native host-boundary initial dispatch sequence,
  fused image/down/up passes, decoder, repack/view folding, GEMM tile/remap
  selection and recorded activation accesses. Its following `Merged` stage
  selects persistent runs, folds DS-last/UPS-first, appends layer/dependency
  tables and lays out sync/epoch/error words using `persistent::Queue`.
  `linking` follows these stages with the tile counters and final routes;
  a GPU executor and temporal frame owner must consume the resulting plan.
- `src/linking.rs`: the pinned tile-counter pair/producer tables, frame tick,
  error/expectation records, dead-row grid clipping, barrier omissions and
  final clamp-free/block routing from the graph. Optional research NR_CHAIN
  and split-ViT configurations are outside the committed product tables.
- `src/graph_plan.rs`: the actual-access arena probe and final lowering at
  reused offsets, including its schedule/link-lifetime consistency checks.
  `Blob::truncate` discards probe records while retaining the weight prefix.
- `src/graph.rs`: the graph's exact descriptor order/push ranges, GPU arena
  upload/initialization, separate seed-zero noise fill, immutable kernels and
  linked dispatch recording (invalidate-only between unjoined steps, full
  barrier after the last). Controls follow `nr_runtime.cpp::patch_push`.
- `src/frame_owner.rs`: the single-feature temporal route of `nr_runtime.cpp`:
  FP16/FP32 history pairs, four-level luma/flow passes, parameter buffers,
  gate/latch/parity/seed/reset rules and begin/graph/end ownership. Its current
  boundary takes caller-prepared colour. `frame_image.rs` ports its copy/NEAREST
  colour blit, LINEAR motion blit and NEAREST colour-format depth routes, with
  checked source/target subrectangles and separate output targets. Formats are
  RGBA32F/RGBA16F/RGBA16 UNORM/packed float11/UNORM10, and RGBA/BGRA/packed
  ABGR bytes as UNORM or sRGB. The latter uses a preallocated raw-UNORM twin;
  byte output patches the unchanged fused post's rounding bit. Format-changing
  blits require a graphics-capable queue and queried format support. The original
  RGB direct-blit fallback list (including SNORM, shared-exponent float and
  16-bit packed colour) is admitted through the same checked route.
  Depth selection is opt-in at construction
  and accepts R16F/R32F colour-aspect sources. `sampled_image.rs` supplies
  fresh, immutable sampled game-image views and the original scalar depth
  extraction pass for depth/stencil formats. `Owner::set_sampled_motion`
  reuses the temporal pipelines with new descriptors for full-resolution
  linear/clamped or point/clamped motion. Reversible mode 0..4 tags
  the history's caller-encoding domain, restarting its gate/seed on a change;
  colour transforms belong to the outer composition, as in the original Runtime.
  Explicit resize carry follows `Runtime::carry_history`, retaining seed,
  parity and input domain while starting fresh estimator luma. A network or
  history-precision change refuses carry. `forget_history` closes the next gate.
  `frame_plan.rs` holds the immutable temporal descriptor/push ABI consumed by
  that constructor. The CPU recording oracle extracts the original temporal
  constructor verbatim and checks both parities, clamp variants, precisions and
  Style grades (28 recipes), alongside 1,440 graph control patches including
  both byte-output rounding states.
  Flow and temporal shaders remain the unchanged originals listed above.

The original upstream portions retain MIT. Neural Forge's own host, shared
model integration and resource ownership are AGPL-3.0-or-later, as declared by
the crate; LICENSE-MIT retains mochizuki0323's notice.

Build dependency: glslang **16.5.0**, upstream pinned archive SHA-256
`b9b1f96acb898a62251b171f7695efcecfc206a530299054071919b06820f657`.
The compiler is a build tool, never linked or shipped. `cargo xtask
check-amd-shaders --update --compiler /absolute/path/to/glslang` builds with it
and validates every result with `spirv-val`. The ordinary check uses only hashes
and SPIR-V validation and needs no compiler. All sources, includes, tables,
generated markers and outputs are covered by `shaders.sha256`.

This crate is not connected to the layer. It has graph recording and a limited
frame/history owner, with no R9700 output validation yet; it must not be offered
as an AMD backend. The test-only `card` example supplies common deterministic
fixtures/transfers for the Rust host and ORIGINAL complete C++ Runtime through
`.tracker/card/host.cpp`. `cargo xtask amd-card-bundle` builds that test folder;
the example's `compare` command compares actual output bytes for both history
precisions and removes each passing case's raw files.
`compare-formats` additionally covers byte/sRGB formats and `compare-engine`
supplies actual engine motion/depth subrectangles and a separate output target,
checking that the input stays unchanged. None has run a neural frame here.
The original Runtime's
configuration and pipeline caches are private per case; immutable shaders and
the user's prepared pack are hard-linked into that temporary root, because its
canonical-path checks reject symlinks outside the root. An explicit allocation limit is not a guaranteed
driver-inclusive VRAM ceiling; see the bundle README and NFAMD report.
The test-only original C++ planner is under `.tracker/plan-oracle`, outside the product.
The CPU `plan_parity` example checks complete plan text against that original;
it does not compare network pixels or measure GPU performance.
The separate `weight_parity` example compares only the listed load-time byte
transforms against original C++ functions and loops, using synthetic inputs.
The ignored integration tests in `tests/{arena,blob,lowering,push}.rs` extract
original blocks from the task's source checkout, with test-only scaffolds in
`.tracker/lowering-oracle`. None is the original whole-network runtime runner.
They require that scaffold folder when invoked explicitly; ordinary tests have
no compile-time dependency on the ignored `.tracker` directory.
`tests/materialize.rs` additionally extracts the ORIGINAL complete initial
lowering loop through matrix packing, persistent merging, arena placement,
tile-counter linking and final shader routing into
`.tracker/lowering-oracle`'s test-only adapter. It uses synthetic records and
no Vulkan calls; it is not a frame runner.

## Neural Forge integration

Imported from the task's `peng-nfamd` amd-rdna4 worktree on 28 December 2026.
The shared GUI/CLI model operation invokes the existing preparation code on
its background executor. Doctor/window admission findings reuse Support::query.
`device_contract.rs` reuses the NVIDIA port's proven read-only chain copier with
AMD-specific requirements; it neither enables an NVIDIA extension nor reports
physical support as the successful game's enabled feature snapshot. The layer's
record/evaluate boundary and production frame connection remain under integration.

The subsequent round-8 transfer from the same reference worktree includes
`sampled_image.rs`, immutable sampled-motion descriptors, point sampling and
the matching card harness's `compare-sampled`, `compare-point` and
`compare-regions` suites. No neural shader, SPIR-V, weight table or model
preparation changed in that transfer. Scalar depth extraction, source
preservation and descriptor rebinding are checked on lavapipe. These checks
do not establish neural parity for the new routes on an RDNA 4 card.

Ignored original-source CPU comparisons read their scaffolds from the explicit
`NEURAL_FORGE_TEST_AMD_ORACLES` directory (the reference job's external
`.tracker/lowering-oracle`), with original source at `NEURAL_FORGE_TEST_AMD_SOURCE`.
No C++ scaffold or original host is copied back into this application tree.
