# NVK driver support

Neural Forge selects its kernel interface from the device's offered features,
not the driver's name. NVIDIA's driver uses `VK_NV_cuda_kernel_launch`.
An RTX 50 (Blackwell) device can instead use `VK_NVX_binary_import`, with
source-keyed cubins prepared in Setup or in the background on first start.
RTX 40 is supported on NVIDIA's own driver; the NVX kernel cache currently
admits Blackwell only. Diagnose reports missing features in plain words.

## Stock Mesa and the tested patched driver

The source inventory below covers clean Mesa 26.3.1, commit
`fec8830e9c94b1d67f3d8469467d5529fb2978cd`; it is not a claim about every
Mesa 26.x distribution package. Stock NVK has not been tested on hardware here.

- `nvk_physical_device.c` exposes `VK_NVX_binary_import` on Maxwell and newer
  only with the experimental DLSS opt-in (`NVK_EXPERIMENTAL=dlss`). It does
  not advertise this extension by default. `VK_NV_shader_sm_builtins` is exposed.
- `VK_NV_cuda_kernel_launch`, `VK_NV_cooperative_matrix2` and
  `VK_EXT_shader_float8` are absent from the supported extension table.
  NVK cannot use the proprietary driver's native Float8 GLSL route.
- `maxComputeSharedMemorySize` is capped at 48 KiB. Imported cubins supply
  static plus dynamic shared memory to the compute QMD, but the imported
  shader's shared-size field is 16 bits. Launches needing 69,632 or 87,040
  bytes overflow that field. Neural Forge selects the existing `_m96` GEMM
  and split C256 variants from the device's offered limits. The CUDA route
  retains its original schedule.
- Cubins contain machine instructions, including QMMA E4M3; they bypass NAK's
  Float8 GLSL path. Binary import alone does not prove numerical correctness.
- Modules, functions, buffers and dispatches belong to the game's `VkDevice`.
  No separate CUDA context or sharing between different drivers' devices is used.
- PengVIn's patched NVK adds an RM backend through Conduit's rmclient, so it
  can use NVIDIA's open kernel modules while the desktop uses NVIDIA's Vulkan
  driver. Stock Nouveau NVK lacks that backend. Binary import and the shared
  memory behavior above already exist in stock source.

A stock probe on the NVIDIA-kernel-driver machine failed with
`ERROR_INITIALIZATION_FAILED` and no valid GPU. No stock feature snapshot,
stock network result or stock game result is claimed. No kernel module or
display change was attempted.

## Validation

The tested driver is PengVIn's patched NVK, Mesa 26.3.1, with
`APP=PengVIn NVK_EXPERIMENTAL=dlss`. Without the experimental opt-in it offers
neither launch extension, and Neural Forge reports that failure. This is a
driver opt-in, not an extra Neural Forge setting.

Both networks, nine sizes through 3840×2160, both allocation layouts and
synchronization modes, and three recording routes passed raw-head comparison
against the frozen C++ reference. Close left zero tracked allocation and added
heap. Shared-queue start, capture and composition were also checked through the
real model server. See [measured results](MEASURED_RESULTS.md) for the native
Vulkan Serious Sam Fusion 2017 game run at 2560×1440 (54 fps, full network).

The tested driver offers one graphics/compute/transfer queue in family 0 and
two transfer-only queues in family 1. It has no spare compute queue. Neural
Forge prefers an unused compute queue when offered; otherwise it submits on
the shared presenting queue, publishes work after submission and handles
completion outside the present call. Busy frames pass through unchanged.
