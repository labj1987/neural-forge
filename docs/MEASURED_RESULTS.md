# Measured results

Four short maintainer runs on 29 December 2026, at 2560×1440 with the full network. These are
in-level checks of the picture, F11 and frame rate, not repeatable paired driver benchmarks.
Frame-generation settings were not supplied for these short runs.

| Game and route | Card | Driver | Model input | Frame rate | Network GPU time | Worker CPU time |
|---|---|---|---|---|---|---|
| Serious Sam Fusion 2017, native Vulkan, finished frame | RTX 5070 | NVIDIA 620.85.02 | 2560×1440 | 47–50 fps | — | — |
| Serious Sam Fusion 2017, native Vulkan, finished frame | RTX 5070 | PengVIn's patched NVK, Mesa 26.3.1 | 2560×1440 | 54 fps | 15.3 ms | — |
| Serious Sam Fusion 2017, native Vulkan, finished frame | Radeon AI PRO R9700 | RADV, Mesa 26.2.4 | 2560×1440 | 65 fps | 13.6 ms | 0.6 ms |
| Shadow Warrior 3: Definitive Edition, Proton, before the upscaler inside DLSS | RTX 5070 | NVIDIA 620.85.02 | 1488×836 | 88 fps | — | — |

All three Serious Sam runs checked the edited picture and F11. AMD runs on each finished frame with
no history, motion or depth. Its normal full and reduced-resolution routes keep frames on the GPU;
frame hold and explicit pipelined mode use slower host transport. Setup warms its disk pipeline cache;
any remaining shader build happens in the background with Status progress. The NVK run checked the
shared presenting queue. A distribution's stock NVK is untested; [NVK_DRIVER.md](NVK_DRIVER.md)
lists the source inventory, missing support and experimental opt-in of the tested driver.

The Shadow Warrior 3 result is from the first level. F11 also toggles the game's own window mode;
choose another toggle key if needed. These results do not establish performance in other levels,
games or drivers. A dash means no separate time was supplied for that run.

`server_gpu_ms` is GPU timestamp time, `server_cpu_ms` worker thread CPU time, and `server_eval_ms`
wall time including queueing and waits. They measure different costs. The above FPS includes the
game and layer, rather than being the reciprocal of the network's GPU time.

Network comparisons and cleanup evidence are summarized in
[NATIVE_BACKEND.md](NATIVE_BACKEND.md#migration-evidence). Measurement commands and the manager's
release game-sweep procedure are in [RUNNING_AND_MEASURING.md](RUNNING_AND_MEASURING.md).
Earlier game and isolated-network measurements remain in the
[November historical record](history/measured-results-2026-11.md) and
[HARDWARE_VALIDATION.md](HARDWARE_VALIDATION.md); they are not current-release results.
