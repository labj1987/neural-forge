# Bridge queue and upload experiment — 1 January 2027

Worktree `gpu2-sink`, issue #63 / PR #107. The ideas came from the-cave-dweller's report in #63; the code
is our own. No new dependency.

The implementation keeps image transitions on the existing present queues, with device-local buffer
copies on those queues and host transfers on private transfer-only queues. Concurrent local buffers
avoid image family ownership changes. Upload candidates are replaceable; the current frame plus
one candidate use two buffers, not an output FIFO. See [SECOND_GPU_PRESENT_DESIGN.md](SECOND_GPU_PRESENT_DESIGN.md).

## Measurement method

One RTX 5070, `NEURAL_FORGE_OFFLOAD_GPU=same`: two logical Vulkan devices on one physical card.
The existing `pan` producer and `finished-frame-probe --sink` consumer exercise the production layer,
network, v1 exported images, timelines, source numbers and consumer readback. The producer uses the runner's X11 display, or the local :0 session when its authority is available,
otherwise a private Xvfb screen. Session authority lookup reuses the existing game runner.
Only its own window is created; desktop resolution/refresh/HDR stay untouched. Producer pacing is 1 ms per frame (1000 fps ceiling),
35 seconds per case. `pan --repeat-frame 1` draws the same deterministic picture once per staging buffer,
so CPU picture generation does not cap bridge throughput; this is a synthetic fixed-scene load. The first 15 seconds are excluded (including the five-second steadiness gate and
model preparation). Both model directories must be available and actual evaluations are checked.

`pan --present-times CSV` records source present number and UNIX nanoseconds immediately before
vkQueuePresentKHR. `finished-frame-probe --sink SOCKET --metrics CSV` records that same source number,
consumer-copy completion time and viewer-copy duration. Joining by source identity measures present-to-readback
age, including upload, network and viewer work. This is not display scanout latency. Game FPS is measured from producer timestamps; sent FPS from the first and last retained consumer completions. The normal probe's “copy done” figure alone
measures only viewer copy time and cannot establish bridge delay.

`cargo xtask finished-frame-probe --bridge-bench BIN_DIR PAN OUTPUT.tsv` runs all four cases, using the
current instrumented pan and a layer library from BIN_DIR. All HOME/XDG/config/channel/log/socket paths
are scratch paths under target; model weights are read through a symlink. Raw samples/logs and temporary
homes are deleted at the end. `--bridge-tests` runs the full lavapipe layer suite with core and synchronization
validation, no diagnostic filtering. The probe's existing self-test checks metric joins, monotonic source
numbers, percentile calculations and warm-up exclusion.

`--bridge-tests --review` groups validation, formatting, Clippy, protocol/probe/installer checks, namespace,
the final release build and lavapipe smoke in one compute job. `--bridge-tests --card --review` selects only
bridge tests on the card (including the DMA gate and real viewer resize/restart), then runs the original
interop probe and both benchmark matrices. It expects the saved baseline in `target/bridge-baseline` and
builds/pan in `target/bridge-after/release`; no full layer suite is run on NVIDIA.

## Results

No speed figures yet. On one RTX 5070 the program checks pass (copy on the transfer queue, upload beside the model,
resize, viewer restart, consumer killed while holding a frame), but every timed case was rejected: both logical devices
share one card, and far fewer frames were edited than delivered, with the code before this change as well. The gain has
to be measured on two cards.

## Scope

Same-card runs establish ordering, same-card contention/cost, source identity and v1 interoperability.
Both logical devices compete for the same SMs, VRAM bandwidth and memory budget, and host transfers
still go out and back on the same card. They cannot establish separate-card upload/network overlap
benefit, a real PCIe x4/x16 link's throughput or frame age, compositor behavior across cards, or Xid
absence beside a game's DLSS. A second physical card and reporter game recordings remain necessary.
