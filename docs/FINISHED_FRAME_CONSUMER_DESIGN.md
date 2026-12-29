# Finished-frame consumer: replace the presenter's swapchain

Design only, 2026-12-13; code references are against worktree HEAD `bb6a989`.
Reuse [the second-GPU presenter](SECOND_GPU_PRESENT_DESIGN.md). Supersedes the separate offscreen-worker plan.
Reporter evidence: their lower layer supplies surface support, owns our presenter's second-GPU swapchain,
and exports its images to a viewer: game 60 fps, edited output 17–21 fps, present-to-delivery 53–63 ms.
The supplied probe result is RTX 5070 / NVIDIA 620.85.02: OPAQUE_FD and DMA_BUF images plus OPAQUE_FD
TIMELINE semaphores passed in all five probe formats. These are reported results, not new measurements here.

## Decision and behavior

`NEURAL_FORGE_SECOND_GPU_SINK=<absolute Unix socket path>` selects an output pool instead of real WSI
when `second_gpu_present=1`, `NEURAL_FORGE_OFFLOAD_GPU` selects a device, and all passes use Finished frame.
Read it through `neural_forge_protocol::env`; unset means today's behavior, with no sink resources or IPC.
Keep target filtering, the ownership lease, one window/consumer, model resolution, passes and cadence intact.
The explicit sink must keep the selected device; bypass only the finished-frame placement trial in this mode.
Reject pipelined/held-previous-frame modes in v1 so the pixels offered belong to the current `Frame.number`.

The **consumer listens**, the presenter connects nonblocking and retries every 250 ms on its existing thread.
The viewer owns endpoint lifetime and can start before or after the game; an injected layer need not bind,
unlink stale sockets or choose which of several game processes owns a listener. One accepted connection only.
Use a Neural Forge-owned private directory, e.g. `/tmp/neural-forge-$UID/viewer.sock`, visible through Proton.
The viewer creates the listener there; the producer never creates, chmods or removes the viewer's endpoint.

The game still gets `Virtual` images: acquire and present consume its waits and return as before.
**Nothing updates the game's window in active sink mode**: it can retain an old picture or appear blank;
the viewer owns the visible output and input/focus remains the game's responsibility. An original-frame mirror
would need another real swapchain/path and is outside this work. Do not promise an untouched game-window feed.
**The window must still be mapped.** A Wayland window takes no keyboard or mouse until it has a buffer, so a sink that
never presents leaves the game without input. Slice 4 must show one frame of each new swapchain in the game's own
window (a short-lived real swapchain on the game's device, or a concrete alternative), then stop presenting there.
Check it on Wayland and Xwayland. This is required for activation, not optional polish.

No connected/import-ready consumer, or no reusable output image: count/drop frames, skip upload/model work,
and keep game acquire/present progressing. Do not silently switch to WSI on disconnect.
Unsupported format/capability before activation uses the existing logged creation fallback; a genuine GPU
failure uses existing `Shared::fail` / OUT_OF_DATE / game-device fallback. IPC absence is not a GPU failure.

## Minimal code seams (all paths relative to repository root)

- `crates/layer/src/gpu2_present.rs`: retain `Ring` (119), `Virtual::present` (1384), staging/import and
  copy fences. `Second::create_swapchain` (549) branches to a three-image export pool **before any surface
  support/caps/formats/modes query**. `Virtual::create/build` (1003/1096) accept either target; no real
  swapchain/oldSwapchain is passed to the driver for a pool. `SecondSide` (875), `destroy` (891),
  `Virtual::retire/release_second` (1527/1541) drain either target; the session retains the retired pool until reclaimed.
- `present_loop` (1610) replaces only target acquisition and final delivery: pool acquire polls releases;
  upload, `HostShower` processing, model, composition, HUD and sharpening stay on the existing second device.
  Add target methods for images/acquire/finish/destroy; the WSI implementation keeps today's calls.
  When idle/full/disconnected, service IPC and close requests without waiting for a peer or holding game locks.
- `crates/layer/src/device.rs`: `gpu2_wanted/make_host/create_swapchain` (2474/2544/2617) select the sink;
  `gpu2_present` (2686) retains game-side semantics. Keep `GPU2_HOSTS` ownership/give-back and
  `gpu2_teardown/release_host` (2406/2425). No second-device surface query in sink setup.
- `HostShower` (2440) registers pool images in the existing `SwapchainState`/tracker using an internal handle.
  Reuse registration/cleanup from `create_swapchain_khr` (2796) / `destroy_swapchain_khr` (3717), bypassing
  only driver create/get-images/destroy and surface admission. Mark pool images admitted with their actual usage.
  `queue_present_khr` (4502) keeps processing; route its final `next_present` calls (starting at 5242) through
  a small dispatch helper: real WSI unchanged, pool target consumes the **final combined wait list** once,
  submits external release + ready signal, and signals any chained present fence with that submission.
  Preserve `present_sync` completion bookkeeping, including capture-series replacement waits; no fake handle
  may reach driver WSI. Do not extract/rewrite the whole finished-frame hook or duplicate its processing.
- `crates/layer/src/preupscale/offload.rs`: `Offload::create` (544) enables/query-checks external memory FD,
  external semaphore FD and timeline features for sink use, independently of SYNC_FD pacing (590).
  Keep the graphics queue and VK_KHR_swapchain extension: existing processing uses PRESENT_SRC_KHR internally.
  That layout does not require an actual surface here (existing real-image tests: `composition/gpu.rs:2824`).
  Export changes PRESENT_SRC_KHR to GENERAL; reuse reacquires external ownership in GENERAL before upload.

No concrete blocker to presenter reuse found. The direct driver get-images/acquire calls at
`gpu2_present.rs:613/1664` and driver-present calls at `device.rs:5242/5261/5277` need adapters, not another worker.
Carry `Frame.number` (`gpu2_present.rs:87`, assigned at 1399) explicitly to the sink, even when
`Second.present_id` (485) is false. WSI keeps its optional VkPresentIdKHR chain (1703).
Numbers include skipped game presents; oldSwapchain carries the count on, destruction-first can restart at 1.
Use a new generation for every replacement, so consumers never infer identity from a present number alone.

## Protocol v1 (complete fields)

Reuse ash plus the probe's rustix `sendmsg/recvmsg`, SCM_RIGHTS, OwnedFd and serde_json; promote these
existing dependencies where used. No raw ancillary parser, new Vulkan loader, WSI shim or custom serializer.
Use AF_UNIX SOCK_SEQPACKET, NONBLOCK/CLOEXEC; one JSON object per packet, at most 16 KiB and three FDs.
All packets contain `version:1, type:string, session:u64, generation:u64`; integers are exact JSON integers
(no floating-point conversion), UUIDs are 32 lowercase hex digits. Reject unknown types/fields, bad ranges,
truncation, unexpected ancillary data or wrong FD counts; close received FDs on every error.
`session` is a producer connection serial (nonzero, increasing per process); the new socket scopes it.
Consumer HELLO uses session/generation 0; producer CONFIG establishes both; subsequent messages echo them.

| Direction / type | All additional fields; SCM_RIGHTS order |
|---|---|
| C→P HELLO | `device_uuid, driver_uuid, formats:[VkFormat i32], color_spaces:[VkColorSpaceKHR i32]`; no FDs. |
| P→C CONFIG | `device_uuid, driver_uuid, width:u32, height:u32, format:i32, color_space:i32, image_count:3, image_type:2D, depth:1, mip_levels:1, array_layers:1, samples:1, tiling:OPTIMAL, usage:u32, flags:0, sharing:EXCLUSIVE, memory_handle:OPAQUE_FD, dedicated:true, bind_offset:0, external_layout:GENERAL, external_family:EXTERNAL, semaphore_handle:OPAQUE_FD, semaphore_type:TIMELINE, ready_initial:0, released_initial:0`; no FDs. Symbolic constants here are literal strings on wire. |
| P→C IMAGE (three packets) | `index:u32, allocation_size:u64, memory_type_index:u32`; one dedicated image-memory FD. Recreate exactly CONFIG's image tuple, validate requirements/type/size, bind at zero. |
| P→C SYNC | No additional fields; two FDs: frame-ready timeline, consumer-released timeline. Permanently import, never TEMPORARY. |
| C→P READY | No additional fields/FDs; means all images and both timelines imported successfully. No frame before this. |
| P→C FRAME | `index:u32, source_present:u64, sequence:u64, ready_value:u64, release_value:u64`; no FDs. Both values equal sequence, starting at 1 per generation. These reference SYNC's ready/release semaphores; no repeated FD export per frame. |
| P→C RETIRE | `last_sequence:u64`; no FDs; ordered after the generation's last FRAME. |
| C→P RETIRED | `last_sequence:u64`; no FDs; all offers released, local work completed and imports destroyed. |
| Either END | `reason:string` (max 256 UTF-8 bytes); no FDs; terminal session, best effort. |
| Either ERROR | `code:u32, reason:string` (max 256 bytes); no FDs; terminal session. Codes: 1 protocol, 2 GPU/driver mismatch, 3 unsupported tuple/HDR, 4 import/GPU failure, 5 resource limit. |

Match deviceUUID **and driverUUID**; images stay on the selected model GPU. v1 accepts only
B8G8R8A8_UNORM/R8G8B8A8_UNORM + SRGB_NONLINEAR, intersected with HELLO; no reinterpretation or tone mapping.
Refuse HDR, scRGB, 10-bit and sRGB-image formats in v1; protocol carries format/colour space for later versions.
Query the exact optimal-tiling image usage (TRANSFER_SRC|TRANSFER_DST|COLOR_ATTACHMENT|SAMPLED), extent,
flags and dedicated export/import requirements on both ends. The probe tested only TRANSFER_SRC|TRANSFER_DST;
its success is not proof of this enlarged tuple. OPAQUE_FD v1 has no DRM modifier/EGL/DMA_BUF promise.

## Synchronization, lifetime and security

Producer creates one ready and one released OPAQUE_FD TIMELINE semaphore per generation, initially zero.
After upload and all final processing waits, release image ownership from producer family to EXTERNAL,
layout GENERAL, then signal ready(sequence). Consumer waits ready, acquires EXTERNAL→its family in GENERAL,
reads/copies into a private viewer image, releases back to EXTERNAL in GENERAL, then signals released(sequence).
Signals of released are **ordered cumulative completion**: value N certifies every offered sequence ≤N is
finished, including discarded frames. Out-of-order viewer work must join before advancing that prefix.
Producer uses `vkGetSemaphoreCounterValue` on released; reuse requires counter ≥ slot.release_value AND
its own final submit fence complete, followed by external ownership acquisition. **Never submit a GPU wait
on consumer-released**, even after polling; never signal a fake release. Ready follows final pixels, not upload.
Keep local binary compose/relay semaphores; they are not SYNC_FD. No SYNC_FD transport: NVIDIA bug 7014572's
fix is unconfirmed. Probe `producer` (823, reuse at 930) currently host-waits then queues a release wait;
replace that probe sequence with counter-only polling and test ownership barriers before claiming this contract.

- Slow consumer/full socket: three held images stop processing; latest source wins in the existing staging ring.
  Bound pending packets to three FRAMEs plus setup/control; EAGAIN keeps one pending offer and stops new work.
  Once an offer might be delivered, never reclaim it as a dropped frame. Viewer repeats its private copy.
- Crash/EOF/stopped peer/no releases: stop offers; no timeout proves GPU completion. A retired pool's Vulkan
  objects are destroyed once our submits' fences are done; the shared memory and semaphore payload stay while
  the consumer imports them (the imported FDs keep the external backing alive). The consumer's release decides
  reuse only, never destruction. A retired pool is destroyed when its submitted fences are done AND (RETIRED
  arrived, or the peer's connection is gone): no permanent quarantine. Reconnect creates new session/generation
  and fresh timelines/images. Retain at most two pools total and ≤256 MiB of actual export allocations,
  including the retired one; otherwise the sink pauses (frames dropped) until a pool is freed or game restart.
  Status says waiting/delivered/dropped, never viewer-displayed.
- The model's warm-up (`swapchain::Warmup`) is timed at the game's presents (`Shared::game_present`), never at the
  delivered frames: those have gaps whenever the viewer pauses, which once looked like a loading game and kept the
  model off.
- The game's window: no driver swapchain presents to it, so the layer asks for its size twice a second and returns
  `VK_SUBOPTIMAL_KHR` when it changed.
- Resize: retire old generation, create an independent pool, await READY; game recreation never waits for
  RETIRED. Reclaim once the submitted fences are done and RETIRED has arrived (or the peer's connection is gone);
  the consumer's releases decide reuse of a live pool, not destruction of a retired one.
  Exhausted budget leaves virtual presents dropping until safe space exists; HDR recreation uses stated fallback.
- Game exit: stop offers, best-effort END, join the presenter without consumer waits, drain own work only.
  Imports/FDs hold external backing references; consumer treats EOF as terminal, drains its own GPU uses and
  destroys imports. Never destroy locally in-use objects after a fence timeout; defer to existing teardown rules.
- Same user only: viewer listener mode 0600 in a verified same-UID 0700 directory; reuse protocol/private_dir.rs
  checks without changing process umask. Both ends check SO_PEERCRED UID against their effective UID before FDs.
  Producer checks socket type/owner/path bounds, refuses symlinks/abstract sockets; consumer authenticates accepted
  peers too. Credentials are the authority, not a PID in a packet. Same-user peers must honor GPU ownership;
  EOF is not revocation. Preserve CLOEXEC, FD RAII and bounds. Do not open viewer source with incompatible terms.

## Five implementation slices (one developer, sequential)

Each includes focused tests and stays below about 400 changed lines, including moves. Keep intermediate
helpers test-used and compiling; enable user-visible sink selection only in slice 4. Stop and rescope a slice
that exceeds the budget; never leave a partially enabled path. No SHM layout or GUI changes are required.
Common acceptance after **each** slice: `cargo check --offline -p neural-forge-layer -p xtask`,
`cargo fmt --all --check`, and `cargo test --offline -p neural-forge-protocol`.
For layer tests set `VK_DRIVER_FILES` to the installed lavapipe manifest (here `/usr/share/vulkan/icd.d/lvp_icd.json`),
`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`, `NEURAL_FORGE_REQUIRE_VULKAN=1`; leave Mesa CPU defaults alone.
Run `cargo test --offline -p neural-forge-layer -- --test-threads=1` with that environment; no validation filtering.
Native tools must already be fetched per AGENTS.md; if a required dependency/tool is absent, stop and name it.

1. **Wire/IPC (~300–380 lines).** Exact files: new `crates/protocol/src/finished_frame.rs` (`send/recv`,
   packet validation and handshake), `crates/protocol/src/lib.rs` module, `crates/protocol/Cargo.toml`, `Cargo.lock`.
   Reuse rustix 1.1.6 (`net,event`) and serde_json 1, already used by xtask; retain existing SHM/env behavior.
   Accept: common checks plus `cargo test --offline -p neural-forge-protocol finished_frame` and
   `cargo xtask cargo-deny`. Tests cover UID rejection, truncation, FD ownership/counts and EAGAIN.
   Traps: blocking five-second probe send helper, descriptor leaks, JSON integer precision, global umask changes.
2. **Pool primitives (~320–390 lines).** Exact files: new `crates/layer/src/gpu2_sink.rs`
   (`Pool::new/acquire/finish/retire`), `crates/layer/src/lib.rs` module; `preupscale/offload.rs::Offload::create`
   for capability/features. Reuse probe `Gpu::image/semaphore/barrier` patterns; only timeline branch.
   Must not change staging, shaders, capture or WSI selection. Accept: common checks plus validated
   `cargo test --offline -p neural-forge-layer gpu2_sink -- --test-threads=1`; test actual usage/reuse/quarantine.
   Traps: native feature-chain collisions, OPAQUE_FD memory-type rules, successful-import FD ownership.
3. **Presenter adapters (~300–390 lines).** Exact files: `gpu2_present.rs::Shower, Second::create_swapchain,
   SecondSide::destroy, Virtual::create/build, present_loop`; `device.rs::HostShower,
   create_swapchain_khr, destroy_swapchain_khr, queue_present_khr` plus small register/dispatch helpers.
   Add a test-only pool target; keep runtime sink disabled. Must preserve WSI calls/results/present IDs,
   final waits and primary/tracker cleanup. Accept: common + full validated layer suite, including existing
   `gpu2_present` tests and pool test proving zero surface queries/acquire/present driver calls.
   Traps: raw get-images bypasses Shower, fake handles reaching WSI, ready before sharpening, double waits.
4. **Activate/lifecycle (~300–390 lines).** Exact files: `gpu2_sink.rs` (`Session::pump/disconnect` and
   generation budget), `gpu2_present.rs::Virtual::present/retire, present_loop`, `device.rs::gpu2_wanted/
   gpu2_make_host/gpu2_create_swapchain/gpu2_teardown/queue_present_khr`; `preupscale.rs::ensure_post_server`
   (6984) guards only sink trial handovers. Include live rejection of held/pipelined modes before sink processing.
   Read env via existing env API. Keep eligibility/lease, WSI defaults, preupscaler and give-back unchanged.
   Accept: common + full validated layer suite; deterministic no-peer/full-pool/resize/reconnect/exit tests,
   source-number/pixel matching with Second.present_id false, and `cargo xtask check-namespace`.
   Traps: shared state locks across IPC, treating disconnect as GPU failure, trial stealing the device, stale IDs.
5. **Consumer harness/evidence (~300–390 lines).** Exact files: `crates/xtask/src/finished_frame_probe.rs`
   (`producer/consumer/run/self_test` reuse production wire; add `--sink SOCKET` headless listener mode),
   `crates/xtask/Cargo.toml`/`Cargo.lock` protocol dependency, `.github/workflows/check.yml` self-test coverage,
   `docs/USER_GUIDE.md` env row and window/SDR limitations.
   Must not add a renderer/viewer or change network scheduling. Accept: common checks,
   `cargo xtask finished-frame-probe --self-test`, namespace and full validated layer tests;
   explicit standalone NVIDIA probe `cargo xtask finished-frame-probe --gpu 0 --sync timeline` (not layer tests).
   New `cargo xtask finished-frame-probe --sink /tmp/neural-forge-$UID/viewer.sock` verifies live sink pixels/IDs,
   release ordering, deliberate delay/kill and resize. Trap: capability SKIP is not interop success.

## Performance, open risks and verification limits

Overlapping upload of N+1 with the network on N is sensible **later performance work**. Today `present_loop`
uses one command buffer/fence and waits for upload before `HostShower::present` (gpu2_present.rs:1670–1717).
Overlap needs another in-flight upload context and explicit staging/output ownership across queues, with GPU
measurements before/after; it is independent of substituting the output target and would enlarge these slices.
Preserve present-number association and newest-frame policy when revisiting it; no claimed speedup here.

One GPU can test CPU wire/lifecycle, two logical devices/processes, validation, real exported pixels, IDs,
slow/crashed consumer, resize and absent surface support. Same-card NVIDIA offload tests use the existing
`NEURAL_FORGE_OFFLOAD_GPU=same`; they cannot prove two-card link cost, contention or end-to-end latency.
Open risks: counter-only external ownership synchronization on NVIDIA, enlarged image usage, imported-memory
lifetime after either process dies, generation/VRAM limits, Proton socket visibility and internal-handle cleanup.
Require reporter two-card recordings/contact sheets and game/output rates, p50/p95 frame age, GPU times and VRAM;
keep the desktop mode unchanged. HDR/stereo presentation remains viewer work. I read the requested code and
local design/architecture guidance; did not run builds, GPU tests, a game, the viewer or the reported prototype,
inspect its source, fetch dependencies or use the network. This edit changes only this document; no commits.

## Viewer route and Rust backend limits

The finished-frame viewer uses the NVIDIA second-GPU presenter and requires spare
queues on both devices. It cannot use a game's only shared queue, a second device
with only one compute queue, or the AMD card-resident backend. The shared-queue
and AMD card-resident routes support local processing with offload disabled; they
do not export viewer images. Active offload on a shared queue leaves frames
untouched, with the missing spare queue reported in Status. No two-card viewer
run with the Rust network has been performed for this port.
