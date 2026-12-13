# Finished-frame consumer on the model GPU

Design for issue #63, against PR #76's unreleased `gpu2-next` worktree, HEAD `e7dae68`.
2026-12-13. This is a proposal, not an implemented or hardware-validated interface.
Line references below name this revision. No release behavior changes in this document.

## Recommendation and evidence boundary

Add an opt-in, offscreen finished-frame sink on the selected model GPU. Keep the game's real
swapchain on its original GPU; copy selected game frames across once, run the existing finished-frame
model and composition on the model GPU, and offer that composed image to one Vulkan consumer on
the **same physical GPU and driver**. The consumer owns its own surface. Neither constructing this
sink nor producing its frames asks whether the model GPU can present the game's surface.

Recommend a small Neural Forge control protocol over a Unix socket, using Vulkan's existing
`OPAQUE_FD` external images and binary `SYNC_FD` synchronization. Reuse libraries for socket/FD
handling and wire access, and reuse Neural Forge's existing model, composition, sharpening, staging,
and latest-frame ring. Do not implement another Vulkan loader, ancillary-data parser, compositor,
DRM allocator, synchronization primitive, or PipeWire substitute. The custom part is the bounded
application contract: frame identity, image description, ownership, generations, and shutdown.

This choice is provisional pending the primary-source and driver gates below. The task prohibits
network use except named build-dependency fetches. No network was used, including no web browsing,
GitHub requests, or dependency fetches. The required research was therefore an **offline search**,
not a completed current-upstream survey. Links identify primary sources to check; an unread link is
not verification. No dependency is needed to write this design. Implementation must stop if its
selected dependency cannot be added or fetched; it must not hand-roll a replacement.

## Existing-solution search, before choosing transport

Searched this repository, locally cached Cargo sources, installed headers and package copyright
files, and local reference/source trees under `/home/alex/scratch`. Relevant evidence:

| Candidate and primary source | What was checked locally; licence | Fit and disposition |
|---|---|---|
| [PipeWire DMA-BUF](https://docs.pipewire.org/page_dma_buf.html), [SPA metadata](https://gitlab.freedesktop.org/pipewire/pipewire/-/blob/master/spa/include/spa/buffer/meta.h) | `/usr/include/spa-0.2/spa/buffer/{buffer,meta}.h`: `SPA_DATA_DmaBuf`, `SPA_DATA_SyncObj`, `SPA_META_SyncTimeline`, acquire/release points, release feature and unscheduled-release flag. `/usr/share/doc/pipewire/copyright`: core Expat/MIT, tree also contains other licences; the inspected SPA headers identify MIT. Current upstream examples and version requirements were not fetched. | Strongest standard alternative: buffer negotiation, metadata, lifecycle and explicit sync already exist. Prefer it if the viewer already accepts PipeWire. For this specific Vulkan-to-Vulkan endpoint, DMA-BUF modifier and DRM timeline interop add unverified NVIDIA requirements and a daemon/session integration. Do not claim PipeWire cannot do this. |
| [obs-vkcapture](https://github.com/nowrep/obs-vkcapture) | No implementation or licence file found in searched local sources. Its Vulkan external-image capture is a relevant reference, but current wire fields, explicit-sync handling, HDR and disconnect behavior were **not inspected**. Licence believed GPL-2.0 family; exact version/`or-later` **unverified**. | Review its Vulkan export/socket implementation before coding. Its OBS receiver is not evidence of a stable general viewer ABI. Do not copy code until the actual licence and relevant source revision are checked. |
| [Looking Glass](https://github.com/gnif/LookingGlass), [documentation](https://looking-glass.io/docs/) | No source/licence found locally. Known VM host/client shared-frame architecture is a conceptual comparison only. Licence believed GPL-2.0 family; exact terms **unverified**. | No locally established drop-in same-device Vulkan image and release protocol. A VM/shared-host-memory route would add an unnecessary transport here. Reassess if the reporter already embeds its client. |
| [gamescope](https://github.com/ValveSoftware/gamescope) | Installed WSI layer observed; `/usr/share/doc/gamescope/copyright` identifies main sources BSD-2-Clause and separate third-party/protocol licences. Current capture/PipeWire/Vulkan implementation not available in searched sources. | Useful compositor/PipeWire reference, not proof that its private WSI protocol is a reusable frame feed. Requiring the viewer or game to run under a new compositor does not solve the surface-independent library contract by itself. |
| [linux-dmabuf](https://gitlab.freedesktop.org/wayland/wayland-protocols/-/blob/main/stable/linux-dmabuf/linux-dmabuf-v1.xml), [linux-drm-syncobj](https://gitlab.freedesktop.org/wayland/wayland-protocols/-/blob/main/staging/linux-drm-syncobj/linux-drm-syncobj-v1.xml) | Read XML in cached `wayland-protocols-0.32.13/protocols/`: dmabuf interface v6 and syncobj v1. Both XML copyright grants are MIT-style. DMA-BUF includes planes/modifiers; syncobj attaches acquire/release timeline points to a `wl_surface`. | These are client-to-Wayland-compositor contracts, not a process-to-process Vulkan stream independent of a surface. Reuse them through the viewer's WSI, where appropriate; do not pretend to be a Wayland compositor to export a frame. |

The offline search establishes that PipeWire should be offered as the standard integration option,
but does not establish that all five latest implementations were reviewed. Before slice 2, obtain
the current obs-vkcapture source/licence and PipeWire Vulkan explicit-sync example or equivalent
documentation, offline from the manager if network permission remains unchanged. If either supplies
a suitable maintained library/ABI, adopt it and revise this wire proposal. Do not recreate a library
merely because the source was unavailable in this design session.

For the proposed small protocol, promote already-resolved crates to direct dependencies where used:
`rustix 1.1.6` (`net`, `event` features as needed: `sendmsg`, `recvmsg`, `ScmRights`, peer credentials,
nonblocking sockets and polling), `zerocopy 0.8.66` (derive and byte-order types for the fixed wire
records), and existing `ash = 0.38.0`. All are in `Cargo.lock` and their sources are locally cached.
Cached licence metadata: rustix Apache-2.0/MIT alternatives including an LLVM-exception alternative;
zerocopy BSD-2-Clause/Apache-2.0/MIT alternatives; ash MIT/Apache-2.0. Select compatible alternatives,
run cargo-deny and include licence texts in the normal generated listing. Use existing OS randomness
through rustix's supported random API for a session nonce. Dependency feature resolution and a build
were not tested. Do not write raw `cmsghdr`/SCM_RIGHTS code instead of using rustix.

## Vulkan and NVIDIA support: requirements, not inferred promises

The inspected Vulkan registry (`/home/alex/scratch/rt-hw/mesa/src/vulkan/registry/vk.xml`) and cached
ash bindings define the relevant handle types and `VkPhysicalDeviceIDProperties`. Registry entries
are API evidence, not NVIDIA implementation evidence. The following primary specification pages
are review targets; their current online text was not retrieved in this session:

| Requirement / primary specification | Design rule and verification status |
|---|---|
| [External image formats](https://docs.vulkan.org/refpages/latest/refpages/source/VkExternalImageFormatProperties.html), [memory FD import](https://docs.vulkan.org/refpages/latest/refpages/source/VkImportMemoryFdInfoKHR.html) | Query `vkGetPhysicalDeviceImageFormatProperties2` with `VkPhysicalDeviceExternalImageFormatInfo(OPAQUE_FD)` for the exact format, flags, optimal tiling and usage. Require exportable on producer and importable on consumer, compatible handle type, supported extent, and valid dedicated allocation. Always allocate dedicated images in v1. Actual NVIDIA image import/export is **unverified here**. |
| [DMA-BUF](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_external_memory_dma_buf.html), [DRM modifiers](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_image_drm_format_modifier.html) | Extension presence alone does not establish support for a format/modifier/plane layout. A PipeWire backend must intersect producer/consumer modifiers and query each exact image combination, with explicit plane offsets/strides. **No NVIDIA modifier support was verified.** OPAQUE_FD v1 needs no DRM modifier negotiation; it cannot be handed directly to PipeWire/EGL as a DMA-BUF. |
| [Semaphore FD](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_external_semaphore_fd.html), [semaphore properties](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceExternalSemaphoreInfo.html) | Enable the extension on both logical devices, query binary `SYNC_FD` importable/exportable in both directions, and perform a real cross-process round trip. Reuse `composition/pace.rs:65–83`'s capability-query pattern. Presence of timeline support says nothing about external handle compatibility. **NVIDIA support not verified here.** |
| [FD export](https://docs.vulkan.org/refpages/latest/refpages/source/vkGetSemaphoreFdKHR.html), [FD import](https://docs.vulkan.org/refpages/latest/refpages/source/VkImportSemaphoreFdInfoKHR.html) | SYNC_FD is a one-shot binary payload, not a shared timeline counter. Export only after its signaling submission exists; import temporarily into a binary semaphore. Export transfers/reset semantics must follow the specification. A successful export returning `-1` means already complete and is encoded explicitly, never put in `OwnedFd` or SCM_RIGHTS. `pace.rs:610–625` and `native_post.rs:580–591` already show these patterns. |
| [Device identity](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceIDProperties.html), [memory FD properties](https://docs.vulkan.org/refpages/latest/refpages/source/vkGetMemoryFdPropertiesKHR.html) | Require exact `deviceUUID` **and** `driverUUID` matches with the producer's 5080; names, PCI vendor/device IDs and enumeration indices are insufficient. For OPAQUE_FD, pass the exporting allocation's memory type index and allocation size; do not use `vkGetMemoryFdPropertiesKHR` to invent a type for an opaque handle. Validate against the importing image's memory requirements. UUID equality is necessary, not a substitute for a working import. |
| [External queue ownership](https://docs.vulkan.org/spec/latest/chapters/synchronization.html) | Both sides use exclusive images and release/acquire ownership via `VK_QUEUE_FAMILY_EXTERNAL`, with GENERAL at the boundary. FD passing and semaphore signal alone do not transfer image layout or queue-family ownership. Do not substitute `FOREIGN_EXT` for an OPAQUE_FD Vulkan-to-Vulkan exchange. Validate paired barriers against the pinned spec/validation layer before implementation lands. |

External timeline semaphores using OPAQUE_FD are a different possible contract. v1 does not require
them, DRM syncobj imports, CUDA interop, or timeline-to-SYNC_FD conversion. An unfulfilled consumer
timeline wait would be particularly dangerous on a shared production queue. Do not add a timeline
fallback simply because binary SYNC_FD is unsupported: fail the optional export cleanly.

Current NVIDIA Linux support could **not** be checked from current NVIDIA primary documentation.
[NVIDIA's Vulkan driver page](https://developer.nvidia.com/vulkan-driver) and the reporter's exact
driver release notes must be checked before setting a minimum supported driver. No minimum version
is asserted. Repository records mention 615.71.09/615.78.08 on a 5070; those records do not validate
this new external-image contract or the reporter's 5080.

Read-only `vulkaninfo --summary` and filtered `vulkaninfo` were attempted in this session. The loader
reported failure to obtain `vkCreateInstance` from `libGLX_nvidia.so.0`; only Mesa llvmpipe 26.3.2
was enumerated. It reported external-memory/semaphore-FD extensions and timeline support on that
software device. That is **not NVIDIA evidence**, nor a handle-type/format capability test. No
interop submits, model runs, surfaces, driver installations or display changes were attempted.

## Where the finished image comes from

The current path is not a ready-made offscreen exporter:

| Existing location | Meaning for this feature |
|---|---|
| `gpu2_present.rs:103` (`Ring`), `:120` (`claim`), `:164` (`take`) | Reuse its three-slot, latest-frame-wins staging policy. A slot whose game-side copy is pending is never reused. Exported consumer images need their own state machine; never let a consumer pin one of these staging slots. |
| `gpu2_present.rs:438` (`Second`), `:499` (`create_swapchain`) | Currently coupled to surface queries and `Shower`. Separate the owned offload device/worker from the optional WSI sink. The offscreen sink must not call this surface support gate. |
| `gpu2_present.rs:825` (`SecondSide`), `:886` (`Virtual`) | `SecondSide.images` are real swapchain images; `Virtual` replaces the game's swapchain with layer images. Neither is necessary for the consumer mode's game-side swapchain. Reuse their staging/resource helpers, not a fake/headless WSI surface. |
| `gpu2_present.rs:1607–1623` | Acquires and uploads into the real second-GPU swapchain. **This is still the unprocessed game frame. Do not export it here.** |
| `gpu2_present.rs:1650`; `device.rs:2448–2452` | `second.shower.present` enters `HostShower` and the second device's `queue_present_khr`. This is how the current second GPU reaches the model and finished-frame composition. |
| `device.rs:5068–5097`, `:5134–5154`, `:5188` | `capture::run` writes the composition back to the full-resolution image; the final sharpening follows; the real present then consumes the resulting synchronization chain. The logical take point is **after the last composition and enabled sharpening, before the real present**, with the final completion dependency. A host return from `Shower::present` does not itself prove GPU completion. |
| `device.rs:2474–2532`, `:2544–2610`, `:2616–2679` | Existing eligibility, placement, trial selection, ownership and offload-device take/give-back rules. Keep target/lease checks, but split consumer mode from `second_gpu_present`, `off.present`/surface gates, and the local-performance trial's choice. There must be one owner of the offload device, never concurrent round-trip and consumer workers. |
| `header.rs:779–790` | `second_gpu_present` currently means presenting the game's surface, not export. Do not overload it or its status with a different meaning. The new transport is independent of SHM layout/version. |

Proposed refactor: extract an image-based finished-frame operation from the existing post path,
with explicit source image, layout, extent, format/colour space, frame identity, settings snapshot,
and a completion token. The WSI adapter keeps its present semantics. The offscreen adapter uploads
into a private, ordinary 5080 image, invokes the same processing operation there, then copies the
final result to an available dedicated export image **on the 5080**. Use one private processing
target initially and three independent export images. This extra local copy keeps consumer ownership
away from the model's internal resources. No result goes back across PCIe to the 4090.

This is a real refactor: existing helpers assume swapchain layouts, present waits, primary-swapchain
admission, SHM requests and server lifetime. Factor those assumptions into adapters; do not fabricate
swapchain handles, mark plain images PRESENT_SRC, or duplicate shaders/the model. Keep full-resolution
composition, HUD rules, HDR encode and pass order. Emit the exact final format, with no implicit SDR
conversion. Unsupported processed formats must be refused, not advertised as composed.

In consumer mode the game retains a normal 4090 swapchain. At its present hook, relay the application's
present waits once, submit a nonblocking image-to-staging copy if a staging slot is free, and signal
a producer-owned semaphore for the real present. Present waits only for this short source copy,
never for the offload model or consumer. If no slot is free, skip capture and forward the present
with the appropriate unconsumed waits. Reuse the wait-relay/present-semaphore retirement discipline
at `device.rs:5005–5043` and the staging mechanism in `gpu2_present`; do not consume a binary wait twice.
Preserve present pNext chains, per-swapchain results and present fences. No frame-sized CPU copy is
needed when shared host staging imports work; the existing mapped-buffer fallback remains allowed.
The original **one** 4090-to-5080 staging crossing is not claimed to be device-local or free.

The worker takes the newest captured frame, waits only on producer-controlled source-copy completion,
uploads, processes and exports it. If no export slot is free, it drops frames rather than accumulating
work. Once the upload no longer reads staging, return that slot to the staging ring; consumer release
controls only export slots. Refusing 5080 presentation to the game's surface must not change this route.

## Window, mode and security decisions

`NEURAL_FORGE_FINISHED_FRAME_EXPORT=1` enables this mode at game start through
`neural_forge_protocol::env`. Unset/0 is off. It requires an explicitly selected offload GPU, eligible
target/channel ownership and all passes on Finished frame. It pins processing to that selected GPU
for this opt-in mode, rather than silently letting the performance trial move it to the 4090.
No model-resolution reduction or default placement change is introduced. Export and
`second_gpu_present` are mutually exclusive; when both are requested, refuse export with a clear
reason and retain the established presentation behavior. No hot switch of swapchain ownership.

While the mode is enabled, the game's own window shows its normal, **unmodified game frame on the
4090**, including the game's HUD/postprocessing/FG. Neural Forge's finished-frame model and optional
sharpening appear in the viewer only. This is explicit in the launch documentation and handshake;
there is no stale processed frame on the game window and no model result copied back. Before attach,
after disconnect or during failure, keep the same game-window semantics until the next game start;
stop offscreen work when no peer is ready. Do not restart the round trip in the middle of that mode.
The reporter must accept this opt-in behavior; normal launches keep today's defaults.

Off means no listener, worker, peer checks, external-image allocation, synchronization export,
additional GPU copy, extension request or per-frame environment lookup. Cache the option once and
keep export state absent. A guarded branch is not literally zero CPU instructions; the acceptance
meaning of “zero cost off” is zero additional GPU work/resources/threads and no measurable CPU cost.

Use a separate pathname socket under the checked `/tmp/neural-forge-$UID` runtime directory, to
preserve pressure-vessel visibility. Suggested name `finished-frame-<producer-pid>-<nonce>.sock`;
explicit path printed once to the log, passed as the viewer's `--socket`. Never discover memory
through `/proc/<pid>/fd`. PID is diagnostic, not identity. Reuse `protocol::private_dir`'s directory
ownership/no-symlink checks and descriptor-relative operations; expose its checked-dir helper rather
than inventing another checker. Add safe socket binding there. Directory 0700; bind the unique
socket inside it, set its pathname inode to 0600 through the checked directory, verify ownership/type,
then listen. The private parent prevents cross-user access during setup. Never change the game's
process-wide umask, and do not assume chmod on a socket FD changes the pathname inode's permissions.
Never replace/unlink an arbitrary existing socket or symlink; use an exclusive, unique path and
remove only the entry owned by this server instance.

Both peers check `SO_PEERCRED`: UID must equal the real/effective user expected for this login;
reject setuid/mismatched-UID contexts. Check the producer's runtime parent and socket owner/type on
the consumer as well. One peer, small backlog, fixed packet/FD/memory limits; reject extra peers.
Use CLOEXEC on socket, received FDs and exports, and `MSG_CMSG_CLOEXEC` on receipt. No abstract/world
socket, network fallback or global frame directory. Keep the target/kernel channel lease effective
before binding or claiming stream ownership; lease loss stops exports and retires the session.
Same-user authentication is not a sandbox: the authorized viewer gets readable frame memory and
could deliberately lie about release or duplicate FDs. Cross-user isolation is required; protection
against malicious same-user GPU clients is not promised.

## Transport and complete v1 wire proposal

Linux AF_UNIX `SOCK_SEQPACKET`, nonblocking, with SCM_RIGHTS. Each message is exactly one packet,
at most 4096 bytes including header and at most one FD. Integer fields are unsigned little endian
unless specified; f32 fields are IEEE-754 little endian bits. No native Rust enum, pointer, Vulkan
structure padding, `pNext` chain or raw Vulkan object handle crosses the socket. Use zerocopy's
byte-order types and derive/size checks; semantic validation remains necessary.

Common 48-byte header, on **every** message:

| Offset | Field | Meaning |
|---|---|---|
| 0 | `magic: u8[4]` | ASCII `NFFC` |
| 4, 6 | `major: u16`, `minor: u16` | 1, 0 in v1 |
| 8, 10 | `opcode: u16`, `flags: u16` | Codes below; flags zero in v1 |
| 12 | `payload_bytes: u32` | Exact payload size, excluding header |
| 16, 18 | `fd_count: u16`, `reserved16: u16` | Exact SCM_RIGHTS count, reserved zero |
| 20 | `session_id: u8[16]` | Random producer-session nonce; zero only on initial HELLO |
| 36 | `message_seq: u64` | Starts at 1, strictly increases independently per direction |
| 44 | `reserved32: u32` | Zero |

Payload fields below are in wire order, packed without implicit padding. Arrays have no hidden
length; every length/count is named. `u32 Vulkan enum` means the registry's numeric value, validated
against the negotiated allow-list. Reserved fields must be zero. Unknown opcodes, incompatible
versions, malformed sizes/FDs, duplicate sequences or invalid state end only the export connection.
No optional unknown packets in v1. Future incompatible layouts require a new major; a future minor
must be explicitly negotiated before its fields/opcodes are sent. No silent tail acceptance.

| Opcode, direction, FDs | Every payload field |
|---|---|
| 1 HELLO, consumer → producer, 0 | `min_major:u16, max_major:u16, max_minor:u16, reserved:u16, device_uuid:u8[16], driver_uuid:u8[16], max_width:u32, max_height:u32, max_buffers:u32, pair_count:u32, required_features:u64, supported_features:u64`, then `pair_count` entries `{vk_format:u32, vk_color_space:u32}`. Count 1–16; max_buffers must admit 3. Consumer chooses its intended 5080 before HELLO. |
| 2 WELCOME, producer → consumer, 0 | `device_uuid:u8[16], driver_uuid:u8[16], api_version:u32, driver_version:u32, selected_features:u64, max_pool_bytes:u64, buffer_count:u32, max_live_generations:u32`. Header supplies the nonce and selected version. buffer_count=3; max_live_generations=2. |
| 3 CONFIG, producer → consumer, 0 | `generation:u64, stream_id:u64, width:u32, height:u32, vk_format:u32, vk_color_space:u32, image_flags:u32, image_type:u32, tiling:u32, usage:u32, mip_levels:u32, array_layers:u32, samples:u32, sharing_mode:u32, initial_layout:u32, boundary_layout:u32, memory_handle_type:u32, buffer_count:u32, surface_transform:u32, composite_alpha:u32, hdr_valid:u32`, then 12 `f32`: red x/y, green x/y, blue x/y, white x/y, max/min mastering luminance, max content light level, max frame-average light level. |
| 4 BUFFER, producer → consumer, 1 | `generation:u64, buffer_id:u32, memory_type_index:u32, allocation_size:u64, bind_offset:u64, dedicated:u32, reserved:u32`. FD is OPAQUE_FD memory, dedicated=1, bind_offset=0; ids 0–2. |
| 5 READY, consumer → producer, 0 | `generation:u64`. All three BUFFERs imported and views usable; not permission to read pixels yet. |
| 6 FRAME, producer → consumer, 0 or 1 | `generation:u64, frame_id:u64, buffer_id:u32, frame_flags:u32, source_present_ns:u64, publish_ns:u64, acquire_kind:u32, reserved:u32`. acquire_kind=1 means one SYNC_FD; =0 means completed export (`-1`), no FD. |
| 7 RELEASE, consumer → producer, 0 or 1 | `generation:u64, frame_id:u64, buffer_id:u32, release_kind:u32`. release_kind as acquire_kind, covering the consumer's final access AND ownership-release barrier. One release per FRAME; READY or a message receipt is never a release. |
| 8 RETIRE, producer → consumer, 0 | `generation:u64, reason:u32, reserved:u32, last_frame_id:u64`. No more FRAMEs for that generation after this packet. |
| 9 RETIRED, consumer → producer, 0 | `generation:u64`. Sent only after every FRAME is released, its own work completed and imported images/memory/views destroyed. |
| 10 END, either direction, 0 | `reason:u32, reserved:u32`. Graceful stop announcement; release/retire may still drain. EOF is also a stop and needs no END. |
| 11 ERROR, either direction, 0 | `code:u32, text_bytes:u32`, followed by `text_bytes` UTF-8 bytes, no NUL. Text ≤256 bytes; best effort, then disconnect. |

Payload byte counts are HELLO `72 + 8*pair_count`, WELCOME 64, CONFIG 140, BUFFER 40,
READY 8, FRAME 48, RELEASE 24, RETIRE 24, RETIRED 8, END 8 and ERROR `8 + text_bytes`.
Reject zero dimensions, out-of-range buffer IDs and capabilities not supported by both peers;
use checked arithmetic for all sizes and allocation totals before accepting them.

Features are u64 bits: bit 0 OPAQUE_FD_IMAGE, bit 1 BINARY_SYNC_FD, bit 2 ORIGINAL_GAME_WINDOW;
all three mandatory. Bit 3 HDR_METADATA is optional and required by the producer for HDR export;
other bits zero. Frame flags: bit 0 MODEL_COMPOSED, bit 1 SHARPENED, bit 2 PASSTHROUGH;
MODEL_COMPOSED and PASSTHROUGH are mutually exclusive. A completed final image includes all enabled
passes; a warm-up/effect-off passthrough is labeled honestly. No uninitialized or failed partial
composition is sent. Error codes: 1 VERSION, 2 DEVICE_MISMATCH, 3 CAPABILITY, 4 FORMAT, 5 PROTOCOL,
6 RESOURCE_LIMIT, 7 DEVICE_LOST, 8 BUSY. END/RETIRE reason codes: 1 RESIZE, 2 FORMAT_OR_COLOR,
3 HDR_METADATA, 4 DISCONNECT, 5 SHUTDOWN, 6 DEVICE_LOST, 7 RESOURCE_LIMIT, 8 OWNERSHIP_LOST.
END uses applicable codes from that same reason set; changing nothing is not a reason to retire.

The stream is one admitted primary swapchain, mono colour, depth=1, mip=1, array_layers=1,
samples=1. stream_id is a producer-assigned, nonzero monotonically increasing u64 per primary stream;
generation is a nonzero monotonically increasing u64 per session. Frame IDs are nonzero increasing
u64 **source-present IDs**, assigned before staging admission, including skipped presents. They are
not NGX IDs or GPU completion order. Carry the ID through staging/model processing; never relabel
an old answer with a newer frame ID. A gap is expected. Counter wrap ends the session.
No stereo pair, pose, depth or motion-vector claim: stereo synthesis/composition belongs to the
viewer. All timestamps use host `CLOCK_MONOTONIC` nanoseconds; neither is a photon timestamp.

CONFIG completely describes the image creation tuple. v1 fixes TYPE_2D, OPTIMAL, EXCLUSIVE,
flags=0, usage=TRANSFER_DST|TRANSFER_SRC|SAMPLED, initial_layout=UNDEFINED,
boundary_layout=GENERAL, memory_handle_type=OPAQUE_FD. No mutable view formats, sparse/protected
images or disjoint planes. Identity component mapping; one colour aspect. surface_transform and
composite_alpha preserve the source swapchain's interpretation; pixels have not had its WSI
transform baked in. The viewer applies the source transform once and handles its own WSI transform
separately. HDR fields use Vulkan `VkHdrMetadataEXT` units (luminances in cd/m²); hdr_valid=0 means
all twelve zero, unknown, not guessed defaults. Format and colour space describe the actual final
pixels: preserve BGRA/RGBA, packed 10-bit and PQ distinctions, and avoid applying sRGB decoding twice.
The current `swapchain.rs:180–192` supports processed SDR8, SDR10 and gated HDR10, not processed scRGB.
v1 refuses scRGB/other unsupported processed outputs; adding a format requires GPU colour tests.

Producer allocates all three export images on the 5080 after matching HELLO and completing exact
capability queries. Each uses `VkExternalMemoryImageCreateInfo`, a separate device-local allocation,
`VkExportMemoryAllocateInfo` and `VkMemoryDedicatedAllocateInfo`. Send one allocation FD per BUFFER;
never export a suballocation containing unrelated data. Importer creates identical external images,
validates requirements/type bits/size, imports each FD with `VkImportMemoryFdInfoKHR` and a dedicated
allocation tied to its image, binds at zero and creates a view. Successful Vulkan FD import consumes
the FD; failure leaves cleanup to its current owner. SCM_RIGHTS duplicates ownership, not integer
FD values. Close sending copies after successful send; retry EAGAIN using the still-owned FD.

Handshake: authenticated HELLO → WELCOME → CONFIG → three BUFFERs → READY → FRAME/RELEASE.
No source work for the consumer until READY; no pixel access before FRAME's acquire condition.
Mismatch in device, driver, extent, format, external memory or sync support rejects attach; no CPU
readback or cross-GPU import fallback hidden behind a “same-device” success. One logical device in
each process is enough; the viewer's render queue may differ in family from the producer's.

## Acquire/release state machine and failure policy

Export slots are distinct from staging slots. The I/O worker owns socket activity and bounded
outbound queues; the render/present thread never does blocking IPC, waits for a peer lock, allocates
a generation or imports a consumer fence. Use nonblocking handoff/try-lock with a drop outcome.
Allocate resources and perform teardown on the offload worker, with short metadata-only critical
sections. A consumer socket becoming full must not hold a lock needed by the game's present.

| State | Allowed transition and safety condition |
|---|---|
| FREE | Producer owns image, local prior-use fence complete. Reserve it or skip this export; never wait for a FREE slot. |
| WRITING | Copy the private final image into it, transition to GENERAL, release producer family → EXTERNAL, signal exportable binary semaphore and local completion fence in the submitted batch. Export the semaphore payload only after submit. |
| OFFERED | FRAME is queued/sent; ownership is external, not FREE. A FRAME not yet sent can be dropped locally only after its copy fence completes and a valid local ownership-recovery operation; simplest v1 retires that slot/generation instead. Once sent, never retract/recycle it without RELEASE. |
| HELD | Consumer temporarily imports the acquire SYNC_FD (fd=-1 for completed kind), waits on the resulting binary semaphore at all accessing stages, and records EXTERNAL → consumer-family acquisition in GENERAL. Samples/copies only after acquisition. It may use GENERAL throughout. Producer cannot write it. |
| RELEASING | Consumer records consumer-family → EXTERNAL release in GENERAL after **all** reads, including other queues and any presentation use. Signal a fresh/exportable binary semaphore, export its SYNC_FD and send RELEASE. No later consumer use is allowed, even for repeating a frame. |
| RELEASE_PENDING | Producer validates session/generation/buffer/frame tuple and fence kind. I/O worker polls the SYNC_FD; error/hangup/invalid FD is failure, not success. Only after successful completion does the producer temporarily import/wait on that binary payload and record EXTERNAL → producer-family acquisition. Reclaim-submission fence completion makes it FREE. Already-complete kind imports fd=-1 into a binary semaphore and follows the same wait/acquire path, without OS polling. |
| RETIRING / QUARANTINED | No more writes. Wait only on producer-controlled local completion to destroy local resources when permitted; unreleased external allocations are never put back in a live pool. |

Use the same GENERAL old/new layout for paired external ownership transfers; initialize only a new
producer allocation from UNDEFINED. Importer's image-create initialLayout does not permit discarding
the exported contents: its first use is the external acquisition of the producer's released layout.
Internal composition layouts remain explicit and independent. Each binary wait is consumed once;
SYNC_FD export semaphore and its local objects remain alive until their own GPU use ends. Export
failure with a pending signal quarantines that semaphore (as `native_post.rs` already does), not
another signal of the same pending binary payload.

Crucially, **never enqueue an unsignaled consumer-controlled wait on the game's queue, the model
queue, or a queue whose progress/idle is needed by the game**. Poll release completion off those
queues first. Validate that a received FD is a usable sync-file via supported kernel/library APIs;
poll readability of an arbitrary passed file is not a valid GPU fence. If the needed safe wrapper
is unavailable, obtain an established crate/binding rather than writing an ad hoc ioctl layer.
Error status is not successful completion. A cooperative viewer is required to honor the sync and
release contract; no protocol makes malicious same-user GPU submissions trustworthy.

| Event | Required behavior |
|---|---|
| Slow consumer / full socket | With three export slots held, skip export and preferably skip new offscreen evaluations until one returns. Game continues normal present. Keep at most one newest unsent source frame, bounded socket queue (at most three FRAME offers plus bounded setup/control), no unbounded latency queue. Consumer releases dropped frames too, through the normal acquire/release GPU chain, or waits for acquire completion before releasing without reading. |
| Consumer repeats display | First copy/sample into its private image, then release the shared image. Repeat its private result. Holding the shared image for repetition is legal but may exhaust the pool and drop incoming frames. |
| Consumer crash, SIGSTOP, EOF or no release | EOF/timeout is never proof that queued GPU reads finished. Stop offers; quarantine the whole affected pool. Do not signal a fake release, reuse the allocation or wait for the consumer in a game hook. Retain suspect allocations until safe teardown; a missing release has no timeout-based reuse. Idle-held timeout of 2 s disconnects export only. |
| Bounded memory / repeated bad peers | Three slots per pool, at most two pools including retiring/quarantined pools, total dedicated export allocations ≤256 MiB (actual requirements, not just pixel bytes). If a new pool cannot fit, refuse it or disable export for this game session; never allocate endlessly on reconnect/resize. One abandoned generation can coexist with one active generation; another unresolved retirement disables export. A restart may be needed to recover this conservative v1 policy. |
| Producer exit | Best-effort END then RETIRE; stop new submits. Consumer treats EOF as terminal, never samples new frames, completes already-submitted local work and destroys imports after its fences. Producer drains only its own work, never a peer's GPU wait. Linux external allocation references held by imports/FDs keep backing storage alive after producer FD/process exit; do not assume a pathname/socket close frees or revokes it. Confirm driver lifetime behavior in the cross-process kill test. |
| Graceful consumer exit | Stop importing/reading new frames, release every offered frame, complete its GPU work, destroy imports; send END and RETIRED as applicable. Producer retires current generation, drains its local uses and can reopen for a fresh handshake within limits. Socket close alone does not establish a clean drain. |
| Resize / format / colour-space / HDR metadata change | Stop old-generation offers, send RETIRE in packet order after its last FRAME. New CONFIG and images have a new generation, even for metadata-only HDR changes in v1. Never resize/rebind old exported memory. Consumer can release old generation while importing the new one; wait for READY before new-generation frames. RETIRED plus completed local uses allows old allocation destruction. On budget exhaustion skip/disable export, never stall resize of the real game swapchain. |
| Game swapchain destroyed while consumer holds frame | Detach its stream immediately; exported images remain independent of game/WSI images. Background drain/quarantine retains the needed references. Do not join a consumer wait from `vkDestroySwapchainKHR`. New primary selection gets a new stream_id/generation. |
| Producer model-GPU device lost / stalled submit | Stop source captures/offers, send ERROR/END if possible, invalidate session, never reuse pending resources or wait forever for their fences. Use existing device-lost bookkeeping and drain/defer-to-device-teardown rules. Keep the 4090 window presenting original frames if its device is healthy. No forced game-device loss just because the optional offload device failed. |
| Consumer device lost | Stop reading, report ERROR if possible and disconnect. Producer quarantines outstanding slots unless it already has valid completed releases. Failed sync files are not a release. |
| Game device lost | Normal game-device failure path; retire stream and END. Export cannot repair the game's loss. |

Local Vulkan objects must outlive local pending work. Quarantine is a bounded safety choice, not
permission to violate Vulkan destruction rules. If a producer fence times out, keep resources until
device teardown rather than destroying a command pool still in use. The existing reverted capture
fence changes are unrelated and must not be reapplied. GPU resource retention can still cost VRAM;
no software contract guarantees game progress through a driver-wide GPU hang or memory exhaustion.

## Latency, measurement and tests

Expected path: game render → source copy → staging availability → upload → model → final composition
and sharpening → local export copy/release → acquire in viewer → viewer composition → viewer WSI.
No deliberate one-game-frame delay and no processed return crossing. There is an additional local
5080 image copy and interprocess scheduling overhead. At 2560×1440 a four-byte export is about
14.1 MiB (eight-byte about 28.1 MiB), three buffers about 42.2/84.4 MiB before allocation rounding,
plus private processing/network/staging resources. Do not label this zero-copy end to end.

No measured latency number is claimed. Triple buffering here bounds ownership, not a FIFO promise;
latest wins upstream and a slow reader drops frames. Frame age can still grow if the viewer queues
work or waits for its display. The viewer's stereo processing/reprojection and display rate are its
own additional latency. SYNC_FD acquire permits waiting on GPU readiness rather than CPU waiting for
the model; producer-side release polling affects buffer reuse, not the current viewer's acquire.

Measure per-frame IDs and host monotonic times at source present, enqueue/take, publish, consumer
receive and consumer submit; measure GPU timestamps for copy-out, upload, network, composition,
export copy, consumer wait-to-first-read and viewer work. Correlate each device's clock to the host
with calibrated timestamps when available, including maximum deviation. Never subtract unrelated
GPU timestamp domains. Actual end-to-end display latency needs presentation timing plus optical
measurement where possible; source_present_ns alone excludes earlier input/rendering.

Compare model off, existing delayed-return fallback, current second-GPU WSI when possible, and
consumer mode, with identical game settings/model/pass scale. Report p50/p95/p99 frame age, presented
game rate and export/viewer rate separately, drop counts by cause, memory, CPU time, and GPU copy/model
times. Include a slow and a killed viewer: source-window present intervals must have no consumer-wait
spikes. Use existing benchmark/recording tools; keep desktop 2560×1440, 288 Hz, VRR/HDR unchanged,
set the game's own resolution, record HDR games with HDR on and inspect contact sheets. A fast log
counter alone does not prove the picture, correct colour or matching frame IDs.

Single-GPU maintainer validation, after implementation:

1. CPU-only protocol and lifecycle tests: exact lengths/endian/offsets, malformed/truncated ancillary
   data, unknown versions, FD count/sequence mismatch, duplicate/stale releases, generation rollover,
   EAGAIN, authentication, FD leaks and resource ceilings. Drive a deterministic state model, not sleeps.
2. Lavapipe GPU tests under Khronos validation, `VK_DRIVER_FILES` explicitly selecting lavapipe and
   `--test-threads=1`. Real images/commands/fences, not handle stand-ins; capability absence is reported
   as a skip, never counted as a successful interop test. Run existing composition/namespace/smoke checks.
3. Explicit manual NVIDIA integration test with a standalone source/consumer on the same card, two
   independent processes and logical devices, layer disabled in the consumer. This is a dedicated
   interop test, not running the layer's lavapipe-only GPU suite on NVIDIA. Prove actual imports,
   sync, layout/ownership, RGB patterns/IDs, SDR10/PQ colour, kill before acquire/during read/before
   release, device teardown, resize/HDR changes and bounded retained VRAM. Never cause a GPU reset on
   the active desktop to test device loss: fault-inject API failure or use an isolated rig.
4. Stand-in/same-card offload exercises staging and the offscreen path; force the “cannot present game
   surface” branch and prove no surface query is made by export. A same-card result establishes
   logical-device/process correctness only. Off-state command/resource counters and benchmark A/B
   must show no added GPU work and no measurable performance difference.

Only the reporter's 4090+5080 setup (or an equivalent two-card rig) can validate real one-way link
costs, GPU selection, isolated 5080 model/viewer contention, original 4090 surface presentability
with the 5080 refusing it, stereo application's rendering/HDR needs, and absence of an extra return
crossing. Record PCI topology, exact driver/kernel/compositor/WSI, UUIDs and settings. Inspect a
capture/recording from the viewer and the game's window, and correlate frame IDs with a known test
pattern. Architecture and profiling showing no return submit, no return staging/readback, and
per-GPU work must support the “one crossing” claim; same-device imported images alone do not prove it.

## Implementation slices, in dependency order

Estimates are changed/added Rust lines including focused tests, not promises. Each slice must pass
before the next; no implementation is authorized by this design-only task.

| Slice | Files and approximate size | Acceptance test |
|---|---|---|
| 1. Offline/source and capability gate | `crates/xtask/src/finished_frame_probe.rs`, xtask dispatch/Cargo manifests; ~200–350 lines. Promote rustix/ash as needed, record inspected reference revisions/licences. | Primary-source review resolves obs/PipeWire reuse choice. Probe exact OPAQUE_FD formats, UUIDs, binary SYNC_FD both ways and real two-process image/sync exchange on NVIDIA. Unsupported devices produce a useful refusal; no claim based only on extension names. Register task self-test in `.github/workflows/check.yml`. |
| 2. Common image-based final processing | `crates/layer/src/device.rs`, `capture.rs`, `composition/gpu.rs`, `preupscale/native_post.rs`, `sharpen.rs`, new `finished_frame.rs` if useful; ~600–1000 lines. | Existing WSI output unchanged with feature off; real-image GPU comparison of the extracted path against current composition/HUD/sharpening in SDR and supported HDR. All validation clean, default pre-upscaler path unchanged. Review preserved semaphore consumption and resource lifetime. |
| 3. Surface-independent second-device worker | `gpu2_present.rs`, `device.rs`, `preupscale/offload.rs`, `lib.rs`, `protocol/src/env.rs`; ~450–750 lines. | Keep a real game-side swapchain and original window; three-slot source staging, latest wins, no return image. Inject no 5080 surface support/no present queue and run through offscreen compute. Source submits and wait ownership remain valid. Only one owner takes the offload device; disable its local performance trial only in explicit export mode. |
| 4. Wire, authentication and lifecycle | New `crates/protocol/src/finished_frame.rs`, `private_dir.rs`, module exports and manifests; ~450–650 lines. No `ShmHeader` change needed for env-only v1. | CPU tests for every message/state/error, peer UID, private socket creation without umask changes, truncated SCM_RIGHTS, CLOEXEC/RAII, EAGAIN, stale generations and all allocation/queue caps. Use rustix and zerocopy; no raw ancillary replacement. |
| 5. Export allocator and synchronization | New `crates/layer/src/finished_frame_export.rs`, second-worker integration, shared binary-sync helper extracted from `composition/pace.rs`/`native_post.rs`; ~500–800 lines. | Three actual dedicated exported images; per-frame acquire/release round trip under validation. Consumer delayed/killed at each state never triggers reuse of held memory or a wait in a game hook. Resize and metadata changes work within two generations; exceed cap and export disables while game keeps presenting. |
| 6. Small example consumer | New unshipped `crates/frame-consumer-example/{Cargo.toml,src/main.rs}`, workspace entry; ~350–600 lines plus tests. Reuse ash, protocol, rustix and cached `x11rb 0.13.2` (MIT/Apache-2.0) for an X11 example surface; no bespoke X protocol. | `--socket` and `--gpu` select/match device; import and acquire, sample/copy to a private viewer image, release shared frame after GPU access, present on its own surface. `--headless` checksum/ID mode and `--hold-ms`/exit hooks exercise lifecycle without WSI. Display frame ID/format/colour-space diagnostics outside frame pixels. Unsupported own-surface presentation fails the example only, not producer export. Example is mono; stereo integration remains the reporter's. |
| 7. Integration, documentation and measurement | `crates/xtask` probe/self-tests, CI workflow, `docs/USER_GUIDE.md`, `docs/README.md`, this design and later release CHANGELOG; ~200–350 lines plus evidence. Optional future GUI/SHM status is separate. | Correct format/HDR/resize and crash matrix on single card; reporter two-card capture and before/after performance evidence; package licences and cargo-deny, fmt, namespace, install and smoke checks. Add the environment-table row. If future settings/status append SHM fields, bump SHM_VERSION and offset assertions; never reuse the existing second-GPU-present flag. |

The example should release the shared image after rendering into a private result, before waiting
for its own WSI pacing. Its general shader route must handle the negotiated format/colour space;
it can initially restrict HELLO to SDR while the headless path verifies raw HDR patterns. Do not
advertise unsupported HDR display by merely setting metadata. New dependencies must follow normal
licence/cooldown checks; if a needed feature/source is unavailable, stop and name that dependency.
No source reuse from unverified GPL reference files is assumed in these estimates.

## Reporter questions, separate from engineering decisions

These answers change interoperability scope; they are not permission questions for ordinary code:

1. What viewer/project and Vulkan integration already exist? Can it accept a small Vulkan FD
   interface, or does it already consume PipeWire DMA-BUF with explicit sync? A working standard
   input favors adopting PipeWire instead of this private wire contract.
2. What exact NVIDIA driver, kernel, compositor, session type (Wayland/X11/Xwayland), container
   boundary and GPU topology are in use? Can both processes see the same 5080 device/driver UUIDs
   and connect to a same-user runtime socket? Is its *own* viewer surface presentable on the 5080?
3. Is showing the untouched game on the 4090 window while the processed result appears only in
   the viewer acceptable, including before attach/after disconnect? A processed 4090 mirror adds
   a return crossing and must be an explicit separate tradeoff.
4. Which pixel formats/HDR colour spaces and maximum extents must the viewer accept? Is mono
   colour sufficient for its 2D/stereo composition, or does it require paired eyes, pose timestamps,
   depth or motion? Those additions need a separate interface, not invented metadata.
5. What maximum frame age/drop behavior is useful, and can it test resize, consumer kill and the
   5080's refusal of the game's surface with correlated recordings? Does it require reconnect after
   a broken client without restarting the game, beyond the conservative bounded v1 allowance?

Decisions we can take ourselves: off by default; no surface dependency; preserve target/lease
ownership; one consumer/stream; original game window; fixed bounds and drop policy; same-device
UUID/driver matching; explicit binary synchronization; no timeout reuse; honest format metadata;
independent generations; one local export copy; use established crates; no changes to upstream
applications or desktop display mode. Do not block those decisions on reporter preferences.

## Work performed and limits

Created only this design file. Read AGENTS.md, PHASE1.md, relevant ARCHITECTURE.md/LESSONS.md sections,
SECOND_GPU_PRESENT_DESIGN.md, the requested Ring/Second/SecondSide/Virtual/presenter code,
`gpu2_*` hooks, header fields and SYNC_FD export; followed relevant capture/offload/format/private-dir
code. Searched local reference files and read installed SPA metadata, Wayland XML, package licence
metadata and cached crate APIs/licences. Ran read-only git status/revision checks, text/line searches,
and the two Vulkan information queries described above. Final checks are whitespace/diff and scope
inspection; no build, dependency resolution, GPU test, benchmark, game, consumer, commit or GitHub
post was run. No native-tool fetch was needed because no code was built.

Not verified: current upstream obs-vkcapture/Looking Glass behavior or exact licences; current
gamescope/PipeWire implementation details beyond inspected local interfaces; current NVIDIA primary
driver documentation; NVIDIA modifier, OPAQUE_FD image, SYNC_FD or external timeline support; real
cross-process memory lifetime/barrier behavior; 5080/4090 performance, HDR/stereo appearance, resize,
crash safety or latency. These are explicit implementation/test gates, not completed checks.

## Fifteen-line summary

1. Export the finished image on the selected model GPU, independently of the game's surface.
2. Keep the game's real swapchain on the 4090 and show its original game frame there.
3. Cross from 4090 to 5080 once; never copy the processed result back.
4. Reuse the existing model, composition, sharpening and latest-frame staging machinery.
5. Provisionally use a small Vulkan FD contract; reassess standard PipeWire integration first.
6. Match deviceUUID and driverUUID and probe exact memory and semaphore capabilities.
7. Producer allocates three dedicated OPAQUE_FD images on the 5080.
8. FRAME carries source frame ID, generation, timing and explicit acquire synchronization.
9. CONFIG carries exact extent, format, colour space, image tuple and HDR metadata.
10. RELEASE covers final consumer GPU use and external image ownership transfer.
11. Slow consumers cause drops; unreleased images are never overwritten on timeout or EOF.
12. Resize and HDR changes create generations within a fixed memory/retirement ceiling.
13. Export is opt-in; off adds no GPU work, listener, thread or external-image allocation.
14. Only the reporter's two-card rig can prove the requested topology and one-way performance.
15. Network research, current NVIDIA support and actual interop/latency remain unverified.
