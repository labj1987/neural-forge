//! GPU dispatch of `shaders/compose.comp`: the composition of every frame the after-the-upscaler
//! path presents (`capture::run`). The shader is the hand-translated GPU twin of the clean-room
//! colour math in `color.rs`.
//!
//! Three storage images bound as inputs (`u_original`, `u_proxy`, `u_model_answer`)
//! and one as output (`u_output`), all `R8G8B8A8_UNORM` (the 8-bit proxy formats). When the
//! model saw the full frame, `u_original` and `u_proxy` are the same image and the shader
//! encodes the proxy itself; when it ran below the frame's size, `u_proxy` is the small
//! encoded proxy, enlarged.
//!
//! [`GpuCompose::present_temporal_delta_async`] is the one path: double-buffered (`async_slots`,
//! 2 of them) so the CPU never has to block on *this* frame's own compute work -- it submits with
//! a signal semaphore and returns immediately, leaving `capture::run`/`device.rs` to chain that
//! semaphore into the real present call's own wait list (a GPU-side dependency, not a CPU one) so
//! the presentation engine -- not our code -- is what actually waits for the compute work to
//! finish before the frame goes on screen. The only CPU wait this introduces is on a slot's *own*
//! fence, immediately before that same slot is reused two dispatches later -- by then the GPU has
//! almost always long since finished, so that wait is normally instant. See its own doc comment
//! for the full reasoning, including why this needed real thought about semaphore reuse safety,
//! not just "make it not block."

use ash::vk;

const SPV: &[u8] = include_bytes!("../../shaders/compose.spv");
const HDR_SPV: &[u8] = include_bytes!("../../shaders/compose_hdr.spv");
const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
const ASYNC_SLOTS: usize = 2;

/// The live composition settings the async present path needs, plus whether the
/// capture leg actually encoded the proxy for this answer (which decides the mode --
/// see `compose.comp`). Grouped so threading them does not add four positional
/// parameters to every function between `capture::run` and the dispatch.
#[derive(Clone, Copy)]
pub struct ComposeParams {
    pub colour_strength: f32,
    pub transfer_strength: f32,
    pub max_ratio: f32,
    /// `compose.comp`'s ghost guard strength (mode 2 only). 0 leaves the ratio per pixel.
    pub ghost_guard: f32,
    /// Comparison view: see `compose.comp`'s `compare_*` push constants.
    pub compare: Compare,
    /// `compose.comp`'s colour trust and ratio smoothing (mode 2).
    pub colour_trust: f32,
    pub ratio_smooth: f32,
    /// `compose.comp`'s transfer mode (0 classic, 1 matched residual, 2 native + edit); only
    /// differs from classic when `model_small`.
    pub transfer: u32,
    /// Set by `present_temporal_delta_async`: the proxy input holds the small proxy scaled up.
    pub model_small: bool,
    /// The white point the proxy encode divided by.
    pub white_point: f32,
    /// See `compose.comp`'s own `debug_view` push constant doc comment.
    pub debug_view: u32,
    /// View 5 only: see `ShmHeader::debug_scale_bits`.
    pub debug_scale: f32,
    /// True when the proxy that produced this answer went through
    /// [`crate::composition::encode_pass`]. False means the proxy is a bit-identical
    /// copy of the frame and the ratio transfer would self-cancel on it.
    pub proxy_encoded: bool,
    /// The curve the proxy encode used (`neural_forge_protocol::enums::reversible_mode`),
    /// which the composition reproduces wherever it rebuilds the frame's proxy.
    pub reversible_mode: u32,
    /// `Some(transfer)`: the frames are raw 10-bit words, HDR10 (`proxy_format::PQ10_*`) or 10-bit SDR
    /// (`SDR10_*`), the answer is the network's 8-bit answer to their 8-bit picture, and `shaders/compose_hdr.comp`
    /// composes instead of `compose.comp` (`crate::hdr_present`). Only full-size answers; none of the settings above
    /// apply to it.
    pub pq10: Option<crate::hdr_present::Transfer>,
}

/// The comparison view, straight from the header.
#[derive(Clone, Copy, Default)]
pub struct Compare {
    pub mode: u32,
    pub split: f32,
    pub zoom: f32,
    pub swap: u32,
}

#[repr(C)]
struct PushConstants {
    colour_strength: f32,
    transfer_strength: f32,
    max_ratio: f32,
    /// Matches `compose.comp`'s own `params.bgr_order` field exactly (same offset,
    /// same 4-byte size as the `f32`s above it -- no padding to worry about).
    bgr_order: u32,
    /// Matches `compose.comp`'s own `params.mode`: 2 selects the ratio transfer on the encoded
    /// proxy (`UpgradeToneMap`), 1 (or any other value) the guarded-additive formula the async
    /// held-answer path needs when the proxy is not encoded -- see that shader's own doc comment on why.
    mode: u32,
    /// Matches `compose.comp`'s `params.ghost_guard` (mode 2 only).
    ghost_guard: f32,
    compare_mode: u32,
    compare_split: f32,
    compare_zoom: f32,
    compare_swap: u32,
    colour_trust: f32,
    ratio_smooth: f32,
    transfer: u32,
    model_small: u32,
    white_point: f32,
    debug_view: u32,
    debug_scale: f32,
    /// Matches `compose.comp`'s `params.reversible_mode`: the encode's curve.
    reversible_mode: u32,
    /// The small proxy's own size while `model_small` (0 otherwise): `compose.comp`'s ghost guard reduces and
    /// enlarges the current frame the same way to compare it with the proxy input.
    proxy_width: u32,
    proxy_height: u32,
    /// The capture's reduction ran in linear light (an `*_SRGB` swapchain, [`GpuCompose::set_capture_srgb`]).
    proxy_srgb: u32,
}

/// `compose_hdr.comp`'s `Params` block, field for field: pushed through `compose.comp`'s pipeline layout
/// (its range covers these 16 bytes).
#[repr(C)]
struct HdrPushConstants {
    reference_nits: f32,
    /// 1 for `A2R10G10B10` (blue in bits 0-9).
    b_low: u32,
    /// `crate::hdr_present::KEEP_CLAMPED`.
    flags: u32,
    /// `crate::hdr_present::Transfer::code`.
    transfer: u32,
}

const _: () = assert!(std::mem::size_of::<HdrPushConstants>() <= std::mem::size_of::<PushConstants>());

struct Image {
    image: vk::Image,
    view: vk::ImageView,
    memory: vk::DeviceMemory,
}

impl Image {
    unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: forwarded from this function's own contract (device-destruction
        // time, or a same-size-class rebuild with no in-flight GPU work referencing
        // these handles -- every caller only ever calls this after a completed
        // `wait_for_fences` on the fence that guards this specific set of resources).
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

fn find_memory_type(props: &vk::PhysicalDeviceMemoryProperties, type_bits: u32, wanted: vk::MemoryPropertyFlags) -> Option<u32> {
    (0..props.memory_type_count).find(|&i| (type_bits & (1 << i)) != 0 && props.memory_types[i as usize].property_flags.contains(wanted))
}

fn create_storage_image(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    width: u32,
    height: u32,
    usage: vk::ImageUsageFlags,
) -> Option<Image> {
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(FORMAT)
        .extent(vk::Extent3D { width, height, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage | vk::ImageUsageFlags::STORAGE)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // SAFETY: `info` is a valid `VkImageCreateInfo`.
    let image = unsafe { device.create_image(&info, None) }.ok()?;
    // SAFETY: `image` was just created, no memory bound yet.
    let reqs = unsafe { device.get_image_memory_requirements(image) };
    let Some(type_index) = find_memory_type(mem_props, reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        .or_else(|| find_memory_type(mem_props, reqs.memory_type_bits, vk::MemoryPropertyFlags::empty()))
    else {
        // SAFETY: `image` has no memory bound; nothing else references it.
        unsafe { device.destroy_image(image, None) };
        return None;
    };
    let alloc = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(type_index);
    // SAFETY: `alloc` is valid; `type_index` satisfies `reqs`.
    let memory = match unsafe { device.allocate_memory(&alloc, None) } {
        Ok(m) => m,
        Err(_) => {
            // SAFETY: `image` has no memory bound.
            unsafe { device.destroy_image(image, None) };
            return None;
        }
    };
    // SAFETY: `image`/`memory` were each just created, sized/typed for each other.
    if unsafe { device.bind_image_memory(image, memory, 0) }.is_err() {
        // SAFETY: neither is aliased anywhere else yet.
        unsafe {
            device.free_memory(memory, None);
            device.destroy_image(image, None);
        }
        return None;
    }
    let view_info = vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(FORMAT).subresource_range(
        vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).base_mip_level(0).level_count(1).base_array_layer(0).layer_count(1),
    );
    // SAFETY: `image` is bound to memory; `view_info` matches it.
    let view = match unsafe { device.create_image_view(&view_info, None) } {
        Ok(v) => v,
        Err(_) => {
            // SAFETY: nothing else references `image`/`memory` yet.
            unsafe {
                device.free_memory(memory, None);
                device.destroy_image(image, None);
            }
            return None;
        }
    };
    Some(Image { image, view, memory })
}

fn image_copy_region(width: u32, height: u32, offset: u64) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(offset)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(0).base_array_layer(0).layer_count(1))
        .image_offset(vk::Offset3D::default())
        .image_extent(vk::Extent3D { width, height, depth: 1 })
}

fn full_subresource() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).base_mip_level(0).level_count(1).base_array_layer(0).layer_count(1)
}

fn image_barrier(image: vk::Image, old: vk::ImageLayout, new: vk::ImageLayout, src: vk::AccessFlags, dst: vk::AccessFlags) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(full_subresource())
        .src_access_mask(src)
        .dst_access_mask(dst)
}

/// Where [`GpuCompose::present_temporal_delta_async`] takes the answer pair from.
#[derive(Clone, Copy)]
pub enum ComposeInputs<'a> {
    /// CPU copies: the frame the model was shown (`base`), its answer, and optionally the small
    /// proxy (the model ran below the frame's size) and the held frame (frame hold). Uploaded
    /// through the slot's staging buffer.
    Cpu { base: &'a [u8], answer: &'a [u8], proxy_small: Option<&'a [u8]>, held_original: Option<&'a [u8]> },
    /// The zero-copy pair already on the GPU (see [`ZeroCopy`]). `fresh` is the present that
    /// received this answer: it copies the capture target and the imported answer region into
    /// `gen_base`/`gen_answer` first. Every other present of the same generation (a carried
    /// frame, the other async slot) reads `gen_*` only. Full-size answers only.
    Gpu { fresh: bool },
    /// The delayed present of the model on a second GPU (`preupscale::offload`): the answer in the answer region is the
    /// previous present's frame, whose proxy and full frame [`GpuCompose::keep_delayed`] kept in its pair `parity`. The
    /// composition works on that frame, not the live image, and its result replaces the live image: each frame is
    /// shown one present late, exactly as it would have been shown without the delay. Full-size answers only.
    ///
    /// `gate`: the answer is not in yet, but the other device has submitted the frame's work: the sync fd of that
    /// submission (`super::pace::Submitted`). It is imported into a semaphore of this device and the compose's
    /// submission waits for it on the GPU. The fd is consumed, whatever the outcome. Where the import is refused,
    /// the compose waits for the relay to resolve the frame instead, and composes only a good answer ([`Gate`]).
    Delayed { parity: usize, gate: Option<Gate> },
}

/// The other device's sync fd a delayed present's compose or send waits for on the GPU, and what to wait for instead
/// when this device cannot: the relay's resolution of frame `token` (`super::pace::Pacer::wait_resolved`), until
/// `until`.
#[derive(Clone, Copy, Debug)]
pub struct Gate {
    pub fd: std::os::fd::RawFd,
    pub token: u64,
    pub until: std::time::Instant,
}

/// What a compose or a send does with its [`Gate`] ([`Paced::take_gate`]).
#[cfg(target_arch = "x86_64")]
enum Gated {
    /// Imported: the submission waits on this semaphore.
    Wait(vk::Semaphore),
    /// Not imported (none can be here, or the import was refused): the relay's resolution of the frame, waited for
    /// on this thread (`Some(true)`: the answer is in and fits).
    Resolved(Option<bool>),
}

/// `compose_hdr.comp`'s pipeline over `layout` (compose.comp's).
///
/// # Safety
/// `device` is live; `layout` is compose.comp's pipeline layout.
unsafe fn hdr_compute_pipeline(device: &ash::Device, layout: vk::PipelineLayout) -> Option<vk::Pipeline> {
    let code = ash::util::read_spv(&mut std::io::Cursor::new(HDR_SPV)).ok()?;
    // SAFETY: valid SPIR-V (compose_hdr.spv, from shaders/compose_hdr.comp, checked by spirv-val).
    let module = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }.ok()?;
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
    let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    // SAFETY: `module` and `layout` outlive the call.
    let pipeline = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), std::slice::from_ref(&info), None) };
    // SAFETY: only needed for creation, which returned.
    unsafe { device.destroy_shader_module(module, None) };
    pipeline.ok().and_then(|p| p.first().copied())
}

/// A plain device-local buffer.
struct DeviceBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

impl DeviceBuffer {
    fn new(device: &ash::Device, mem_props: &vk::PhysicalDeviceMemoryProperties, bytes: u64) -> Option<Self> {
        let info = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `info` is valid.
        let buffer = unsafe { device.create_buffer(&info, None) }.ok()?;
        // SAFETY: `buffer` was just created, not yet bound to memory.
        let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let Some(type_index) = find_memory_type(mem_props, reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .or_else(|| find_memory_type(mem_props, reqs.memory_type_bits, vk::MemoryPropertyFlags::empty()))
        else {
            // SAFETY: `buffer` has no memory bound.
            unsafe { device.destroy_buffer(buffer, None) };
            return None;
        };
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(type_index);
        // SAFETY: `alloc` is valid; `type_index` satisfies `reqs`.
        let Ok(memory) = (unsafe { device.allocate_memory(&alloc, None) }) else {
            // SAFETY: `buffer` has no memory bound.
            unsafe { device.destroy_buffer(buffer, None) };
            return None;
        };
        // SAFETY: `buffer`/`memory` were each just created, sized/typed for each other.
        if unsafe { device.bind_buffer_memory(buffer, memory, 0) }.is_err() {
            // SAFETY: neither is aliased anywhere else yet.
            unsafe {
                device.free_memory(memory, None);
                device.destroy_buffer(buffer, None);
            }
            return None;
        }
        Some(Self { buffer, memory })
    }

    /// # Safety
    /// No GPU work referencing the buffer may still be in flight.
    unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: forwarded from this function's own contract.
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// Device-local capture and generation buffers. The pair also fits odd model rasters rounded up.
struct ZeroCopyFrames {
    frame_bytes: u64,
    pair_bytes: u64,
    /// Written by `capture::DirectCapture` in the same submission as the proxy region: the
    /// full frame, or the encoded model raster in its prefix when scaled. Kept
    /// on the GPU instead of copied out to the CPU.
    capture_target: DeviceBuffer,
    /// The current generation's base and answer, copied from `capture_target` and the imported
    /// answer region by the present that received it. Everything after that reads these, so
    /// nothing depends on how long the proxy/answer regions stay untouched.
    gen_base: DeviceBuffer,
    gen_answer: DeviceBuffer,
}

/// The model server's slot-0 answer region, imported as device memory (`VK_EXT_external_memory_host`).
struct AnswerImport {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    bytes: u64,
    resident: Option<std::sync::Arc<crate::resident_frame::Buffer>>,
}

/// The synchronous present's zero-copy compose (`docs/EXTERNAL_MEMORY_HOST_DESIGN.md`): the
/// answer pair reaches the compose without the three per-frame CPU frame copies (capture
/// readback, answer readback, staging upload). Empty until `capture::run` asks for it.
#[derive(Default)]
struct ZeroCopy {
    frames: Option<ZeroCopyFrames>,
    answer_import: Option<AnswerImport>,
    /// A pointer/size the import already failed for, so it is not retried every present.
    failed_import: Option<(*mut u8, u64)>,
    /// The generation `gen_*` hold (0: none).
    generation: u64,
    /// The fence of the async slot whose submission read the answer region (the fresh copy),
    /// until it has been seen signaled. The model server, another process on another device, may only
    /// write the region again after that: see [`GpuCompose::wait_answer_region_reads`].
    answer_reader: Option<vk::Fence>,
    /// The queue the last zero-copy compose was submitted on. Queue order is what orders the
    /// capture target's and `gen_*`'s reads and writes; on a different queue every async slot is
    /// waited instead.
    last_queue: Option<vk::Queue>,
    /// The delayed present's kept frames ([`GpuCompose::keep_delayed`]).
    delayed: Option<Delayed>,
    /// The delayed present's relay and its sends ([`GpuCompose::ensure_paced`]).
    #[cfg(target_arch = "x86_64")]
    paced: Option<Paced>,
    /// The relay ended, or its resources could not be made: not tried again on this compose.
    #[cfg(target_arch = "x86_64")]
    paced_dead: bool,
}

/// The delayed present with the relay (`super::pace`): each pair's copy of its frame into the proxy region, and
/// the relay that waits for those copies and lets the other GPU run the frames.
#[cfg(target_arch = "x86_64")]
struct Paced {
    cmd: [vk::CommandBuffer; 2],
    fence: [vk::Fence; 2],
    armed: [bool; 2],
    pacer: super::pace::Pacer,
    /// The number of the frame sent last.
    sent: u64,
    /// The semaphores the other device's sync fds are imported into, on a device with
    /// `VK_KHR_external_semaphore_fd`.
    sync: Option<SyncFd>,
    /// This device refused an import: no compose or send waits on the GPU again on this compose ([`Self::take_gate`]).
    refused: bool,
}

#[cfg(test)]
thread_local! {
    /// The next this many sync-fd imports on this thread are refused, as a driver may refuse one.
    pub(crate) static REFUSE_IMPORTS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Binary semaphores of this device that take the other device's sync fds as temporary payloads: one per async slot
/// for the compose that waits for an answer on the GPU, one per pair for the send that waits for the server to be
/// done with the proxy region. A payload is consumed by the submission that waits on it.
#[cfg(target_arch = "x86_64")]
struct SyncFd {
    api: ash::khr::external_semaphore_fd::Device,
    compose: [vk::Semaphore; ASYNC_SLOTS],
    send: [vk::Semaphore; 2],
}

#[cfg(target_arch = "x86_64")]
impl SyncFd {
    /// Imports sync fd `fd` into `semaphore` as its temporary payload. The fd is consumed: by the import, or closed
    /// here when the import is refused (`false`).
    fn import(&self, semaphore: vk::Semaphore, fd: std::os::fd::RawFd) -> bool {
        let info = vk::ImportSemaphoreFdInfoKHR::default()
            .semaphore(semaphore)
            .flags(vk::SemaphoreImportFlags::TEMPORARY)
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
            .fd(fd);
        #[cfg(test)]
        if REFUSE_IMPORTS.with(|r| r.get() > 0 && (r.set(r.get() - 1), true).1) {
            // SAFETY: the caller's, handed over to this function.
            unsafe { libc::close(fd) };
            return false;
        }
        // SAFETY: a semaphore of this device with no pending operation (its last wait's submission was waited for);
        // `fd` is a sync fd the caller owns.
        let imported = unsafe { self.api.import_semaphore_fd(&info) }.is_ok();
        if !imported {
            // SAFETY: still the caller's, and handed over to this function.
            unsafe { libc::close(fd) };
        }
        imported
    }
}

#[cfg(target_arch = "x86_64")]
impl Paced {
    /// Imports `gate` into the semaphore `pick` names, for a submission to wait on; or, where this compose has no
    /// semaphores or this device refused an import (the first refusal is logged and ends the gating for this compose:
    /// [`GpuCompose::can_gate`] is false from then on), waits for the relay to resolve the frame. The fd is consumed.
    fn take_gate(&mut self, pick: impl FnOnce(&SyncFd) -> vk::Semaphore, gate: Gate) -> Gated {
        match self.sync.as_ref().filter(|_| !self.refused) {
            Some(sync) => {
                let semaphore = pick(sync);
                if sync.import(semaphore, gate.fd) {
                    return Gated::Wait(semaphore);
                }
                self.refused = true;
                crate::log!(
                    "[offload] this GPU refused the other GPU's sync fd: the presents wait for the answers on the game's thread from here (no more waits on the GPU)"
                );
            }
            // SAFETY: the caller's fd, handed over and not imported.
            None => unsafe {
                libc::close(gate.fd);
            },
        }
        Gated::Resolved(self.pacer.wait_resolved(gate.token, gate.until))
    }

    /// Replaces `semaphore` (one of [`SyncFd`]'s) with a new one, after a submission that was to wait on its imported
    /// payload failed: the payload is never consumed, and the next import needs a semaphore with none. Where a new one
    /// cannot be made, the gating ends for this compose.
    ///
    /// # Safety
    /// No submission that was made waits on `semaphore` (the one that was to failed).
    unsafe fn renew(&mut self, device: &ash::Device, semaphore: vk::Semaphore) {
        let Some(sync) = self.sync.as_mut() else { return };
        let Some(at) = sync.compose.iter_mut().chain(sync.send.iter_mut()).find(|s| **s == semaphore) else { return };
        // SAFETY: the contract: nothing pending uses it.
        unsafe { device.destroy_semaphore(*at, None) };
        // SAFETY: a plain creation on the live device.
        *at = unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }.unwrap_or_default();
        if *at == vk::Semaphore::null() {
            self.refused = true;
        }
    }

    /// # Safety
    /// The relay has ended and every send was waited.
    unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: the contract; the command buffers go with the compose's pool (or are freed by the caller).
        unsafe {
            for f in self.fence {
                device.destroy_fence(f, None);
            }
            if let Some(sync) = &self.sync {
                for s in sync.compose.iter().chain(&sync.send) {
                    device.destroy_semaphore(*s, None);
                }
            }
        }
    }
}

/// Two presents' frames for the delayed present ([`ComposeInputs::Delayed`]): each one's full frame (read off the
/// swapchain image before anything is composed into it) and the proxy the model was shown (the capture target), kept
/// until the next present composes its answer or shows the frame as it was ([`GpuCompose::show_kept`]).
struct Delayed {
    frame_bytes: u64,
    raw: [DeviceBuffer; 2],
    /// The proxies, made the first time a frame is kept with its proxy (a raw keep needs none).
    base: Option<[DeviceBuffer; 2]>,
    /// Each pair's keep, then the show of a kept frame (index 2).
    cmd: [vk::CommandBuffer; 3],
    fence: [vk::Fence; 3],
    /// Which of them were submitted and not yet seen waited (their fence armed).
    armed: [bool; 3],
    /// A pair holds a kept frame, and with it the proxy that frame was sent as.
    kept: [bool; 2],
    kept_proxy: [bool; 2],
}

impl Delayed {
    /// # Safety
    /// Nothing submitted may still use them.
    unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: forwarded; the command buffers go with the compose's pool.
        unsafe {
            for b in self.raw.iter().chain(self.base.iter().flatten()) {
                b.destroy(device);
            }
            for f in self.fence {
                device.destroy_fence(f, None);
            }
            // The command buffers go with the compose's pool.
        }
    }
}

struct Sized_ {
    width: u32,
    height: u32,
    original: Image,
    model_answer: Image,
    // The game frame that produced `model_answer`; used to carry its enhancement
    // delta onto newer game frames.
    proxy: Image,
    output: Image,
    staging_buffer: vk::Buffer,
    staging_memory: vk::DeviceMemory,
    staging_ptr: *mut u8,
    staging_capacity: vk::DeviceSize,
    // A device-local copy of the most recent raw model frame.  Re-presenting a
    // held answer must not re-upload 4K pixels from the CPU every swapchain present.
    cached_buffer: vk::Buffer,
    cached_memory: vk::DeviceMemory,
    current_buffer: vk::Buffer,
    current_memory: vk::DeviceMemory,
}

/// One independent, fully self-contained resource set: its own images/staging buffer
/// (sized on first use, rebuilt on resize), descriptor set, command buffer, and fence.
/// The sync path uses exactly one of these; the async path uses [`ASYNC_SLOTS`] of
/// them, alternating (see [`AsyncSlot`]); presentation semaphores follow images.
struct ComposeSlot {
    descriptor_set: vk::DescriptorSet,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    /// The fence will signal: it starts signaled, or a submission of this slot's went in after its
    /// last reset. A submit that fails after `vkResetFences` leaves it unsignaled with nothing to
    /// signal it, so every wait skips a slot without this.
    armed: bool,
    sized: Option<Sized_>,
    cached_generation: u64,
    /// `working_scale`'s compose-side scratch: an intermediate image at the answer's
    /// own (usually smaller) resolution, blitted up into `Sized_::model_answer`
    /// before the compute shader reads it -- the same `vkCmdBlitImage`/
    /// `VK_FILTER_LINEAR` mechanism `capture::ModelScratch` uses on the capture side,
    /// so the compute shader itself (and every image binding downstream of
    /// `model_answer`) is completely unaware scaling happened at all. Independent of
    /// `sized`'s own lifetime -- the answer's resolution and the output's resolution
    /// change on different triggers (a `working_scale` edit vs. a swapchain resize),
    /// so tying this to `ensure_sized`'s full rebuild would destroy/rebuild
    /// `original`/`proxy`/`output` for no reason whenever only one of them changes.
    /// `None` until the first scaled answer is ever composited on this slot.
    small_answer: Option<(Image, u32, u32)>,
    /// The small proxy the model was shown, when it ran below the frame's size: uploaded here and
    /// blitted up into `proxy`, the same way `small_answer` is into `model_answer`, so the
    /// shader can take the model's edit as `answer - proxy` at matching resolution (the transfer
    /// modes). Same lifetime rules as `small_answer`.
    small_proxy: Option<(Image, u32, u32)>,
}

impl ComposeSlot {
    fn new(device: &ash::Device, pool: vk::CommandPool, descriptor_pool: vk::DescriptorPool, descriptor_set_layout: vk::DescriptorSetLayout) -> Option<Self> {
        let alloc_info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(descriptor_pool).set_layouts(std::slice::from_ref(&descriptor_set_layout));
        // SAFETY: `descriptor_pool` was sized by the caller for this and every other slot.
        let descriptor_set = unsafe { device.allocate_descriptor_sets(&alloc_info) }.ok()?[0];
        let cmd_alloc_info = vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        // SAFETY: `pool` was created by the caller with `RESET_COMMAND_BUFFER`.
        let Ok(cmd) = (unsafe { crate::loader_data::allocate_commands(device, &cmd_alloc_info) }) else { return None };
        let cmd = cmd[0];
        let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        // SAFETY: starting signaled means this slot's first real use never blocks on a
        // fence nothing has submitted work against yet.
        let Ok(fence) = (unsafe { device.create_fence(&fence_info, None) }) else { return None };
        Some(Self { descriptor_set, cmd, fence, armed: true, sized: None, cached_generation: 0, small_answer: None, small_proxy: None })
    }

    /// The fence, when it will signal (see `armed`).
    fn armed_fence(&self) -> Option<vk::Fence> {
        self.armed.then_some(self.fence)
    }

    /// Resets the fence for a submission; nothing will signal it until [`Self::submit`] succeeds.
    fn reset(&mut self, device: &ash::Device) -> bool {
        self.armed = false;
        // SAFETY: callers wait for the fence (or know it was never submitted) before resetting it.
        unsafe { device.reset_fences(&[self.fence]) }.is_ok()
    }

    /// Submits `submit` with the slot's fence (after [`Self::reset`]).
    fn submit(&mut self, device: &ash::Device, queue: vk::Queue, submit: vk::SubmitInfo) -> bool {
        // SAFETY: the caller recorded and ended the buffers `submit` names; the fence is reset.
        let ok = crate::note_vk(device.handle(), unsafe { crate::shared_queue::submit(device, queue, &[submit], self.fence) }).is_ok();
        self.armed = ok;
        ok
    }
}

/// Waits (bounded) for every fence that will signal: an unsignaled fence nothing will signal is skipped
/// instead of timing out on it.
fn wait_armed(device: &ash::Device, fences: &[Option<vk::Fence>], site: &'static str) -> bool {
    let fences: Vec<vk::Fence> = fences.iter().flatten().copied().collect();
    if fences.is_empty() {
        return true;
    }
    if crate::resident_frame::shared(device.handle()) && crate::shared_queue::presenting() {
        // App work can wait on a timeline value signalled only after present
        // returns. A busy slot drops this frame; it must never wait here.
        return fences.into_iter().all(|f| unsafe { device.get_fence_status(f) } == Ok(true));
    }
    // SAFETY: the callers' own fences. Bounded: see `crate::FENCE_WAIT_TIMEOUT`.
    let wait = unsafe { device.wait_for_fences(&fences, true, crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64) };
    crate::note_fence_wait(device.handle(), wait, site).is_ok()
}

impl ComposeSlot {
    /// (Re)builds this slot's own images/staging buffer if `width`/`height` changed
    /// (or this is the first use). Never touches any *other* slot's resources.
    fn ensure_sized(&mut self, device: &ash::Device, mem_props: &vk::PhysicalDeviceMemoryProperties, width: u32, height: u32) -> bool {
        if let Some(s) = &self.sized {
            if s.width == width && s.height == height {
                return true;
            }
            // SAFETY: called only after this slot's own fence has been waited on
            // (every caller below does this before calling `ensure_sized`) -- never
            // while GPU work referencing these specific images might still be in
            // flight.
            unsafe {
                s.original.destroy(device);
                s.model_answer.destroy(device);
                s.proxy.destroy(device);
                s.output.destroy(device);
                device.destroy_buffer(s.staging_buffer, None);
                device.free_memory(s.staging_memory, None);
                device.destroy_buffer(s.cached_buffer, None);
                device.free_memory(s.cached_memory, None);
                device.destroy_buffer(s.current_buffer, None);
                device.free_memory(s.current_memory, None);
            }
            self.sized = None;
            self.cached_generation = 0;
        }

        let usage_in = vk::ImageUsageFlags::TRANSFER_DST;
        let usage_out = vk::ImageUsageFlags::TRANSFER_SRC;
        let images = [usage_in, usage_in, usage_in, usage_out].map(|usage| create_storage_image(device, mem_props, width, height, usage));
        if images.iter().any(Option::is_none) {
            // SAFETY: freshly created, never used by any submission.
            for image in images.iter().flatten() {
                unsafe { image.destroy(device) };
            }
            return false;
        }
        let [Some(original), Some(model_answer), Some(proxy), Some(output)] = images else { return false };
        // For the failure paths below, before the images are handed to `Sized_`.
        // SAFETY (at each call): the images are freshly created and unused.
        let release_images = || unsafe {
            original.destroy(device);
            model_answer.destroy(device);
            proxy.destroy(device);
            output.destroy(device);
        };

        let frame_bytes = u64::from(width) * u64::from(height) * 4;
        // Base (or the small proxy) + the model's answer, plus a held frame when frame hold is on.
        let staging_capacity = frame_bytes * 3;
        let buf_info = vk::BufferCreateInfo::default()
            .size(staging_capacity)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `buf_info` is valid.
        let Ok(staging_buffer) = (unsafe { device.create_buffer(&buf_info, None) }) else {
            release_images();
            return false;
        };
        // SAFETY: `staging_buffer` was just created, not yet bound to memory.
        let reqs = unsafe { device.get_buffer_memory_requirements(staging_buffer) };
        let Some(type_index) =
            find_memory_type(mem_props, reqs.memory_type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)
        else {
            // SAFETY: `staging_buffer` has no memory bound.
            unsafe { device.destroy_buffer(staging_buffer, None) };
            release_images();
            return false;
        };
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(type_index);
        // SAFETY: `alloc` is valid; `type_index` satisfies `reqs`.
        let Ok(staging_memory) = (unsafe { device.allocate_memory(&alloc, None) }) else {
            // SAFETY: same reasoning as above.
            unsafe { device.destroy_buffer(staging_buffer, None) };
            release_images();
            return false;
        };
        // SAFETY: `staging_buffer`/`staging_memory` were each just created, sized/typed
        // for each other.
        if unsafe { device.bind_buffer_memory(staging_buffer, staging_memory, 0) }.is_err() {
            // SAFETY: neither is aliased anywhere else.
            unsafe {
                device.free_memory(staging_memory, None);
                device.destroy_buffer(staging_buffer, None);
            }
            release_images();
            return false;
        }
        // SAFETY: `staging_memory` is `HOST_VISIBLE`; mapping the whole allocation is
        // always in bounds.
        let Ok(staging_ptr) = (unsafe { device.map_memory(staging_memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }) else {
            // SAFETY: same reasoning as above.
            unsafe {
                device.free_memory(staging_memory, None);
                device.destroy_buffer(staging_buffer, None);
            }
            release_images();
            return false;
        };

        // Keep the held raw model frame in device-local memory.  The staging buffer
        // stays CPU-visible only for the infrequent model-answer update; regular
        // presents copy this cached buffer straight to the swapchain image.
        let cache_info = vk::BufferCreateInfo::default()
            .size(frame_bytes)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let Ok(cached_buffer) = (unsafe { device.create_buffer(&cache_info, None) }) else {
            unsafe {
                device.destroy_buffer(staging_buffer, None);
                device.free_memory(staging_memory, None);
                original.destroy(device);
                model_answer.destroy(device);
                proxy.destroy(device);
                output.destroy(device);
            }
            return false;
        };
        let cached_reqs = unsafe { device.get_buffer_memory_requirements(cached_buffer) };
        let Some(cached_type) = find_memory_type(mem_props, cached_reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .or_else(|| find_memory_type(mem_props, cached_reqs.memory_type_bits, vk::MemoryPropertyFlags::empty()))
        else {
            unsafe {
                device.destroy_buffer(cached_buffer, None);
                device.destroy_buffer(staging_buffer, None);
                device.free_memory(staging_memory, None);
                original.destroy(device);
                model_answer.destroy(device);
                proxy.destroy(device);
                output.destroy(device);
            }
            return false;
        };
        let cached_alloc = vk::MemoryAllocateInfo::default().allocation_size(cached_reqs.size).memory_type_index(cached_type);
        let Ok(cached_memory) = (unsafe { device.allocate_memory(&cached_alloc, None) }) else {
            unsafe {
                device.destroy_buffer(cached_buffer, None);
                device.destroy_buffer(staging_buffer, None);
                device.free_memory(staging_memory, None);
                original.destroy(device);
                model_answer.destroy(device);
                proxy.destroy(device);
                output.destroy(device);
            }
            return false;
        };
        if unsafe { device.bind_buffer_memory(cached_buffer, cached_memory, 0) }.is_err() {
            unsafe {
                device.free_memory(cached_memory, None);
                device.destroy_buffer(cached_buffer, None);
                device.destroy_buffer(staging_buffer, None);
                device.free_memory(staging_memory, None);
                original.destroy(device);
                model_answer.destroy(device);
                proxy.destroy(device);
                output.destroy(device);
            }
            return false;
        }

        let current_info = vk::BufferCreateInfo::default()
            .size(frame_bytes)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let current = (|| {
            let current_buffer = unsafe { device.create_buffer(&current_info, None) }.ok()?;
            let current_reqs = unsafe { device.get_buffer_memory_requirements(current_buffer) };
            let current_type = find_memory_type(mem_props, current_reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .or_else(|| find_memory_type(mem_props, current_reqs.memory_type_bits, vk::MemoryPropertyFlags::empty()));
            let current_memory = current_type.and_then(|current_type| {
                let current_alloc = vk::MemoryAllocateInfo::default().allocation_size(current_reqs.size).memory_type_index(current_type);
                unsafe { device.allocate_memory(&current_alloc, None) }.ok()
            });
            let Some(current_memory) = current_memory else {
                unsafe { device.destroy_buffer(current_buffer, None) };
                return None;
            };
            if unsafe { device.bind_buffer_memory(current_buffer, current_memory, 0) }.is_err() {
                unsafe {
                    device.free_memory(current_memory, None);
                    device.destroy_buffer(current_buffer, None)
                };
                return None;
            }
            Some((current_buffer, current_memory))
        })();
        let Some((current_buffer, current_memory)) = current else {
            // Everything built above is released too; nothing has used any of it yet.
            unsafe {
                device.destroy_buffer(cached_buffer, None);
                device.free_memory(cached_memory, None);
                device.destroy_buffer(staging_buffer, None);
                device.free_memory(staging_memory, None);
                original.destroy(device);
                model_answer.destroy(device);
                proxy.destroy(device);
                output.destroy(device);
            }
            return false;
        };

        let image_info = |view: vk::ImageView| vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL);
        let infos = [image_info(original.view), image_info(proxy.view), image_info(model_answer.view), image_info(output.view)];
        let writes: Vec<_> = (0..4u32)
            .map(|i| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.descriptor_set)
                    .dst_binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(std::slice::from_ref(&infos[i as usize]))
            })
            .collect();
        // SAFETY: `self.descriptor_set` was allocated for exactly this slot, matches
        // `writes`' layout (4 storage-image bindings); every image view is live for at
        // least as long as `self.sized` holds its owning `Image`.
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        let proxy_view = proxy.view;

        self.sized = Some(Sized_ {
            width,
            height,
            original,
            model_answer,
            proxy,
            output,
            staging_buffer,
            staging_memory,
            staging_ptr: staging_ptr.cast(),
            staging_capacity,
            cached_buffer,
            cached_memory,
            current_buffer,
            current_memory,
        });
        self.bind_small_proxy(device, proxy_view);
        true
    }

    /// Binding 4 (`u_proxy_small`): the small proxy's image while there is one, else `fallback` (the proxy's own
    /// view: the binding is always valid, and not read while the model runs at the frame's size). Called whenever
    /// either changes, with nothing of this slot pending.
    fn bind_small_proxy(&self, device: &ash::Device, fallback: vk::ImageView) {
        let view = self.small_proxy.as_ref().map_or(fallback, |(image, _, _)| image.view);
        let info = vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(std::slice::from_ref(&info));
        // SAFETY: this slot's own set, with a live view; no submission of the slot's is pending (its callers' contract).
        unsafe { device.update_descriptor_sets(std::slice::from_ref(&write), &[]) };
    }

    /// `working_scale`'s compose-side counterpart to `capture::CapturePipeline`'s own
    /// `ensure_model_scratch`-equivalent lazy build/rebuild -- see `small_answer`'s
    /// own doc comment on why this is a separate image with its own independent
    /// lifetime rather than folded into `ensure_sized`.
    /// Same as [`Self::ensure_small_answer`], for [`Self::small_proxy`].
    fn ensure_small_proxy(&mut self, device: &ash::Device, mem_props: &vk::PhysicalDeviceMemoryProperties, width: u32, height: u32) -> bool {
        if let Some((_, w, h)) = &self.small_proxy {
            if *w == width && *h == height {
                return true;
            }
        }
        let fallback = self.sized.as_ref().map(|s| s.proxy.view);
        if let Some((old, _, _)) = self.small_proxy.take() {
            // The binding leaves the image before it goes.
            if let Some(view) = fallback {
                self.bind_small_proxy(device, view);
            }
            // SAFETY: as in `ensure_small_answer`: only after this slot's fence was waited on.
            unsafe { old.destroy(device) };
        }
        let usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
        let Some(image) = create_storage_image(device, mem_props, width, height, usage) else { return false };
        self.small_proxy = Some((image, width, height));
        // Bound for the ghost guard, which reads it at its own size (the frame's images are sized before this).
        if let Some(view) = fallback {
            self.bind_small_proxy(device, view);
        }
        true
    }

    fn ensure_small_answer(&mut self, device: &ash::Device, mem_props: &vk::PhysicalDeviceMemoryProperties, width: u32, height: u32) -> bool {
        if let Some((_, w, h)) = &self.small_answer {
            if *w == width && *h == height {
                return true;
            }
        }
        if let Some((old, _, _)) = self.small_answer.take() {
            // SAFETY: called only after this slot's own fence has been waited on --
            // every caller of this method (`present_temporal_delta_async`) does so
            // before reaching this point, mirroring `ensure_sized`'s identical
            // reasoning -- never while GPU work referencing this image might still
            // be in flight.
            unsafe { old.destroy(device) };
        }
        let usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
        // Only `TRANSFER_DST`/`TRANSFER_SRC` are actually needed (this image is never
        // bound to the compute shader, only blitted from) -- `create_storage_image`
        // bakes `STORAGE` into every image it builds regardless, accepted here as a
        // harmless simplification rather than a second, near-identical image builder
        // just to drop one usage flag.
        let Some(image) = create_storage_image(device, mem_props, width, height, usage) else { return false };
        self.small_answer = Some((image, width, height));
        true
    }

    /// Records a lightweight temporal carry pass.  It reads the current swapchain
    /// image into device-local storage, applies the cached model delta, then writes
    /// the result back; no per-frame CPU readback or upload is involved.
    /// Despite the name (kept to avoid a bigger rename tonight -- see
    /// `ATTRIBUTION.md`/`docs/GHOSTING_PLAN.md`), this no longer carries a "delta" across
    /// frames: `compose.comp`'s `carry_delta` branch was deleted 2026-09-17 after
    /// reading DLSS5VKLayer's own resolve function (AGPL-3.0), which documents trying
    /// exactly that reprojection technique and measuring it a dead end. What this
    /// dispatches now is the same ratio-transfer `UpgradeToneMap` path
    /// `record_upload_and_compute` already used -- `s.proxy`/`s.model_answer` are
    /// still whatever the most recent answer pair is (held between round trips,
    /// updated only when `update_cache` is true, unchanged from before), and
    /// `s.original` is still read fresh off `target_image` every single call
    /// (unchanged from before) -- this function's real remaining value versus just
    /// calling `record_upload_and_compute` directly is the caching/device-local-copy
    /// performance structure below (upload only on a new generation, otherwise reuse
    /// `s.cached_buffer`), not any longer a different composition strategy.
    ///
    /// `answer_width`/`answer_height` are the model answer's *own* resolution --
    /// usually equal to `width`/`height`, but smaller when `working_scale` is active
    /// (see [`ComposeSlot::small_answer`]'s own doc comment). When they differ, the
    /// staging buffer's second half (uploaded at `answer_width*answer_height*4`
    /// bytes, not the full `frame_bytes`) goes into `self.small_answer` first, then a
    /// GPU blit (`VK_FILTER_LINEAR`) grows it up into `s.model_answer` -- after which
    /// the rest of this function, and the compute shader it dispatches, reads
    /// `s.model_answer` exactly as it always has, completely unaware scaling
    /// happened at all.
    ///
    /// `update_src` is `(base_buffer, base_offset, answer_buffer, answer_offset)`, where a
    /// full-size update reads the pair from: the staging buffer (`(staging, 0, staging,
    /// frame_bytes)`) for CPU inputs, `gen_base`/`gen_answer` for the zero-copy compose. The
    /// small proxy/answer uploads stay staging-only (CPU inputs only). `fresh_copy`, when
    /// `Some([(capture_target, gen_base), (imported_answer, gen_answer)])`, first copies the
    /// new zero-copy pair into `gen_*` (`frame_bytes` each).
    #[allow(clippy::too_many_arguments)]
    unsafe fn record_temporal_delta_into_image(
        &self,
        device: &ash::Device,
        pipeline: vk::Pipeline,
        pipeline_layout: vk::PipelineLayout,
        width: u32,
        height: u32,
        answer_width: u32,
        answer_height: u32,
        frame_bytes: u64,
        update_cache: bool,
        small_proxy: bool,
        original_from: Option<(vk::Buffer, u64)>,
        bgr_order: bool,
        target_image: vk::Image,
        compose: ComposeParams,
        update_src: (vk::Buffer, u64, vk::Buffer, u64),
        fresh_copy: Option<[(vk::Buffer, vk::Buffer); 2]>,
        timer: Option<&crate::gpu_timer::GpuTimer>,
        capture_srgb: bool,
    ) {
        let s = self.sized.as_ref().expect("caller already ensured this");
        let cached_before = self.cached_generation != 0;
        let scaled_answer = answer_width != width || answer_height != height;
        let (base_src, base_offset, answer_src, answer_offset) = update_src;
        unsafe {
            // Its `ALL_COMMANDS` first scope is also what orders the fresh copy below after every
            // earlier read of `gen_*` on this queue (the other slot's carried compose).
            let target_to_src = image_barrier(
                target_image,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_READ,
            );
            device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[target_to_src],
            );
            // The timed span starts here, after the barrier that waits for the queue's earlier
            // work (see `crate::gpu_timer`); the caller records the end. SAFETY: `self.cmd` is
            // recording outside a render pass, and the caller waited this slot's fence, so the
            // timer's previous submission is complete.
            if let Some(timer) = timer {
                timer.record_start(device, self.cmd);
            }
            device.cmd_copy_image_to_buffer(
                self.cmd,
                target_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                s.current_buffer,
                &[image_copy_region(width, height, 0)],
            );
            let current_ready = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(s.current_buffer)
                .offset(0)
                .size(frame_bytes);
            device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[current_ready],
                &[],
            );

            if let Some(copies) = fresh_copy {
                // The capture's own closing barrier made the capture target's write visible to
                // this read; submission made the model server's host writes to the answer region
                // visible. The barriers after the copies cover this slot's reads below and every
                // later submission's (the other slot's carried frames).
                for (i, (src, dst)) in copies.into_iter().enumerate() {
                    let bytes = if i == 1 || small_proxy { u64::from(answer_width) * u64::from(answer_height) * 4 } else { frame_bytes };
                    device.cmd_copy_buffer(self.cmd, src, dst, &[vk::BufferCopy::default().size(bytes)]);
                }
                let ready = copies.map(|(_, dst)| {
                    vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(dst)
                        .offset(0)
                        .size(vk::WHOLE_SIZE)
                });
                device.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &ready,
                    &[],
                );
            }

            if update_cache {
                let old = if cached_before { vk::ImageLayout::GENERAL } else { vk::ImageLayout::UNDEFINED };
                let to_dst = [
                    image_barrier(s.proxy.image, old, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::AccessFlags::SHADER_READ, vk::AccessFlags::TRANSFER_WRITE),
                    image_barrier(
                        s.model_answer.image,
                        old,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::AccessFlags::SHADER_READ,
                        vk::AccessFlags::TRANSFER_WRITE,
                    ),
                ];
                device.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_dst,
                );
                if small_proxy {
                    // The proxy the model was shown, at its own (smaller) size, is at the start of
                    // the staging buffer in place of the full frame: blit it up into `proxy` with
                    // the same filter the answer gets below, so `answer - proxy` is the model's
                    // edit and not the enlargement's blur.
                    let (sp, _, _) = self.small_proxy.as_ref().expect("caller already ensured this");
                    let sp_to_dst = image_barrier(
                        sp.image,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::TRANSFER_WRITE,
                    );
                    device.cmd_pipeline_barrier(
                        self.cmd,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[sp_to_dst],
                    );
                    device.cmd_copy_buffer_to_image(
                        self.cmd,
                        base_src,
                        sp.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[image_copy_region(answer_width, answer_height, base_offset)],
                    );
                    let sp_to_src = image_barrier(
                        sp.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                    );
                    device.cmd_pipeline_barrier(
                        self.cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[sp_to_src],
                    );
                    let blit = vk::ImageBlit::default()
                        .src_subresource(
                            vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(0).base_array_layer(0).layer_count(1),
                        )
                        .src_offsets([vk::Offset3D::default(), vk::Offset3D { x: answer_width as i32, y: answer_height as i32, z: 1 }])
                        .dst_subresource(
                            vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(0).base_array_layer(0).layer_count(1),
                        )
                        .dst_offsets([vk::Offset3D::default(), vk::Offset3D { x: width as i32, y: height as i32, z: 1 }]);
                    device.cmd_blit_image(
                        self.cmd,
                        sp.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        s.proxy.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[blit],
                        vk::Filter::LINEAR,
                    );
                    // The pass reads the small proxy itself too (binding 4, the ghost guard), on this and on the
                    // carried presents after it.
                    let sp_to_read = image_barrier(
                        sp.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::GENERAL,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::AccessFlags::SHADER_READ,
                    );
                    device.cmd_pipeline_barrier(
                        self.cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[sp_to_read],
                    );
                } else {
                    device.cmd_copy_buffer_to_image(
                        self.cmd,
                        base_src,
                        s.proxy.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[image_copy_region(width, height, base_offset)],
                    );
                }
                if scaled_answer {
                    // `self.small_answer` was already ensured sized to
                    // `(answer_width, answer_height)` by `present_temporal_delta_async`
                    // before this call -- required precondition, matching every other
                    // `self.sized.as_ref().expect(...)` in this file.
                    let (small, _, _) = self.small_answer.as_ref().expect("caller already ensured this");
                    let small_to_dst = image_barrier(
                        small.image,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::TRANSFER_WRITE,
                    );
                    device.cmd_pipeline_barrier(
                        self.cmd,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[small_to_dst],
                    );
                    device.cmd_copy_buffer_to_image(
                        self.cmd,
                        answer_src,
                        small.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[image_copy_region(answer_width, answer_height, answer_offset)],
                    );
                    let small_to_src = image_barrier(
                        small.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                    );
                    device.cmd_pipeline_barrier(
                        self.cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[small_to_src],
                    );
                    let blit = vk::ImageBlit::default()
                        .src_subresource(
                            vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(0).base_array_layer(0).layer_count(1),
                        )
                        .src_offsets([vk::Offset3D::default(), vk::Offset3D { x: answer_width as i32, y: answer_height as i32, z: 1 }])
                        .dst_subresource(
                            vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(0).base_array_layer(0).layer_count(1),
                        )
                        .dst_offsets([vk::Offset3D::default(), vk::Offset3D { x: width as i32, y: height as i32, z: 1 }]);
                    // `s.model_answer.image` was already transitioned to
                    // `TRANSFER_DST_OPTIMAL` in `to_dst` above -- the blit target here
                    // is the same layout the direct-copy branch below would have used.
                    device.cmd_blit_image(
                        self.cmd,
                        small.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        s.model_answer.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[blit],
                        vk::Filter::LINEAR,
                    );
                } else {
                    device.cmd_copy_buffer_to_image(
                        self.cmd,
                        answer_src,
                        s.model_answer.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[image_copy_region(width, height, answer_offset)],
                    );
                }
                let to_general = [
                    image_barrier(
                        s.proxy.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::GENERAL,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ),
                    image_barrier(
                        s.model_answer.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::GENERAL,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ),
                ];
                device.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_general,
                );
            }
            let current_old = if cached_before { vk::ImageLayout::GENERAL } else { vk::ImageLayout::UNDEFINED };
            let output_old = if cached_before { vk::ImageLayout::TRANSFER_SRC_OPTIMAL } else { vk::ImageLayout::UNDEFINED };
            let to_compute = [
                image_barrier(
                    s.original.image,
                    current_old,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_WRITE,
                ),
                image_barrier(s.output.image, output_old, vk::ImageLayout::GENERAL, vk::AccessFlags::TRANSFER_READ, vk::AccessFlags::SHADER_WRITE),
            ];
            // This batch prepares both the upload destination and the compute
            // output. SHADER_WRITE needs COMPUTE_SHADER in the destination scope.
            device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_compute,
            );
            // Frame hold: the composition works on the held frame (third staging segment) rather
            // than whatever the game has drawn since, and the result replaces the live image.
            // The delayed present: the kept frame the answer belongs to (`ComposeInputs::Delayed`).
            let (original_src, original_offset) = original_from.unwrap_or((s.current_buffer, 0));
            device.cmd_copy_buffer_to_image(
                self.cmd,
                original_src,
                s.original.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[image_copy_region(width, height, original_offset)],
            );
            let original_general = image_barrier(
                s.original.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
            );
            device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[original_general],
            );
            device.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            device.cmd_bind_descriptor_sets(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline_layout, 0, std::slice::from_ref(&self.descriptor_set), &[]);
            // Mode 2 when the capture leg encoded the proxy, mode 1 when it could not
            // (see `compose.comp`'s own comments on both). Mode 2 is the encoded-proxy
            // ratio transfer -- the formula upstream uses, which needs no motion mask
            // because only a dimensionless relighting factor is carried across the
            // round trip rather than spatially-fixed additive detail. Mode 1 remains
            // the fallback for devices where the proxy cannot be encoded, since
            // feeding an unencoded proxy to mode 2 would make its ratio identically
            // one (proxy == original) and discard the answer.
            //
            // The live settings are threaded now rather than hardcoded: mode 2 reads
            // transfer_strength as a power on the ratio and max_ratio as the guard, so
            // both genuinely decide the picture here.
            if let Some(transfer) = compose.pq10 {
                let push = HdrPushConstants {
                    reference_nits: transfer.reference_nits(),
                    b_low: u32::from(bgr_order),
                    flags: transfer.compose_flags(),
                    transfer: transfer.code(),
                };
                let push_bytes = std::slice::from_raw_parts(std::ptr::from_ref(&push).cast::<u8>(), std::mem::size_of::<HdrPushConstants>());
                device.cmd_push_constants(self.cmd, pipeline_layout, vk::ShaderStageFlags::COMPUTE, 0, push_bytes);
            } else {
                let push = PushConstants {
                    colour_strength: compose.colour_strength,
                    transfer_strength: compose.transfer_strength,
                    max_ratio: compose.max_ratio,
                    bgr_order: bgr_order as u32,
                    mode: if compose.proxy_encoded { 2 } else { 1 },
                    ghost_guard: compose.ghost_guard,
                    compare_mode: compose.compare.mode,
                    compare_split: compose.compare.split,
                    compare_zoom: compose.compare.zoom,
                    compare_swap: compose.compare.swap,
                    colour_trust: compose.colour_trust,
                    ratio_smooth: compose.ratio_smooth,
                    transfer: compose.transfer,
                    model_small: u32::from(compose.model_small),
                    white_point: compose.white_point,
                    debug_view: compose.debug_view,
                    debug_scale: compose.debug_scale,
                    reversible_mode: compose.reversible_mode,
                    proxy_width: if compose.model_small { answer_width } else { 0 },
                    proxy_height: if compose.model_small { answer_height } else { 0 },
                    proxy_srgb: u32::from(capture_srgb),
                };
                let push_bytes = std::slice::from_raw_parts(std::ptr::from_ref(&push).cast::<u8>(), std::mem::size_of::<PushConstants>());
                device.cmd_push_constants(self.cmd, pipeline_layout, vk::ShaderStageFlags::COMPUTE, 0, push_bytes);
            }
            device.cmd_dispatch(self.cmd, width.div_ceil(8), height.div_ceil(8), 1);
            let output_src = image_barrier(
                s.output.image,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
            );
            device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[output_src],
            );
            device.cmd_copy_image_to_buffer(
                self.cmd,
                s.output.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                s.cached_buffer,
                &[image_copy_region(width, height, 0)],
            );
            let output_ready = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(s.cached_buffer)
                .offset(0)
                .size(frame_bytes);
            device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[output_ready],
                &[],
            );
            let target_to_dst = image_barrier(
                target_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::TRANSFER_WRITE,
            );
            device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[target_to_dst],
            );
            device.cmd_copy_buffer_to_image(
                self.cmd,
                s.cached_buffer,
                target_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[image_copy_region(width, height, 0)],
            );
            let to_present = image_barrier(
                target_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::empty(),
            );
            device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_present],
            );
        }
    }

    /// # Safety
    /// No GPU work referencing this slot's handles may still be in flight.
    unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: forwarded from this function's own contract.
        unsafe {
            if let Some(s) = &self.sized {
                s.original.destroy(device);
                s.model_answer.destroy(device);
                s.proxy.destroy(device);
                s.output.destroy(device);
                device.destroy_buffer(s.staging_buffer, None);
                device.free_memory(s.staging_memory, None);
                device.destroy_buffer(s.cached_buffer, None);
                device.free_memory(s.cached_memory, None);
                device.destroy_buffer(s.current_buffer, None);
                device.free_memory(s.current_memory, None);
            }
            if let Some((small_proxy, _, _)) = &self.small_proxy {
                small_proxy.destroy(device);
            }
            if let Some((small_answer, _, _)) = &self.small_answer {
                small_answer.destroy(device);
            }
            device.destroy_fence(self.fence, None);
        }
    }
}

/// One independently fenced command/resource slot. Two of these
/// alternate in [`GpuCompose::present_temporal_delta_async`] so a slot is never reused
/// until its *previous* use (two dispatches ago) has genuinely finished.
struct AsyncSlot {
    slot: ComposeSlot,
    /// This slot's GPU timestamp pair (see [`crate::gpu_timer`]) around the temporal-delta
    /// compose, `None` until the first async compose builds it (or for good when the queue
    /// family cannot write timestamps). Read when the slot's fence is waited for reuse;
    /// destroyed with the slot.
    timer: Option<crate::gpu_timer::GpuTimer>,
}

/// The size-independent pipeline state (shader module, descriptor/pipeline layouts,
/// the compute pipeline itself) plus every [`ComposeSlot`]/[`AsyncSlot`] that shares
/// it. Built once and reused across every resolution -- each slot's own `Sized_` is
/// what actually changes on a resize.
pub struct GpuCompose {
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    /// `compose_hdr.comp` over the same layout (HDR10 frames, [`ComposeParams::pq10`]); null when it could not
    /// be built, and HDR10 frames then present untouched.
    hdr_pipeline: vk::Pipeline,
    descriptor_pool: vk::DescriptorPool,
    pool: vk::CommandPool,
    async_slots: [AsyncSlot; ASYNC_SLOTS],
    next_async_slot: usize,
    present_semaphores: crate::present_sync::PresentSemaphores,
    zc: ZeroCopy,
    /// The queue family the command pool (and so every slot's command buffers) serves: only a present on a
    /// queue of this family may use it (`capture::run` builds a new one for a present on another family).
    queue_family: u32,
    /// Whether the async slots' timers were built yet: lazily, by the first async compose,
    /// which is the first call that has the instance and physical device they need.
    timers_built: bool,
    /// The latest compose GPU reading not yet taken by [`Self::take_compose_gpu_ms`].
    compose_gpu_ms: Option<f32>,
    /// The captured swapchain is `*_SRGB` ([`Self::set_capture_srgb`]).
    capture_srgb: bool,
}

// SAFETY: every field is either a plain Vulkan handle or (inside a slot's own
// `Sized_`) a `vkMapMemory` pointer into memory that slot owns exclusively -- never
// aliased outside the `Mutex<State>` this whole struct always lives behind in
// `NeuralForgeDeviceInfo`, same reasoning as `capture::CaptureResources`.
unsafe impl Send for GpuCompose {}

impl GpuCompose {
    /// Builds the size-independent pipeline state plus every compose slot (the sync
    /// one and [`ASYNC_SLOTS`] async ones). `None` on any failure -- callers treat
    /// that as "the GPU compose path isn't available", falling back to
    /// [`super::apply`]'s CPU path, never a reason to stop presenting frames.
    pub fn new(device: &ash::Device, queue_family: u32) -> Option<Self> {
        // The four images of the pass, and the small proxy at its own size (`compose.comp`'s ghost guard).
        let bindings: Vec<_> = (0..5)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: `layout_info` is valid.
        let descriptor_set_layout = unsafe { device.create_descriptor_set_layout(&layout_info, None) }.ok()?;

        let push_constant_range =
            vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<PushConstants>() as u32);
        let pipeline_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&descriptor_set_layout))
            .push_constant_ranges(std::slice::from_ref(&push_constant_range));
        // SAFETY: `pipeline_layout_info` is valid; `descriptor_set_layout` was just
        // created above.
        let pipeline_layout = match unsafe { device.create_pipeline_layout(&pipeline_layout_info, None) } {
            Ok(l) => l,
            Err(_) => {
                // SAFETY: nothing else references `descriptor_set_layout` yet.
                unsafe { device.destroy_descriptor_set_layout(descriptor_set_layout, None) };
                return None;
            }
        };

        let Ok(code) = ash::util::read_spv(&mut std::io::Cursor::new(SPV)) else {
            // SAFETY: neither `pipeline_layout` nor `descriptor_set_layout` is
            // referenced anywhere else yet.
            unsafe {
                device.destroy_pipeline_layout(pipeline_layout, None);
                device.destroy_descriptor_set_layout(descriptor_set_layout, None);
            }
            return None;
        };
        let module_info = vk::ShaderModuleCreateInfo::default().code(&code);
        // SAFETY: `module_info.code` is a valid SPIR-V module (`compose.spv`, compiled
        // from `shaders/compose.comp` via `glslangValidator -V`, validated with
        // `spirv-val` before being committed).
        let shader_module = match unsafe { device.create_shader_module(&module_info, None) } {
            Ok(m) => m,
            Err(_) => {
                // SAFETY: same reasoning as the branch above.
                unsafe {
                    device.destroy_pipeline_layout(pipeline_layout, None);
                    device.destroy_descriptor_set_layout(descriptor_set_layout, None);
                }
                return None;
            }
        };
        let entry_point = c"main";
        let stage_info = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader_module).name(entry_point);
        let pipeline_info = vk::ComputePipelineCreateInfo::default().stage(stage_info).layout(pipeline_layout);
        // SAFETY: `pipeline_info` is valid; `shader_module`/`pipeline_layout` were
        // just created above and outlive this call.
        let pipeline_result = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), std::slice::from_ref(&pipeline_info), None) };
        // SAFETY: the module is never referenced again after pipeline creation
        // (successful or not) -- the Vulkan spec allows destroying it immediately.
        unsafe { device.destroy_shader_module(shader_module, None) };
        let pipeline = match pipeline_result {
            Ok(pipelines) => pipelines[0],
            Err(_) => {
                // SAFETY: same reasoning as the branches above.
                unsafe {
                    device.destroy_pipeline_layout(pipeline_layout, None);
                    device.destroy_descriptor_set_layout(descriptor_set_layout, None);
                }
                return None;
            }
        };

        // One sync slot plus `ASYNC_SLOTS` async ones, each needing its own 4
        // storage-image descriptors.
        let total_sets = 1 + ASYNC_SLOTS as u32;
        let pool_size = vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(5 * total_sets);
        let pool_info = vk::DescriptorPoolCreateInfo::default().max_sets(total_sets).pool_sizes(std::slice::from_ref(&pool_size));
        // SAFETY: `pool_info` is valid.
        let descriptor_pool = match unsafe { device.create_descriptor_pool(&pool_info, None) } {
            Ok(p) => p,
            Err(_) => {
                // SAFETY: nothing else references these yet.
                unsafe {
                    device.destroy_pipeline(pipeline, None);
                    device.destroy_pipeline_layout(pipeline_layout, None);
                    device.destroy_descriptor_set_layout(descriptor_set_layout, None);
                }
                return None;
            }
        };

        let pool_create_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: `pool_create_info` is valid.
        let Ok(cmd_pool) = (unsafe { device.create_command_pool(&pool_create_info, None) }) else {
            // SAFETY: nothing else references these yet.
            unsafe {
                device.destroy_descriptor_pool(descriptor_pool, None);
                device.destroy_pipeline(pipeline, None);
                device.destroy_pipeline_layout(pipeline_layout, None);
                device.destroy_descriptor_set_layout(descriptor_set_layout, None);
            }
            return None;
        };

        let cleanup_partial = |device: &ash::Device| {
            // SAFETY: called only on a failure path below, before this function has
            // returned `Some` -- nothing outside this function references any of
            // these yet.
            unsafe {
                device.destroy_command_pool(cmd_pool, None);
                device.destroy_descriptor_pool(descriptor_pool, None);
                device.destroy_pipeline(pipeline, None);
                device.destroy_pipeline_layout(pipeline_layout, None);
                device.destroy_descriptor_set_layout(descriptor_set_layout, None);
            }
        };

        let mut async_slots = Vec::with_capacity(ASYNC_SLOTS);
        for _ in 0..ASYNC_SLOTS {
            let Some(slot) = ComposeSlot::new(device, cmd_pool, descriptor_pool, descriptor_set_layout) else {
                // SAFETY: every already-built async slot so far owns no GPU
                // work in flight (nothing has been submitted yet at construction time).
                unsafe {
                    for s in &async_slots {
                        let s: &AsyncSlot = s;
                        s.slot.destroy(device);
                    }
                }
                cleanup_partial(device);
                return None;
            };
            async_slots.push(AsyncSlot { slot, timer: None });
        }

        // SAFETY: `pipeline_layout` is live and matches the shader's interface (the same four storage images,
        // a push block within its range). Not fatal: only HDR10 frames need it.
        let hdr_pipeline = unsafe { hdr_compute_pipeline(device, pipeline_layout) }.unwrap_or_else(|| {
            crate::log!("[layer] the HDR10 composition's pipeline could not be built; HDR10 frames present untouched");
            vk::Pipeline::null()
        });

        Some(Self {
            descriptor_set_layout,
            pipeline_layout,
            pipeline,
            hdr_pipeline,
            descriptor_pool,
            pool: cmd_pool,
            async_slots: async_slots.try_into().unwrap_or_else(|_| unreachable!("pushed exactly ASYNC_SLOTS elements above")),
            next_async_slot: 0,
            present_semaphores: Default::default(),
            zc: ZeroCopy::default(),
            queue_family,
            timers_built: false,
            compose_gpu_ms: None,
            capture_srgb: false,
        })
    }

    /// `answer_width`/`answer_height` describe the model raster. Scaled proxy
    /// and answer images use the existing GPU blits before composition. CPU
    /// inputs cannot exceed the full-frame staging segment; resident generation
    /// buffers explicitly fit both rasters. HDR10 requires full-size answers.
    ///
    /// A fresh zero-copy present copies the captured proxy and imported answer
    /// into `gen_*`. Carried presents use only their retained generation, never
    /// shared regions that a later request may have overwritten.
    #[allow(clippy::too_many_arguments)]
    pub fn present_temporal_delta_async(
        &mut self,
        device: &ash::Device,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        queue: vk::Queue,
        width: u32,
        height: u32,
        answer_width: u32,
        answer_height: u32,
        inputs: ComposeInputs,
        generation: u64,
        bgr_order: bool,
        target_image: vk::Image,
        compose: ComposeParams,
    ) -> Option<vk::Semaphore> {
        let srgb = self.capture_srgb;
        let bytes = (u64::from(width) * u64::from(height) * 4) as usize;
        let answer_bytes = (u64::from(answer_width) * u64::from(answer_height) * 4) as usize;
        // The gate's sync fd is this call's from here: closed on every way out that does not import it.
        #[cfg(target_arch = "x86_64")]
        let mut gate_fd = match inputs {
            // SAFETY: the caller hands the fd over (`ComposeInputs::Delayed`).
            ComposeInputs::Delayed { gate: Some(gate), .. } => Some((unsafe { <std::os::fd::OwnedFd as std::os::fd::FromRawFd>::from_raw_fd(gate.fd) }, gate)),
            _ => None,
        };
        // An HDR10 frame composes only a full-size answer (the 8-bit enlargement would blur the frame's own
        // words), and only with its own pipeline: anything else presents it untouched.
        if compose.pq10.is_some() && (self.hdr_pipeline == vk::Pipeline::null() || (answer_width, answer_height) != (width, height)) {
            return None;
        }
        let scaled = (answer_width, answer_height) != (width, height);
        // The zero-copy sources, `(capture_target, gen_base, gen_answer, fresh_source)`, resolved
        // before a slot is taken.
        let zero_copy = match inputs {
            ComposeInputs::Gpu { fresh } => {
                let frames = self.zc.frames.as_ref()?;
                if generation == 0 || frames.frame_bytes != bytes as u64 || frames.pair_bytes < answer_bytes as u64 {
                    return None;
                }
                let fresh_source = if fresh {
                    let import = self.zc.answer_import.as_ref().filter(|a| a.bytes >= answer_bytes as u64)?;
                    Some(import.buffer)
                } else if self.zc.generation != generation {
                    return None;
                } else {
                    None
                };
                let sources = (frames.capture_target.buffer, frames.gen_base.buffer, frames.gen_answer.buffer, fresh_source);
                // Another queue: nothing orders this compose against the previous one's reads and
                // writes of `gen_*`, so wait them out.
                if self.zc.last_queue.is_some_and(|q| q != queue) && !self.wait_async_slots(device) {
                    return None;
                }
                Some(sources)
            }
            ComposeInputs::Delayed { parity, .. } => {
                let frames = self.zc.frames.as_ref()?;
                let kept = self.zc.delayed.as_ref().filter(|d| d.kept_proxy[parity])?;
                if generation == 0 || (answer_width, answer_height) != (width, height) || frames.frame_bytes != bytes as u64 || kept.frame_bytes != bytes as u64
                {
                    return None;
                }
                let import = self.zc.answer_import.as_ref().filter(|a| a.bytes >= bytes as u64)?;
                // The kept proxy stands where the capture target does on a fresh present.
                let sources = (kept.base.as_ref()?[parity].buffer, frames.gen_base.buffer, frames.gen_answer.buffer, Some(import.buffer));
                if self.zc.last_queue.is_some_and(|q| q != queue) && !self.wait_async_slots(device) {
                    return None;
                }
                Some(sources)
            }
            ComposeInputs::Cpu { .. } => None,
        };
        let semaphore = self.present_semaphores.get(target_image, || unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).ok() })?;
        if !self.timers_built {
            self.timers_built = true;
            for s in &mut self.async_slots {
                s.timer = crate::gpu_timer::GpuTimer::new(device, instance, physical_device, self.queue_family);
            }
        }
        let idx = self.next_async_slot;
        self.next_async_slot = (self.next_async_slot + 1) % ASYNC_SLOTS;
        let slot = &mut self.async_slots[idx];
        if !wait_armed(device, &[slot.slot.armed_fence()], "gpu::present_temporal_delta_async slot reuse") {
            return None;
        }
        if self.zc.answer_reader == Some(slot.slot.fence) {
            self.zc.answer_reader = None;
        }
        // The reuse wait just above (which this path always had) is what makes the slot's last
        // timestamps readable; no wait of its own.
        if let Some(ms) = slot.timer.as_mut().and_then(|t| {
            t.read_if_pending(device);
            t.take_reading()
        }) {
            self.compose_gpu_ms = Some(ms);
        }
        if generation == 0 || (matches!(inputs, ComposeInputs::Cpu { .. }) && answer_bytes > bytes) {
            return None;
        }
        let props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let delayed_original = match inputs {
            ComposeInputs::Delayed { parity, .. } => self.zc.delayed.as_ref().map(|d| (d.raw[parity].buffer, 0)),
            _ => None,
        };
        let mut held_at_base = false;
        let (update_src, fresh_copy, small_proxy, held) = match inputs {
            ComposeInputs::Cpu { base, answer, proxy_small, held_original } => {
                if base.len() < bytes || answer.len() < answer_bytes {
                    return None;
                }
                if !slot.slot.ensure_sized(device, &props, width, height) {
                    return None;
                }
                let scaled_answer = answer_width != width || answer_height != height;
                if scaled_answer && !slot.slot.ensure_small_answer(device, &props, answer_width, answer_height) {
                    return None;
                }
                // The small proxy stands in for the full frame in the proxy input only when the model ran
                // small and the caller has it (the synchronous present does; the pipelined one does not).
                let small_proxy = scaled_answer
                    && proxy_small.is_some_and(|p| p.len() >= answer_bytes)
                    && slot.slot.ensure_small_proxy(device, &props, answer_width, answer_height);
                let s = slot.slot.sized.as_ref().expect("ensured");
                if slot.slot.cached_generation != generation {
                    unsafe {
                        match proxy_small.filter(|_| small_proxy) {
                            Some(p) => std::ptr::copy_nonoverlapping(p.as_ptr(), s.staging_ptr, answer_bytes),
                            None => std::ptr::copy_nonoverlapping(base.as_ptr(), s.staging_ptr, bytes),
                        }
                        std::ptr::copy_nonoverlapping(answer.as_ptr(), s.staging_ptr.add(bytes), answer_bytes);
                    }
                }
                let held = held_original.is_some_and(|h| h.len() >= bytes) && (s.staging_capacity as usize) >= bytes * 3;
                // The held frame is the base itself at the frame's size (the delayed present's): it is in the staging
                // buffer's first segment already, and is not copied twice.
                held_at_base = held && !small_proxy && held_original.is_some_and(|h| std::ptr::eq(h.as_ptr(), base.as_ptr()));
                if let Some(h) = held_original.filter(|_| held && !held_at_base) {
                    // SAFETY: capacity checked just above; the slot's fence was waited on before reuse.
                    unsafe { std::ptr::copy_nonoverlapping(h.as_ptr(), s.staging_ptr.add(bytes * 2), bytes) };
                }
                ((s.staging_buffer, 0, s.staging_buffer, bytes as u64), None, small_proxy, held)
            }
            ComposeInputs::Gpu { .. } | ComposeInputs::Delayed { .. } => {
                let (capture_target, gen_base, gen_answer, fresh_source) = zero_copy.expect("resolved above");
                if !slot.slot.ensure_sized(device, &props, width, height) {
                    return None;
                }
                if scaled
                    && (!slot.slot.ensure_small_answer(device, &props, answer_width, answer_height)
                        || !slot.slot.ensure_small_proxy(device, &props, answer_width, answer_height))
                {
                    return None;
                }
                ((gen_base, 0, gen_answer, 0), fresh_source.map(|answer| [(capture_target, gen_base), (answer, gen_answer)]), scaled, false)
            }
        };
        let update = slot.slot.cached_generation != generation;
        let compose = ComposeParams { model_small: small_proxy, ..compose };
        if unsafe { device.reset_command_buffer(slot.slot.cmd, vk::CommandBufferResetFlags::empty()) }.is_err() {
            return None;
        }
        let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        if unsafe { device.begin_command_buffer(slot.slot.cmd, &begin) }.is_err() {
            return None;
        }
        // Timed span: from just after the opening `ALL_COMMANDS -> TRANSFER` barrier on the
        // target image (so not the wait for the queue's earlier work) to the end of the buffer.
        // That covers the copy of the target out, the zero-copy `gen_*` copies, the uploads and
        // the upscale blits of a cache update, the compute dispatch, and the copy back into the
        // target image -- everything this submission does. See `crate::gpu_timer`.
        unsafe {
            slot.slot.record_temporal_delta_into_image(
                device,
                if compose.pq10.is_some() { self.hdr_pipeline } else { self.pipeline },
                self.pipeline_layout,
                width,
                height,
                answer_width,
                answer_height,
                bytes as u64,
                update,
                small_proxy,
                if held {
                    Some((slot.slot.sized.as_ref().expect("ensured").staging_buffer, if held_at_base { 0 } else { bytes as u64 * 2 }))
                } else {
                    delayed_original
                },
                bgr_order,
                target_image,
                compose,
                update_src,
                fresh_copy,
                slot.timer.as_ref(),
                srgb,
            );
        }
        if let Some(timer) = &slot.timer {
            // SAFETY: `slot.slot.cmd` is recording and `record_start` went into it above.
            unsafe { timer.record_end(device, slot.slot.cmd) };
        }
        if unsafe { device.end_command_buffer(slot.slot.cmd) }.is_err() || !slot.slot.reset(device) {
            return None;
        }
        let cmd = slot.slot.cmd;
        let mut submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd)).signal_semaphores(std::slice::from_ref(&semaphore));
        // Gated: the other device's submission of this answer, imported, is what this submission waits for on the GPU.
        // That signal is submitted already (the fd exists), so the present's wait on `semaphore` depends on nothing
        // that is not (VUID-vkQueuePresentKHR-pWaitSemaphores-03268).
        // Refused (or nothing to import into): the frame's answer is waited for here instead, and composed ungated
        // only when it is in and fits; otherwise nothing is submitted and the caller shows the kept frame.
        #[cfg(target_arch = "x86_64")]
        let gate = match gate_fd.take() {
            Some((fd, gate)) => match self.zc.paced.as_mut()?.take_gate(|sync| sync.compose[idx], Gate { fd: std::os::fd::IntoRawFd::into_raw_fd(fd), ..gate })
            {
                Gated::Wait(semaphore) => Some(semaphore),
                Gated::Resolved(Some(true)) => None,
                Gated::Resolved(_) => return None,
            },
            None => None,
        };
        #[cfg(not(target_arch = "x86_64"))]
        let gate: Option<vk::Semaphore> = None;
        let resident = fresh_copy.and(self.zc.answer_import.as_ref()).and_then(|a| a.resident.as_ref()).and_then(|b| b.take_ready());
        let waits: Vec<_> = gate.into_iter().chain(resident).collect();
        let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
        if !waits.is_empty() {
            submit = submit.wait_semaphores(&waits).wait_dst_stage_mask(&stages);
        }
        if !slot.slot.submit(device, queue, submit) {
            if resident.is_some() {
                self.zc.answer_import.as_ref().and_then(|a| a.resident.as_ref()).unwrap().signalled(true);
            }
            #[cfg(target_arch = "x86_64")]
            if let (Some(semaphore), Some(p)) = (gate, self.zc.paced.as_mut()) {
                // SAFETY: the submission that was to wait on it failed.
                unsafe { p.renew(device, semaphore) };
            }
            return None;
        }
        if let Some(timer) = slot.timer.as_mut() {
            timer.mark_submitted();
        }
        if update {
            slot.slot.cached_generation = generation;
        }
        if zero_copy.is_some() {
            self.zc.last_queue = Some(queue);
            if fresh_copy.is_some() {
                self.zc.generation = generation;
                self.zc.answer_reader = Some(slot.slot.fence);
            }
        }
        Some(semaphore)
    }

    /// Waits for every async slot's last submission. Used before anything a slot's submission
    /// may still read or write is replaced, and when a zero-copy compose changes queue.
    fn wait_async_slots(&self, device: &ash::Device) -> bool {
        wait_armed(device, &self.all_armed(), "gpu::zero-copy drain")
    }

    /// Every armed fence of the compose's submissions: the async slots' and the delayed present's keeps and show.
    fn all_armed(&self) -> Vec<Option<vk::Fence>> {
        let mut fences: Vec<Option<vk::Fence>> = self.async_slots.iter().map(|s| s.slot.armed_fence()).collect();
        if let Some(d) = &self.zc.delayed {
            fences.extend((0..3).map(|k| d.armed[k].then_some(d.fence[k])));
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(p) = &self.zc.paced {
            fences.extend((0..2).map(|k| p.armed[k].then_some(p.fence[k])));
        }
        fences
    }

    /// Imports the model server's answer region (`host_ptr`, `bytes`: aligned and sized to the driver's
    /// `minImportedHostPointerAlignment` by the caller) for the zero-copy compose, or confirms the
    /// existing import already covers it. `false` when it cannot be imported: that present, and
    /// every later one with the same region, takes the CPU path. A replaced import is only freed
    /// once every async slot is done with it (never unmapped: the mapping is `ShmClient`'s).
    pub fn ensure_answer_import(
        &mut self,
        device: &ash::Device,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        host_ptr: *mut u8,
        bytes: u64,
    ) -> bool {
        if self
            .zc
            .answer_import
            .as_ref()
            .is_some_and(|a| a.ptr == host_ptr && a.bytes == bytes && a.resident.is_some() == crate::resident_frame::active(device.handle()))
        {
            return true;
        }
        if !crate::resident_frame::active(device.handle()) && self.zc.failed_import == Some((host_ptr, bytes)) {
            return false;
        }
        if let Some(old) = &self.zc.answer_import {
            if !self.wait_async_slots(device) {
                return false;
            }
            // SAFETY: every async slot (the only submissions reading the import) was just waited.
            unsafe {
                if old.resident.is_none() {
                    device.destroy_buffer(old.buffer, None);
                    device.free_memory(old.memory, None);
                }
            }
            self.zc.answer_import = None;
            self.zc.answer_reader = None;
        }
        // SAFETY: the caller hands over `ShmClient`'s answer region, mapped for the life of the
        // process and aligned/sized as `import_host_buffer` requires.
        if let Some(buffer) = crate::resident_frame::acquire(device, instance, physical_device, host_ptr, bytes) {
            let Ok(buffer) = buffer else { return false };
            self.zc.answer_import = Some(AnswerImport { buffer: buffer.raw, memory: buffer.memory, ptr: host_ptr, bytes, resident: Some(buffer) });
            return true;
        }
        match unsafe { crate::capture::import_host_buffer(device, instance, physical_device, host_ptr, bytes, vk::BufferUsageFlags::empty()) } {
            Some((buffer, memory)) => {
                self.zc.answer_import = Some(AnswerImport { buffer, memory, ptr: host_ptr, bytes, resident: None });
                static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    crate::log!("[zc] answer region imported ({bytes} bytes): synchronous presents compose without CPU frame copies");
                    crate::logging::flush();
                }
                true
            }
            None => {
                self.zc.failed_import = Some((host_ptr, bytes));
                crate::log!("[zc] answer region import failed ({bytes} bytes): synchronous presents keep the CPU copies");
                crate::logging::flush();
                false
            }
        }
    }

    /// The device-local capture target `capture::DirectCapture` copies the frame into for the
    /// zero-copy compose. The generation buffers fit the larger of the frame and model rasters. A rebuild needs
    /// `capture_idle` (no direct capture pending, since it may be writing the old target) and
    /// every async slot waited (a compose may be reading any of the three); without those this
    /// present gets `None` and takes the CPU path. On a queue other than the last zero-copy
    /// compose's, every async slot is waited first: the capture about to be submitted is not
    /// ordered against that compose's read of the target.
    #[allow(clippy::too_many_arguments)]
    pub fn zero_copy_capture_target(
        &mut self,
        device: &ash::Device,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        queue: vk::Queue,
        frame_bytes: u64,
        answer_bytes: u64,
        capture_idle: bool,
    ) -> Option<vk::Buffer> {
        if self.zc.last_queue.is_some_and(|q| q != queue) {
            if !self.wait_async_slots(device) {
                return None;
            }
            self.zc.last_queue = Some(queue);
        }
        let pair_bytes = frame_bytes.max(answer_bytes);
        if let Some(f) = self.zc.frames.as_ref().filter(|f| f.frame_bytes == frame_bytes && f.pair_bytes >= pair_bytes) {
            return Some(f.capture_target.buffer);
        }
        if !capture_idle || !self.wait_async_slots(device) {
            return None;
        }
        if let Some(old) = self.zc.frames.take() {
            // SAFETY: no capture is pending against the target (`capture_idle`) and every async
            // slot was just waited.
            unsafe {
                old.capture_target.destroy(device);
                old.gen_base.destroy(device);
                old.gen_answer.destroy(device);
            }
        }
        self.zc.generation = 0;
        // SAFETY: `physical_device` is the device this instance was created against.
        let props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let capture_target = DeviceBuffer::new(device, &props, pair_bytes)?;
        let Some(gen_base) = DeviceBuffer::new(device, &props, pair_bytes) else {
            // SAFETY: nothing has used it yet.
            unsafe { capture_target.destroy(device) };
            return None;
        };
        let Some(gen_answer) = DeviceBuffer::new(device, &props, pair_bytes) else {
            // SAFETY: nothing has used either yet.
            unsafe {
                capture_target.destroy(device);
                gen_base.destroy(device);
            }
            return None;
        };
        let target = capture_target.buffer;
        self.zc.frames = Some(ZeroCopyFrames { frame_bytes, pair_bytes, capture_target, gen_base, gen_answer });
        Some(target)
    }

    /// Waits until no submission still reads the model server's answer region. Called before every new
    /// request is handed to the model server, which writes that region from another process the GPU's
    /// own ordering cannot reach. Normally already signaled (the capture that precedes a request
    /// was queued behind the compose that read the region). `false` if the wait failed: the
    /// request must not be sent.
    pub fn wait_answer_region_reads(&mut self, device: &ash::Device) -> bool {
        if self.zc.answer_import.as_ref().is_some_and(|a| a.resident.is_some()) {
            // The new capture was submitted behind the previous compose on
            // this queue. Its ready semaphore orders the worker after that
            // read too. Queue changes drain the compose before capture.
            self.zc.answer_reader = None;
            return true;
        }
        let Some(fence) = self.zc.answer_reader else { return true };
        // SAFETY: `fence` is one of this `GpuCompose`'s own async slot fences.
        let wait = unsafe { device.wait_for_fences(&[fence], true, crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64) };
        if crate::note_fence_wait(device.handle(), wait, "gpu::wait_answer_region_reads").is_err() {
            return false;
        }
        self.zc.answer_reader = None;
        true
    }

    /// The delayed present ([`ComposeInputs::Delayed`]): keeps this present's frame in pair `parity` before anything is
    /// composed into it: `target_image` (in `PRESENT_SRC_KHR`, `width` x `height`, 4 bytes a pixel) as it is, and with
    /// `with_proxy` the capture target the capture just wrote (the proxy the model is shown). Submitted on `queue`
    /// behind the capture, ahead of what writes the image after it; waits only for the pair's keep of two presents ago.
    /// With `signal` the submission signals the image's present semaphore, returned (nothing else of this present
    /// will). `None` when the pair cannot be kept.
    #[allow(clippy::too_many_arguments)]
    pub fn keep_delayed(
        &mut self,
        device: &ash::Device,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        queue: vk::Queue,
        target_image: vk::Image,
        width: u32,
        height: u32,
        parity: usize,
        with_proxy: bool,
        signal: bool,
        proxy_from_image: bool,
    ) -> Option<Option<vk::Semaphore>> {
        let bytes = u64::from(width) * u64::from(height) * 4;
        let capture_target = self.zc.frames.as_ref().filter(|f| f.frame_bytes == bytes).map(|f| f.capture_target.buffer);
        // `proxy_from_image` (the present that hands its frame to the relay): no capture ran; the proxy is the frame
        // itself, copied off the image here, and [`Self::send_delayed`] sends it from the pair.
        if with_proxy && !proxy_from_image && capture_target.is_none() {
            return None;
        }
        if !self.ensure_delayed(device, instance, physical_device, bytes) {
            return None;
        }
        let semaphore = if signal {
            Some(self.present_semaphores.get(target_image, || unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).ok() })?)
        } else {
            None
        };
        // The proxies, made with the first keep that has one.
        if with_proxy && self.zc.delayed.as_ref().is_some_and(|d| d.base.is_none()) {
            // SAFETY: plain property query.
            let props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
            match (DeviceBuffer::new(device, &props, bytes), DeviceBuffer::new(device, &props, bytes)) {
                (Some(a), Some(b)) => self.zc.delayed.as_mut().expect("checked").base = Some([a, b]),
                (a, b) => {
                    // SAFETY: never used.
                    unsafe {
                        for x in [a, b].into_iter().flatten() {
                            x.destroy(device);
                        }
                    }
                    return None;
                }
            }
        }
        let d = self.zc.delayed.as_mut().expect("ensured");
        if d.armed[parity] && !wait_armed(device, &[Some(d.fence[parity])], "gpu::keep_delayed reuse") {
            return None;
        }
        d.armed[parity] = false;
        d.kept[parity] = false;
        d.kept_proxy[parity] = false;
        let cmd = d.cmd[parity];
        let (raw, base) = (d.raw[parity].buffer, d.base.as_ref().map_or(vk::Buffer::null(), |b| b[parity].buffer));
        // SAFETY: the pair's last keep was waited; every handle is live; the image is the swapchain's, in PRESENT_SRC_KHR
        // with transfer-source usage (the capture copies it too).
        let recorded = unsafe {
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).is_ok()
                && device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).is_ok()
                && {
                    // After everything before it on the queue (the capture's writes of the target, earlier composes' and
                    // shows' reads of these buffers), and the image readable.
                    let to_src = image_barrier(
                        target_image,
                        vk::ImageLayout::PRESENT_SRC_KHR,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::TRANSFER_READ,
                    );
                    let memory = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[memory],
                        &[],
                        &[to_src],
                    );
                    device.cmd_copy_image_to_buffer(cmd, target_image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, raw, &[image_copy_region(width, height, 0)]);
                    if with_proxy && proxy_from_image {
                        device.cmd_copy_image_to_buffer(cmd, target_image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, base, &[image_copy_region(width, height, 0)]);
                    } else if let Some(target) = capture_target.filter(|_| with_proxy) {
                        device.cmd_copy_buffer(cmd, target, base, &[vk::BufferCopy::default().size(bytes)]);
                    }
                    let back = image_barrier(
                        target_image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::PRESENT_SRC_KHR,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::AccessFlags::empty(),
                    );
                    // What comes after it overwrites the image and reads the kept pair: both ordered by this.
                    let written = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::DependencyFlags::empty(),
                        &[written],
                        &[],
                        &[back],
                    );
                    device.end_command_buffer(cmd).is_ok()
                }
        };
        if !recorded {
            return None;
        }
        let d = self.zc.delayed.as_mut().expect("ensured");
        let mut submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
        if let Some(sem) = semaphore.as_ref() {
            submit = submit.signal_semaphores(std::slice::from_ref(sem));
        }
        // SAFETY: the fence was waited and is reset here; the caller holds the queue (the present's).
        let submitted =
            unsafe { device.reset_fences(&[d.fence[parity]]).and_then(|()| crate::shared_queue::submit(device, queue, &[submit], d.fence[parity])) };
        if crate::note_vk(device.handle(), submitted).is_err() {
            return None;
        }
        d.armed[parity] = true;
        d.kept[parity] = true;
        d.kept_proxy[parity] = with_proxy;
        self.zc.last_queue = Some(queue);
        Some(semaphore)
    }

    /// The delayed present's frame kept in pair `parity` written into `target_image` as it was (its answer did not come
    /// in time, or it was never sent): the frame shown in its place, one present late, without the model's edit.
    /// Signals and returns the image's present semaphore; `None` when nothing was kept there or the submit failed.
    #[allow(clippy::too_many_arguments)]
    pub fn show_kept(
        &mut self,
        device: &ash::Device,
        queue: vk::Queue,
        target_image: vk::Image,
        width: u32,
        height: u32,
        parity: usize,
    ) -> Option<vk::Semaphore> {
        let bytes = u64::from(width) * u64::from(height) * 4;
        if !self.zc.delayed.as_ref().is_some_and(|d| d.kept[parity] && d.frame_bytes == bytes) {
            return None;
        }
        let semaphore = self.present_semaphores.get(target_image, || unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).ok() })?;
        let d = self.zc.delayed.as_mut().expect("checked");
        if d.armed[2] && !wait_armed(device, &[Some(d.fence[2])], "gpu::show_kept reuse") {
            return None;
        }
        d.armed[2] = false;
        let (cmd, raw) = (d.cmd[2], d.raw[parity].buffer);
        // SAFETY: the show's last submission was waited; the image is the swapchain's in PRESENT_SRC_KHR with
        // transfer-destination usage (the compose writes it too).
        let recorded = unsafe {
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).is_ok()
                && device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).is_ok()
                && {
                    let to_dst = image_barrier(
                        target_image,
                        vk::ImageLayout::PRESENT_SRC_KHR,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::TRANSFER_WRITE,
                    );
                    let memory = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[memory],
                        &[],
                        &[to_dst],
                    );
                    device.cmd_copy_buffer_to_image(cmd, raw, target_image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[image_copy_region(width, height, 0)]);
                    let back = image_barrier(
                        target_image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::PRESENT_SRC_KHR,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::empty(),
                    );
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[back],
                    );
                    device.end_command_buffer(cmd).is_ok()
                }
        };
        if !recorded {
            return None;
        }
        let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd)).signal_semaphores(std::slice::from_ref(&semaphore));
        // SAFETY: the fence was waited and is reset here; the caller holds the queue.
        let submitted = unsafe { device.reset_fences(&[d.fence[2]]).and_then(|()| crate::shared_queue::submit(device, queue, &[submit], d.fence[2])) };
        if crate::note_vk(device.handle(), submitted).is_err() {
            return None;
        }
        d.armed[2] = true;
        Some(semaphore)
    }

    /// Waits for pair `parity`'s keep (a present whose image nothing else of this layer's touches after the keep: the
    /// present must not read the image while the keep's copy does). `false` if the wait failed.
    pub fn wait_keep(&mut self, device: &ash::Device, parity: usize) -> bool {
        let Some(d) = self.zc.delayed.as_mut() else { return true };
        if d.armed[parity] && !wait_armed(device, &[Some(d.fence[parity])], "gpu::wait_keep") {
            return false;
        }
        d.armed[parity] = false;
        true
    }

    /// Whether the delayed present's kept frames exist ([`Self::release_delayed`] frees them).
    pub fn has_delayed(&self) -> bool {
        self.zc.delayed.is_some()
    }

    /// Frees the delayed present's kept frames (it is no longer used: the model came back to this GPU), once nothing
    /// may still read them. `false` if a wait failed (they are kept).
    pub fn release_delayed(&mut self, device: &ash::Device) -> bool {
        // The relay first: it waits on the sends' fences.
        #[cfg(target_arch = "x86_64")]
        if !self.release_paced(device) {
            return false;
        }
        if self.zc.delayed.is_none() {
            return true;
        }
        if !self.wait_async_slots(device) {
            return false;
        }
        if let Some(d) = self.zc.delayed.take() {
            // SAFETY: every submission that used them (keeps, show, composes) was just waited.
            unsafe {
                d.destroy(device);
                device.free_command_buffers(self.pool, &d.cmd);
            }
        }
        true
    }

    /// Makes the delayed present's buffers at `bytes` a frame (again, at another size, once nothing reads the old ones).
    fn ensure_delayed(&mut self, device: &ash::Device, instance: &ash::Instance, physical_device: vk::PhysicalDevice, bytes: u64) -> bool {
        if self.zc.delayed.as_ref().is_some_and(|d| d.frame_bytes == bytes) {
            return true;
        }
        if !self.release_delayed(device) {
            return false;
        }
        // SAFETY: plain property query.
        let props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let made: Vec<DeviceBuffer> = (0..2).filter_map(|_| DeviceBuffer::new(device, &props, bytes)).collect();
        // SAFETY: plain creations; each is destroyed below when the set is incomplete.
        let fences: Vec<vk::Fence> = (0..3).filter_map(|_| unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.ok()).collect();
        // SAFETY: the compose's own pool (reset-able buffers), used on the present's thread only.
        let cmds =
            unsafe { crate::loader_data::allocate_commands(device, &vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(3)) };
        match (made.len(), fences.len(), cmds) {
            (2, 3, Ok(cmds)) => {
                let mut b = made.into_iter();
                let mut next = || b.next().expect("two");
                self.zc.delayed = Some(Delayed {
                    frame_bytes: bytes,
                    raw: [next(), next()],
                    base: None,
                    cmd: [cmds[0], cmds[1], cmds[2]],
                    fence: [fences[0], fences[1], fences[2]],
                    armed: [false; 3],
                    kept: [false; 2],
                    kept_proxy: [false; 2],
                });
                true
            }
            (_, _, cmds) => {
                // SAFETY: none of it was used.
                unsafe {
                    for m in &made {
                        m.destroy(device);
                    }
                    for f in fences {
                        device.destroy_fence(f, None);
                    }
                    if let Ok(c) = cmds {
                        device.free_command_buffers(self.pool, &c);
                    }
                }
                false
            }
        }
    }

    /// The delayed present's relay (`super::pace`) over `port` (the channel's request side) and each pair's send,
    /// made on first use. `false` when they cannot be made or the relay ended: the present then makes every wait
    /// itself, for the life of this compose.
    #[cfg(target_arch = "x86_64")]
    pub fn ensure_paced(&mut self, device: &ash::Device, instance: &ash::Instance, port: impl FnOnce() -> Option<Box<dyn super::pace::Port>>) -> bool {
        if self.zc.paced_dead {
            return false;
        }
        if let Some(p) = &self.zc.paced {
            if !p.pacer.ended() {
                return true;
            }
            self.zc.paced_dead = true;
            return false;
        }
        // SAFETY: plain creations on the live device, each destroyed below when the set is incomplete.
        let made = unsafe {
            let fences: Vec<vk::Fence> = (0..2).filter_map(|_| device.create_fence(&vk::FenceCreateInfo::default(), None).ok()).collect();
            let cmds = crate::loader_data::allocate_commands(device, &vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(2));
            // SAFETY: the device outlives the relay (`release_paced` and `destroy` end it first), and so do the fences.
            let pacer = match (fences.len(), &cmds) {
                (2, Ok(_)) => port().and_then(|port| super::pace::Pacer::start(device.clone(), port)),
                _ => None,
            };
            match (pacer, cmds) {
                (Some(pacer), Ok(cmds)) => {
                    // The semaphores for the other device's sync fds, where this device can import them.
                    let sync = super::pace::has_semaphore_fd(device.handle())
                        .then(|| {
                            let made: Vec<vk::Semaphore> =
                                (0..ASYNC_SLOTS + 2).filter_map(|_| device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).ok()).collect();
                            if made.len() == ASYNC_SLOTS + 2 {
                                Some(SyncFd {
                                    api: ash::khr::external_semaphore_fd::Device::new(instance, device),
                                    compose: std::array::from_fn(|k| made[k]),
                                    send: [made[ASYNC_SLOTS], made[ASYNC_SLOTS + 1]],
                                })
                            } else {
                                for s in made {
                                    device.destroy_semaphore(s, None);
                                }
                                None
                            }
                        })
                        .flatten();
                    Some(Paced { cmd: [cmds[0], cmds[1]], fence: [fences[0], fences[1]], armed: [false; 2], pacer, sent: 0, sync, refused: false })
                }
                (_, cmds) => {
                    for f in fences {
                        device.destroy_fence(f, None);
                    }
                    if let Ok(c) = cmds {
                        device.free_command_buffers(self.pool, &c);
                    }
                    None
                }
            }
        };
        self.zc.paced_dead = made.is_none();
        self.zc.paced = made;
        self.zc.paced.is_some()
    }

    /// Whether a compose and a send can wait on the GPU for the other device's sync fd (`ComposeInputs::Delayed`'s
    /// `gate`, [`Self::send_delayed`]'s `after`): this device has `VK_KHR_external_semaphore_fd`.
    #[cfg(target_arch = "x86_64")]
    pub fn can_gate(&self) -> bool {
        self.zc.paced.as_ref().is_some_and(|p| p.sync.is_some() && !p.refused)
    }

    /// The delayed present's relay, once [`Self::ensure_paced`] made it.
    #[cfg(target_arch = "x86_64")]
    pub fn pacer(&self) -> Option<&super::pace::Pacer> {
        self.zc.paced.as_ref().map(|p| &p.pacer)
    }

    /// Sends the frame kept in pair `parity` (with its proxy, [`Self::keep_delayed`]) to the other GPU: its proxy copied
    /// into `proxy` (the proxy region on this device, `bytes` of it) on `queue`, behind the compose of the frame before
    /// (which reads the answer region: the server may write it again once this copy is done). Nothing is waited for
    /// here: the frame's number and the copy's fence go to the relay ([`super::pace::Token`]), which waits for the
    /// fence and posts the request. The server must be done with the proxy region before the copy runs: the caller
    /// knows the frame before is resolved, or gives `after`, the sync fd of the other device's submission of that
    /// frame (consumed, whatever the outcome), which the copy then waits for on the GPU. `None` when nothing was
    /// submitted.
    #[cfg(target_arch = "x86_64")]
    pub fn send_delayed(
        &mut self,
        device: &ash::Device,
        queue: vk::Queue,
        parity: usize,
        proxy: vk::Buffer,
        bytes: u64,
        after: Option<Gate>,
    ) -> Option<(u64, vk::Fence)> {
        let close = |gate: Option<Gate>| {
            if let Some(gate) = gate {
                // SAFETY: the caller's fd, handed over to this function and not used yet.
                unsafe { libc::close(gate.fd) };
            }
        };
        let Some(base) =
            self.zc.delayed.as_ref().filter(|d| d.kept_proxy[parity] && d.frame_bytes == bytes).and_then(|d| d.base.as_ref()).map(|b| b[parity].buffer)
        else {
            close(after);
            return None;
        };
        let Some(p) = self.zc.paced.as_mut() else {
            close(after);
            return None;
        };
        // The pair's last send is two frames old, and the relay is done with its fence (its frame was resolved).
        if p.armed[parity] && !wait_armed(device, &[Some(p.fence[parity])], "gpu::send_delayed reuse") {
            close(after);
            return None;
        }
        p.armed[parity] = false;
        let cmd = p.cmd[parity];
        // SAFETY: the pair's last send was waited; the buffers are live; nothing else writes the proxy region now.
        let recorded = unsafe {
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).is_ok()
                && device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).is_ok()
                && {
                    let before = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::MEMORY_READ)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[before],
                        &[],
                        &[],
                    );
                    device.cmd_copy_buffer(cmd, base, proxy, &[vk::BufferCopy::default().size(bytes)]);
                    let to_host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[to_host],
                        &[],
                        &[],
                    );
                    device.end_command_buffer(cmd).is_ok()
                }
        };
        if !recorded {
            close(after);
            return None;
        }
        let mut submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
        // Nothing to import into, or refused: the copy must not run under the server's read, so the frame before is
        // waited for here; resolved, the server is done with the region (answered or given up).
        let gate = match after {
            Some(after) => match p.take_gate(|sync| sync.send[parity], after) {
                Gated::Wait(semaphore) => Some(semaphore),
                Gated::Resolved(Some(_)) => None,
                Gated::Resolved(None) => return None,
            },
            None => None,
        };
        let (waits, stages) = ([gate.unwrap_or_default()], [vk::PipelineStageFlags::ALL_COMMANDS]);
        if gate.is_some() {
            submit = submit.wait_semaphores(&waits).wait_dst_stage_mask(&stages);
        }
        // SAFETY: the fence was waited and is reset here; the caller holds the queue (the present's).
        let submitted =
            unsafe { device.reset_fences(&[p.fence[parity]]).and_then(|()| crate::shared_queue::submit(device, queue, &[submit], p.fence[parity])) };
        if crate::note_vk(device.handle(), submitted).is_err() {
            if let Some(semaphore) = gate {
                // SAFETY: the submission that was to wait on it failed.
                unsafe { p.renew(device, semaphore) };
            }
            return None;
        }
        p.armed[parity] = true;
        p.sent += 1;
        self.zc.last_queue = Some(queue);
        Some((p.sent, p.fence[parity]))
    }

    /// Ends the relay and frees the sends: the relay first (the frame in its hand is resolved without an answer), then
    /// every send is waited. `false` when a wait failed: nothing is freed (drain before free), and it is not used again.
    #[cfg(target_arch = "x86_64")]
    pub fn release_paced(&mut self, device: &ash::Device) -> bool {
        let Some(p) = self.zc.paced.as_ref() else { return true };
        p.pacer.stop();
        if !wait_armed(device, &[p.armed[0].then_some(p.fence[0]), p.armed[1].then_some(p.fence[1])], "gpu::release_paced") {
            self.zc.paced_dead = true;
            return false;
        }
        if let Some(p) = self.zc.paced.take() {
            // SAFETY: the relay ended and both sends were just waited.
            unsafe {
                p.destroy(device);
                device.free_command_buffers(self.pool, &p.cmd);
            }
        }
        true
    }

    /// Whether the frames this composes come from an `*_SRGB` swapchain: the capture's blit to a small proxy then
    /// filters in linear light, and the ghost guard reduces the current frame the same way (`compose.comp`).
    pub fn set_capture_srgb(&mut self, srgb: bool) {
        self.capture_srgb = srgb;
    }

    /// Whether `gen_*` hold this answer generation, so a zero-copy compose can present it again
    /// (a carried frame) with no CPU copy of the answer anywhere.
    pub fn holds_generation(&self, generation: u64) -> bool {
        generation != 0 && self.zc.generation == generation && self.zc.frames.is_some()
    }

    /// Waits for every compose this `GpuCompose` has submitted. Only its own fences, so it is
    /// legal from any hook on any thread.
    pub fn wait_in_flight(&self, device: &ash::Device) -> bool {
        wait_armed(device, &self.all_armed(), "gpu::wait_in_flight")
    }

    /// The latest async compose GPU time read back since the last call (see
    /// [`crate::gpu_timer`]), for the caller to publish.
    pub fn take_compose_gpu_ms(&mut self) -> Option<f32> {
        self.compose_gpu_ms.take()
    }

    /// The queue family this compose's command buffers may be submitted to.
    pub fn queue_family(&self) -> u32 {
        self.queue_family
    }

    /// Makes this compose look as if it were built for `family`, for tests of the rebuild on a
    /// family change (lavapipe has one queue family).
    #[cfg(test)]
    pub(crate) fn pretend_queue_family(&mut self, family: u32) {
        self.queue_family = family;
    }

    pub fn retire_present_images(&mut self, images: &[vk::Image]) {
        self.present_semaphores.retire(images);
    }

    /// The semaphores the presents of composed frames wait on: the present path notes each wait
    /// ([`crate::present_sync::PresentSemaphores::note`]) and frees retired ones once it is complete.
    pub fn present_semaphores_mut(&mut self) -> &mut crate::present_sync::PresentSemaphores {
        &mut self.present_semaphores
    }

    /// # Safety
    /// No submitted work may still reference these handles (every compose's fence waited), and
    /// no present may still wait on its present semaphores: at device destruction, or after they were
    /// moved out ([`Self::present_semaphores_mut`]) to the compose that replaces this one.
    pub unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: forwarded from this function's own contract.
        unsafe {
            self.present_semaphores.destroy(device);
            for async_slot in &self.async_slots {
                async_slot.slot.destroy(device);
                if let Some(timer) = &async_slot.timer {
                    timer.destroy(device);
                }
            }
            if let Some(f) = &self.zc.frames {
                f.capture_target.destroy(device);
                f.gen_base.destroy(device);
                f.gen_answer.destroy(device);
            }
            if let Some(d) = &self.zc.delayed {
                d.destroy(device);
            }
            #[cfg(target_arch = "x86_64")]
            if let Some(p) = &self.zc.paced {
                // The relay ends first (its thread waits on the sends' fences).
                p.pacer.stop();
                p.destroy(device);
            }
            // Freeing imported memory never unmaps it: the mapping is `ShmClient`'s.
            if let Some(a) = &self.zc.answer_import {
                if a.resident.is_none() {
                    device.destroy_buffer(a.buffer, None);
                    device.free_memory(a.memory, None);
                }
            }
            device.destroy_command_pool(self.pool, None);
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline(self.hdr_pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
        }
    }
}

/// A real `VkInstance`/`VkDevice`/queue through the system Vulkan loader --
/// `None` if no loader/ICD is available in this environment (this crate's own
/// `examples/smoke.rs` doc comment already establishes lavapipe is enough, no real
/// GPU needed, for exactly this kind of check). Shared by every `#[test]` below
/// rather than each standing up its own instance/device.
///
/// With `NEURAL_FORGE_REQUIRE_VULKAN=1` (set in CI) a missing device panics instead of
/// letting every GPU test skip and pass. Each device handed out prints a
/// `[neural-forge-gpu-test] device acquired` line straight to stderr (past libtest's
/// capture) so CI can count the GPU tests that really ran.
#[cfg(test)]
pub(crate) fn test_device() -> Option<(ash::Entry, ash::Instance, vk::PhysicalDevice, ash::Device, vk::Queue, u32)> {
    let device = open_test_device();
    if device.is_none() && neural_forge_protocol::env::var("NEURAL_FORGE_REQUIRE_VULKAN").as_deref() == Some("1") {
        panic!("NEURAL_FORGE_REQUIRE_VULKAN=1 but no Vulkan device could be created (check VK_DRIVER_FILES / the lavapipe ICD)");
    }
    if device.is_some() {
        use std::io::Write;
        let _ = std::io::stderr().write_all(b"[neural-forge-gpu-test] device acquired\n");
    }
    device
}

#[cfg(test)]
fn open_test_device() -> Option<(ash::Entry, ash::Instance, vk::PhysicalDevice, ash::Device, vk::Queue, u32)> {
    // SAFETY: same reasoning as `examples/smoke.rs`'s identical call.
    let entry = unsafe { ash::Entry::load() }.ok()?;
    let (instance, surface) = test_instance(&entry)?;
    // SAFETY: `instance` was just created and outlives every use of `physical_device`.
    let physical_device = *unsafe { instance.enumerate_physical_devices() }.ok()?.first()?;
    let queue_family = 0;
    let queue_info = [vk::DeviceQueueCreateInfo::default().queue_family_index(queue_family).queue_priorities(&[1.0])];
    let extension_names = test_device_extensions(&instance, physical_device, surface, &[]);
    let device_create_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info).enabled_extension_names(&extension_names);
    // SAFETY: `device_create_info` is valid; every physical device has a family 0
    // (the Vulkan spec guarantees at least one queue family).
    let device = unsafe { instance.create_device(physical_device, &device_create_info, None) }.ok()?;
    // SAFETY: `device`/family/index 0 match what `device_create_info` just requested.
    let queue = unsafe { device.get_device_queue(queue_family, 0) };
    Some((entry, instance, physical_device, device, queue, queue_family))
}

/// A Vulkan 1.3 instance for a test device, with `VK_KHR_surface` when the loader offers it (the
/// `bool`), which `VK_KHR_swapchain` on the device needs ([`test_device_extensions`]).
#[cfg(test)]
pub(crate) fn test_instance(entry: &ash::Entry) -> Option<(ash::Instance, bool)> {
    let surface_name = ash::khr::surface::NAME;
    // SAFETY: a plain query on the loaded entry.
    let surface = unsafe { entry.enumerate_instance_extension_properties(None) }
        // SAFETY: each name is a NUL-terminated array.
        .is_ok_and(|e| e.iter().any(|x| unsafe { std::ffi::CStr::from_ptr(x.extension_name.as_ptr()) } == surface_name));
    let names = [surface_name.as_ptr()];
    let app_info = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    let create_info = vk::InstanceCreateInfo::default().application_info(&app_info).enabled_extension_names(if surface { &names } else { &[] });
    // SAFETY: `create_info` is valid.
    let instance = unsafe { entry.create_instance(&create_info, None) }.ok()?;
    Some((instance, surface))
}

/// The extensions a test device is created with: `extra` (each one the caller found offered) and
/// `VK_KHR_swapchain` when the device offers it and the instance has `VK_KHR_surface` (`surface`;
/// lavapipe has both). The capture and composition paths move images to and from `PRESENT_SRC_KHR`,
/// a layout that exists only with that extension enabled, as it is on every device the layer sees a
/// present on.
#[cfg(test)]
pub(crate) fn test_device_extensions(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    surface: bool,
    extra: &[&'static std::ffi::CStr],
) -> Vec<*const std::ffi::c_char> {
    let swapchain = ash::khr::swapchain::NAME;
    // SAFETY: `physical_device` is the instance's own; each name is a NUL-terminated array.
    let offered = surface
        && unsafe { instance.enumerate_device_extension_properties(physical_device) }
            .is_ok_and(|e| e.iter().any(|x| unsafe { std::ffi::CStr::from_ptr(x.extension_name.as_ptr()) } == swapchain));
    extra.iter().copied().chain(offered.then_some(swapchain)).map(std::ffi::CStr::as_ptr).collect()
}

/// [`test_device`] with `VK_EXT_descriptor_buffer` and buffer device addresses enabled (the binding model
/// vkd3d-proton uses on NVIDIA): `None` when there is no Vulkan device or it lacks either (the tests that
/// need it skip then).
#[cfg(test)]
pub(crate) fn test_device_with_descriptor_buffer() -> Option<(ash::Entry, ash::Instance, vk::PhysicalDevice, ash::Device, vk::Queue, u32)> {
    // SAFETY: same reasoning as `test_device`.
    let entry = unsafe { ash::Entry::load() }.ok()?;
    let (instance, surface) = test_instance(&entry)?;
    let physical_device = *unsafe { instance.enumerate_physical_devices() }.ok()?.first()?;
    let name = ash::ext::descriptor_buffer::NAME;
    let offered = unsafe { instance.enumerate_device_extension_properties(physical_device) }
        .is_ok_and(|e| e.iter().any(|x| unsafe { std::ffi::CStr::from_ptr(x.extension_name.as_ptr()) } == name));
    let mut db = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
    let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut db).push_next(&mut v12);
    // SAFETY: a plain query into a valid chain.
    unsafe { instance.get_physical_device_features2(physical_device, &mut features) };
    if !offered || db.descriptor_buffer == 0 || v12.buffer_device_address == 0 {
        // SAFETY: nothing was made from it.
        unsafe { instance.destroy_instance(None) };
        return None;
    }
    let mut db = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default().descriptor_buffer(true);
    let mut v12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
    let names = test_device_extensions(&instance, physical_device, surface, &[name]);
    let queue_info = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&[1.0])];
    let info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info).enabled_extension_names(&names).push_next(&mut db).push_next(&mut v12);
    // SAFETY: a valid create info whose features the device has.
    let device = unsafe { instance.create_device(physical_device, &info, None) }.ok()?;
    // SAFETY: family 0, index 0, as requested.
    let queue = unsafe { device.get_device_queue(0, 0) };
    use std::io::Write;
    let _ = std::io::stderr().write_all(b"[neural-forge-gpu-test] device acquired\n");
    Some((entry, instance, physical_device, device, queue, 0))
}

/// [`test_device`] with `VK_EXT_external_memory_host` enabled -- `None` when there is no
/// Vulkan device, or it does not advertise the extension (the zero-copy tests skip then).
#[cfg(test)]
pub(crate) fn test_device_with_external_memory_host() -> Option<(ash::Entry, ash::Instance, vk::PhysicalDevice, ash::Device, vk::Queue, u32)> {
    // SAFETY: same reasoning as `test_device`.
    let entry = unsafe { ash::Entry::load() }.ok()?;
    let (instance, surface) = test_instance(&entry)?;
    let physical_device = *unsafe { instance.enumerate_physical_devices() }.ok()?.first()?;
    let supported = unsafe { instance.enumerate_device_extension_properties(physical_device) }.is_ok_and(|extensions| {
        extensions.iter().any(|e| unsafe { std::ffi::CStr::from_ptr(e.extension_name.as_ptr()) } == crate::EXTERNAL_MEMORY_HOST_EXTENSION)
    });
    if !supported {
        unsafe { instance.destroy_instance(None) };
        return None;
    }
    let queue_family = 0;
    let queue_info = [vk::DeviceQueueCreateInfo::default().queue_family_index(queue_family).queue_priorities(&[1.0])];
    // With sync-fd semaphores where the driver has them (the delayed present's wait for the answer on the GPU).
    let semaphore_fd = ash::khr::external_semaphore_fd::NAME;
    let has_semaphore_fd = unsafe { instance.enumerate_device_extension_properties(physical_device) }
        .is_ok_and(|e| e.iter().any(|x| unsafe { std::ffi::CStr::from_ptr(x.extension_name.as_ptr()) } == semaphore_fd));
    let wanted: &[&'static std::ffi::CStr] =
        if has_semaphore_fd { &[crate::EXTERNAL_MEMORY_HOST_EXTENSION, semaphore_fd] } else { &[crate::EXTERNAL_MEMORY_HOST_EXTENSION] };
    let extension_names = test_device_extensions(&instance, physical_device, surface, wanted);
    let device_create_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info).enabled_extension_names(&extension_names);
    let device = unsafe { instance.create_device(physical_device, &device_create_info, None) }.ok()?;
    let queue = unsafe { device.get_device_queue(queue_family, 0) };
    Some((entry, instance, physical_device, device, queue, queue_family))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small host-visible/host-coherent buffer pre-filled with `bytes`, for
    /// uploading test fixture content into an image via `cmd_copy_buffer_to_image`.
    /// Caller destroys/frees both returned handles once the upload's fence signals.
    fn build_upload_staging(device: &ash::Device, mem_props: &vk::PhysicalDeviceMemoryProperties, bytes: &[u8]) -> (vk::Buffer, vk::DeviceMemory) {
        let buf_info =
            vk::BufferCreateInfo::default().size(bytes.len() as u64).usage(vk::BufferUsageFlags::TRANSFER_SRC).sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { device.create_buffer(&buf_info, None) }.unwrap();
        let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let type_index =
            find_memory_type(mem_props, reqs.memory_type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT).unwrap();
        let memory =
            unsafe { device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(type_index), None) }.unwrap();
        unsafe { device.bind_buffer_memory(buffer, memory, 0).unwrap() };
        let ptr = unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }.unwrap().cast::<u8>();
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
        unsafe { device.unmap_memory(memory) };
        (buffer, memory)
    }

    /// Composes `answer` (and `proxy`, the frame the model was shown) onto a target holding
    /// `current` through the real async path on lavapipe, and reads the result back. `None` when
    /// no Vulkan device is available.
    fn compose_once(width: u32, height: u32, current: &[u8], proxy: &[u8], answer: &[u8], params: ComposeParams) -> Option<Vec<u8>> {
        compose_once_scaled(width, height, current, proxy, answer, (width, height), None, None, params)
    }

    /// [`compose_once`] with the model's answer at `answer_dims`, and optionally the small proxy it
    /// was shown (which puts the transfer modes in play).
    #[allow(clippy::too_many_arguments)]
    fn compose_once_scaled(
        width: u32,
        height: u32,
        current: &[u8],
        proxy: &[u8],
        answer: &[u8],
        answer_dims: (u32, u32),
        proxy_small: Option<&[u8]>,
        held: Option<&[u8]>,
        params: ComposeParams,
    ) -> Option<Vec<u8>> {
        compose_once_ordered(width, height, current, proxy, answer, answer_dims, proxy_small, held, params, false)
    }

    thread_local! {
        /// Tests: the next [`compose_once_ordered`] on this thread composes as for an `*_SRGB` swapchain
        /// ([`GpuCompose::set_capture_srgb`]).
        static COMPOSE_SRGB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// [`compose_once_scaled`] with the frame's channel order: `bgr_order` for a `B8G8R8A8` swapchain.
    #[allow(clippy::too_many_arguments)]
    fn compose_once_ordered(
        width: u32,
        height: u32,
        current: &[u8],
        proxy: &[u8],
        answer: &[u8],
        answer_dims: (u32, u32),
        proxy_small: Option<&[u8]>,
        held: Option<&[u8]>,
        params: ComposeParams,
        bgr_order: bool,
    ) -> Option<Vec<u8>> {
        let (_entry, instance, physical_device, device, queue, queue_family) = test_device()?;
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.unwrap();
        let mut gpu = GpuCompose::new(&device, queue_family).expect("GpuCompose::new");
        gpu.set_capture_srgb(COMPOSE_SRGB.with(std::cell::Cell::get));
        let target = make_target_image(&device, &mem_props, width, height);
        let staging = build_upload_staging(&device, &mem_props, current);
        let cmd = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )
        }
        .unwrap()[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
        unsafe {
            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            let to_dst = image_barrier(
                target.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
            );
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_dst],
            );
            device.cmd_copy_buffer_to_image(cmd, staging.0, target.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[image_copy_region(width, height, 0)]);
            let to_present = image_barrier(
                target.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::empty(),
            );
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_present],
            );
            device.end_command_buffer(cmd).unwrap();
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd))], fence).unwrap();
            device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            device.destroy_buffer(staging.0, None);
            device.free_memory(staging.1, None);
        }
        let sem = gpu
            .present_temporal_delta_async(
                &device,
                &instance,
                physical_device,
                queue,
                width,
                height,
                answer_dims.0,
                answer_dims.1,
                ComposeInputs::Cpu { base: proxy, answer, proxy_small, held_original: held },
                1,
                bgr_order,
                target.image,
                params,
            )
            .expect("compose");
        let wait_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
        let stage = vk::PipelineStageFlags::ALL_COMMANDS;
        unsafe {
            device
                .queue_submit(
                    queue,
                    &[vk::SubmitInfo::default().wait_semaphores(std::slice::from_ref(&sem)).wait_dst_stage_mask(std::slice::from_ref(&stage))],
                    wait_fence,
                )
                .unwrap();
            device.wait_for_fences(&[wait_fence], true, u64::MAX).unwrap();
            device.destroy_fence(wait_fence, None);
        }
        let out = read_back_image(&device, &mem_props, queue, pool, target.image, width, height);
        unsafe {
            device.destroy_fence(fence, None);
            target.destroy(&device);
            gpu.destroy(&device);
            device.destroy_command_pool(pool, None);
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
        Some(out)
    }

    /// A `B8G8R8A8` frame (R and B swapped in memory, `bgr_order`) composes to the same true colours
    /// as the same frame in `R8G8B8A8`: the shader reads and writes through the swizzle, so a BGRA
    /// swapchain never gets a channel-swapped picture (the 2026-09-11 blue-tint bug).
    #[test]
    fn bgr_order_composes_the_same_true_colours_as_rgb_order() {
        let (width, height) = (8u32, 8u32);
        let n = (width * height) as usize;
        let frame: Vec<u8> = (0..n)
            .flat_map(|i| {
                let t = (i * 37 % 256) as u8;
                [t, t.wrapping_add(64), t.wrapping_add(128), 255]
            })
            .collect();
        let answer: Vec<u8> = (0..n)
            .flat_map(|i| {
                let t = (i * 53 % 256) as u8;
                [t.wrapping_add(20), t, t.wrapping_add(200), 255]
            })
            .collect();
        let swap = |v: &[u8]| v.as_chunks::<4>().0.iter().flat_map(|p| [p[2], p[1], p[0], p[3]]).collect::<Vec<u8>>();
        let params = ComposeParams {
            colour_strength: 0.7,
            transfer_strength: 0.8,
            max_ratio: 2.0,
            ghost_guard: 0.0,
            compare: Compare::default(),
            colour_trust: 2.0,
            ratio_smooth: 1.0,
            transfer: 1,
            model_small: false,
            white_point: 1.0,
            debug_view: 0,
            debug_scale: 1.0,
            proxy_encoded: true,
            reversible_mode: 0,
            pq10: None,
        };
        let Some(rgb) = compose_once_ordered(width, height, &frame, &frame, &answer, (width, height), None, None, params, false) else {
            eprintln!("bgr_order_composes_the_same_true_colours_as_rgb_order: no Vulkan device, skipping");
            return;
        };
        let bgr =
            compose_once_ordered(width, height, &swap(&frame), &swap(&frame), &swap(&answer), (width, height), None, None, params, true).expect("compose");
        assert_ne!(rgb, frame, "the answer must change the frame for this to test anything");
        assert_eq!(swap(&bgr), rgb, "the BGRA run's true colours differ from the RGBA run's");
    }

    /// Ratio smoothing flattens a lone bright pixel in the model's answer to its neighbourhood;
    /// colour trust shortens a large colour swing without reversing it.
    #[test]
    fn ratio_smoothing_and_colour_trust() {
        let (w, h) = (16u32, 16u32);
        let grey: Vec<u8> = (0..w * h).flat_map(|_| [120u8, 120, 120, 255]).collect();
        let mut speckle = grey.clone();
        let centre = ((8 * w + 8) * 4) as usize;
        speckle[centre..centre + 3].copy_from_slice(&[200, 200, 200]);
        let base = ComposeParams {
            colour_strength: 0.0,
            transfer_strength: 1.0,
            max_ratio: 2.0,
            ghost_guard: 0.0,
            compare: Compare::default(),
            colour_trust: 2.0,
            ratio_smooth: 0.0,
            transfer: 0,
            model_small: false,
            white_point: 1.0,
            debug_view: 0,
            debug_scale: 1.0,
            proxy_encoded: true,
            reversible_mode: 0,
            pq10: None,
        };
        let Some(sharp) = compose_once(w, h, &grey, &grey, &speckle, base) else {
            eprintln!("ratio smoothing test: no Vulkan device, skipping");
            return;
        };
        let smooth = compose_once(w, h, &grey, &grey, &speckle, ComposeParams { ratio_smooth: 1.0, ..base }).unwrap();
        let (s_px, m_px) = (sharp[centre], smooth[centre]);
        assert!(s_px > 155, "without smoothing the speckle comes through, capped by the 2x guard ({s_px}, ~165)");
        assert!(m_px < s_px - 15, "smoothing must flatten the speckle toward its neighbours: {s_px} -> {m_px}");
        let neighbour = ((8 * w + 9) * 4) as usize;
        assert!(smooth[neighbour] > sharp[neighbour], "and spread a little of it to the neighbours");

        // The model turns a bluish frame red. (The composition takes the model's hue *direction* at
        // the frame's own saturation, so the frame needs some colour to rotate.) Trust 0: the frame's
        // hue; a small trust shortens the swing; more trust moves further the same way, never back.
        let blue: Vec<u8> = (0..w * h).flat_map(|_| [100u8, 120, 160, 255]).collect();
        let red: Vec<u8> = (0..w * h).flat_map(|_| [170u8, 110, 100, 255]).collect();
        let coloured = ComposeParams { colour_strength: 1.0, ..base };
        let none = compose_once(w, h, &blue, &blue, &red, ComposeParams { colour_trust: 0.0, ..coloured }).unwrap();
        let little = compose_once(w, h, &blue, &blue, &red, ComposeParams { colour_trust: 0.1, ..coloured }).unwrap();
        let lots = compose_once(w, h, &blue, &blue, &red, ComposeParams { colour_trust: 4.0, ..coloured }).unwrap();
        let chroma = |px: &[u8]| i32::from(px[0]) - i32::from(px[1]);
        let (c0, c1, c2) = (chroma(&none[centre..]), chroma(&little[centre..]), chroma(&lots[centre..]));
        assert!(c0 < 0, "trust 0 keeps the frame's own (blue) hue: {c0}");
        assert!(c1 > c0 && c2 > c1, "more trust, more of the model's red, never reversed: {c0} {c1} {c2}");
    }

    /// Debug views on a real device. 1/2/3 match the CPU reference's semantics exactly (original,
    /// raw answer, amplified diff); 4 is the colour-trust bound shown as green (passing)/red (held
    /// back); 5 is the colour before that bound, which upstream's own doc comment says should not
    /// itself depend on how much of it the bound lets through.
    #[test]
    fn debug_views() {
        let (w, h) = (16u32, 16u32);
        let blue: Vec<u8> = (0..w * h).flat_map(|_| [100u8, 120, 160, 255]).collect();
        let red: Vec<u8> = (0..w * h).flat_map(|_| [170u8, 110, 100, 255]).collect();
        let centre = ((8 * w + 8) * 4) as usize;
        let base = ComposeParams {
            colour_strength: 1.0,
            transfer_strength: 1.0,
            max_ratio: 2.0,
            ghost_guard: 0.0,
            compare: Compare::default(),
            colour_trust: 0.5,
            ratio_smooth: 0.0,
            transfer: 0,
            model_small: false,
            white_point: 1.0,
            debug_view: 0,
            debug_scale: 1.0,
            proxy_encoded: true,
            reversible_mode: 0,
            pq10: None,
        };

        let Some(normal) = compose_once(w, h, &blue, &blue, &red, base) else {
            eprintln!("debug_views test: no Vulkan device, skipping");
            return;
        };
        let original = compose_once(w, h, &blue, &blue, &red, ComposeParams { debug_view: 1, ..base }).unwrap();
        let raw_answer = compose_once(w, h, &blue, &blue, &red, ComposeParams { debug_view: 2, ..base }).unwrap();
        let diff = compose_once(w, h, &blue, &blue, &red, ComposeParams { debug_view: 3, ..base }).unwrap();
        let trust_view = compose_once(w, h, &blue, &blue, &red, ComposeParams { debug_view: 4, ..base }).unwrap();
        let pre_bound = compose_once(w, h, &blue, &blue, &red, ComposeParams { debug_view: 5, ..base }).unwrap();

        let px = |out: &[u8]| (out[centre], out[centre + 1], out[centre + 2]);
        let (ob, og, obl) = px(&original);
        assert!(
            (i32::from(ob) - 100).abs() <= 2 && (i32::from(og) - 120).abs() <= 2 && (i32::from(obl) - 160).abs() <= 2,
            "view 1 is the original frame: got ({ob},{og},{obl})"
        );

        let (rr, rg, rb) = px(&raw_answer);
        assert!(
            (i32::from(rr) - 170).abs() <= 2 && (i32::from(rg) - 110).abs() <= 2 && (i32::from(rb) - 100).abs() <= 2,
            "view 2 is the model's raw answer: got ({rr},{rg},{rb})"
        );

        // View 3 is 0.5 + (normal - original) * 4: it must actually move away from mid-gray here
        // (there is a real composited edit to show), and in the direction the real edit moved.
        let (dr, _dg, _db) = px(&diff);
        let (nr, _ng, _nb) = px(&normal);
        assert!(i32::from(dr) != 128, "view 3 must show something other than flat mid-gray when there is a real edit");
        assert!((i32::from(dr) > 128) == (i32::from(nr) > 100), "view 3's direction must match the real edit's direction");

        // View 4: colour_trust 0.5 against this swing does not let the correction through whole
        // (asserted by the colour_trust test already), so red (held back) must dominate green.
        let (tr, tg, _tb) = px(&trust_view);
        assert!(tr > tg, "view 4 must show red (held back) where the bound is actually engaging: r={tr} g={tg}");

        // View 5 is the colour before the bound -- it must not depend on colour_trust at all.
        let pre_bound_low_trust = compose_once(w, h, &blue, &blue, &red, ComposeParams { debug_view: 5, colour_trust: 0.0, ..base }).unwrap();
        let pre_bound_high_trust = compose_once(w, h, &blue, &blue, &red, ComposeParams { debug_view: 5, colour_trust: 4.0, ..base }).unwrap();
        assert_eq!(px(&pre_bound), px(&pre_bound_low_trust), "view 5 must not move with colour_trust");
        assert_eq!(px(&pre_bound), px(&pre_bound_high_trust), "view 5 must not move with colour_trust");
        // And it must differ from the normal (bounded) result, since the bound is actually engaging.
        assert_ne!(px(&pre_bound), px(&normal), "view 5 (pre-bound) must differ from the normal composited result when the bound engages");

        // debug_scale amplifies view 5 alone: at 1.0 it must match the unscaled pre_bound above,
        // and a larger scale must push the (already above mid-tone) red channel higher still.
        let pre_bound_scale1 = compose_once(w, h, &blue, &blue, &red, ComposeParams { debug_view: 5, debug_scale: 1.0, ..base }).unwrap();
        let pre_bound_scale3 = compose_once(w, h, &blue, &blue, &red, ComposeParams { debug_view: 5, debug_scale: 3.0, ..base }).unwrap();
        assert_eq!(px(&pre_bound), px(&pre_bound_scale1), "debug_scale 1.0 must match the default (unscaled)");
        let (r1, _, _) = px(&pre_bound_scale1);
        let (r3, _, _) = px(&pre_bound_scale3);
        assert!(r3 > r1, "a larger debug_scale must push the amplified colour further: r1={r1} r3={r3}");
        // debug_scale must not leak into any other view.
        let normal_scale3 = compose_once(w, h, &blue, &blue, &red, ComposeParams { debug_scale: 3.0, ..base }).unwrap();
        assert_eq!(px(&normal), px(&normal_scale3), "debug_scale must only affect view 5");

        // colour_strength 0 (luminance-only, no colour ever computed): 4/5 fall back to the
        // normal result rather than a stale sentinel, since colour_allow_debug/pre_bound_debug
        // are only set inside mode 2's colour_strength > 0 branch.
        let no_colour = ComposeParams { colour_strength: 0.0, ..base };
        let no_colour_normal = compose_once(w, h, &blue, &blue, &red, no_colour).unwrap();
        let no_colour_view4 = compose_once(w, h, &blue, &blue, &red, ComposeParams { debug_view: 4, ..no_colour }).unwrap();
        assert_eq!(px(&no_colour_normal), px(&no_colour_view4), "view 4 falls back to the normal result where colour is never computed");
    }

    /// Debug view 2 is the model's answer as it arrived, also when a transfer mode rewrote the
    /// answer it composes from (the model at half size, matched residual).
    #[test]
    fn debug_view_2_shows_the_answer_the_model_gave() {
        let (w, h, sw, sh) = (16u32, 8u32, 8u32, 4u32);
        let frame: Vec<u8> = (0..w * h).flat_map(|_| [60u8, 60, 60, 255]).collect();
        let small_proxy: Vec<u8> = (0..sw * sh).flat_map(|_| [100u8, 100, 100, 255]).collect();
        let answer: Vec<u8> = (0..sw * sh).flat_map(|_| [85u8, 85, 85, 255]).collect();
        let params = ComposeParams {
            colour_strength: 0.0,
            transfer_strength: 1.0,
            max_ratio: 2.0,
            ghost_guard: 0.0,
            compare: Compare::default(),
            colour_trust: 2.0,
            ratio_smooth: 0.0,
            transfer: 1,
            model_small: false,
            white_point: 1.0,
            debug_view: 2,
            debug_scale: 1.0,
            proxy_encoded: true,
            reversible_mode: 0,
            pq10: None,
        };
        let Some(out) = compose_once_scaled(w, h, &frame, &frame, &answer, (sw, sh), Some(&small_proxy), None, params) else {
            eprintln!("debug view 2 test: no Vulkan device, skipping");
            return;
        };
        let centre = ((4 * w + 8) * 4) as usize;
        assert!(out[centre].abs_diff(85) <= 2, "view 2 shows the answer (85), not the rewritten one: {}", out[centre]);
    }

    /// The composed frame keeps the frame's own alpha.
    #[test]
    fn the_frames_alpha_is_kept() {
        let (w, h) = (8u32, 8u32);
        let frame: Vec<u8> = (0..w * h).flat_map(|_| [100u8, 120, 160, 77]).collect();
        let answer: Vec<u8> = (0..w * h).flat_map(|_| [170u8, 110, 100, 255]).collect();
        let params = ComposeParams {
            colour_strength: 1.0,
            transfer_strength: 1.0,
            max_ratio: 2.0,
            ghost_guard: 0.0,
            compare: Compare::default(),
            colour_trust: 2.0,
            ratio_smooth: 0.0,
            transfer: 1,
            model_small: false,
            white_point: 1.0,
            debug_view: 0,
            debug_scale: 1.0,
            proxy_encoded: true,
            reversible_mode: 0,
            pq10: None,
        };
        let Some(out) = compose_once(w, h, &frame, &frame, &answer, params) else { return };
        assert_ne!(out[..3], frame[..3], "the answer changed the colour");
        assert!(out.chunks(4).all(|p| p[3] == 77), "alpha {:?}", &out[..4]);
    }

    /// Transfer modes with the model at half size. With no edit every mode hands back the frame;
    /// with a uniform brightening, native + edit keeps the frame's own sharp edge (the enlarged
    /// answer is blurred across it) and still brightens both sides.
    #[test]
    fn transfer_modes_when_the_model_ran_small() {
        let (w, h) = (32u32, 8u32);
        let (sw, sh) = (16u32, 4u32);
        // A hard dark/light edge at x = 16.
        let frame: Vec<u8> = (0..w * h).flat_map(|i| if i % w < 16 { [60u8, 60, 60, 255] } else { [180u8, 180, 180, 255] }).collect();
        let small: Vec<u8> = (0..sw * sh).flat_map(|i| if i % sw < 8 { [60u8, 60, 60, 255] } else { [180u8, 180, 180, 255] }).collect();
        let brighter: Vec<u8> = small.chunks(4).flat_map(|p| [p[0] + 25, p[1] + 25, p[2] + 25, 255]).collect();
        let base = ComposeParams {
            colour_strength: 0.0,
            transfer_strength: 1.0,
            max_ratio: 2.0,
            ghost_guard: 0.0,
            compare: Compare::default(),
            colour_trust: 2.0,
            ratio_smooth: 0.0,
            transfer: 0,
            model_small: false,
            white_point: 1.0,
            debug_view: 0,
            debug_scale: 1.0,
            proxy_encoded: true,
            reversible_mode: 0,
            pq10: None,
        };
        let px = |out: &[u8], x: u32| i32::from(out[((4 * w + x) * 4) as usize]);
        for transfer in [0u32, 1, 2] {
            let Some(out) = compose_once_scaled(w, h, &frame, &frame, &small, (sw, sh), Some(&small), None, ComposeParams { transfer, ..base }) else {
                eprintln!("transfer test: no Vulkan device, skipping");
                return;
            };
            for x in [2, 15, 16, 30] {
                assert!((px(&out, x) - px(&frame, x)).abs() <= 3, "transfer {transfer}: no edit must leave x={x} alone ({} vs {})", px(&out, x), px(&frame, x));
            }
        }
        let native = compose_once_scaled(w, h, &frame, &frame, &brighter, (sw, sh), Some(&small), None, ComposeParams { transfer: 2, ..base }).unwrap();
        let classic = compose_once_scaled(w, h, &frame, &frame, &brighter, (sw, sh), Some(&small), None, ComposeParams { transfer: 0, ..base }).unwrap();
        let residual = compose_once_scaled(w, h, &frame, &frame, &brighter, (sw, sh), Some(&small), None, ComposeParams { transfer: 1, ..base }).unwrap();
        // Classic reads the enlargement's blur as part of the edit and rings at the edge (measured:
        // the dark side dips to 77 against a flat 84); the other two leave the edge pixel at the
        // level of its own side.
        assert!(px(&classic, 2) - px(&classic, 15) >= 4, "classic rings at the edge (the artifact the modes exist for)");
        for (name, out) in [("residual", &residual), ("native", &native)] {
            assert!((px(out, 15) - px(out, 2)).abs() <= 2, "{name}: the edge pixel matches its flat side");
        }
        let edge_before = px(&frame, 16) - px(&frame, 15);
        let edge_after = px(&native, 16) - px(&native, 15);
        assert!(px(&native, 2) > px(&frame, 2) && px(&native, 30) > px(&frame, 30), "native + edit brightens both sides");
        assert!((edge_after - edge_before).abs() * 5 <= edge_before, "native + edit keeps the edge sharp: {edge_before} -> {edge_after}");
    }

    /// With no edit from the model (its answer equals the encoded proxy it was shown) the frame
    /// comes back unchanged, whatever the white point and above the knee too. The answer is in the
    /// encoded space (frame / white point, then the knee); comparing it with the raw frame used to
    /// dim every highlight.
    #[test]
    fn no_edit_is_identity_across_white_points_and_highlights() {
        let srgb_to_lin = |c: u8| {
            let c = f32::from(c) / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        };
        let lin_to_srgb = |l: f32| {
            let l = l.clamp(0.0, 1.0);
            let c = if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
            (c * 255.0).round() as u8
        };
        let knee = |l: f32| if l > 0.75 { 0.75 + 0.25 * (1.0 - (-(l - 0.75) / 0.25).exp()) } else { l };
        let (w, h) = (16u32, 16u32);
        let base = ComposeParams {
            colour_strength: 0.0,
            transfer_strength: 1.0,
            max_ratio: 2.0,
            ghost_guard: 0.0,
            compare: Compare::default(),
            colour_trust: 2.0,
            ratio_smooth: 0.0,
            transfer: 0,
            model_small: false,
            white_point: 1.0,
            debug_view: 0,
            debug_scale: 1.0,
            proxy_encoded: true,
            reversible_mode: 0,
            pq10: None,
        };
        // Also with ratio smoothing and the ghost guard on: their neighbourhood taps of the proxy go
        // through the same encode as the centre's.
        for (smooth, ghost) in [(0.0f32, 0.0f32), (1.0, 1.0)] {
            for (value, wp) in [(90u8, 1.0f32), (90, 0.5), (230, 1.0), (240, 1.0)] {
                let frame: Vec<u8> = (0..w * h).flat_map(|_| [value, value, value, 255]).collect();
                let encoded = lin_to_srgb(knee(srgb_to_lin(value) / wp));
                let answer: Vec<u8> = (0..w * h).flat_map(|_| [encoded, encoded, encoded, 255]).collect();
                let params = ComposeParams { white_point: wp, ratio_smooth: smooth, ghost_guard: ghost, ..base };
                let Some(out) = compose_once(w, h, &frame, &frame, &answer, params) else {
                    eprintln!("white point test: no Vulkan device, skipping");
                    return;
                };
                let got = out[((8 * w + 8) * 4) as usize];
                assert!(
                    (i32::from(got) - i32::from(value)).abs() <= 2,
                    "frame {value} at white point {wp} (smoothing {smooth}, ghost guard {ghost}): expected ~{value}, got {got}"
                );
            }
        }
    }

    /// The same, for every encode curve and a white point below 1, on saturated colours: the
    /// composition must rebuild the frame's proxy with the curve the encode used (including the
    /// knee's peak step, which keeps a saturated pixel's hue), or an unedited answer is read as
    /// an edit and the frame shifts.
    #[test]
    fn no_edit_is_identity_for_every_encode_curve() {
        use neural_forge_protocol::enums::reversible_mode;
        let (w, h) = (16u32, 16u32);
        let base = ComposeParams {
            colour_strength: 1.0,
            transfer_strength: 1.0,
            max_ratio: 2.0,
            ghost_guard: 0.0,
            compare: Compare::default(),
            colour_trust: 2.0,
            ratio_smooth: 0.0,
            transfer: 0,
            model_small: false,
            white_point: 1.0,
            debug_view: 0,
            debug_scale: 1.0,
            proxy_encoded: true,
            reversible_mode: 0,
            pq10: None,
        };
        let colours: [[u8; 3]; 4] = [[250, 60, 20], [30, 90, 245], [200, 200, 200], [120, 140, 60]];
        let frame: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let c = colours[(i % 4) as usize];
                [c[0], c[1], c[2], 255]
            })
            .collect();
        for (mode, wp, smooth) in
            [reversible_mode::KNEE, reversible_mode::NEUTWO, reversible_mode::NEUTWO_REPLACE, reversible_mode::HYBRID, reversible_mode::HYBRID_REPLACE]
                .into_iter()
                .flat_map(|m| [1.0f32, 0.8].into_iter().flat_map(move |wp| [0.0f32, 1.0].map(|s| (m, wp, s))))
        {
            {
                let answer: Vec<u8> = frame
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|p| crate::composition::encode::reference_encode_pixel([p[0], p[1], p[2], p[3]], false, wp, mode))
                    .collect();
                // Ratio smoothing and the ghost guard on as well (`smooth`): their taps are encoded too.
                let params = ComposeParams { white_point: wp, reversible_mode: mode, ratio_smooth: smooth, ghost_guard: smooth, ..base };
                let Some(out) = compose_once(w, h, &frame, &frame, &answer, params) else {
                    eprintln!("encode curve test: no Vulkan device, skipping");
                    return;
                };
                let worst = out
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(frame.as_chunks::<4>().0.iter())
                    .flat_map(|(o, f)| (0..3).map(move |c| (i32::from(o[c]) - i32::from(f[c])).abs()))
                    .max()
                    .unwrap_or(0);
                assert!(
                    worst <= 3,
                    "curve {mode} at white point {wp} (smoothing and ghost guard {smooth}): an unedited answer moved the frame by up to {worst}"
                );
            }
        }
    }

    /// A submit that fails after its fence was reset leaves that fence unsignaled with nothing to
    /// signal it: no wait may then sit on it for the whole timeout (and report a stall).
    #[test]
    fn a_failed_submit_leaves_no_slot_waiting_on_its_fence() {
        let Some((_entry, _instance, _physical, device, _queue, family)) = test_device() else { return };
        let mut gpu = GpuCompose::new(&device, family).expect("compose resources");
        // What every submit site does when `vkQueueSubmit` fails: the fence was reset, nothing was submitted.
        assert!(gpu.async_slots[0].slot.reset(&device));
        assert!(gpu.async_slots[1].slot.reset(&device));
        let started = std::time::Instant::now();
        assert!(gpu.wait_in_flight(&device), "waited on a fence nothing will signal");
        assert!(gpu.wait_async_slots(&device));
        assert!(started.elapsed() < std::time::Duration::from_secs(1), "the waits sat out the timeout ({:?})", started.elapsed());
        // SAFETY: nothing of it was submitted.
        unsafe { gpu.destroy(&device) };
    }

    /// Detail strength in the ratio transfer: 0 returns the frame untouched (light and colour), 1 applies
    /// the model's answer, and values between land between.
    #[test]
    fn detail_strength_scales_the_ratio_transfer_down_to_nothing() {
        let (w, h) = (16u32, 16u32);
        let original = [100u8, 110, 70];
        let frame: Vec<u8> = (0..w * h).flat_map(|_| [original[0], original[1], original[2], 255]).collect();
        // A brighter answer of another hue: an edit of both light and colour.
        let answer: Vec<u8> = (0..w * h).flat_map(|_| [160u8, 120, 90, 255]).collect();
        let base = ComposeParams {
            colour_strength: 1.0,
            transfer_strength: 1.0,
            max_ratio: 2.0,
            ghost_guard: 0.0,
            compare: Compare::default(),
            colour_trust: 2.0,
            ratio_smooth: 0.0,
            transfer: 0,
            model_small: false,
            white_point: 1.0,
            debug_view: 0,
            debug_scale: 1.0,
            proxy_encoded: true,
            reversible_mode: 0,
            pq10: None,
        };
        let centre = ((8 * w + 8) * 4) as usize;
        let at = |strength: f32| {
            compose_once(w, h, &frame, &frame, &answer, ComposeParams { transfer_strength: strength, ..base })
                .map(|o| [o[centre], o[centre + 1], o[centre + 2]])
        };
        let Some(none) = at(0.0) else {
            eprintln!("detail strength test: no Vulkan device, skipping");
            return;
        };
        assert!(none.iter().zip(original).all(|(&c, o)| (i32::from(c) - i32::from(o)).abs() <= 1), "strength 0 changed the frame: {none:?}");
        let full = at(1.0).unwrap();
        let half = at(0.5).unwrap();
        assert_ne!(half, full);
        assert!(full[0] > original[0] + 10, "strength 1 applies the brighter answer: {full:?}");
        for c in 0..3 {
            let (lo, hi) = (none[c].min(full[c]), none[c].max(full[c]));
            assert!((lo..=hi).contains(&half[c]), "strength 0.5 lands between 0 and 1: {none:?} {half:?} {full:?}");
        }
    }

    /// The replace modes bring the model's answer straight back (through the inverse of its
    /// curve) instead of composing it: an answer far brighter than the frame arrives whole,
    /// where the composition's relighting guard would hold it to at most twice the frame's light.
    #[test]
    fn replace_modes_bring_the_answer_back_whole() {
        use neural_forge_protocol::enums::reversible_mode;
        let (w, h) = (16u32, 16u32);
        let frame: Vec<u8> = (0..w * h).flat_map(|_| [60u8, 60, 60, 255]).collect();
        let base = ComposeParams {
            colour_strength: 0.0,
            transfer_strength: 1.0,
            max_ratio: 2.0,
            ghost_guard: 0.0,
            compare: Compare::default(),
            colour_trust: 2.0,
            ratio_smooth: 0.0,
            transfer: 0,
            model_small: false,
            white_point: 1.0,
            debug_view: 0,
            debug_scale: 1.0,
            proxy_encoded: true,
            reversible_mode: 0,
            pq10: None,
        };
        let centre = ((8 * w + 8) * 4) as usize;
        for (replace, composed) in [(reversible_mode::NEUTWO_REPLACE, reversible_mode::NEUTWO), (reversible_mode::HYBRID_REPLACE, reversible_mode::HYBRID)] {
            let answer: Vec<u8> =
                (0..w * h).flat_map(|_| crate::composition::encode::reference_encode_pixel([200, 200, 200, 255], false, 1.0, replace)).collect();
            let Some(out) = compose_once(w, h, &frame, &frame, &answer, ComposeParams { reversible_mode: replace, ..base }) else {
                eprintln!("replace mode test: no Vulkan device, skipping");
                return;
            };
            assert!((i32::from(out[centre]) - 200).abs() <= 3, "replace mode {replace}: the answer comes back whole ({})", out[centre]);
            let guarded = compose_once(w, h, &frame, &frame, &answer, ComposeParams { reversible_mode: composed, ..base }).unwrap();
            assert!(guarded[centre] < 100, "composition mode {composed} holds the same answer to the guard ({})", guarded[centre]);
        }
    }

    /// A replace mode's answer above white comes back with its hue: the triple is scaled down by its peak
    /// channel, where clipping each channel at 1 would turn it. An answer at the top of the curve in red
    /// (255), with green and blue below it, decodes above 1 in red and green (the inverse diverges at the
    /// top); scaled by the peak it keeps the answer's own ratios, here its bytes, where the clip gave
    /// yellow-white.
    #[test]
    fn a_replace_modes_highlight_keeps_its_hue() {
        use neural_forge_protocol::enums::reversible_mode;
        let (w, h) = (16u32, 16u32);
        let frame: Vec<u8> = (0..w * h).flat_map(|_| [60u8, 60, 60, 255]).collect();
        let hue = [255u8, 160, 60];
        let answer: Vec<u8> = (0..w * h).flat_map(|_| [hue[0], hue[1], hue[2], 255]).collect();
        let base = ComposeParams {
            colour_strength: 0.0,
            transfer_strength: 1.0,
            max_ratio: 2.0,
            ghost_guard: 0.0,
            compare: Compare::default(),
            colour_trust: 2.0,
            ratio_smooth: 0.0,
            transfer: 0,
            model_small: false,
            white_point: 1.0,
            debug_view: 0,
            debug_scale: 1.0,
            proxy_encoded: true,
            reversible_mode: 0,
            pq10: None,
        };
        let centre = ((8 * w + 8) * 4) as usize;
        for replace in [reversible_mode::NEUTWO_REPLACE, reversible_mode::HYBRID_REPLACE] {
            let Some(out) = compose_once(w, h, &frame, &frame, &answer, ComposeParams { reversible_mode: replace, ..base }) else {
                eprintln!("replace mode hue test: no Vulkan device, skipping");
                return;
            };
            let got = [out[centre], out[centre + 1], out[centre + 2]];
            assert!(
                got.iter().zip(hue).all(|(&g, a)| (i32::from(g) - i32::from(a)).abs() <= 1),
                "replace mode {replace}: {got:?}, the answer's hue is {hue:?}"
            );
        }
    }

    /// Frame hold: with a held frame supplied the composition works on it and replaces the live
    /// image, so the screen shows the held picture however the game has moved on.
    #[test]
    fn frame_hold_composes_the_held_frame_not_the_live_one() {
        let (w, h) = (16u32, 16u32);
        let live: Vec<u8> = (0..w * h).flat_map(|_| [30u8, 30, 30, 255]).collect();
        let held: Vec<u8> = (0..w * h).flat_map(|_| [140u8, 140, 140, 255]).collect();
        let base = ComposeParams {
            colour_strength: 0.0,
            transfer_strength: 1.0,
            max_ratio: 2.0,
            ghost_guard: 0.0,
            compare: Compare::default(),
            colour_trust: 2.0,
            ratio_smooth: 0.0,
            transfer: 0,
            model_small: false,
            white_point: 1.0,
            debug_view: 0,
            debug_scale: 1.0,
            proxy_encoded: true,
            reversible_mode: 0,
            pq10: None,
        };
        // No edit: the answer is the held frame's own proxy.
        let Some(out) = compose_once_scaled(w, h, &live, &held, &held, (w, h), None, Some(&held), base) else {
            eprintln!("frame hold test: no Vulkan device, skipping");
            return;
        };
        let got = out[((8 * w + 8) * 4) as usize];
        assert!((i32::from(got) - 140).abs() <= 2, "held frame shown ({got}), not the live one (30)");
        let unheld = compose_once_scaled(w, h, &live, &held, &held, (w, h), None, None, base).unwrap();
        assert!(unheld[((8 * w + 8) * 4) as usize] < 100, "without hold the live frame is composed");
    }

    /// The CPU delayed present's compose (the model on a second GPU below Full): a scaled answer with its small proxy is
    /// composed onto the held frame, not the live one; and a held frame that is the base itself at the frame's size is
    /// read from the base's own upload.
    #[test]
    fn a_scaled_answer_is_composed_onto_the_held_frame() {
        let (w, h) = (16u32, 16u32);
        let px = |n: u32, v: u8| -> Vec<u8> { (0..n).flat_map(|_| [v, v, v, 255]).collect() };
        let live = px(w * h, 30);
        let held = px(w * h, 140);
        let proxy_small = px(w * h / 4, 140);
        let answer_small = px(w * h / 4, 110);
        let params = ComposeParams {
            colour_strength: 0.0,
            transfer_strength: 1.0,
            max_ratio: 2.0,
            ghost_guard: 0.0,
            compare: Compare::default(),
            colour_trust: 2.0,
            ratio_smooth: 0.0,
            transfer: 0,
            model_small: false,
            white_point: 1.0,
            debug_view: 0,
            debug_scale: 1.0,
            proxy_encoded: true,
            reversible_mode: 0,
            pq10: None,
        };
        let Some(out) = compose_once_scaled(w, h, &live, &held, &answer_small, (w / 2, h / 2), Some(&proxy_small), Some(&held), params) else {
            eprintln!("a_scaled_answer_is_composed_onto_the_held_frame: no Vulkan device, skipping");
            return;
        };
        let got = i32::from(out[((8 * w + 8) * 4) as usize]);
        assert!((got - 110).abs() <= 4, "the held frame with the answer's edit ({got}), not the live frame (30) or the held frame unedited (140)");
        // The held frame is the base itself at full size: no second upload, the same picture.
        let edited = px(w * h, 110);
        let same = compose_once_scaled(w, h, &live, &held, &edited, (w, h), None, Some(&held), params).expect("composes");
        let got = i32::from(same[((8 * w + 8) * 4) as usize]);
        assert!((got - 110).abs() <= 4, "the base as the held frame ({got})");
    }

    /// Compare views on a real (lavapipe) device: the wipe shows the untouched frame on one side,
    /// the composition on the other and a white hairline at the split; side by side letterboxes.
    #[test]
    fn compare_views_split_the_frame_and_letterbox() {
        let Some((_entry, instance, physical_device, device, queue, queue_family)) = test_device() else {
            eprintln!("compare test: no Vulkan loader/ICD, skipping");
            return;
        };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.unwrap();
        let (width, height) = (64u32, 32u32);
        let frame: Vec<u8> = (0..width * height).flat_map(|_| [100u8, 100, 100, 255]).collect();
        let answer: Vec<u8> = (0..width * height).flat_map(|_| [150u8, 150, 150, 255]).collect();
        let run = |compare: Compare| -> Vec<u8> {
            let mut gpu = GpuCompose::new(&device, queue_family).expect("GpuCompose::new");
            let target = make_target_image(&device, &mem_props, width, height);
            let staging = build_upload_staging(&device, &mem_props, &frame);
            let cmd = unsafe {
                device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
                )
            }
            .unwrap()[0];
            let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
            unsafe {
                device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
                let to_dst = image_barrier(
                    target.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                );
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_dst],
                );
                device.cmd_copy_buffer_to_image(cmd, staging.0, target.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[image_copy_region(width, height, 0)]);
                let to_present = image_barrier(
                    target.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::empty(),
                );
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_present],
                );
                device.end_command_buffer(cmd).unwrap();
                device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd))], fence).unwrap();
                device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
                device.destroy_buffer(staging.0, None);
                device.free_memory(staging.1, None);
            }
            let params = ComposeParams {
                colour_strength: 0.0,
                transfer_strength: 1.0,
                max_ratio: 2.0,
                ghost_guard: 0.0,
                compare,
                colour_trust: 2.0,
                ratio_smooth: 0.0,
                transfer: 0,
                model_small: false,
                white_point: 1.0,
                debug_view: 0,
                debug_scale: 1.0,
                proxy_encoded: true,
                reversible_mode: 0,
                pq10: None,
            };
            let sem = gpu
                .present_temporal_delta_async(
                    &device,
                    &instance,
                    physical_device,
                    queue,
                    width,
                    height,
                    width,
                    height,
                    ComposeInputs::Cpu { base: &frame, answer: &answer, proxy_small: None, held_original: None },
                    1,
                    false,
                    target.image,
                    params,
                )
                .expect("compose");
            let wait_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
            let stage = vk::PipelineStageFlags::ALL_COMMANDS;
            unsafe {
                device
                    .queue_submit(
                        queue,
                        &[vk::SubmitInfo::default().wait_semaphores(std::slice::from_ref(&sem)).wait_dst_stage_mask(std::slice::from_ref(&stage))],
                        wait_fence,
                    )
                    .unwrap();
                device.wait_for_fences(&[wait_fence], true, u64::MAX).unwrap();
                device.destroy_fence(wait_fence, None);
            }
            let out = read_back_image(&device, &mem_props, queue, pool, target.image, width, height);
            unsafe {
                device.destroy_fence(fence, None);
                target.destroy(&device);
                gpu.destroy(&device);
            }
            out
        };
        let px = |out: &[u8], x: u32, y: u32| out[((y * width + x) * 4) as usize];

        let off = run(Compare::default());
        assert!(px(&off, 10, 16) > 110, "compare off: the whole frame is composited");

        let wipe = run(Compare { mode: 2, split: 0.5, zoom: 1.0, swap: 0 });
        assert!((i32::from(px(&wipe, 10, 16)) - 100).abs() <= 1, "wipe: left of the split is the untouched frame");
        assert_eq!(px(&wipe, 50, 16), px(&off, 50, 16), "wipe: right of the split is the composition");
        assert_eq!(px(&wipe, 32, 16), 255, "wipe: a white hairline at the split");

        let swapped = run(Compare { mode: 2, split: 0.5, zoom: 1.0, swap: 1 });
        assert!((i32::from(px(&swapped, 50, 16)) - 100).abs() <= 1, "swap: the untouched frame moves to the right");

        let side = run(Compare { mode: 1, split: 0.5, zoom: 1.0, swap: 0 });
        assert_eq!(px(&side, 10, 1), 0, "side by side, zoom 1: letterbox bar at the top");
        assert!((i32::from(px(&side, 10, 16)) - 100).abs() <= 1, "side by side: left half is the untouched frame");
        assert!(px(&side, 50, 16) > 110, "side by side: right half is the composition");

        unsafe {
            device.destroy_command_pool(pool, None);
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    /// The parameters of a carried answer (the model interval's presents between two runs of the model): mode 2 with
    /// the model's colour, the ghost guard as given.
    fn carried_params(guard: f32) -> ComposeParams {
        ComposeParams {
            colour_strength: 1.0,
            transfer_strength: 1.0,
            max_ratio: 2.0,
            ghost_guard: guard,
            compare: Default::default(),
            colour_trust: 2.0,
            ratio_smooth: 1.0,
            transfer: 0,
            model_small: false,
            white_point: 1.0,
            debug_view: 0,
            debug_scale: 1.0,
            proxy_encoded: true,
            reversible_mode: 0,
            pq10: None,
        }
    }

    /// A carried answer's colour (#63: model interval 2 left pink and orange edges on whatever moved): the model
    /// turned a dark stroke at x=20..22 magenta. On a frame where the stroke has moved to x=40..42, the model's hue
    /// at the old place would tint what is there now; with the ghost guard nothing of it stays, and what did not
    /// move keeps the model's colour whole.
    #[test]
    fn ghost_guard_keeps_a_stale_colour_edit_off_what_moved() {
        let (width, height) = (64u32, 32u32);
        // A warm grey with a 3 px darker stroke: every pixel has some colour of its own for the model's hue to turn.
        let frame = |stroke_x: u32| -> Vec<u8> {
            (0..width * height).flat_map(|i| if (stroke_x..stroke_x + 3).contains(&(i % width)) { [70, 50, 40, 255] } else { [150, 120, 100, 255] }).collect()
        };
        let proxy = frame(20);
        let mut answer = proxy.clone();
        for px in answer.as_chunks_mut::<4>().0.iter_mut().enumerate().filter(|(i, _)| (20..23).contains(&(*i as u32 % width))).map(|(_, px)| px) {
            px[..3].copy_from_slice(&[90, 30, 90]);
        }
        let Some(still) = compose_once(width, height, &proxy, &proxy, &answer, carried_params(1.0)) else {
            eprintln!("ghost_guard colour test: no Vulkan loader/ICD, skipping");
            return;
        };
        let unguarded_still = compose_once(width, height, &proxy, &proxy, &answer, carried_params(0.0)).unwrap();
        assert_eq!(still, unguarded_still, "nothing moved: the guard changes nothing");
        let at = |out: &[u8], x: u32| -> [i32; 3] {
            let o = ((height / 2 * width + x) * 4) as usize;
            [i32::from(out[o]), i32::from(out[o + 1]), i32::from(out[o + 2])]
        };
        let magenta = |c: [i32; 3]| (c[0] - c[1]) + (c[2] - c[1]);
        assert!(magenta(at(&still, 21)) > 25, "the still stroke takes the model's magenta: {:?}", at(&still, 21));
        let moved = frame(40);
        let guarded = compose_once(width, height, &moved, &proxy, &answer, carried_params(1.0)).unwrap();
        let unguarded = compose_once(width, height, &moved, &proxy, &answer, carried_params(0.0)).unwrap();
        // The frame's own colour at the stroke's old place: red over green by 30, blue under it by 20.
        eprintln!("moved: unguarded {:?}, guarded {:?}, the frame {:?}", at(&unguarded, 21), at(&guarded, 21), at(&moved, 21));
        assert!(
            magenta(at(&unguarded, 21)) > magenta(at(&moved, 21)) + 20,
            "without the guard the old stroke's magenta lies on the new frame: {:?}",
            at(&unguarded, 21)
        );
        let (now, own) = (at(&guarded, 21), at(&moved, 21));
        assert!((0..3).all(|c| (now[c] - own[c]).abs() <= 4), "the guard keeps the stale colour off: {now:?} against the frame's {own:?}");
        // And the stroke at its new place is the frame's own, not tinted by anything.
        let (now, own) = (at(&guarded, 41), at(&moved, 41));
        assert!((0..3).all(|c| (now[c] - own[c]).abs() <= 6), "the moved stroke keeps its colour: {now:?} against {own:?}");
    }

    /// A carried answer at a Model resolution below Full (#63: model interval 2 at half size): the proxy the guard
    /// compares the frame with is the enlarged small one, softer than the frame at every edge. On a frame that did
    /// not move the guard must not read that softness as motion: the composition is the one without the guard.
    #[test]
    fn ghost_guard_reads_no_motion_into_an_enlarged_proxy() {
        let (width, height) = (64u32, 32u32);
        let (sw, sh) = (width / 2, height / 2);
        // Bars of 9 px, dark and bright, with a colour of their own: their edges fall inside the small proxy's pixels.
        let shade = |x: u32| if (x / 9).is_multiple_of(2) { [60u8, 45, 40] } else { [190, 160, 150] };
        let frame: Vec<u8> = (0..width * height)
            .flat_map(|i| {
                let c = shade(i % width);
                [c[0], c[1], c[2], 255]
            })
            .collect();
        // The half-size proxy and the model's answer: brighter, and greener.
        let small: Vec<u8> = (0..sw * sh)
            .flat_map(|i| {
                let (a, b) = (shade(i % sw * 2), shade(i % sw * 2 + 1));
                [
                    ((u16::from(a[0]) + u16::from(b[0])) / 2) as u8,
                    ((u16::from(a[1]) + u16::from(b[1])) / 2) as u8,
                    ((u16::from(a[2]) + u16::from(b[2])) / 2) as u8,
                    255,
                ]
            })
            .collect();
        let answer: Vec<u8> = small
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [(f32::from(p[0]) * 1.1) as u8, (f32::from(p[1]) * 1.45).min(255.0) as u8, (f32::from(p[2]) * 1.1) as u8, 255])
            .collect();
        let run = |guard: f32| compose_once_scaled(width, height, &frame, &frame, &answer, (sw, sh), Some(&small), None, carried_params(guard));
        let Some(guarded) = run(1.0) else {
            eprintln!("ghost_guard small-proxy test: no Vulkan loader/ICD, skipping");
            return;
        };
        let unguarded = run(0.0).unwrap();
        let worst = guarded.iter().zip(&unguarded).map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs()).max().unwrap();
        assert!(worst <= 2, "a still frame at half size composes as without the guard; it differs by {worst} of 255");
        let edited = unguarded.iter().zip(&frame).map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs()).max().unwrap();
        assert!(edited > 20, "the answer edits the frame at all ({edited})");
        // The bars moved on by their own width (dark where it was bright): there the guard still holds the answer's
        // green off, at half size too.
        let moved: Vec<u8> = (0..width * height)
            .flat_map(|i| {
                let c = shade(i % width + 9);
                [c[0], c[1], c[2], 255]
            })
            .collect();
        let green = |out: &[u8]| {
            out.as_chunks::<4>()
                .0
                .iter()
                .zip(moved.as_chunks::<4>().0.iter())
                .map(|(o, f)| (i32::from(o[1]) - i32::from(o[0])) - (i32::from(f[1]) - i32::from(f[0])))
                .max()
                .unwrap()
        };
        let guarded = compose_once_scaled(width, height, &moved, &moved, &answer, (sw, sh), Some(&small), None, carried_params(1.0)).unwrap();
        let unguarded = compose_once_scaled(width, height, &moved, &moved, &answer, (sw, sh), Some(&small), None, carried_params(0.0)).unwrap();
        assert!(green(&unguarded) > 15, "without the guard the old answer's green lies on the moved frame ({})", green(&unguarded));
        assert!(green(&guarded) <= 5, "the guard keeps it off ({})", green(&guarded));
    }

    /// The small proxy of `frame` as the capture makes it: the frame reduced to `small` with a linear blit of its
    /// stored values, then encoded (`encode::reference_encode_pixel`, white point 1, the soft knee).
    fn reduced(frame: &[u8], (w, h): (u32, u32), (sw, sh): (u32, u32), srgb: bool) -> Vec<u8> {
        // An `*_SRGB` image is filtered in linear light and stored encoded again; a UNORM one as it is stored.
        let decode = |v: f32| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
        let encode = |v: f32| if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
        let at = |x: i64, y: i64, c: usize| {
            let v = f32::from(frame[((y.clamp(0, i64::from(h) - 1) as u32 * w + x.clamp(0, i64::from(w) - 1) as u32) * 4) as usize + c]);
            if srgb {
                decode(v / 255.0) * 255.0
            } else {
                v
            }
        };
        let mut out = Vec::with_capacity((sw * sh * 4) as usize);
        for j in 0..sh {
            for i in 0..sw {
                let (u, v) = ((i as f32 + 0.5) * w as f32 / sw as f32 - 0.5, (j as f32 + 0.5) * h as f32 / sh as f32 - 0.5);
                let (x0, y0) = (u.floor(), v.floor());
                let (a, b) = (u - x0, v - y0);
                let (x0, y0) = (x0 as i64, y0 as i64);
                let px: [u8; 3] = std::array::from_fn(|c| {
                    let top = at(x0, y0, c) * (1.0 - a) + at(x0 + 1, y0, c) * a;
                    let bottom = at(x0, y0 + 1, c) * (1.0 - a) + at(x0 + 1, y0 + 1, c) * a;
                    let v = top * (1.0 - b) + bottom * b;
                    (if srgb { encode(v / 255.0) * 255.0 } else { v }).round() as u8
                });
                out.extend_from_slice(&crate::composition::encode::reference_encode_pixel([px[0], px[1], px[2], 255], false, 1.0, 0));
            }
        }
        out
    }

    /// The model's stand-in for the carried-frame tests: it turns what is bright in the small proxy magenta and
    /// leaves the rest as it is, so its edit is tied to where things were.
    fn magenta_where_bright(small: &[u8]) -> Vec<u8> {
        small.as_chunks::<4>().0.iter().flat_map(|p| if p[1] > 120 { [p[0].saturating_add(40), p[1] - 45, p[2].saturating_add(40), 255] } else { *p }).collect()
    }

    /// The ghost guard at every Model resolution (#63, review S1): a still frame with what an enlarged proxy
    /// softens most (one-pixel lines along both axes and both diagonals, corners, an edge between two colours of
    /// one brightness) composes as it does without the guard, at a half, a third and a quarter of the frame, in
    /// every transfer mode. The guard compares the frame as the proxy would hold it, so nothing of the enlargement
    /// is left to read as motion.
    #[test]
    fn ghost_guard_reads_no_motion_into_a_still_frame_at_any_model_resolution() {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                COMPOSE_SRGB.with(|s| s.set(false));
            }
        }
        let (w, h) = (96u32, 48u32);
        let frame: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                let bright = [235u8, 215, 200];
                // One-pixel diagonals, a horizontal and a vertical line; a block (four corners).
                let lines = x < 30 && (x == y || x + y == 29) || (y == 40 && x < 60) || (x == 70 && y < 30);
                let block = (36..52).contains(&x) && (6..22).contains(&y);
                let c = if lines || block {
                    bright
                } else if x >= 76 && y >= 30 {
                    if x < 86 {
                        [150, 60, 60]
                    } else {
                        [40, 100, 60]
                    } // red against green, about one brightness
                } else {
                    [18, 16, 16]
                };
                [c[0], c[1], c[2], 255]
            })
            .collect();
        // On a UNORM swapchain and on an `*_SRGB` one, whose capture reduces the frame in linear light: there a bright
        // line on black comes out of the reduction brighter than the mean of its stored values, and a guard that mixed
        // the stored values read that as motion.
        for (divisor, srgb) in [(2u32, false), (3, false), (4, false), (2, true), (3, true), (4, true)] {
            COMPOSE_SRGB.with(|s| s.set(srgb));
            let _reset = Reset;
            let small_size = (w / divisor, h / divisor);
            let small = reduced(&frame, (w, h), small_size, srgb);
            let answer = magenta_where_bright(&small);
            for transfer in [0u32, 1, 2] {
                let run = |guard: f32| {
                    let params = ComposeParams { transfer, ..carried_params(guard) };
                    compose_once_scaled(w, h, &frame, &frame, &answer, small_size, Some(&small), None, params)
                };
                let Some(guarded) = run(1.0) else {
                    eprintln!("ghost_guard still-frame test: no Vulkan loader/ICD, skipping");
                    return;
                };
                let unguarded = run(0.0).unwrap();
                let worst = guarded.iter().zip(&unguarded).map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs()).max().unwrap();
                assert!(worst <= 2, "1/{divisor} of the frame, sRGB {srgb}, transfer {transfer}: a still frame differs by {worst} of 255 with the guard");
                let edited = unguarded.iter().zip(&frame).map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs()).max().unwrap();
                assert!(edited > 15, "1/{divisor}, transfer {transfer}: the answer edits the frame at all ({edited})");
            }
        }
    }

    /// A pan over texture at a Model resolution below Full (#63, review S2): bright and dark patches of 6 px, moved
    /// on by 2 px since the frame the model answered (less than the old test's reach, and inside the texture's own
    /// range of values). The answer's magenta belongs to where the bright patches were. With the guard none of it
    /// lies on what is dark now; without it, it does. At a half and a quarter of the frame.
    #[test]
    fn ghost_guard_keeps_a_stale_answer_off_texture_that_moved_a_little() {
        let (w, h) = (96u32, 48u32);
        let patch = |x: u32, y: u32| ((x / 6).wrapping_mul(2654435761) ^ (y / 6).wrapping_mul(40503)).wrapping_mul(2246822519) >> 16 & 1 == 1;
        let texture = |shift: u32| -> Vec<u8> {
            (0..w * h).flat_map(|i| if patch(i % w + shift, i / w + shift) { [190u8, 165, 150, 255] } else { [105, 80, 60, 255] }).collect()
        };
        let (old, now) = (texture(0), texture(2));
        for divisor in [2u32, 4] {
            let small_size = (w / divisor, h / divisor);
            let small = reduced(&old, (w, h), small_size, false);
            let answer = magenta_where_bright(&small);
            let run = |guard: f32| compose_once_scaled(w, h, &now, &now, &answer, small_size, Some(&small), None, carried_params(guard));
            let Some(guarded) = run(1.0) else {
                eprintln!("ghost_guard texture test: no Vulkan loader/ICD, skipping");
                return;
            };
            let unguarded = run(0.0).unwrap();
            // Magenta over the frame's own colour, on pixels that are dark now and well inside a dark patch.
            let inside_dark = |x: u32, y: u32| (0..3).all(|d| !patch(x + 2 + d - 1, y + 2) && !patch(x + 2, y + 2 + d - 1)) && !patch(x + 2, y + 2);
            let excess = |out: &[u8]| -> (i32, usize) {
                let mut worst = 0;
                let mut n = 0;
                for y in 1..h - 1 {
                    for x in 1..w - 1 {
                        if !inside_dark(x, y) {
                            continue;
                        }
                        let o = ((y * w + x) * 4) as usize;
                        let m = |p: &[u8]| (i32::from(p[0]) - i32::from(p[1])) + (i32::from(p[2]) - i32::from(p[1]));
                        let e = m(&out[o..o + 3]) - m(&now[o..o + 3]);
                        worst = worst.max(e);
                        n += 1;
                    }
                }
                (worst, n)
            };
            let ((with, n), (without, _)) = (excess(&guarded), excess(&unguarded));
            eprintln!("texture moved 2 px, 1/{divisor} of the frame: stale magenta on {n} dark pixels: {without} of 255 without the guard, {with} with it");
            assert!(n > 100, "the texture has dark pixels to look at ({n})");
            assert!(without >= 12, "1/{divisor}: without the guard the old patches' magenta lies on what is dark now ({without})");
            // The guard compares the small proxy's own texels, every one of them two each way around the pixel at
            // these sizes, so a strip two pixels wide is never between two taps.
            assert!(with <= 4, "1/{divisor}: the guard keeps it off ({with} of 255)");
            let total = |out: &[u8]| -> i64 {
                let m = |p: &[u8]| (i64::from(p[0]) - i64::from(p[1])) + (i64::from(p[2]) - i64::from(p[1]));
                (0..w * h)
                    .filter(|i| inside_dark(i % w, i / w) && i % w > 0 && i / w > 0 && i % w < w - 1 && i / w < h - 1)
                    .map(|i| (m(&out[(i * 4) as usize..]) - m(&now[(i * 4) as usize..])).max(0))
                    .sum()
            };
            let (sum_with, sum_without) = (total(&guarded), total(&unguarded));
            eprintln!("  summed over them: {sum_without} without the guard, {sum_with} with it");
            assert!(sum_with * 20 <= sum_without, "1/{divisor}: nineteen twentieths of the stale colour is gone ({sum_with} against {sum_without})");
        }
    }

    /// Mode 2, on a real (lavapipe) device: the model brightened a dark stroke at x=20..22 of
    /// the frame it was shown. When the current frame has moved on (the stroke is now at
    /// x=40..42), the per-pixel ratio would lay a pale copy of the old stroke at x=21 --
    /// `ghost_guard` must remove that. When nothing has moved, the guard must leave the
    /// model's detail exactly as it was.
    #[test]
    fn ghost_guard_suppresses_a_stale_detail_edit_and_keeps_static_detail() {
        let Some((_entry, instance, physical_device, device, queue, queue_family)) = test_device() else {
            eprintln!("ghost_guard test: no Vulkan loader/ICD, skipping");
            return;
        };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.unwrap();
        let (width, height) = (64u32, 32u32);

        // Grey 120 with a 3px dark (30) vertical stroke starting at `stroke_x`.
        let frame = |stroke_x: u32| -> Vec<u8> {
            (0..width * height)
                .flat_map(|i| {
                    let x = i % width;
                    let v = if (stroke_x..stroke_x + 3).contains(&x) { 30u8 } else { 120u8 };
                    [v, v, v, 255]
                })
                .collect()
        };
        let proxy = frame(20); // what the model was shown
        let mut answer = proxy.clone(); // the model brightened the stroke: 30 -> 60
        for i in 0..(width * height) {
            let x = i % width;
            if (20..23).contains(&x) {
                let o = (i * 4) as usize;
                answer[o] = 60;
                answer[o + 1] = 60;
                answer[o + 2] = 60;
            }
        }

        let run = |current: &[u8], guard: f32| -> Vec<u8> {
            let mut gpu = GpuCompose::new(&device, queue_family).expect("GpuCompose::new");
            let target = make_target_image(&device, &mem_props, width, height);
            let staging = build_upload_staging(&device, &mem_props, current);
            let cmd = unsafe {
                device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
                )
            }
            .unwrap()[0];
            let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
            unsafe {
                device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
                let to_dst = image_barrier(
                    target.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                );
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_dst],
                );
                device.cmd_copy_buffer_to_image(cmd, staging.0, target.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[image_copy_region(width, height, 0)]);
                let to_present = image_barrier(
                    target.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::empty(),
                );
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_present],
                );
                device.end_command_buffer(cmd).unwrap();
                device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd))], fence).unwrap();
                device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
                device.destroy_buffer(staging.0, None);
                device.free_memory(staging.1, None);
            }
            let params = ComposeParams {
                colour_strength: 0.0,
                transfer_strength: 1.0,
                max_ratio: 2.0,
                ghost_guard: guard,
                compare: Default::default(),
                colour_trust: 2.0,
                ratio_smooth: 0.0,
                transfer: 0,
                model_small: false,
                white_point: 1.0,
                debug_view: 0,
                debug_scale: 1.0,
                proxy_encoded: true,
                reversible_mode: 0,
                pq10: None,
            };
            let sem = gpu
                .present_temporal_delta_async(
                    &device,
                    &instance,
                    physical_device,
                    queue,
                    width,
                    height,
                    width,
                    height,
                    ComposeInputs::Cpu { base: &proxy, answer: &answer, proxy_small: None, held_original: None },
                    1,
                    false,
                    target.image,
                    params,
                )
                .expect("compose");
            let wait_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
            let stage = vk::PipelineStageFlags::ALL_COMMANDS;
            unsafe {
                device
                    .queue_submit(
                        queue,
                        &[vk::SubmitInfo::default().wait_semaphores(std::slice::from_ref(&sem)).wait_dst_stage_mask(std::slice::from_ref(&stage))],
                        wait_fence,
                    )
                    .unwrap();
                device.wait_for_fences(&[wait_fence], true, u64::MAX).unwrap();
                device.destroy_fence(wait_fence, None);
            }
            let out = read_back_image(&device, &mem_props, queue, pool, target.image, width, height);
            unsafe {
                device.destroy_fence(fence, None);
                target.destroy(&device);
                gpu.destroy(&device);
            }
            out
        };
        let px = |out: &[u8], x: u32| out[((16 * width + x) * 4) as usize];

        // The frame has moved: the stroke is now at x=40, and x=21 (the old stroke) is plain grey.
        let moved = frame(40);
        let ghost = px(&run(&moved, 0.0), 21);
        let guarded = px(&run(&moved, 1.0), 21);
        assert!(ghost > 150, "without the guard a stale brightening should lift plain grey (got {ghost}, expected > 150)");
        assert!(guarded < ghost - 20 && guarded < 140, "the guard must remove most of the ghost: unguarded {ghost}, guarded {guarded}");

        // Nothing has moved: the frame still has the stroke where the model saw it. The model's
        // brightening of it must survive the guard exactly.
        let still = frame(20);
        let unguarded_static = px(&run(&still, 0.0), 21);
        let guarded_static = px(&run(&still, 1.0), 21);
        assert!(
            (i32::from(unguarded_static) - i32::from(guarded_static)).abs() <= 2,
            "static detail must be untouched by the guard: unguarded {unguarded_static}, guarded {guarded_static}"
        );

        unsafe {
            device.destroy_command_pool(pool, None);
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    #[test]
    fn present_temporal_delta_async_upscales_a_smaller_answer_and_rejects_an_oversized_one() {
        // `working_scale`'s compose-side counterpart to `capture.rs`'s own
        // `working_scale_sends_a_genuinely_smaller_proxy_and_still_composites` --
        // that test proves the *pipeline* end to end; this one proves this specific
        // function's own two documented behaviors directly: (1) a smaller `answer`
        // genuinely lands in the output (not silently dropped/left native), and (2)
        // an `answer` larger than the frame (the out-of-scope `working_scale > 1.0`
        // case, see this function's own doc comment) is safely rejected rather than
        // overflowing the shared staging buffer.
        let Some((_entry, instance, physical_device, device, queue, queue_family)) = test_device() else {
            eprintln!("present_temporal_delta_async_upscales_a_smaller_answer_and_rejects_an_oversized_one: no Vulkan loader/ICD, skipping");
            return;
        };
        let Some(mut gpu) = GpuCompose::new(&device, queue_family) else {
            eprintln!("present_temporal_delta_async_upscales_a_smaller_answer_and_rejects_an_oversized_one: GpuCompose::new failed, skipping");
            unsafe {
                device.destroy_device(None);
                instance.destroy_instance(None)
            };
            return;
        };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.unwrap();

        let (width, height) = (16u32, 16u32);
        let (answer_width, answer_height) = (8u32, 8u32);
        let base = vec![50u8; (width * height * 4) as usize]; // what the model was shown ("proxy").
        let answer = vec![200u8; (answer_width * answer_height * 4) as usize]; // the model's answer: brighter than `base`, a real delta.
        let target = make_target_image(&device, &mem_props, width, height);
        // `record_temporal_delta_into_image` reads the shader's "current frame"
        // (`u_original`) straight off `target_image`'s own live content, *not* from
        // `base` -- the motion mask compares that against `base` ("proxy") to decide
        // how much of the model's delta to keep. For this test to actually exercise
        // the delta (not have the mask suppress it because the target starts
        // uninitialized, far from `base`), `target` needs `base`'s own bytes as its
        // starting content -- a stable/motionless frame, exactly the case
        // `stability` should hold near its maximum for.
        let staging = build_upload_staging(&device, &mem_props, &base);
        let cmd = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )
        }
        .unwrap()[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
        unsafe {
            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            let to_dst = image_barrier(
                target.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
            );
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_dst],
            );
            device.cmd_copy_buffer_to_image(cmd, staging.0, target.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[image_copy_region(width, height, 0)]);
            let to_present = image_barrier(
                target.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::empty(),
            );
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_present],
            );
            device.end_command_buffer(cmd).unwrap();
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd))], fence).unwrap();
            device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            device.destroy_buffer(staging.0, None);
            device.free_memory(staging.1, None);
        }

        // (1) A smaller answer must still be accepted and actually change the output.
        let sem = gpu.present_temporal_delta_async(
            &device,
            &instance,
            physical_device,
            queue,
            width,
            height,
            answer_width,
            answer_height,
            ComposeInputs::Cpu { base: &base, answer: &answer, proxy_small: None, held_original: None },
            1,
            false,
            target.image,
            crate::composition::gpu::ComposeParams {
                colour_strength: 1.0,
                transfer_strength: 1.0,
                max_ratio: 2.0,
                ghost_guard: 0.0,
                compare: Default::default(),
                colour_trust: 2.0,
                ratio_smooth: 0.0,
                transfer: 0,
                model_small: false,
                white_point: 1.0,
                debug_view: 0,
                debug_scale: 1.0,
                proxy_encoded: false,
                reversible_mode: 0,
                pq10: None,
            },
        );
        assert!(sem.is_some(), "a genuinely smaller answer must still be composited, not rejected");
        let sem = sem.unwrap();
        let wait_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
        let wait_stage = vk::PipelineStageFlags::ALL_COMMANDS;
        unsafe {
            device
                .queue_submit(
                    queue,
                    &[vk::SubmitInfo::default().wait_semaphores(std::slice::from_ref(&sem)).wait_dst_stage_mask(std::slice::from_ref(&wait_stage))],
                    wait_fence,
                )
                .unwrap();
            device.wait_for_fences(&[wait_fence], true, u64::MAX).unwrap();
            device.destroy_fence(wait_fence, None);
        }
        // Present->transfer-src round trip so `read_back_image` (which assumes
        // `PRESENT_SRC_KHR`) can read it -- `present_temporal_delta_async` itself
        // already leaves `target` in `PRESENT_SRC_KHR` (see its own barrier at the
        // end of `record_temporal_delta_into_image`), so no extra transition needed.
        let out = read_back_image(&device, &mem_props, queue, pool, target.image, width, height);
        // `base` (50) is uniform, so the motion mask holds `stability` at its
        // maximum everywhere -- the composited pixel should sit meaningfully above
        // `base` and not still be exactly `base`, proving the (upscaled) answer
        // really reached the shader, not a silently-empty/no-op composite.
        let avg = out.as_chunks::<4>().0.iter().map(|p| p[0] as u32).sum::<u32>() / (out.len() as u32 / 4);
        assert!(avg > 60, "composited output (avg r={avg}) should be visibly brighter than the 50-valued base if the upscaled answer reached the shader");

        // (2) An answer *larger* than the frame (working_scale > 1.0, out of scope
        // for this function -- see its own doc comment) must be rejected, not
        // overflow the shared staging buffer.
        let big_answer = vec![200u8; ((width + 8) * (height + 8) * 4) as usize];
        let oversized = gpu.present_temporal_delta_async(
            &device,
            &instance,
            physical_device,
            queue,
            width,
            height,
            width + 8,
            height + 8,
            ComposeInputs::Cpu { base: &base, answer: &big_answer, proxy_small: None, held_original: None },
            2,
            false,
            target.image,
            crate::composition::gpu::ComposeParams {
                colour_strength: 1.0,
                transfer_strength: 1.0,
                max_ratio: 2.0,
                ghost_guard: 0.0,
                compare: Default::default(),
                colour_trust: 2.0,
                ratio_smooth: 0.0,
                transfer: 0,
                model_small: false,
                white_point: 1.0,
                debug_view: 0,
                debug_scale: 1.0,
                proxy_encoded: false,
                reversible_mode: 0,
                pq10: None,
            },
        );
        assert!(oversized.is_none(), "an answer larger than the frame must be safely rejected, not overflow the staging buffer");

        unsafe {
            device.device_wait_idle().unwrap();
            device.destroy_fence(fence, None);
            device.destroy_command_pool(pool, None);
            target.destroy(&device);
            gpu.destroy(&device);
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    /// The zero-copy inputs compose exactly what the CPU inputs do for the same pair: the fresh
    /// present copies the capture target and the imported answer region into `gen_*`, and a later
    /// present of the same generation on the other async slot reads only `gen_*` -- the answer
    /// region can be overwritten in between (a late answer, the next request) without touching
    /// the picture. A generation `gen_*` do not hold is refused rather than read from shm.
    #[test]
    fn gpu_inputs_compose_identically_to_cpu_inputs() {
        gpu_inputs_case(16, 16, 16, 16, 0);
    }

    #[test]
    fn scaled_resident_inputs_compose_identically_to_cpu_inputs() {
        for transfer in 0..=2 {
            gpu_inputs_case(16, 16, 8, 8, transfer);
            gpu_inputs_case(15, 13, 16, 14, transfer);
        }
    }

    fn gpu_inputs_case(width: u32, height: u32, answer_width: u32, answer_height: u32, transfer: u32) {
        let Some((_entry, instance, physical_device, device, queue, queue_family)) = test_device_with_external_memory_host() else {
            eprintln!("gpu_inputs_compose_identically_to_cpu_inputs: no Vulkan device with VK_EXT_external_memory_host, skipping");
            return;
        };
        let scaled = (width, height) != (answer_width, answer_height);
        let answer_bytes = u64::from(answer_width * answer_height * 4);
        let frame_bytes = u64::from(width * height * 4);
        let current: Vec<u8> = (0..width * height)
            .flat_map(|i| {
                let t = (i * 29 % 200) as u8;
                [t + 20, t + 10, 200 - t, 255]
            })
            .collect();
        let base: Vec<u8> = (0..width * height)
            .flat_map(|i| {
                let t = (i * 37 % 200) as u8;
                [t + 30, 220 - t, t + 5, 255]
            })
            .collect();
        let answer: Vec<u8> = (0..answer_width * answer_height)
            .flat_map(|i| {
                let t = (i * 53 % 200) as u8;
                [t + 40, t, 180 - t / 2, 255]
            })
            .collect();
        // Uniform proxy/answer also give an independent 1x1 CPU reference for
        // odd swapchains rounded UP by capture, without a full-frame upload.
        let proxy = [64, 64, 64, 255].repeat((answer_width * answer_height) as usize);
        let answer = if answer_bytes > frame_bytes { [128, 128, 128, 255].repeat((answer_width * answer_height) as usize) } else { answer };
        let params = ComposeParams {
            colour_strength: 0.8,
            transfer_strength: 1.0,
            max_ratio: 2.0,
            ghost_guard: 0.0,
            compare: Compare::default(),
            colour_trust: 2.0,
            ratio_smooth: 0.5,
            transfer,
            model_small: false,
            white_point: 1.0,
            debug_view: 0,
            debug_scale: 1.0,
            proxy_encoded: scaled,
            reversible_mode: 0,
            pq10: None,
        };
        let expected = if !scaled {
            compose_once(width, height, &current, &base, &answer, params)
        } else if answer_bytes > frame_bytes {
            compose_once_scaled(width, height, &current, &base, &[128, 128, 128, 255], (1, 1), Some(&[64, 64, 64, 255]), None, params)
        } else {
            compose_once_scaled(width, height, &current, &base, &answer, (answer_width, answer_height), Some(&proxy), None, params)
        }
        .expect("the CPU reference composes");

        let alignment = crate::capture::min_imported_host_pointer_alignment(&instance, physical_device).expect("alignment query");
        let region_len = frame_bytes.max(answer_bytes).div_ceil(alignment) * alignment;
        // SAFETY: a plain anonymous mapping standing in for the answer region, unmapped at the end.
        let region = unsafe {
            libc::mmap(std::ptr::null_mut(), region_len as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0)
        };
        assert_ne!(region, libc::MAP_FAILED);
        let region = region.cast::<u8>();
        unsafe { std::ptr::copy_nonoverlapping(answer.as_ptr(), region, answer.len()) };

        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.unwrap();
        if scaled {
            crate::resident_frame::enable(device.handle(), vec![queue_family]);
            crate::resident_frame::set_active(device.handle(), true);
        }
        let mut gpu = GpuCompose::new(&device, queue_family).expect("GpuCompose::new");
        assert!(gpu.ensure_answer_import(&device, &instance, physical_device, region, region_len), "lavapipe imports anonymous host memory");
        let capture_target = gpu.zero_copy_capture_target(&device, &instance, physical_device, queue, frame_bytes, answer_bytes, true).expect("capture target");
        let target = make_target_image(&device, &mem_props, width, height);

        // One-shot uploads: `bytes` into the capture target (what the direct capture's second copy
        // does), or into the target image (the live frame the compose reads).
        let upload_to = |bytes: &[u8], into_image: bool, destination: Option<vk::Buffer>| {
            let staging = build_upload_staging(&device, &mem_props, bytes);
            let cmd = unsafe {
                device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
                )
            }
            .unwrap()[0];
            let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
            unsafe {
                device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
                if into_image {
                    let to_dst = image_barrier(
                        target.image,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::TRANSFER_WRITE,
                    );
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[to_dst],
                    );
                    device.cmd_copy_buffer_to_image(
                        cmd,
                        staging.0,
                        target.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[image_copy_region(width, height, 0)],
                    );
                    let to_present = image_barrier(
                        target.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::PRESENT_SRC_KHR,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::empty(),
                    );
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[to_present],
                    );
                } else {
                    device.cmd_copy_buffer(cmd, staging.0, destination.unwrap_or(capture_target), &[vk::BufferCopy::default().size(bytes.len() as u64)]);
                    let ready = vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(destination.unwrap_or(capture_target))
                        .offset(0)
                        .size(bytes.len() as u64);
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[ready],
                        &[],
                    );
                }
                device.end_command_buffer(cmd).unwrap();
                device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd))], fence).unwrap();
                device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
                device.destroy_fence(fence, None);
                device.free_command_buffers(pool, &[cmd]);
                device.destroy_buffer(staging.0, None);
                device.free_memory(staging.1, None);
            }
        };
        let upload = |bytes: &[u8], into_image: bool| upload_to(bytes, into_image, None);
        let present = |gpu: &mut GpuCompose, inputs: ComposeInputs, generation: u64| -> Option<Vec<u8>> {
            let sem = gpu.present_temporal_delta_async(
                &device,
                &instance,
                physical_device,
                queue,
                width,
                height,
                answer_width,
                answer_height,
                inputs,
                generation,
                false,
                target.image,
                params,
            )?;
            let wait_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
            let stage = vk::PipelineStageFlags::ALL_COMMANDS;
            unsafe {
                device
                    .queue_submit(
                        queue,
                        &[vk::SubmitInfo::default().wait_semaphores(std::slice::from_ref(&sem)).wait_dst_stage_mask(std::slice::from_ref(&stage))],
                        wait_fence,
                    )
                    .unwrap();
                device.wait_for_fences(&[wait_fence], true, u64::MAX).unwrap();
                device.destroy_fence(wait_fence, None);
            }
            Some(read_back_image(&device, &mem_props, queue, pool, target.image, width, height))
        };

        if scaled {
            upload_to(&answer, false, Some(gpu.zc.answer_import.as_ref().unwrap().buffer));
        }
        upload(if scaled { &proxy } else { &base }, false);
        upload(&current, true);
        assert!(!gpu.holds_generation(1));
        let fresh = present(&mut gpu, ComposeInputs::Gpu { fresh: true }, 1).expect("the fresh zero-copy present composes");
        assert_eq!(fresh, expected, "the zero-copy fresh present must match the CPU inputs byte for byte");
        assert!(gpu.holds_generation(1));
        assert!(gpu.wait_answer_region_reads(&device));

        // The model server answers the next request (or a late one) into the region, and the next capture
        // overwrites the capture target. The carried present (the other async slot, which has never
        // seen this generation) must still compose the pair it was given.
        unsafe { std::ptr::write_bytes(region, 0x5a, region_len as usize) };
        upload(&vec![7u8; frame_bytes as usize], false);
        if scaled {
            upload_to(&vec![0x5a; answer_bytes as usize], false, Some(gpu.zc.answer_import.as_ref().unwrap().buffer));
        }
        upload(&current, true);
        let carried = present(&mut gpu, ComposeInputs::Gpu { fresh: false }, 1).expect("a carried zero-copy present composes");
        assert_eq!(carried, expected, "a carried present reads the generation's own copy, not the shared regions");

        assert!(present(&mut gpu, ComposeInputs::Gpu { fresh: false }, 2).is_none(), "a generation gen_* do not hold must be refused, not read from shm");

        if scaled {
            unsafe {
                device.device_wait_idle().unwrap();
                target.destroy(&device);
                gpu.destroy(&device);
                drop(gpu);
                crate::resident_frame::forget(device.handle());
                device.destroy_command_pool(pool, None);
                device.destroy_device(None);
                instance.destroy_instance(None);
                libc::munmap(region.cast(), region_len as usize);
            }
            return;
        }
        // The delayed present (the model on a second GPU, `capture::delayed_present`): frame A and the proxy it was
        // sent as are kept, then the live image and the capture target move on to frame B. The answer to A composes
        // onto A, not B, and replaces the live image: frame A as it would have been shown, one present late.
        let frame_b: Vec<u8> = current.chunks(4).flat_map(|p| [p[0].wrapping_add(90), p[1].wrapping_add(60), p[2].wrapping_add(30), 255]).collect();
        upload(&base, false);
        upload(&current, true);
        assert!(gpu.keep_delayed(&device, &instance, physical_device, queue, target.image, width, height, 1, true, false, false).is_some());
        upload(&vec![9u8; frame_bytes as usize], false);
        upload(&frame_b, true);
        unsafe { std::ptr::copy_nonoverlapping(answer.as_ptr(), region, answer.len()) };
        let delayed = present(&mut gpu, ComposeInputs::Delayed { parity: 1, gate: None }, 3).expect("the delayed present composes");
        assert_eq!(delayed, expected, "the delayed present composes the kept frame and proxy, not the live ones");
        let on_b = compose_once(width, height, &frame_b, &base, &answer, params).expect("the CPU reference composes");
        assert_ne!(delayed, on_b, "the live frame must not be what the answer composes onto");
        assert!(present(&mut gpu, ComposeInputs::Delayed { parity: 0, gate: None }, 4).is_none(), "a pair never kept is refused");
        // A kept frame with no answer is shown as it was, in its turn (the live image is frame B; the read-back above
        // left the image in TRANSFER_SRC_OPTIMAL, and the upload puts it back in PRESENT_SRC_KHR, as a present would).
        upload(&frame_b, true);
        let sem = gpu.show_kept(&device, queue, target.image, width, height, 1).expect("a kept frame is shown");
        let stage = vk::PipelineStageFlags::ALL_COMMANDS;
        unsafe {
            let wait_fence = device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            device
                .queue_submit(
                    queue,
                    &[vk::SubmitInfo::default().wait_semaphores(std::slice::from_ref(&sem)).wait_dst_stage_mask(std::slice::from_ref(&stage))],
                    wait_fence,
                )
                .unwrap();
            device.wait_for_fences(&[wait_fence], true, u64::MAX).unwrap();
            device.destroy_fence(wait_fence, None);
        }
        let shown = read_back_image(&device, &mem_props, queue, pool, target.image, width, height);
        assert_eq!(shown, current, "the kept frame A replaces the live frame B, untouched");
        assert!(gpu.show_kept(&device, queue, target.image, width, height, 0).is_none(), "nothing kept in pair 0");

        // With the relay (`super::pace`): the frame is kept with its proxy copied off the image, sent from the pair
        // behind whatever the queue holds, and the relay posts its request once that copy is done. The answer then
        // composes exactly as on the present's own waits, where the proxy is the frame.
        {
            use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
            use std::sync::Arc;
            #[derive(Default)]
            struct Fake {
                begun: AtomicU32,
                good: AtomicBool,
            }
            impl super::super::pace::Port for Arc<Fake> {
                fn begin(&self) -> Option<u32> {
                    Some(self.begun.fetch_add(1, Ordering::SeqCst) + 1)
                }
                fn answered(&self, _req: u32) -> bool {
                    true
                }
                fn fits(&self, _req: u32, _proxy: (u32, u32), _pq10: bool) -> bool {
                    self.good.load(Ordering::SeqCst)
                }
                fn quit(&self) -> bool {
                    false
                }
                fn publish_white(&self, _reading: f32) {}
            }
            let fake = Arc::new(Fake::default());
            let port = fake.clone();
            // On a device with sync-fd semaphores the compose and the send can wait for the other device on the GPU.
            let other = super::super::pace::test_support::OtherDevice::open();
            super::super::pace::note_semaphore_fd(device.handle(), other.is_some());
            assert!(gpu.ensure_paced(&device, &instance, || Some(Box::new(port))));
            assert!(gpu.ensure_paced(&device, &instance, || None), "made once");
            assert_eq!(gpu.can_gate(), other.is_some());
            // The proxy region's stand-in on this device: host-visible, so the test can read what was sent.
            let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let (sent_buffer, sent_memory, sent_ptr) = unsafe {
                let info = vk::BufferCreateInfo::default().size(frame_bytes).usage(vk::BufferUsageFlags::TRANSFER_DST);
                let buffer = device.create_buffer(&info, None).unwrap();
                let reqs = device.get_buffer_memory_requirements(buffer);
                let kind = find_memory_type(&mem_props, reqs.memory_type_bits, host).expect("host-visible memory");
                let memory = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(kind), None).unwrap();
                device.bind_buffer_memory(buffer, memory, 0).unwrap();
                (buffer, memory, device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap().cast::<u8>())
            };
            let composed = compose_once(width, height, &current, &current, &answer, params).expect("the CPU reference composes");
            for (round, good) in [true, false].into_iter().enumerate() {
                fake.good.store(good, Ordering::SeqCst);
                upload(&current, true);
                assert!(gpu.keep_delayed(&device, &instance, physical_device, queue, target.image, width, height, 1, true, false, true).is_some());
                let (number, copied) = gpu.send_delayed(&device, queue, 1, sent_buffer, frame_bytes, None).expect("the frame is sent");
                assert_eq!(number, round as u64 + 1);
                let pacer = gpu.pacer().expect("made");
                assert!(pacer.post(super::super::pace::Token {
                    number,
                    copied,
                    proxy: (width, height),
                    pq10: false,
                    dims: (width, height),
                    budget: std::time::Duration::from_secs(30),
                    posted: std::time::Instant::now(),
                    judged: false,
                    meter: None,
                }));
                assert_eq!(pacer.wait_resolved(number, std::time::Instant::now() + std::time::Duration::from_secs(30)), Some(good));
                // The request was posted after the copy: the region holds the frame.
                assert_eq!(unsafe { std::slice::from_raw_parts(sent_ptr, frame_bytes as usize) }, &current[..], "the proxy sent is the kept frame");
                // The next present: the live image is frame B, and A's answer composes onto A.
                upload(&frame_b, true);
                unsafe { std::ptr::copy_nonoverlapping(answer.as_ptr(), region, answer.len()) };
                let shown = present(&mut gpu, ComposeInputs::Delayed { parity: 1, gate: None }, 10 + number).expect("the delayed present composes");
                assert_eq!(shown, composed, "the answer composes onto the kept frame, whose proxy is the frame itself");
            }
            assert_eq!(fake.begun.load(Ordering::SeqCst), 2, "one request a frame");
            // The answer waited for on the GPU: the other device's submission of the frame, as a sync fd, gates the
            // compose and the next frame's send. The compose is the same compose.
            if let Some(other) = other {
                use std::os::fd::IntoRawFd;
                for round in 0..3u64 {
                    upload(&current, true);
                    assert!(gpu.keep_delayed(&device, &instance, physical_device, queue, target.image, width, height, 1, true, false, true).is_some());
                    upload(&frame_b, true);
                    unsafe { std::ptr::copy_nonoverlapping(answer.as_ptr(), region, answer.len()) };
                    let (gate, after) = (other.submit(), other.submit());
                    let gate = Gate { fd: gate.into_raw_fd(), token: 0, until: std::time::Instant::now() };
                    let shown = present(&mut gpu, ComposeInputs::Delayed { parity: 1, gate: Some(gate) }, 20 + round).expect("the gated compose is submitted");
                    assert_eq!(shown, composed, "the gated compose is the same compose");
                    let after = Gate { fd: after.into_raw_fd(), token: 0, until: std::time::Instant::now() };
                    let sent = gpu.send_delayed(&device, queue, 1, sent_buffer, frame_bytes, Some(after)).expect("the gated send is submitted");
                    unsafe { device.wait_for_fences(&[sent.1], true, 30_000_000_000) }.expect("the send ran once the other device's work was done");
                }
                // An import the driver refuses: the compose waits for the relay's resolution of the frame instead and
                // composes the good answer ungated, and nothing waits on the GPU on this compose again (the send after
                // it, and the next frame, wait here: their frame before is resolved).
                assert!(gpu.can_gate());
                fake.good.store(true, Ordering::SeqCst);
                let post = |gpu: &GpuCompose, (number, copied): (u64, vk::Fence)| {
                    assert!(gpu.pacer().expect("made").post(super::super::pace::Token {
                        number,
                        copied,
                        proxy: (width, height),
                        pq10: false,
                        dims: (width, height),
                        budget: std::time::Duration::from_secs(30),
                        posted: std::time::Instant::now(),
                        judged: false,
                        meter: None,
                    }));
                    number
                };
                upload(&current, true);
                assert!(gpu.keep_delayed(&device, &instance, physical_device, queue, target.image, width, height, 1, true, false, true).is_some());
                let sent = gpu.send_delayed(&device, queue, 1, sent_buffer, frame_bytes, None).expect("the frame is sent");
                let mut number = post(&gpu, sent);
                for round in 0..2u64 {
                    upload(&frame_b, true);
                    unsafe { std::ptr::copy_nonoverlapping(answer.as_ptr(), region, answer.len()) };
                    REFUSE_IMPORTS.with(|r| r.set(1));
                    let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
                    let gate = Gate { fd: other.submit().into_raw_fd(), token: number, until };
                    let shown = present(&mut gpu, ComposeInputs::Delayed { parity: 1, gate: Some(gate) }, 40 + round)
                        .expect("a refused import composes the answer once the relay has it");
                    assert_eq!(shown, composed, "the same compose, ungated");
                    assert!(!gpu.can_gate(), "no wait on the GPU after a refused import");
                    assert_eq!(REFUSE_IMPORTS.with(std::cell::Cell::get), u32::from(round == 1), "the first refusal ends the imports");
                    REFUSE_IMPORTS.with(|r| r.set(0));
                    // The next frame, kept and sent behind that compose, ungated.
                    upload(&current, true);
                    assert!(gpu.keep_delayed(&device, &instance, physical_device, queue, target.image, width, height, 1, true, false, true).is_some());
                    let after = Gate { fd: other.submit().into_raw_fd(), token: number, until };
                    let sent = gpu.send_delayed(&device, queue, 1, sent_buffer, frame_bytes, Some(after)).expect("the send goes ungated");
                    number = post(&gpu, sent);
                }
                assert_eq!(gpu.pacer().expect("made").wait_resolved(number, std::time::Instant::now() + std::time::Duration::from_secs(30)), Some(true));
                // A pair that was never kept: the fd is consumed all the same (nothing is left open or imported).
                let gate = Gate { fd: other.submit().into_raw_fd(), token: 0, until: std::time::Instant::now() };
                assert!(present(&mut gpu, ComposeInputs::Delayed { parity: 0, gate: Some(gate) }, 30).is_none());
                assert!(gpu.wait_in_flight(&device));
                other.close();
            }
            super::super::pace::note_semaphore_fd(device.handle(), false);
            assert!(gpu.release_paced(&device) && gpu.pacer().is_none());
            unsafe {
                device.destroy_buffer(sent_buffer, None);
                device.free_memory(sent_memory, None);
            }
        }
        assert!(gpu.wait_in_flight(&device));
        assert!(gpu.release_delayed(&device));
        assert!(present(&mut gpu, ComposeInputs::Delayed { parity: 1, gate: None }, 5).is_none(), "released pairs are gone");
        unsafe {
            device.device_wait_idle().unwrap();
            target.destroy(&device);
            gpu.destroy(&device);
            drop(gpu);
            crate::resident_frame::forget(device.handle());
            device.destroy_command_pool(pool, None);
            device.destroy_device(None);
            instance.destroy_instance(None);
            libc::munmap(region.cast(), region_len as usize);
        }
    }

    /// A swapchain-like image of `format` (no view: it is only copied to and from), for the HDR10 tests.
    fn make_target_image_as(device: &ash::Device, mem_props: &vk::PhysicalDeviceMemoryProperties, width: u32, height: u32, format: vk::Format) -> Image {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { device.create_image(&info, None) }.unwrap();
        let reqs = unsafe { device.get_image_memory_requirements(image) };
        let type_index = find_memory_type(mem_props, reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
        let memory =
            unsafe { device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(type_index), None) }.unwrap();
        unsafe { device.bind_image_memory(image, memory, 0) }.unwrap();
        Image { image, view: vk::ImageView::null(), memory }
    }

    /// One HDR10 composition through the real async path: a `A2B10G10R10` (or, `b_low`, `A2R10G10B10`) target
    /// holding `current`'s words, the words the network was shown (`proxy`) and its 8-bit answer (R, G, B), at
    /// the reference white `reference`; the target's words after it. `answer_dims` other than the frame's asks for
    /// a scaled answer (refused: `None` from the compose is `Some(None)` here). `None` without a Vulkan device.
    #[allow(clippy::too_many_arguments)]
    fn compose_hdr_once(
        width: u32,
        height: u32,
        current: &[u32],
        proxy: &[u32],
        answer: &[[u8; 3]],
        b_low: bool,
        reference: f32,
        answer_dims: (u32, u32),
    ) -> Option<Option<Vec<u32>>> {
        compose_ten_bit_once(width, height, current, proxy, answer, b_low, crate::hdr_present::Transfer::Pq { reference_nits: reference }, answer_dims)
    }

    /// [`compose_hdr_once`] with any 10-bit transfer (HDR10 or 10-bit SDR).
    #[allow(clippy::too_many_arguments)]
    fn compose_ten_bit_once(
        width: u32,
        height: u32,
        current: &[u32],
        proxy: &[u32],
        answer: &[[u8; 3]],
        b_low: bool,
        transfer: crate::hdr_present::Transfer,
        answer_dims: (u32, u32),
    ) -> Option<Option<Vec<u32>>> {
        let (_entry, instance, physical_device, device, queue, queue_family) = test_device()?;
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.unwrap();
        let mut gpu = GpuCompose::new(&device, queue_family).expect("GpuCompose::new");
        let format = if b_low { vk::Format::A2R10G10B10_UNORM_PACK32 } else { vk::Format::A2B10G10R10_UNORM_PACK32 };
        let target = make_target_image_as(&device, &mem_props, width, height, format);
        let words = |w: &[u32]| w.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>();
        let staging = build_upload_staging(&device, &mem_props, &words(current));
        let cmd = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )
        }
        .unwrap()[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
        unsafe {
            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            let to_dst = image_barrier(
                target.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
            );
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_dst],
            );
            device.cmd_copy_buffer_to_image(cmd, staging.0, target.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[image_copy_region(width, height, 0)]);
            let to_present = image_barrier(
                target.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::empty(),
            );
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_present],
            );
            device.end_command_buffer(cmd).unwrap();
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd))], fence).unwrap();
            device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            device.destroy_buffer(staging.0, None);
            device.free_memory(staging.1, None);
        }
        let answer: Vec<u8> = answer.iter().flat_map(|a| [a[0], a[1], a[2], 255]).collect();
        let params = ComposeParams {
            colour_strength: 1.0,
            transfer_strength: 1.0,
            max_ratio: 4.0,
            ghost_guard: 0.0,
            compare: Compare::default(),
            colour_trust: 1.0,
            ratio_smooth: 0.0,
            transfer: 0,
            model_small: false,
            white_point: 1.0,
            debug_view: 0,
            debug_scale: 1.0,
            proxy_encoded: false,
            reversible_mode: 0,
            pq10: Some(transfer),
        };
        let proxy = words(proxy);
        let sem = gpu.present_temporal_delta_async(
            &device,
            &instance,
            physical_device,
            queue,
            width,
            height,
            answer_dims.0,
            answer_dims.1,
            ComposeInputs::Cpu { base: &proxy, answer: &answer, proxy_small: None, held_original: None },
            1,
            b_low,
            target.image,
            params,
        );
        let out = sem.map(|sem| {
            let wait_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
            let stage = vk::PipelineStageFlags::ALL_COMMANDS;
            unsafe {
                device
                    .queue_submit(
                        queue,
                        &[vk::SubmitInfo::default().wait_semaphores(std::slice::from_ref(&sem)).wait_dst_stage_mask(std::slice::from_ref(&stage))],
                        wait_fence,
                    )
                    .unwrap();
                device.wait_for_fences(&[wait_fence], true, u64::MAX).unwrap();
                device.destroy_fence(wait_fence, None);
            }
            let bytes = read_back_image(&device, &mem_props, queue, pool, target.image, width, height);
            bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect()
        });
        unsafe {
            device.device_wait_idle().unwrap();
            device.destroy_fence(fence, None);
            target.destroy(&device);
            gpu.destroy(&device);
            device.destroy_command_pool(pool, None);
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
        Some(out)
    }

    /// A varied HDR10 picture: codes over the whole range, every channel its own, the alpha bits varying.
    fn hdr_words(width: u32, height: u32, b_low: bool) -> Vec<u32> {
        use crate::hdr_present::reference::pack;
        (0..width * height).map(|i| pack([(i * 37 + 11) % 1024, (i * 101 + 300) % 1024, (i * 53 + 700) % 1024], i % 4, b_low)).collect()
    }

    /// Whether the CPU reference's 8-bit SDR picture of `word` sits clear of a rounding step in every channel, so
    /// the shader's single-precision maths rounds it the same way.
    fn clear_of_rounding(word: u32, b_low: bool) -> bool {
        crate::hdr_present::reference::sdr(word, b_low, 203.0).iter().all(|v| ((v * 255.0).fract() - 0.5).abs() > 0.01)
    }

    /// 10-bit SDR (#51): no edit (the answer equals each code taken to 8 bits) keeps every word bit for bit, alpha bits
    /// included, in both channel orders; an edit moves the light as the CPU reference says (within a code), brightens
    /// where the answer is brighter, and keeps the words the network left alone.
    #[test]
    fn sdr10_composes_in_linear_light_and_keeps_unedited_words() {
        use crate::hdr_present::reference::{compose_sdr10, sdr10_8, unpack};
        let srgb = crate::hdr_present::Transfer::Srgb;
        for b_low in [false, true] {
            let (w, h) = (16u32, 16u32);
            let frame = hdr_words(w, h, b_low);
            let same: Vec<[u8; 3]> = frame.iter().map(|&t| sdr10_8(t, b_low)).collect();
            let Some(out) = compose_ten_bit_once(w, h, &frame, &frame, &same, b_low, srgb, (w, h)) else { return };
            assert_eq!(out.expect("composed"), frame, "no edit: the frame bit for bit (b_low {b_low})");
            let answer: Vec<[u8; 3]> = same.iter().enumerate().map(|(i, s)| if i % 5 == 0 { *s } else { s.map(|v| v.saturating_add(12)) }).collect();
            let Some(out) = compose_ten_bit_once(w, h, &frame, &frame, &answer, b_low, srgb, (w, h)) else { return };
            let out = out.expect("composed");
            for i in 0..(w * h) as usize {
                if i % 5 == 0 {
                    assert_eq!(out[i], frame[i], "pixel {i}: no edit, the frame's word");
                    continue;
                }
                let (got, alpha) = unpack(out[i], b_low);
                let (base, base_alpha) = unpack(frame[i], b_low);
                assert_eq!(alpha, base_alpha, "alpha bits kept");
                let want = unpack(compose_sdr10(frame[i], frame[i], answer[i], b_low), b_low).0;
                for c in 0..3 {
                    assert!(got[c].abs_diff(want[c]) <= 1, "pixel {i} channel {c}: {} vs the reference's {}", got[c], want[c]);
                    if same[i][c] < 243 {
                        assert!(got[c] > base[c], "pixel {i} channel {c}: brightened ({} -> {})", base[c], got[c]);
                    }
                }
            }
        }
    }

    /// No edit (the answer equals the frame's SDR picture) leaves every word of an HDR10 frame bit for bit, alpha
    /// bits included, in both channel orders.
    #[test]
    fn hdr10_no_edit_keeps_the_frame_bit_for_bit() {
        use crate::hdr_present::reference::sdr8;
        for b_low in [false, true] {
            let (w, h) = (16u32, 16u32);
            let frame = hdr_words(w, h, b_low);
            let answer: Vec<[u8; 3]> = frame.iter().map(|&t| sdr8(t, b_low, 203.0)).collect();
            let Some(out) = compose_hdr_once(w, h, &frame, &frame, &answer, b_low, 203.0, (w, h)) else { return };
            let out = out.expect("composed");
            let rounding = frame.iter().filter(|&&t| !clear_of_rounding(t, b_low)).count();
            for (i, (&o, &f)) in out.iter().zip(&frame).enumerate() {
                if clear_of_rounding(f, b_low) {
                    assert_eq!(o, f, "pixel {i} (b_low {b_low}): {o:#010x} vs {f:#010x}");
                }
            }
            assert!(rounding < frame.len() / 20, "{rounding} of {} pixels near a rounding step", frame.len());
        }
    }

    /// A brightening edit raises the light by the reference white times the edit in linear SDR units (the CPU
    /// reference, within a code), in mid-tones and colours; a pixel the network left alone keeps its word; a
    /// newer frame than the one the network saw gets the change of the older one.
    #[test]
    fn hdr10_an_edit_moves_the_light_as_the_reference_says() {
        use crate::hdr_present::reference::{code_of, compose, pack, sdr8, unpack};
        for b_low in [false, true] {
            let (w, h) = (8u32, 8u32);
            // Mid-tones and colours: 1 to 120 nits in each channel.
            let proxy: Vec<u32> = (0..w * h)
                .map(|i| pack([code_of(1.0 + f64::from(i) * 1.8), code_of(120.0 - f64::from(i) * 1.5), code_of(20.0 + f64::from(i % 7) * 9.0)], i % 4, b_low))
                .collect();
            // The frame presented now: the network's frame, a little brighter (the carried case).
            let current: Vec<u32> = proxy.iter().map(|&t| unpack(t, b_low)).map(|(c, a)| pack(c.map(|v| (v + 6).min(1023)), a, b_low)).collect();
            let answer: Vec<[u8; 3]> =
                proxy.iter().enumerate().map(|(i, &t)| sdr8(t, b_low, 203.0).map(|v| if i % 5 == 0 { v } else { v.saturating_add(12) })).collect();
            let Some(out) = compose_hdr_once(w, h, &current, &proxy, &answer, b_low, 203.0, (w, h)) else { return };
            let out = out.expect("composed");
            for i in 0..(w * h) as usize {
                let (got, alpha) = unpack(out[i], b_low);
                assert_eq!(alpha, unpack(current[i], b_low).1, "alpha bits kept");
                if !clear_of_rounding(proxy[i], b_low) {
                    continue;
                }
                if i % 5 == 0 {
                    assert_eq!(out[i], current[i], "pixel {i}: no edit, the frame's word");
                    continue;
                }
                let want = unpack(compose(current[i], proxy[i], answer[i], b_low, 203.0), b_low).0;
                let base = unpack(current[i], b_low).0;
                for c in 0..3 {
                    assert!(got[c].abs_diff(want[c]) <= 1, "pixel {i} channel {c}: {} vs the reference's {}", got[c], want[c]);
                    if i % 5 != 0 {
                        assert!(got[c] > base[c], "pixel {i} channel {c}: brightened ({} -> {})", base[c], got[c]);
                    }
                }
            }
        }
    }

    /// A highlight whose SDR picture is at the shoulder's top keeps the frame's word whatever the answer, and one
    /// on the shoulder below it gets a faded change (the CPU reference, within a code).
    #[test]
    fn hdr10_a_highlight_at_the_shoulders_top_keeps_the_frame() {
        use crate::hdr_present::reference::{code_of, compose, pack, sdr8, unpack};
        let (w, h) = (8u32, 2u32);
        let frame: Vec<u32> = (0..w * h)
            .map(|i| {
                if i < w {
                    pack([code_of(4000.0 + f64::from(i) * 500.0); 3], 3, false)
                } else {
                    pack([code_of(240.0 + f64::from(i - w) * 25.0); 3], 3, false)
                }
            })
            .collect();
        let answer: Vec<[u8; 3]> = frame.iter().map(|&t| sdr8(t, false, 203.0).map(|v| v.saturating_sub(40))).collect();
        let Some(out) = compose_hdr_once(w, h, &frame, &frame, &answer, false, 203.0, (w, h)) else { return };
        let out = out.expect("composed");
        for i in 0..w as usize {
            assert_eq!(sdr8(frame[i], false, 203.0), [255; 3]);
            assert_eq!(out[i], frame[i], "pixel {i}: a clamped highlight keeps the frame");
        }
        for i in (w as usize..(2 * w) as usize).filter(|&i| clear_of_rounding(frame[i], false)) {
            let want = unpack(compose(frame[i], frame[i], answer[i], false, 203.0), false).0;
            let got = unpack(out[i], false).0;
            assert!(got.iter().zip(&want).all(|(g, w)| g.abs_diff(*w) <= 1), "pixel {i}: {got:?} vs {want:?}");
        }
    }

    /// An HDR10 frame composes only a full-size answer: a scaled one presents the frame untouched (no compose).
    #[test]
    fn hdr10_refuses_a_scaled_answer() {
        let (w, h) = (8u32, 8u32);
        let frame = hdr_words(w, h, false);
        let Some(out) = compose_hdr_once(w, h, &frame, &frame, &[[0u8; 3]; 16], false, 203.0, (4, 4)) else { return };
        assert!(out.is_none(), "a scaled answer is not composed onto an HDR10 frame");
    }

    fn make_target_image(device: &ash::Device, mem_props: &vk::PhysicalDeviceMemoryProperties, width: u32, height: u32) -> Image {
        create_storage_image(device, mem_props, width, height, vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC)
            .expect("failed to create the test's own target image")
    }

    /// Reads `target` (assumed already `PRESENT_SRC_KHR`, transitioning it to
    /// `TRANSFER_SRC_OPTIMAL` and back is not needed since the test throws the image
    /// away afterward) back into a fresh CPU buffer, blocking until done -- test-only
    /// verification plumbing; production code never needs to read the real swapchain
    /// image back.
    fn read_back_image(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        queue: vk::Queue,
        pool: vk::CommandPool,
        image: vk::Image,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let frame_bytes = (width * height * 4) as u64;
        let alloc_info = vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        let cmd = unsafe { device.allocate_command_buffers(&alloc_info) }.unwrap()[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();

        let buf_info = vk::BufferCreateInfo::default().size(frame_bytes).usage(vk::BufferUsageFlags::TRANSFER_DST).sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { device.create_buffer(&buf_info, None) }.unwrap();
        let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let type_index =
            find_memory_type(mem_props, reqs.memory_type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT).unwrap();
        let memory =
            unsafe { device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(type_index), None) }.unwrap();
        unsafe { device.bind_buffer_memory(buffer, memory, 0) }.unwrap();
        let ptr = unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }.unwrap().cast::<u8>();

        let begin_info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            device.begin_command_buffer(cmd, &begin_info).unwrap();
            let to_src = image_barrier(
                image,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_READ,
            );
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_src],
            );
            device.cmd_copy_image_to_buffer(cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &[image_copy_region(width, height, 0)]);
            device.end_command_buffer(cmd).unwrap();
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd))], fence).unwrap();
            device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
        }

        let result = unsafe { std::slice::from_raw_parts(ptr, frame_bytes as usize) }.to_vec();
        unsafe {
            device.unmap_memory(memory);
            device.free_memory(memory, None);
            device.destroy_buffer(buffer, None);
            device.destroy_fence(fence, None);
            device.free_command_buffers(pool, &[cmd]);
        }
        result
    }
}
