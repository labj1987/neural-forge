//! The after-the-upscaler path: capture the image `queue_present_khr` is about to present into
//! the shared-memory proxy region, have the model server answer it (in this process, the native
//! backend: `preupscale::native_post`), and compose the answer back before the real present.
//!
//! The capture goes into the mapping either directly (`VK_EXT_external_memory_host`, zero-copy)
//! or through a host-visible staging buffer and a CPU copy. The per-frame path (`run`) composes
//! through `composition::gpu::GpuCompose::present_temporal_delta_async`. Captures to disk
//! (`crate::series`) read the frame back around [`run`] and need nothing of their own here.

use ash::vk;

use crate::shm::ShmClient;
use neural_forge_protocol::capture::reason;
use neural_forge_protocol::Slot;

/// One command pool/buffer + fence + host-coherent staging buffer -- what each of
/// [`CapturePipeline`]'s slots is built from (see its own doc comment).
struct CaptureBuffer {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    capacity: vk::DeviceSize,
    resident: Option<std::sync::Arc<crate::resident_frame::Buffer>>,
}

// SAFETY: plain Vulkan handles (as `Send`-safe as `ash::Device` itself already assumes)
// plus a `vkMapMemory` pointer into memory this struct owns exclusively -- never aliased
// outside the `Mutex<State>` this always lives behind in `NeuralForgeDeviceInfo`.
unsafe impl Send for CaptureBuffer {}

impl CaptureBuffer {
    /// # Safety
    /// Must not be called while any submitted work referencing these handles might
    /// still be in flight -- see every caller's own safety comment for how each
    /// upholds that.
    unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: forwarded from this function's own contract.
        unsafe {
            device.destroy_fence(self.fence, None);
            if self.resident.is_none() {
                device.destroy_buffer(self.buffer, None);
                device.free_memory(self.memory, None);
            }
            device.destroy_command_pool(self.pool, None);
        }
    }
}

/// `working_scale`'s capture-side machinery: a small GPU image plus its own small
/// CPU-readable buffer, built only when the model's resolution differs from the
/// capture's own. [`submit_pipeline_capture`] blits the full-resolution `capture_image`
/// down into `image` -- a hardware resize unit (`vkCmdBlitImage`, `VK_FILTER_LINEAR`),
/// sub-millisecond, unlike the CPU resample this replaces (measured 315-546ms at GTA's
/// resolution on 2026-09-17, unusable on the present thread; see `docs/GHOSTING_PLAN.md`
/// step 1). `image` then copies into `buffer`, which is what actually crosses SHM as
/// the proxy -- smaller proxy, smaller `DLSSNR.Width`/`Height` at `CreateFeature`,
/// faster model evaluation, the whole point of `working_scale`.
///
/// Deliberately only `VK_FILTER_LINEAR`: the hardware blit, sub-millisecond, is the
/// quality/speed tradeoff chosen here.
///
/// Never touches [`CaptureBuffer`]'s own full-resolution buffer/copy at all: the
/// full-resolution bytes this slot always still produces are what `run` swaps into
/// `inflight[slot.index()].original`, the compositor's motion-mask reference, which must stay
/// full-resolution (see `run`'s own doc comment on `raw_answer_base`).
struct ModelScratch {
    image: vk::Image,
    image_memory: vk::DeviceMemory,
    buffer: vk::Buffer,
    buffer_memory: vk::DeviceMemory,
    ptr: *mut u8,
    width: u32,
    height: u32,
    /// What `image` was created as: the channel order the blit writes, and (with the device's
    /// storage support for it) whether the encode can run over it. A scratch of another format
    /// is rebuilt, never reused: the blit converts between formats, so a stale `R8G8B8A8` scratch
    /// under a BGRA swapchain would hand the model a red/blue-swapped proxy.
    format: vk::Format,
    capacity: vk::DeviceSize,
    /// The encode's storage-image view and its descriptor set, both `None` when the
    /// encode isn't available on this device/format (see
    /// [`crate::composition::encode_pass::supports_storage`]) -- in which case the
    /// proxy crosses to the model server unencoded, exactly as it did before the encode
    /// existed, and the resolve is told so.
    ///
    /// The view is always `R8G8B8A8_UNORM` even when `image` is `B8G8R8A8_UNORM` or an
    /// sRGB format: the image carries `MUTABLE_FORMAT` (and, for sRGB, `EXTENDED_USAGE`:
    /// [`crate::composition::encode_pass::storage_create_flags`]) and the formats are
    /// compatible (same 32-bit class), which makes `encode.comp`'s `rgba8` layout qualifier
    /// correct against the view while `bgr_order` carries what the channels actually mean.
    /// Through it the encode reads the stored (sRGB-encoded) bytes as they are and decodes
    /// them once, itself.
    encode_view: Option<vk::ImageView>,
    encode_set: Option<vk::DescriptorSet>,
}

// SAFETY: same reasoning as `CaptureBuffer`'s own impl -- plain Vulkan handles plus a
// `vkMapMemory` pointer into memory this struct owns exclusively.
unsafe impl Send for ModelScratch {}

impl ModelScratch {
    /// # Safety
    /// Same contract as [`CaptureBuffer::destroy`]: no submitted work referencing
    /// `image`/`buffer` may still be in flight.
    unsafe fn destroy(&self, device: &ash::Device, encode: Option<&crate::composition::encode_pass::EncodePass>) {
        // SAFETY: forwarded from this function's own contract.
        unsafe {
            // The set first: freeing it while the view it points at still exists is
            // the only valid order, and both must outlive any submission using them
            // (this function's own contract).
            if let (Some(set), Some(pass)) = (self.encode_set, encode) {
                pass.free_set(device, set);
            }
            if let Some(view) = self.encode_view {
                device.destroy_image_view(view, None);
            }
            device.destroy_image(self.image, None);
            device.free_memory(self.image_memory, None);
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.buffer_memory, None);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_model_scratch(
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    width: u32,
    height: u32,
    format: vk::Format,
    extended_usage: bool,
    encode: Option<&crate::composition::encode_pass::EncodePass>,
    readback: bool,
) -> Option<ModelScratch> {
    #[cfg(test)]
    if TEST_FAIL_MODEL_SCRATCH.with(std::cell::Cell::get) {
        return None;
    }
    // The encode needs this image to be dispatchable over in place, which needs
    // `STORAGE` usage -- not guaranteed for `B8G8R8A8_UNORM`, so it is asked rather
    // than assumed. When it isn't available the image is built exactly as it was
    // before the encode existed and the proxy crosses unencoded; nothing fails.
    //
    // `MUTABLE_FORMAT` is what lets the view below be `R8G8B8A8_UNORM` over a BGRA
    // image (same 32-bit compatibility class), so `encode.comp`'s `rgba8` qualifier is
    // correct against the view rather than relying on a driver tolerating a mismatch.
    let encode_flags = encode.and(crate::composition::encode_pass::storage_create_flags(instance, physical_device, format, extended_usage));
    let want_encode = encode_flags.is_some();
    // Logged once per process, because "is the encode actually running" cannot be read
    // off the self-check below: on SDR content the encode's own effect is small, so an
    // unencoded proxy and a correctly encoded one produce similar deltas against the
    // reference. This line is the unambiguous signal.
    {
        static ANNOUNCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !ANNOUNCED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            if want_encode {
                crate::log!("[encode] active: dispatching over the {width}x{height} scratch ({format:?}), composition uses mode 2");
            } else if encode.is_none() {
                crate::log!("[encode] unavailable: the encode pipeline itself failed to build, composition stays on mode 1");
            } else {
                crate::log!("[encode] unavailable: a {format:?} image cannot have a storage view on this device, composition stays on mode 1");
            }
            crate::logging::flush();
        }
    }
    let mut usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
    let mut create_flags = vk::ImageCreateFlags::empty();
    if let Some(flags) = encode_flags {
        usage |= vk::ImageUsageFlags::STORAGE;
        create_flags |= flags;
    }
    let image_info = vk::ImageCreateInfo::default()
        .flags(create_flags)
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D { width, height, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // SAFETY: `image_info` is a valid `VkImageCreateInfo`.
    let Ok(image) = (unsafe { device.create_image(&image_info, None) }) else { return None };
    // SAFETY: `image` was just created, no memory bound yet.
    let image_reqs = unsafe { device.get_image_memory_requirements(image) };
    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
    let image_type = (0..mem_props.memory_type_count)
        .find(|&i| {
            image_reqs.memory_type_bits & (1 << i) != 0 && mem_props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        })
        .or_else(|| (0..mem_props.memory_type_count).find(|&i| image_reqs.memory_type_bits & (1 << i) != 0));
    let Some(image_type) = image_type else {
        // SAFETY: `image` has no memory bound; nothing else references it.
        unsafe { device.destroy_image(image, None) };
        return None;
    };
    let image_alloc = vk::MemoryAllocateInfo::default().allocation_size(image_reqs.size).memory_type_index(image_type);
    // SAFETY: `image_alloc` is valid; `image_type` satisfies `image_reqs`.
    let Ok(image_memory) = (unsafe { device.allocate_memory(&image_alloc, None) }) else {
        // SAFETY: same reasoning as above.
        unsafe { device.destroy_image(image, None) };
        return None;
    };
    // SAFETY: `image`/`image_memory` were each just created, sized/typed for each other.
    if unsafe { device.bind_image_memory(image, image_memory, 0) }.is_err() {
        // SAFETY: neither is aliased anywhere else yet.
        unsafe {
            device.free_memory(image_memory, None);
            device.destroy_image(image, None);
        }
        return None;
    }

    let bytes = vk::DeviceSize::from(width) * vk::DeviceSize::from(height) * 4;
    let buf_info = vk::BufferCreateInfo::default()
        .size(bytes)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: `buf_info` is valid.
    let Ok(buffer) = (unsafe { device.create_buffer(&buf_info, None) }) else {
        // SAFETY: `image`/`image_memory` are bound to each other, own nothing else yet.
        unsafe {
            device.destroy_image(image, None);
            device.free_memory(image_memory, None);
        }
        return None;
    };
    // SAFETY: `buffer` was just created, no memory bound yet.
    let buf_reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let buf_type = if readback {
        pick_readback_memory_type(buf_reqs, &mem_props)
    } else {
        (0..mem_props.memory_type_count).find(|&i| {
            buf_reqs.memory_type_bits & (1 << i) != 0 && mem_props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        })
    };
    let Some(buf_type) = buf_type else {
        // SAFETY: `buffer` has no memory bound; `image`/`image_memory` own nothing else.
        unsafe {
            device.destroy_buffer(buffer, None);
            device.destroy_image(image, None);
            device.free_memory(image_memory, None);
        }
        return None;
    };
    let buf_alloc = vk::MemoryAllocateInfo::default().allocation_size(buf_reqs.size).memory_type_index(buf_type);
    // SAFETY: `buf_alloc` is valid; `buf_type` satisfies `buf_reqs`.
    let Ok(buffer_memory) = (unsafe { device.allocate_memory(&buf_alloc, None) }) else {
        // SAFETY: same reasoning as above.
        unsafe {
            device.destroy_buffer(buffer, None);
            device.destroy_image(image, None);
            device.free_memory(image_memory, None);
        }
        return None;
    };
    // SAFETY: `buffer`/`buffer_memory` were each just created, sized/typed for each other.
    if unsafe { device.bind_buffer_memory(buffer, buffer_memory, 0) }.is_err() {
        // SAFETY: neither is aliased anywhere else yet.
        unsafe {
            device.free_memory(buffer_memory, None);
            device.destroy_buffer(buffer, None);
            device.destroy_image(image, None);
            device.free_memory(image_memory, None);
        }
        return None;
    }
    // SAFETY: `buffer_memory` is `HOST_VISIBLE` (`pick_readback_memory_type`'s own
    // contract); mapping the whole allocation is always in bounds.
    let mapped = if readback { unsafe { device.map_memory(buffer_memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) } } else { Ok(std::ptr::null_mut()) };
    let Ok(ptr) = mapped else {
        // SAFETY: same reasoning as the bind-failure branch above.
        unsafe {
            device.free_memory(buffer_memory, None);
            device.destroy_buffer(buffer, None);
            device.destroy_image(image, None);
            device.free_memory(image_memory, None);
        }
        return None;
    };

    // The encode's view and descriptor set, last so every earlier failure path stays
    // exactly as it was. Both are optional: if either step fails the scratch is still
    // perfectly usable for the blit/download it existed for before the encode, so the
    // proxy simply crosses unencoded rather than the whole capture failing.
    let (encode_view, encode_set) = if want_encode {
        let view_info =
            vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(vk::Format::R8G8B8A8_UNORM).subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1),
            );
        // SAFETY: `image` is bound and was created with `MUTABLE_FORMAT` (and
        // `EXTENDED_USAGE` where its format has no storage) plus `STORAGE` usage (all
        // gated on `want_encode`); `R8G8B8A8_UNORM` is in the same format-compatibility
        // class as the image's own format.
        match unsafe { device.create_image_view(&view_info, None) } {
            Ok(view) => match encode.and_then(|e| e.allocate_set(device, view)) {
                Some(set) => (Some(view), Some(set)),
                None => {
                    // SAFETY: nothing was submitted against `view`; no set references it.
                    unsafe { device.destroy_image_view(view, None) };
                    (None, None)
                }
            },
            Err(_) => (None, None),
        }
    } else {
        (None, None)
    };

    Some(ModelScratch { image, image_memory, buffer, buffer_memory, ptr: ptr.cast(), width, height, format, capacity: buf_reqs.size, encode_view, encode_set })
}

/// Picks the best `HOST_VISIBLE` memory type for a buffer the GPU writes and the CPU
/// then reads back on the present thread -- the exact readback-cost fix from
/// `capture_hot_path_cost_per_present` (87ms -> 5.7ms/present at 1440p): prefer
/// `HOST_CACHED` system memory that is *not* `DEVICE_LOCAL` (not NVIDIA's small PCIe
/// BAR, whose CPU reads are uncached and brutally slow), falling back to any
/// `HOST_VISIBLE|HOST_COHERENT` type only if no cached system-memory type exists.
/// Pulled out of [`build_capture_buffer`] so [`build_model_scratch`]'s own small
/// readback buffer (`working_scale`'s scaled proxy) gets the identical fix rather than
/// a copy that could quietly regress on its own.
fn pick_readback_memory_type(reqs: vk::MemoryRequirements, mem_props: &vk::PhysicalDeviceMemoryProperties) -> Option<u32> {
    let host_visible = vk::MemoryPropertyFlags::HOST_VISIBLE;
    let cached = vk::MemoryPropertyFlags::HOST_CACHED;
    let coherent = vk::MemoryPropertyFlags::HOST_COHERENT;
    let device_local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let usable = |i: u32| reqs.memory_type_bits & (1 << i) != 0;
    let flags = |i: u32| mem_props.memory_types[i as usize].property_flags;
    let pick = |pred: &dyn Fn(vk::MemoryPropertyFlags) -> bool| (0..mem_props.memory_type_count).find(|&i| usable(i) && pred(flags(i)));
    pick(&|f| f.contains(host_visible | cached | coherent) && !f.contains(device_local)).or_else(|| pick(&|f| f.contains(host_visible | coherent)))
}

fn build_capture_buffer(
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue_family: u32,
    bytes: vk::DeviceSize,
) -> Option<CaptureBuffer> {
    let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    // SAFETY: `device` is the live device this capture serves; `pool_info` is valid.
    let Ok(pool) = (unsafe { device.create_command_pool(&pool_info, None) }) else { return None };

    let alloc_info = vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
    // SAFETY: `pool` was just created above.
    let cmd = match unsafe { crate::loader_data::allocate_commands(device, &alloc_info) } {
        Ok(bufs) => bufs[0],
        Err(_) => {
            // SAFETY: `pool` owns no other resources yet.
            unsafe { device.destroy_command_pool(pool, None) };
            return None;
        }
    };

    let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
    // SAFETY: starting signaled means the first use's own wait/poll never blocks (or
    // reports pending) on a fence nothing has submitted work against yet.
    let fence = match unsafe { device.create_fence(&fence_info, None) } {
        Ok(f) => f,
        Err(_) => {
            // SAFETY: `pool` owns no other resources yet; freeing it also frees `cmd`.
            unsafe { device.destroy_command_pool(pool, None) };
            return None;
        }
    };

    let buf_info = vk::BufferCreateInfo::default()
        .size(bytes)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: `buf_info` is valid.
    let buffer = match unsafe { device.create_buffer(&buf_info, None) } {
        Ok(b) => b,
        Err(_) => {
            // SAFETY: neither `fence` nor `pool` owns `buffer` (it doesn't exist).
            unsafe {
                device.destroy_fence(fence, None);
                device.destroy_command_pool(pool, None);
            }
            return None;
        }
    };
    // SAFETY: `buffer` was just created and is not yet bound to memory.
    let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
    // SAFETY: `physical_device` is the device this capture serves; `instance` is its
    // owning instance (recorded per physical device, see `crate::PHYSICAL_DEVICE_INSTANCES`).
    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
    // This buffer is written by the GPU and then *read back by the CPU* on the game's
    // own present thread every capture -- see `pick_readback_memory_type`'s own doc
    // comment for why the memory type chosen for it dominates that cost (the
    // 87ms->5.7ms/present fix). The Vulkan spec guarantees at least one
    // HOST_VISIBLE|HOST_COHERENT type, so that function returning `None` would mean a
    // spec-non-compliant driver, not a real device limitation -- still handled as a
    // plain "skip capture" rather than assumed away.
    let Some(type_index) = pick_readback_memory_type(reqs, &mem_props) else {
        // SAFETY: `buffer` has no memory bound yet; nothing else owns `fence`/`pool`.
        unsafe {
            device.destroy_buffer(buffer, None);
            device.destroy_fence(fence, None);
            device.destroy_command_pool(pool, None);
        }
        return None;
    };

    let alloc = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(type_index);
    // SAFETY: `alloc` is valid; `type_index` was just confirmed to satisfy `reqs`.
    let memory = match unsafe { device.allocate_memory(&alloc, None) } {
        Ok(m) => m,
        Err(_) => {
            // SAFETY: same reasoning as the branch above.
            unsafe {
                device.destroy_buffer(buffer, None);
                device.destroy_fence(fence, None);
                device.destroy_command_pool(pool, None);
            }
            return None;
        }
    };
    // SAFETY: `buffer`/`memory` were each just created above, sized/typed to satisfy
    // each other by construction.
    if unsafe { device.bind_buffer_memory(buffer, memory, 0) }.is_err() {
        // SAFETY: `memory` is not yet bound to anything that would make freeing it
        // unsound; `buffer` has no memory bound.
        unsafe {
            device.free_memory(memory, None);
            device.destroy_buffer(buffer, None);
            device.destroy_fence(fence, None);
            device.destroy_command_pool(pool, None);
        }
        return None;
    }
    // SAFETY: `memory` is `HOST_VISIBLE` by the type selection above; mapping the
    // whole allocation is always in bounds.
    let ptr = match unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) } {
        Ok(p) => p.cast::<u8>(),
        Err(_) => {
            // SAFETY: same reasoning as the bind-failure branch above.
            unsafe {
                device.free_memory(memory, None);
                device.destroy_buffer(buffer, None);
                device.destroy_fence(fence, None);
                device.destroy_command_pool(pool, None);
            }
            return None;
        }
    };

    Some(CaptureBuffer { pool, cmd, fence, buffer, memory, ptr, capacity: reqs.size, resident: None })
}

/// Builds (or rebuilds, if the queue family changed or `bytes` grew past what's
/// already allocated) the resources capture needs. `existing` is left `None` on any
/// failure -- every caller treats that as "skip capture this frame, present
/// unmodified", never a reason to stop trying on a later frame.
fn subresource() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).base_mip_level(0).level_count(1).base_array_layer(0).layer_count(1)
}

fn barrier(image: vk::Image, old: vk::ImageLayout, new: vk::ImageLayout, src: vk::AccessFlags, dst: vk::AccessFlags) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(subresource())
        .src_access_mask(src)
        .dst_access_mask(dst)
}

/// What [`run`] is carrying forward from the round trip it most recently *sent* **on
/// one wire slot**, across as many present calls as the model server takes to answer it.
/// `original` holds the exact pixels captured at send time -- needed again once the
/// answer finally arrives, since composition combines the two -- alongside the
/// dimensions/format that capture was taken at, so a resolution change mid-flight is
/// detected (and the stale pair discarded) rather than composited against a
/// mismatched frame size.
///
/// Protocol v3 (`docs/PROTOCOL_V3_DESIGN.md`) gives the wire two independent slots, so
/// `run` carries `[Inflight; 2]`, one per slot -- each slot's own in-flight capture is
/// completely independent of the other's. What *isn't* per-slot (moved out to `run`'s
/// own parameters instead, alongside `last_answer`): the single currently-presented
/// answer and the one-shot bootstrap flag, both of which are properties of the
/// process's presentation state as a whole, not of either slot specifically -- see
/// `run`'s own doc comment for why "whichever slot answers most recently wins" is the
/// same kind of bounded staleness tradeoff this module already accepts.
#[derive(Default)]
pub struct Inflight {
    original: Vec<u8>,
    /// Synchronous presents seen on this device (slot 0's counter), for the model interval.
    presents: u64,
    dims: Option<(u32, u32, u32)>,
    /// The proxy's own `(width, height)` at the moment this slot's outstanding request
    /// was actually sent -- `working_scale`'s answer comes back at whatever resolution
    /// the request was sent at, which is no longer always `dims`' own `(width,
    /// height)` once scaling is active. `None` means "sent at the swapchain's own
    /// resolution", the only possibility before `working_scale` existed -- callers
    /// resizing the answer buffer fall back to `dims` in that case, unchanged old
    /// behavior. Kept as a wholly separate field from `dims` rather than folding into
    /// it: `dims` also drives the swapchain-resize-detection comparison in `run`,
    /// which must keep comparing against the swapchain's own resolution regardless of
    /// what the proxy itself was scaled to.
    proxy_dims: Option<(u32, u32)>,
    /// The outstanding request's proxy went through the encode ([`Captured::encoded`]).
    encoded: bool,
    /// The small proxy the synchronous present's last accepted answer was computed from (slot 0
    /// only; empty when that answer was at the frame's own size). A carried present composes
    /// that answer against this, never against `model_scratch`, which a later capture may have
    /// refilled with another frame.
    answer_proxy: Vec<u8>,
    /// The delayed present's request (the model on a second GPU): the frame posted at the last present, whose answer
    /// this present composes ([`delayed_present`]).
    delayed: Option<DelayedRequest>,
    /// Presents in a row whose frame could be captured for the other GPU and was not ([`delayed_present`]).
    unsent: u32,
    /// Delayed presents in a row, on their own waits, that composed their frame's answer: after
    /// `composition::pace::PACE_AFTER` of them the relay takes the frames ([`paced_previous`]).
    paced_streak: u32,
    /// The CPU delayed present's two pairs ([`delayed_present_cpu`]), and the answer it reads (kept between presents).
    kept_cpu: [KeptCpu; 2],
    answer_cpu: Vec<u8>,
    /// The delayed present's last accepted answer came from the model ([`showed_model`]), set when it was accepted: once
    /// the next frame is posted the channel may speak of that one.
    evaluated: bool,
    /// The same of the answer `last_answer` holds, which a carried present composes again.
    last_evaluated: bool,
}

impl Inflight {}

/// A frame the delayed present kept ([`delayed_present`]), sent to the other GPU or not.
#[derive(Clone, Copy, Debug, PartialEq)]
struct DelayedRequest {
    /// The frame's size and format (the answer is composed only onto a frame of the same).
    dims: (u32, u32, u32),
    /// The pair [`crate::composition::gpu::GpuCompose::keep_delayed`] kept it in.
    parity: usize,
    encoded: bool,
    /// When it was kept (and posted, when `sent`).
    posted: std::time::Instant,
    /// It was posted to the other GPU (else only kept: it is shown as it was).
    sent: bool,
    /// Kept on the CPU ([`delayed_present_cpu`], `Inflight::kept_cpu`), not in the compose's GPU pairs.
    cpu: bool,
    /// The size of the proxy it was sent as (its answer's: the Model resolution's), which the server echoes.
    proxy: (u32, u32),
    /// The white point and reversible mode its proxy was encoded with: its answer is composed with those, not with
    /// what the settings (or the white meter) say by the next present.
    white_point: f32,
    reversible_mode: u32,
    /// Kept as a raw frame on the GPU only (`GpuCompose::keep_delayed` without its proxy): shown as it was.
    raw_gpu: bool,
    /// Its number with the relay when the present that sent it handed it over (`composition::pace`,
    /// [`paced_present`]): its request is the relay's, not the channel client's. 0 otherwise.
    token: u64,
}

/// A frame the CPU delayed present kept ([`delayed_present_cpu`]): the frame as captured, the proxy it was sent as when
/// that was the model scratch (at the Model resolution), and that proxy's size.
#[derive(Default)]
struct KeptCpu {
    original: Vec<u8>,
    proxy_small: Vec<u8>,
    sent: (u32, u32),
}

/// What the delayed present did.
enum Delayed {
    /// Composed the previous frame's answer into this image.
    Composed(vk::Semaphore),
    /// Wrote the previous frame into this image as it was (no answer for it in time): the stream keeps its cadence.
    Shown(vk::Semaphore),
    /// Presented this image untouched (`why`); `Some` when a submission of this present must be waited by it.
    Untouched(u32, Option<vk::Semaphore>),
    /// Not possible here (no zero-copy pair): the synchronous present runs.
    NotHere,
}

/// What the previous present's kept frame becomes at this present ([`delayed_present`]).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Previous {
    /// Nothing kept (the delay starts, or starts again).
    None,
    /// Its answer came and fits: composed.
    Answer(DelayedRequest),
    /// No usable answer (not sent, not back in time, another size, an HDR10 frame the model was not run on): shown as it was.
    Raw(DelayedRequest),
    /// Kept before a stall of the game (posted longer than the budget ago): dropped, the delay starts again.
    Stale,
}

/// The decision for the previous present's frame: `pending` it, `answered` whether its answer came back, `answer_fits`
/// whether that answer is for a frame of this present's size and kind, `since` how long ago it was kept.
fn previous_frame(pending: Option<DelayedRequest>, answered: bool, answer_fits: bool, dims: (u32, u32, u32), since: std::time::Duration) -> Previous {
    let Some(req) = pending else { return Previous::None };
    if since > SYNC_BUDGET {
        return Previous::Stale;
    }
    if req.dims != dims {
        return Previous::None;
    }
    if req.sent && answered && answer_fits {
        Previous::Answer(req)
    } else {
        Previous::Raw(req)
    }
}

/// After this many presents in a row whose frame could not be captured for the other GPU, the synchronous present has
/// the frames for [`UNSENT_RETRY`] presents before the delayed one tries again.
const UNSENT_GIVE_WAY: u32 = 3;
const UNSENT_RETRY: u32 = 30;

/// Whether the delayed present keeps this present's frame: when it was captured (it is sent), when it could not be sent
/// at all (the answer to the frame before is still out), or after a capture that failed while fewer than
/// [`UNSENT_GIVE_WAY`] failed in a row before it (`unsent`): kept as it is, it is shown in its turn.
fn keeps_frame(captured: bool, can_send: bool, unsent: u32) -> bool {
    captured || !can_send || unsent + 1 < UNSENT_GIVE_WAY
}

/// A frame the delayed present could capture and did not (logged a few times).
fn note_unsent() {
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3 {
        crate::log!("[offload] a frame could not be captured for the other GPU: the frame waiting is shown, and the next present starts again");
    }
}

/// Whether an answer is the one to a kept frame: the server echoes the size of the proxy it answered (`answered`, `None`
/// from a server that does not), which is the size the frame was sent at (`proxy`: the Model resolution's, not the
/// frame's); an HDR10 frame's must also have run through the network (`evaluated`: else it is the frame's own words).
pub(crate) fn answer_fits(answered: Option<(u32, u32)>, proxy: (u32, u32), pq10: bool, evaluated: bool) -> bool {
    answered.is_none_or(|d| d == proxy) && (!pq10 || evaluated)
}

/// The pair this present's frame is kept in: the other one than the frame waiting to be shown (whose pair the compose
/// or the show still reads).
fn next_parity(pending: Option<DelayedRequest>) -> usize {
    pending.map_or(0, |r| 1 - r.parity)
}

/// The delayed present's previous frame ([`delayed_present`], [`delayed_present_cpu`]): taken from `inflight`, its answer
/// waited for until `deadline` (only while its request is out), the late rule fed, and what becomes of it.
#[cfg(target_arch = "x86_64")]
fn take_previous(
    shm: &mut ShmClient,
    inflight: &mut [Inflight; 2],
    deadline: std::time::Instant,
    pq10: bool,
    dims: (u32, u32, u32),
) -> (Option<DelayedRequest>, Previous) {
    use crate::preupscale::offload::STATS;
    use std::sync::atomic::Ordering::Relaxed;
    const SLOT: Slot = Slot::Primary;
    let pending = inflight[SLOT.index()].delayed.take();
    let arrived = std::time::Instant::now();
    let mut round_trip = None;
    let mut answered = false;
    let mut fits = false;
    if pending.is_some_and(|r| r.sent) {
        // Only while a request is out: with none (its budget ran out in the channel) there is nothing to wait for.
        while shm.has_pending_request(SLOT) {
            match shm.poll_async_request(SLOT) {
                Some(true) => {
                    answered = true;
                    let req = pending.expect("checked");
                    inflight[SLOT.index()].evaluated = shm.answer_evaluated(SLOT);
                    fits = answer_fits(shm.answered_dims(), req.proxy, pq10, shm.answer_evaluated(SLOT));
                    round_trip = Some(req.posted.elapsed());
                    if fits {
                        STATS.round_trip_us.fetch_add(req.posted.elapsed().as_micros() as u64, Relaxed);
                        STATS.round_trips.fetch_add(1, Relaxed);
                    }
                    break;
                }
                Some(false) if std::time::Instant::now() < deadline => std::thread::sleep(std::time::Duration::from_micros(100)),
                _ => break,
            }
        }
    } else if shm.has_pending_request(SLOT) {
        // A late answer to a request whose frame was shown without it lands here and is dropped (polling it ends it).
        let _ = shm.poll_async_request(SLOT);
    }
    // Judged where the game waits: a frame late against the present interval counts toward giving the other GPU up.
    // Not in the `same` test, where the other device shares the game's GPU: it is as slow as the network there.
    if let Some(req) = pending.filter(|r| r.sent && crate::preupscale::offload::Choice::current() != crate::preupscale::offload::Choice::Same) {
        let interval = arrived.saturating_duration_since(req.posted);
        let verdict = crate::preupscale::offload::LATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get_or_insert_default().note(
            round_trip,
            interval,
            (dims.0, dims.1),
        );
        if let Some(why) = verdict {
            crate::preupscale::offload::give_up(why);
        }
    }
    // How long the game took from that present to this one, not counting the wait above: a late answer is not a stall.
    let previous = previous_frame(pending, answered, fits, dims, pending.map_or(std::time::Duration::ZERO, |r| arrived.saturating_duration_since(r.posted)));
    (pending, previous)
}

/// The channel order a present composes and meters with: the run's own (`swapchain::is_bgr_order` of the
/// swapchain's format), which the run's encode push carries. Never re-derived from the proxy format: an HDR10
/// `A2R10G10B10` frame's proxy is `PQ10_BGR` and an SDR one's `RGBA8`, neither `BGRA8`, yet both put blue low.
fn compose_bgr_order(encode_push: &crate::composition::encode_pass::EncodePush) -> bool {
    encode_push.bgr_order != 0
}

/// The composition's GPU time by kind of present, for the log: every [`COMPOSE_COST_FRAMES`] readings of a kind (`carried`:
/// a present between two runs of the model, which composes the last answer with the ghost guard; else a present with
/// its own answer), its median and its longest. `None` between lines.
fn compose_cost_line(carried: bool, ms: f32) -> Option<String> {
    thread_local! {
        static READINGS: std::cell::RefCell<[Vec<f32>; 2]> = const { std::cell::RefCell::new([Vec::new(), Vec::new()]) };
        static SAID: std::cell::Cell<[(u32, Option<std::time::Instant>); 2]> = const { std::cell::Cell::new([(0, None); 2]) };
    }
    let line = READINGS.with(|r| compose_cost(&mut r.borrow_mut()[usize::from(carried)], carried, ms))?;
    let mut said = SAID.get();
    let now = std::time::Instant::now();
    let say = compose_cost_due(&mut said[usize::from(carried)], now);
    SAID.set(said);
    say.then_some(line)
}

/// How many of a kind's lines are logged as they come, and how far apart the ones after them are: a line every 300
/// presents is one every few seconds for a whole session otherwise.
const COMPOSE_COST_FIRST: u32 = 3;
const COMPOSE_COST_EVERY: std::time::Duration = std::time::Duration::from_secs(600);

/// Whether a kind's line is logged now (`said`: how many were, and when the last was).
fn compose_cost_due(said: &mut (u32, Option<std::time::Instant>), now: std::time::Instant) -> bool {
    let due = said.0 < COMPOSE_COST_FIRST || said.1.is_none_or(|t| now.saturating_duration_since(t) >= COMPOSE_COST_EVERY);
    if due {
        *said = (said.0.saturating_add(1), Some(now));
    }
    due
}

const COMPOSE_COST_FRAMES: usize = 300;

fn compose_cost(readings: &mut Vec<f32>, carried: bool, ms: f32) -> Option<String> {
    if !ms.is_finite() {
        return None;
    }
    readings.push(ms);
    if readings.len() < COMPOSE_COST_FRAMES {
        return None;
    }
    readings.sort_by(f32::total_cmp);
    let (median, max) = (readings[readings.len() / 2], readings[readings.len() - 1]);
    let n = readings.len();
    readings.clear();
    Some(format!(
        "[compose] gpu_ms of presents {}: median={median:.3} max={max:.3} ({n} frames)",
        if carried { "carrying the last answer (model interval)" } else { "with their own answer" }
    ))
}

/// The log's line when the effect was switched off or on since the last present (`neural_enabled`: the Neural rendering
/// switch and the toggle key; `apply_model`: Apply model edit), `None` while nothing changed. The first present says
/// it only when it starts switched off.
pub(crate) fn effect_switch_line(neural_enabled: bool, apply_model: bool) -> Option<String> {
    static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);
    effect_switch_change(&LAST, neural_enabled, apply_model)
}

pub(crate) fn effect_switch_change(last: &std::sync::atomic::AtomicU8, neural_enabled: bool, apply_model: bool) -> Option<String> {
    let now = u8::from(neural_enabled) | u8::from(apply_model) << 1;
    let before = last.swap(now, std::sync::atomic::Ordering::Relaxed);
    if before == now || (before == u8::MAX && now == 3) {
        return None;
    }
    Some(match (neural_enabled, apply_model) {
        (true, true) => "[layer] the effect is switched on: frames are composed with the model again".to_string(),
        (false, _) => {
            "[layer] the effect is switched off (Neural rendering: the app's switch or the toggle key): frames go out without the model until it is switched on"
                .to_string()
        }
        (true, false) => {
            "[layer] the effect is switched off (Apply model edit, in the Composition tab): frames go out without the model until it is switched on".to_string()
        }
    })
}

/// The model on a second GPU (`preupscale::offload`): the present composes the answer to the frame the last present
/// kept and posted, onto that frame as it was kept, and the result replaces this image; then it keeps and posts this
/// frame. The game's GPU renders the next frame while the other GPU runs this one's network: every frame is shown one
/// present late, with exactly the composition it would have had without the delay (the original and the proxy it was
/// computed for, not the live frame). A frame whose answer is missing is shown as it was in its turn, so each frame is
/// shown once. Where the delay starts (the first present, or after a stall of the game) the frame is shown live and
/// once more, composed, at the next present. Needs the zero-copy pair (direct capture at the frame's size, the answer
/// region imported); [`Delayed::NotHere`] otherwise.
///
/// # Safety
/// As [`run`].
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
unsafe fn delayed_present(
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue: vk::Queue,
    queue_family: u32,
    capture_image: vk::Image,
    capture_layout: vk::ImageLayout,
    image: vk::Image,
    width: u32,
    height: u32,
    proxy_format: u32,
    frame_bytes: u64,
    use_direct: bool,
    external_memory_host: &mut bool,
    pipeline: &mut Option<CapturePipeline>,
    direct: &mut [Option<DirectCapture>; 2],
    gpu_compose: &mut Option<crate::composition::gpu::GpuCompose>,
    answer_import: Option<(*mut u8, u64)>,
    shm: &mut ShmClient,
    original_scratch: &mut Vec<u8>,
    model_scratch: &mut Vec<u8>,
    inflight: &mut [Inflight; 2],
    model_request: Option<(u32, u32, vk::Format, bool)>,
    encode_push: crate::composition::encode_pass::EncodePush,
    deadline: std::time::Instant,
    pq10: bool,
    raw_answer_generation: &mut u64,
    settings: &crate::shm::CompositionSettings,
) -> Delayed {
    use crate::preupscale::offload::STATS;
    use std::sync::atomic::Ordering::Relaxed;
    const SLOT: Slot = Slot::Primary;
    let Some((answer_ptr, import_bytes)) = answer_import.filter(|_| zero_copy_allowed()) else {
        // No zero-copy pair (the Model resolution below Full, an odd size, no host-memory import): the CPU pairs.
        return delayed_present_cpu(
            device,
            instance,
            physical_device,
            queue,
            queue_family,
            capture_image,
            capture_layout,
            image,
            width,
            height,
            proxy_format,
            frame_bytes,
            use_direct,
            external_memory_host,
            pipeline,
            direct,
            gpu_compose,
            shm,
            original_scratch,
            model_scratch,
            inflight,
            model_request,
            encode_push,
            deadline,
            pq10,
            raw_answer_generation,
            settings,
        );
    };
    if gpu_compose.is_none() {
        *gpu_compose = crate::composition::gpu::GpuCompose::new(device, queue_family);
    }
    let Some(gpu) = gpu_compose.as_mut() else { return Delayed::NotHere };
    if !gpu.ensure_answer_import(device, instance, physical_device, answer_ptr, import_bytes) {
        return Delayed::NotHere;
    }
    let dims = (width, height, proxy_format);
    // 1. The previous present's frame: its answer, waited for within the budget (the other GPU had a whole frame).
    let relay = crate::composition::pace::wanted();
    let (pending, mut previous, with_relay, mut gate) = paced_previous(gpu, shm, inflight, deadline, pq10, dims);
    // With the relay from here, or still: the relay had the frame before and its answer is in, or this client has
    // composed the answers for a while and this one's is in. Everything the present needs for it is made ready first;
    // when something is not, the present goes on as it always did.
    if let Some(req) = pending.filter(|r| {
        relay
            && !r.cpu
            && matches!(previous, Previous::Answer(_))
            && (with_relay || inflight[SLOT.index()].paced_streak >= crate::composition::pace::PACE_AFTER)
            && !shm.has_pending_request(SLOT)
    }) {
        let port = shm.request_port(SLOT);
        // (With the answer waited for on the GPU the relay still has the frame before: it is idle for the next one
        // once that answer is in, and takes it in turn.)
        let ready = gpu.ensure_paced(device, instance, || port.map(|p| Box::new(p) as Box<dyn crate::composition::pace::Port>))
            && (gate.is_some() || relay_idle(gpu, shm, None))
            && gpu.zero_copy_capture_target(device, instance, physical_device, queue, frame_bytes, frame_bytes, true).is_some();
        let mut done = None;
        if ready {
            shm.set_frame_info(SLOT, width, height, proxy_format, (width, height));
            // SAFETY: the proxy region is `shm`'s own.
            let proxy = if use_direct && shm.can_request(SLOT) {
                unsafe { idle_proxy_buffer(direct, device, instance, physical_device, queue_family, shm, SLOT, frame_bytes) }
            } else {
                None
            };
            if let Some(proxy) = proxy {
                // SAFETY: as this function's own contract.
                done = unsafe {
                    paced_present(
                        device,
                        instance,
                        physical_device,
                        queue,
                        image,
                        width,
                        height,
                        proxy_format,
                        frame_bytes,
                        gpu,
                        proxy,
                        shm,
                        inflight,
                        req,
                        &mut gate,
                        encode_push,
                        pq10,
                        raw_answer_generation,
                        settings,
                    )
                };
            }
        }
        if let Some(result) = done {
            return result;
        }
        inflight[SLOT.index()].paced_streak = 0;
    }
    if let Some(req) = pending.filter(|_| gate.take().is_some()) {
        // The frame before is on its way and this present cannot wait for it on the GPU after all (also when
        // `paced_present` could not keep this frame: it hands the gate back): it waits here, and the server's writes
        // of the answer region are done before step 4 composes it.
        #[cfg(test)]
        GATE_WAITED_HERE.with(|c| c.set(c.get() + 1));
        let valid = gpu.pacer().and_then(|p| p.wait_resolved(req.token, deadline + SYNC_BUDGET)).unwrap_or(false);
        previous = previous_frame(Some(req), valid, valid, dims, std::time::Duration::ZERO);
        relay_idle(gpu, shm, None);
    }
    // The CPU pairs of `delayed_present_cpu`, if the path changed under them.
    if inflight[SLOT.index()].kept_cpu.iter().any(|k| !k.original.is_empty()) || !inflight[SLOT.index()].answer_cpu.is_empty() {
        inflight[SLOT.index()].kept_cpu = Default::default();
        inflight[SLOT.index()].answer_cpu = Vec::new();
    }
    // A frame the CPU pairs kept (the path changed under it) is not in the GPU pairs: the delay starts again.
    let (pending, previous) = if pending.is_some_and(|r| r.cpu) { (None, Previous::None) } else { (pending, previous) };
    // 2. This frame, kept in the other pair; captured and sent only when the server is done with the proxy region. After
    // captures that keep failing, the synchronous present has the frames for a while (no capture tried here twice).
    let parity = next_parity(pending);
    let unsent = inflight[SLOT.index()].unsent;
    if pending.is_none() && unsent >= UNSENT_GIVE_WAY {
        inflight[SLOT.index()].unsent = if unsent >= UNSENT_GIVE_WAY + UNSENT_RETRY { 0 } else { unsent + 1 };
        return Delayed::NotHere;
    }
    // Not while the relay still has a frame (its request would be written over).
    let can_send = !shm.has_pending_request(SLOT) && relay_idle(gpu, shm, None);
    let mut sent_dims = None;
    let mut encoded = false;
    let mut gpu_original = false;
    if can_send {
        let capture_idle = direct[SLOT.index()].as_ref().is_none_or(|d| d.pending.is_none());
        if let Some(zc_target) = gpu.zero_copy_capture_target(device, instance, physical_device, queue, frame_bytes, frame_bytes, capture_idle) {
            let t_start = std::time::Instant::now();
            loop {
                match poll_or_submit_capture(
                    SLOT,
                    use_direct,
                    external_memory_host,
                    pipeline,
                    direct,
                    device,
                    instance,
                    physical_device,
                    queue,
                    queue_family,
                    capture_image,
                    capture_layout,
                    width,
                    height,
                    proxy_format,
                    frame_bytes,
                    model_request,
                    encode_push,
                    shm,
                    original_scratch,
                    model_scratch,
                    Some(zc_target),
                    Some(t_start),
                ) {
                    CaptureStep::Captured(captured) => {
                        sent_dims = Some(captured.sent);
                        encoded = captured.encoded;
                        gpu_original = captured.gpu_original;
                        break;
                    }
                    CaptureStep::Failed => break,
                    CaptureStep::Pending => {}
                }
                if std::time::Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
        } else if pending.is_none() {
            return Delayed::NotHere;
        }
    }
    let captured = sent_dims == Some((width, height)) && gpu_original;
    // The white meter (as the synchronous present's, every 8th frame): the proxy region holds this frame now.
    if captured && !pq10 {
        static METER_FRAME: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if METER_FRAME.fetch_add(1, Relaxed).is_multiple_of(8) {
            // SAFETY: the capture that wrote it was just seen complete (its fence, host-coherent memory) and no request is out.
            let frame =
                shm.proxy_region(SLOT).map_or(&[][..], |(ptr, capacity)| unsafe { std::slice::from_raw_parts(ptr, capacity.min(frame_bytes as usize)) });
            if let Some(white) = meter_white(frame, width, height, compose_bgr_order(&encode_push)) {
                shm.publish_measured_white(white);
            }
        }
    }
    let Some(gpu) = gpu_compose.as_mut() else { return Delayed::NotHere };
    // 3. Kept before anything is written into the image: this frame as it is (and the proxy it is sent as). After a
    // stall the delay starts again with this frame, kept and sent like the first one's. A frame that could be captured
    // but was not is kept as it is (shown in its turn, without the model) once or twice; after
    // [`UNSENT_GIVE_WAY`] in a row it is not kept: with nothing waiting the synchronous present takes it, else the frame
    // waiting is shown and the synchronous present has the next ones for a while.
    let shows_after = matches!(previous, Previous::Answer(_) | Previous::Raw(_));
    inflight[SLOT.index()].unsent = if captured || !can_send { 0 } else { unsent + 1 };
    let keeps = keeps_frame(captured, can_send, unsent);
    if !keeps {
        if pending.is_none() || previous == Previous::Stale {
            return Delayed::NotHere;
        }
        note_unsent();
    }
    let keep =
        if keeps { gpu.keep_delayed(device, instance, physical_device, queue, image, width, height, parity, captured, !shows_after, false) } else { None };
    // 4. The previous frame into this image: composed with its answer, or as it was.
    let mut result = None;
    if let Previous::Answer(req) = previous {
        *raw_answer_generation = raw_answer_generation.wrapping_add(1).max(1);
        result = gpu
            .present_temporal_delta_async(
                device,
                instance,
                physical_device,
                queue,
                width,
                height,
                width,
                height,
                crate::composition::gpu::ComposeInputs::Delayed { parity: req.parity, gate: None },
                *raw_answer_generation,
                compose_bgr_order(&encode_push),
                image,
                crate::composition::gpu::ComposeParams {
                    colour_strength: settings.colour_strength,
                    transfer_strength: settings.transfer_strength,
                    max_ratio: settings.max_ratio,
                    ghost_guard: 0.0,
                    transfer: settings.transfer,
                    model_small: false,
                    white_point: req.white_point,
                    compare: settings.compare,
                    colour_trust: settings.colour_trust,
                    ratio_smooth: settings.ratio_smooth,
                    debug_view: settings.debug_view,
                    debug_scale: settings.debug_scale,
                    proxy_encoded: req.encoded,
                    reversible_mode: req.reversible_mode,
                    pq10: crate::hdr_present::Transfer::for_format(proxy_format),
                },
            )
            .map(Delayed::Composed);
        if let Some(ms) = gpu.take_compose_gpu_ms() {
            shm.publish_compose_gpu_ms(ms);
        }
    }
    if result.is_none() {
        if let Previous::Answer(req) | Previous::Raw(req) = previous {
            result = gpu.show_kept(device, queue, image, width, height, req.parity).map(Delayed::Shown);
        }
    }
    // 5. This frame posted, once the compose's read of the answer region is done (the server writes it next).
    let kept = keep.is_some();
    let posted = kept && captured && can_send && gpu.wait_answer_region_reads(device) && shm.begin_async_request(SLOT);
    if kept {
        inflight[SLOT.index()].dims = Some(dims);
        inflight[SLOT.index()].proxy_dims = None;
        inflight[SLOT.index()].delayed = Some(DelayedRequest {
            dims,
            parity,
            encoded,
            posted: std::time::Instant::now(),
            sent: posted,
            cpu: false,
            proxy: (width, height),
            white_point: encode_push.white_point,
            reversible_mode: encode_push.reversible_mode,
            raw_gpu: false,
            token: 0,
        });
    }
    let result = match result {
        Some(r) => r,
        None => {
            // Nothing of the previous frame went into the image: this present shows its own frame. The keep's
            // submission signalled the present semaphore when nothing was to follow it; when something was and failed,
            // its copy is waited for here (the present must not read the image while it is copied).
            let signalled = keep.flatten();
            if signalled.is_none() && kept && !gpu.wait_keep(device, parity) {
                inflight[SLOT.index()].delayed = None;
            }
            Delayed::Untouched(if shows_after { reason::NOT_COMPOSED } else { reason::NO_ANSWER }, signalled)
        }
    };
    match &result {
        Delayed::Composed(_) => STATS.shown.fetch_add(1, Relaxed),
        _ => STATS.fell_back.fetch_add(1, Relaxed),
    };
    if kept && !posted {
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, Relaxed) < 3 {
            crate::log!(
                "[offload] a frame was kept but not sent to the other GPU (captured {sent_dims:?} of {width}x{height}; the channel may not answer yet): it is shown as it was"
            );
        }
    }
    result
}

thread_local! {
    /// Whether this thread's last delayed present handed its frame to the relay ([`paced_present`]), for the summary's timing.
    static PACED_PRESENT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// Test faults for [`paced_present`]: its next gated present cannot keep its frame, or cannot duplicate its gate.
    static PACED_FAULT_KEEP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PACED_FAULT_DUP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The relay's budget for the frames this thread posts, where a test makes it longer than the present's own wait.
    static PACED_RELAY_BUDGET: std::cell::Cell<Option<std::time::Duration>> = const { std::cell::Cell::new(None) };
    /// How many gates the present waited for on its own thread after [`paced_present`] did not take the frame.
    static GATE_WAITED_HERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// How long the relay waits for the answer to a frame this thread posts.
fn relay_budget() -> std::time::Duration {
    #[cfg(test)]
    if let Some(budget) = PACED_RELAY_BUDGET.with(std::cell::Cell::get) {
        return budget;
    }
    SYNC_BUDGET
}

/// Whether the delayed present just made on this thread handed its frame to the relay (and forgets it).
#[cfg(target_arch = "x86_64")]
pub(crate) fn took_paced_present() -> bool {
    PACED_PRESENT.with(|p| p.replace(false))
}

/// The relay is done with every frame it was given (checked without waiting, or waited for until `deadline`): a
/// request it gave up on that is still out at the server becomes the channel client's, so that no new one is written
/// over it, and the relay may be given frames again. `false` while it still has a frame: the present sends none itself.
#[cfg(target_arch = "x86_64")]
fn relay_idle(gpu: &crate::composition::gpu::GpuCompose, shm: &mut ShmClient, deadline: Option<std::time::Instant>) -> bool {
    let Some(p) = gpu.pacer() else { return true };
    if !p.drain(deadline.unwrap_or_else(std::time::Instant::now)) {
        return false;
    }
    if let Some((req, sent_at)) = p.take_outstanding() {
        shm.adopt_request(Slot::Primary, req, sent_at);
    }
    p.recover();
    true
}

/// The previous present's frame, at a present that may hand its own to the relay (`composition::pace`).
///
/// A frame this client sent is taken as always ([`take_previous`]), and counted toward the streak after which the
/// relay takes the frames. A frame the relay sent is waited for here, the present's one wait: until the relay has
/// resolved it (within the frame's budget once its copy is done, and at most `deadline` and that budget), or, where
/// the answer can be waited for on the GPU (`GpuCompose::can_gate`), only until the other device has submitted the
/// frame's work: the fourth value is then that submission's sync fd, which the compose and the next send wait on.
/// The third value: the relay had that frame and its answer is good (in, or on its way with a fitting size), so the
/// relay may have this present's too.
#[cfg(target_arch = "x86_64")]
fn paced_previous(
    gpu: &crate::composition::gpu::GpuCompose,
    shm: &mut ShmClient,
    inflight: &mut [Inflight; 2],
    deadline: std::time::Instant,
    pq10: bool,
    dims: (u32, u32, u32),
) -> (Option<DelayedRequest>, Previous, bool, Option<std::os::fd::OwnedFd>) {
    use crate::composition::pace::Ready;
    const SLOT: Slot = Slot::Primary;
    let Some(req) = inflight[SLOT.index()].delayed.filter(|r| r.token != 0) else {
        let (pending, previous) = take_previous(shm, inflight, deadline, pq10, dims);
        let streak = &mut inflight[SLOT.index()].paced_streak;
        *streak = if matches!(previous, Previous::Answer(_)) { streak.saturating_add(1) } else { 0 };
        return (pending, previous, false, None);
    };
    inflight[SLOT.index()].delayed = None;
    // How long the game took from that present to this one, not counting the wait below: a late answer is not a stall.
    let age = req.posted.elapsed();
    let until = deadline + SYNC_BUDGET;
    // (Only a device set up for the wait on the GPU can gate: `NEURAL_FORGE_OFFLOAD_PACING=gpu`, `pace::gpu_wait_wanted`.)
    let on_gpu = gpu.can_gate();
    let ready = gpu.pacer().and_then(|p| if on_gpu { p.wait_ready(req.token, until) } else { p.wait_resolved(req.token, until).map(Ready::Resolved) });
    let (valid, mut gate) = match ready {
        Some(Ready::Resolved(valid)) => (valid, None),
        Some(Ready::Submitted { fd, fits: true }) => (true, Some(fd)),
        // Submitted, and its answer will not be this frame's: nothing to compose, but the server reads the regions
        // until it is done.
        Some(Ready::Submitted { fits: false, .. }) => {
            let _ = gpu.pacer().and_then(|p| p.wait_resolved(req.token, until));
            (false, None)
        }
        None => (false, None),
    };
    // Submitted on the other device: that is the network's work. Else the relay has seen the answer, and nothing was
    // posted since.
    inflight[SLOT.index()].evaluated = gate.is_some() || shm.last_answer_from_model();
    let previous = previous_frame(Some(req), valid, valid, dims, age);
    let goes_on = valid && matches!(previous, Previous::Answer(_)) && gpu.pacer().is_some_and(|p| !p.lost());
    if !goes_on && gate.take().is_some() {
        // Not composed after all (a stall of the game, another size): the answer is not waited for on the GPU.
        let _ = gpu.pacer().and_then(|p| p.wait_resolved(req.token, until));
    }
    if !goes_on {
        inflight[SLOT.index()].paced_streak = 0;
        // A request the relay gave up on is the channel client's from here; while the relay still has the frame (its
        // copy never finished), the present sends nothing (`relay_idle` again below).
        relay_idle(gpu, shm, None);
    }
    (Some(req), previous, goes_on, gate)
}

/// The proxy region of `slot` as a buffer of this device (the direct capture's import of it), when no capture of
/// that path is writing it: where the present paced on the GPU sends its frame (`GpuCompose::send_delayed`).
///
/// # Safety
/// As [`ensure_direct_capture`]'s: the region is `shm`'s own, mapped for the life of the process.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
unsafe fn idle_proxy_buffer(
    direct: &mut [Option<DirectCapture>; 2],
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue_family: u32,
    shm: &ShmClient,
    slot: Slot,
    frame_bytes: u64,
) -> Option<vk::Buffer> {
    let (host_ptr, capacity) = shm.proxy_region(slot)?;
    let import_bytes = exchange_alignment(device, instance, physical_device)
        .map_or(capacity as u64, |alignment| frame_bytes.div_ceil(alignment) * alignment)
        .min(capacity as u64);
    // SAFETY: the contract.
    if !unsafe { ensure_direct_capture(&mut direct[slot.index()], device, instance, physical_device, queue_family, host_ptr, import_bytes) } {
        return None;
    }
    let d = direct[slot.index()].as_mut()?;
    if d.pending.is_some() {
        let _ = poll_direct_capture(d, device);
    }
    d.pending.is_none().then_some(d.buf.buffer)
}

/// The delayed present with the relay (`composition::pace`): after the answer to the frame before (`req`: in and good,
/// or, with `gate`, submitted on the other device and waited for on the GPU by the compose and by this frame's send),
/// this present waits for nothing. It keeps this frame, composes the frame before, copies this frame's proxy from
/// the kept pair into the proxy region behind that compose, and hands the frame to the relay, which lets the other
/// GPU run it once the game's GPU is done with the copy. `None` when the frame cannot be kept: the caller's own path
/// has the present, and `gate` is left where it is, so that the caller waits for that answer itself before it
/// composes. `gate` is taken only once the frame is kept.
///
/// # Safety
/// As [`run`]; `proxy` is the proxy region's buffer on this device, idle.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
unsafe fn paced_present(
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue: vk::Queue,
    image: vk::Image,
    width: u32,
    height: u32,
    proxy_format: u32,
    frame_bytes: u64,
    gpu: &mut crate::composition::gpu::GpuCompose,
    proxy: vk::Buffer,
    shm: &ShmClient,
    inflight: &mut [Inflight; 2],
    req: DelayedRequest,
    gate: &mut Option<std::os::fd::OwnedFd>,
    encode_push: crate::composition::encode_pass::EncodePush,
    pq10: bool,
    raw_answer_generation: &mut u64,
    settings: &crate::shm::CompositionSettings,
) -> Option<Delayed> {
    use crate::preupscale::offload::STATS;
    use std::sync::atomic::Ordering::Relaxed;
    const SLOT: Slot = Slot::Primary;
    use std::os::fd::IntoRawFd;
    let dims = (width, height, proxy_format);
    let parity = 1 - req.parity;
    // This frame as it is, and as the proxy it is sent as, before anything is written into the image. Not kept: the
    // gate stays with the caller, which waits for the answer before it composes.
    #[cfg(test)]
    if gate.is_some() && PACED_FAULT_KEEP.with(|f| f.replace(false)) {
        return None;
    }
    gpu.keep_delayed(device, instance, physical_device, queue, image, width, height, parity, true, false, true)?;
    // The other device's submission is waited for twice on the GPU: by the compose (the answer region is written) and
    // by this frame's send (the proxy region is read). Without a second fd for the send, the answer is waited for here,
    // and composed only when it came and fits (else the frame goes out as it was kept).
    let dup = |fd: &std::os::fd::OwnedFd| {
        #[cfg(test)]
        if PACED_FAULT_DUP.with(|f| f.replace(false)) {
            return Err(std::io::Error::other("test fault"));
        }
        fd.try_clone()
    };
    // A gate for the compose or the send; where this device refuses its import, they wait for the relay to resolve the
    // frame before instead, within its budget.
    let as_gate =
        |fd: std::os::fd::OwnedFd, token| crate::composition::gpu::Gate { fd: fd.into_raw_fd(), token, until: std::time::Instant::now() + SYNC_BUDGET };
    let mut answered = true;
    // Whether the frame before was not resolved in time, when the gate could not be duplicated: nothing waits for the
    // server's read of the regions then, so this frame is neither composed nor sent (as a refused import is).
    let mut unresolved = false;
    let (gate, after) = match gate.take().map(|fd| (dup(&fd), fd)) {
        Some((Ok(after), fd)) => (Some(fd), Some(after)),
        Some((Err(_), _)) => {
            let resolved = gpu.pacer().and_then(|p| p.wait_resolved(req.token, std::time::Instant::now() + SYNC_BUDGET));
            answered = resolved == Some(true);
            unresolved = resolved.is_none();
            (None, None)
        }
        None => (None, None),
    };
    let gated = gate.is_some();
    // The frame before into this image, composed with its answer (or as it was, when the compose cannot be made or
    // the answer did not come).
    *raw_answer_generation = raw_answer_generation.wrapping_add(1).max(1);
    let composed = if answered {
        gpu.present_temporal_delta_async(
            device,
            instance,
            physical_device,
            queue,
            width,
            height,
            width,
            height,
            crate::composition::gpu::ComposeInputs::Delayed { parity: req.parity, gate: gate.map(|fd| as_gate(fd, req.token)) },
            *raw_answer_generation,
            compose_bgr_order(&encode_push),
            image,
            crate::composition::gpu::ComposeParams {
                colour_strength: settings.colour_strength,
                transfer_strength: settings.transfer_strength,
                max_ratio: settings.max_ratio,
                ghost_guard: 0.0,
                transfer: settings.transfer,
                model_small: false,
                white_point: req.white_point,
                compare: settings.compare,
                colour_trust: settings.colour_trust,
                ratio_smooth: settings.ratio_smooth,
                debug_view: settings.debug_view,
                debug_scale: settings.debug_scale,
                proxy_encoded: req.encoded,
                reversible_mode: req.reversible_mode,
                pq10: crate::hdr_present::Transfer::for_format(proxy_format),
            },
        )
    } else {
        None
    };
    if let Some(ms) = gpu.take_compose_gpu_ms() {
        shm.publish_compose_gpu_ms(ms);
    }
    let result = match composed {
        Some(sem) => {
            STATS.shown.fetch_add(1, Relaxed);
            if gated {
                crate::composition::pace::WAITS.gated.fetch_add(1, Relaxed);
                #[cfg(test)]
                crate::composition::pace::GATED_TOTAL.fetch_add(1, Relaxed);
            }
            Some(Delayed::Composed(sem))
        }
        None => {
            STATS.fell_back.fetch_add(1, Relaxed);
            gpu.show_kept(device, queue, image, width, height, req.parity).map(Delayed::Shown)
        }
    };
    // This frame to the other GPU, behind the compose. The frame before is resolved (the server is done with both
    // regions) or its sync fd gates the copy; where the gate could not be duplicated and the frame before was not
    // resolved in time, the server may still be reading the proxy region: nothing is sent.
    let posted_at = std::time::Instant::now();
    let sent = if unresolved { None } else { gpu.send_delayed(device, queue, parity, proxy, frame_bytes, after.map(|fd| as_gate(fd, req.token))) };
    static METER_FRAME: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let meter = (!pq10 && METER_FRAME.fetch_add(1, Relaxed).is_multiple_of(8)).then(|| shm.proxy_region(SLOT)).flatten().map(|(frame, capacity)| {
        crate::composition::pace::Meter {
            frame: frame.cast_const(),
            bytes: capacity.min(frame_bytes as usize),
            width,
            height,
            bgr: compose_bgr_order(&encode_push),
        }
    });
    let posted = sent.is_some_and(|(number, copied)| {
        gpu.pacer().is_some_and(|p| {
            p.post(crate::composition::pace::Token {
                number,
                copied,
                proxy: (width, height),
                pq10,
                dims: (width, height),
                budget: relay_budget(),
                posted: posted_at,
                judged: crate::preupscale::offload::Choice::current() != crate::preupscale::offload::Choice::Same,
                meter,
            })
        })
    });
    inflight[SLOT.index()].unsent = 0;
    inflight[SLOT.index()].dims = Some(dims);
    inflight[SLOT.index()].proxy_dims = None;
    inflight[SLOT.index()].delayed = Some(DelayedRequest {
        dims,
        parity,
        encoded: false,
        posted: posted_at,
        sent: posted,
        cpu: false,
        proxy: (width, height),
        white_point: encode_push.white_point,
        reversible_mode: encode_push.reversible_mode,
        raw_gpu: false,
        token: if posted { sent.map_or(0, |(number, _)| number) } else { 0 },
    });
    PACED_PRESENT.with(|p| p.set(true));
    Some(match result {
        Some(r) => r,
        None => {
            // Nothing of the previous frame went into the image: this present shows its own frame, once its keep's
            // copy is done with the image.
            if !gpu.wait_keep(device, parity) {
                inflight[SLOT.index()].delayed = None;
            }
            Delayed::Untouched(reason::NOT_COMPOSED, None)
        }
    })
}

/// [`delayed_present`] without the zero-copy pair: the Model resolution below Full (the proxy is the scaled model scratch),
/// an odd frame size or no host-memory import. The frames go through the CPU, as the synchronous present's do there:
/// each present keeps its frame and proxy in one of two CPU pairs (`Inflight::kept_cpu`), and composes the previous
/// frame's answer onto that frame as it was (the compose's held frame, as frame hold does), which replaces the live
/// image. A frame whose answer is missing is shown as itself ([`show_kept_cpu`]). A frame that cannot be captured (the
/// answer before it still out: the capture would write the proxy region the other GPU still reads; or a failed capture)
/// is kept as a raw frame on the GPU and shown in its turn.
///
/// # Safety
/// As [`run`].
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
unsafe fn delayed_present_cpu(
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue: vk::Queue,
    queue_family: u32,
    capture_image: vk::Image,
    capture_layout: vk::ImageLayout,
    image: vk::Image,
    width: u32,
    height: u32,
    proxy_format: u32,
    frame_bytes: u64,
    use_direct: bool,
    external_memory_host: &mut bool,
    pipeline: &mut Option<CapturePipeline>,
    direct: &mut [Option<DirectCapture>; 2],
    gpu_compose: &mut Option<crate::composition::gpu::GpuCompose>,
    shm: &mut ShmClient,
    original_scratch: &mut Vec<u8>,
    model_scratch: &mut Vec<u8>,
    inflight: &mut [Inflight; 2],
    model_request: Option<(u32, u32, vk::Format, bool)>,
    encode_push: crate::composition::encode_pass::EncodePush,
    deadline: std::time::Instant,
    pq10: bool,
    raw_answer_generation: &mut u64,
    settings: &crate::shm::CompositionSettings,
) -> Delayed {
    use crate::preupscale::offload::STATS;
    use std::sync::atomic::Ordering::Relaxed;
    const SLOT: Slot = Slot::Primary;
    // An HDR10 frame composes only a full-size answer, which this path is not for.
    if pq10 {
        return Delayed::NotHere;
    }
    if gpu_compose.is_none() {
        *gpu_compose = crate::composition::gpu::GpuCompose::new(device, queue_family);
    }
    if gpu_compose.is_none() {
        return Delayed::NotHere;
    }
    let dims = (width, height, proxy_format);
    // 1. The previous present's frame and its answer.
    let (pending, previous) = take_previous(shm, inflight, deadline, false, dims);
    let (pending, previous) = if pending.is_some_and(|r| !r.cpu) { (None, Previous::None) } else { (pending, previous) };
    // A frame kept only as a raw frame on the GPU has no proxy or answer here: shown as it was.
    let previous = match previous {
        Previous::Answer(req) if req.raw_gpu => Previous::Raw(req),
        p => p,
    };
    let bpp = neural_forge_protocol::enums::proxy_format::bytes_per_pixel(proxy_format);
    if let Previous::Answer(req) = previous {
        let (aw, ah) = inflight[SLOT.index()].kept_cpu[req.parity].sent;
        let answer = &mut inflight[SLOT.index()].answer_cpu;
        answer.resize(aw as usize * ah as usize * bpp, 0);
        shm.read_answer(SLOT, answer);
    }
    // 2. This frame, captured and sent when the server is done with the proxy region. After captures that keep failing,
    // the synchronous present has the frames for a while.
    let parity = next_parity(pending);
    let unsent = inflight[SLOT.index()].unsent;
    if pending.is_none() && unsent >= UNSENT_GIVE_WAY {
        inflight[SLOT.index()].unsent = if unsent >= UNSENT_GIVE_WAY + UNSENT_RETRY { 0 } else { unsent + 1 };
        return Delayed::NotHere;
    }
    let can_send = !shm.has_pending_request(SLOT);
    let mut captured = None;
    if can_send {
        let t_start = std::time::Instant::now();
        loop {
            match poll_or_submit_capture(
                SLOT,
                use_direct,
                external_memory_host,
                pipeline,
                direct,
                device,
                instance,
                physical_device,
                queue,
                queue_family,
                capture_image,
                capture_layout,
                width,
                height,
                proxy_format,
                frame_bytes,
                model_request,
                encode_push,
                shm,
                original_scratch,
                model_scratch,
                None,
                Some(t_start),
            ) {
                CaptureStep::Captured(c) => {
                    captured = Some(c);
                    break;
                }
                CaptureStep::Failed => break,
                CaptureStep::Pending => {}
            }
            if std::time::Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
    }
    // The frame and its proxy, kept (swapped: these are full frames).
    let kept = captured.as_ref().filter(|c| original_scratch.len() >= frame_bytes as usize && (!c.from_model_scratch || !model_scratch.is_empty())).map(|c| {
        static METER_FRAME: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if METER_FRAME.fetch_add(1, Relaxed).is_multiple_of(8) {
            if let Some(white) = meter_white(original_scratch, width, height, compose_bgr_order(&encode_push)) {
                shm.publish_measured_white(white);
            }
        }
        let k = &mut inflight[SLOT.index()].kept_cpu[parity];
        std::mem::swap(&mut k.original, original_scratch);
        if c.from_model_scratch {
            std::mem::swap(&mut k.proxy_small, model_scratch);
        } else {
            k.proxy_small.clear();
        }
        k.sent = c.sent;
        c.encoded
    });
    let shows_after = matches!(previous, Previous::Answer(_) | Previous::Raw(_));
    // A frame not captured (the answer before it still out, or a capture that failed) is kept as a raw frame on the GPU
    // and shown as it was in its turn, as on the zero-copy path; after [`UNSENT_GIVE_WAY`] failed captures in a row it is
    // not kept, and the synchronous present takes the frames for a while.
    inflight[SLOT.index()].unsent = if kept.is_some() || !can_send { 0 } else { unsent + 1 };
    let mut raw_keep = None;
    if kept.is_none() {
        if !keeps_frame(false, can_send, unsent) {
            if pending.is_none() || previous == Previous::Stale {
                return Delayed::NotHere;
            }
            note_unsent();
        } else if previous != Previous::Stale {
            let gpu = gpu_compose.as_mut().expect("made above");
            raw_keep = gpu.keep_delayed(device, instance, physical_device, queue, image, width, height, parity, false, !shows_after, false);
        }
    }
    // 3. The previous frame into this image: composed with its answer (with the white point and reversible mode its
    // proxy was encoded with), or as it was.
    let mut result = None;
    if let Previous::Answer(req) = previous {
        let k = &inflight[SLOT.index()].kept_cpu[req.parity];
        let small = k.sent != (width, height);
        *raw_answer_generation = raw_answer_generation.wrapping_add(1).max(1);
        let gpu = gpu_compose.as_mut().expect("made above");
        result = gpu
            .present_temporal_delta_async(
                device,
                instance,
                physical_device,
                queue,
                width,
                height,
                k.sent.0,
                k.sent.1,
                crate::composition::gpu::ComposeInputs::Cpu {
                    base: &k.original,
                    answer: &inflight[SLOT.index()].answer_cpu,
                    proxy_small: small.then_some(&k.proxy_small[..]),
                    held_original: Some(&k.original),
                },
                *raw_answer_generation,
                compose_bgr_order(&encode_push),
                image,
                crate::composition::gpu::ComposeParams {
                    colour_strength: settings.colour_strength,
                    transfer_strength: settings.transfer_strength,
                    max_ratio: settings.max_ratio,
                    ghost_guard: 0.0,
                    transfer: settings.transfer,
                    model_small: false,
                    white_point: req.white_point,
                    compare: settings.compare,
                    colour_trust: settings.colour_trust,
                    ratio_smooth: settings.ratio_smooth,
                    debug_view: settings.debug_view,
                    debug_scale: settings.debug_scale,
                    proxy_encoded: req.encoded,
                    reversible_mode: req.reversible_mode,
                    pq10: None,
                },
            )
            .map(Delayed::Composed);
        if let Some(ms) = gpu.take_compose_gpu_ms() {
            shm.publish_compose_gpu_ms(ms);
        }
    }
    if result.is_none() {
        if let Previous::Answer(req) | Previous::Raw(req) = previous {
            let gpu = gpu_compose.as_mut().expect("made above");
            result = if req.raw_gpu {
                gpu.show_kept(device, queue, image, width, height, req.parity).map(Delayed::Shown)
            } else {
                // As it was: the kept frame itself, written into the image (never the enlarged proxy).
                show_kept_cpu(
                    gpu,
                    device,
                    instance,
                    physical_device,
                    queue,
                    image,
                    width,
                    height,
                    proxy_format,
                    compose_bgr_order(&encode_push),
                    &inflight[SLOT.index()].kept_cpu[req.parity],
                    raw_answer_generation,
                    settings,
                )
                .map(Delayed::Shown)
            };
        }
    }
    // 4. This frame posted once nothing reads the answer region any more (the compose read it into memory above; a
    // zero-copy compose before the switch may still).
    let posted = kept.is_some() && can_send && gpu_compose.as_mut().is_some_and(|g| g.wait_answer_region_reads(device)) && shm.begin_async_request(SLOT);
    if let Some(encoded) = kept {
        let sent = inflight[SLOT.index()].kept_cpu[parity].sent;
        inflight[SLOT.index()].dims = Some(dims);
        inflight[SLOT.index()].proxy_dims = (sent != (width, height)).then_some(sent);
        inflight[SLOT.index()].delayed = Some(DelayedRequest {
            dims,
            parity,
            encoded,
            posted: std::time::Instant::now(),
            sent: posted,
            cpu: true,
            proxy: sent,
            white_point: encode_push.white_point,
            reversible_mode: encode_push.reversible_mode,
            raw_gpu: false,
            token: 0,
        });
    } else if raw_keep.is_some() {
        inflight[SLOT.index()].delayed = Some(DelayedRequest {
            dims,
            parity,
            encoded: false,
            posted: std::time::Instant::now(),
            sent: false,
            cpu: true,
            proxy: (width, height),
            white_point: encode_push.white_point,
            reversible_mode: encode_push.reversible_mode,
            raw_gpu: true,
            token: 0,
        });
    }
    let result = match result {
        Some(r) => r,
        None => {
            // Nothing of the previous frame went into the image: the raw keep signalled the present semaphore when
            // nothing was to follow it; when something was and failed, its copy is waited for here.
            let signalled = raw_keep.flatten();
            if signalled.is_none() && raw_keep.is_some() {
                if let Some(gpu) = gpu_compose.as_mut() {
                    if !gpu.wait_keep(device, parity) {
                        inflight[SLOT.index()].delayed = None;
                    }
                }
            }
            Delayed::Untouched(if shows_after { reason::NOT_COMPOSED } else { reason::NO_ANSWER }, signalled)
        }
    };
    match &result {
        Delayed::Composed(_) => STATS.shown.fetch_add(1, Relaxed),
        _ => STATS.fell_back.fetch_add(1, Relaxed),
    };
    result
}

/// A frame the CPU delayed present kept, written into `image` as it was (its answer missing): composed with itself as
/// the answer and the proxy at the frame's size, so every composition mode gives the frame back (never the enlarged
/// small proxy).
///
/// # Safety
/// As [`run`].
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
unsafe fn show_kept_cpu(
    gpu: &mut crate::composition::gpu::GpuCompose,
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue: vk::Queue,
    image: vk::Image,
    width: u32,
    height: u32,
    proxy_format: u32,
    // The run's channel order (`swapchain::is_bgr_order`), as the synchronous present's compose takes it.
    bgr_order: bool,
    kept: &KeptCpu,
    raw_answer_generation: &mut u64,
    settings: &crate::shm::CompositionSettings,
) -> Option<vk::Semaphore> {
    let bytes = width as usize * height as usize * neural_forge_protocol::enums::proxy_format::bytes_per_pixel(proxy_format);
    let frame = kept.original.get(..bytes)?;
    *raw_answer_generation = raw_answer_generation.wrapping_add(1).max(1);
    gpu.present_temporal_delta_async(
        device,
        instance,
        physical_device,
        queue,
        width,
        height,
        width,
        height,
        crate::composition::gpu::ComposeInputs::Cpu { base: frame, answer: frame, proxy_small: None, held_original: Some(frame) },
        *raw_answer_generation,
        bgr_order,
        image,
        crate::composition::gpu::ComposeParams {
            colour_strength: settings.colour_strength,
            transfer_strength: settings.transfer_strength,
            max_ratio: settings.max_ratio,
            ghost_guard: 0.0,
            transfer: settings.transfer,
            model_small: false,
            white_point: 1.0,
            compare: Default::default(),
            colour_trust: settings.colour_trust,
            ratio_smooth: settings.ratio_smooth,
            debug_view: 0,
            debug_scale: settings.debug_scale,
            proxy_encoded: false,
            reversible_mode: 0,
            pq10: None,
        },
    )
}

/// Leaves the delayed present (the model is back on this GPU, or frame hold took over): the frame kept last is dropped,
/// so the stream steps over one frame, as it would on any switch of path; the kept frames are freed.
#[cfg(target_arch = "x86_64")]
fn leave_delayed(device: &ash::Device, gpu_compose: &mut Option<crate::composition::gpu::GpuCompose>, shm: &mut ShmClient, inflight: &mut [Inflight; 2]) {
    if inflight[Slot::Primary.index()].delayed.take().is_some_and(|r| r.sent) && shm.has_pending_request(Slot::Primary) {
        let _ = shm.poll_async_request(Slot::Primary);
    }
    if let Some(gpu) = gpu_compose.as_mut() {
        // The relay finishes what it has first, and a request of its own that is still out becomes the channel client's.
        relay_idle(gpu, shm, Some(std::time::Instant::now() + SYNC_BUDGET));
        inflight[Slot::Primary.index()].paced_streak = 0;
        gpu.release_delayed(device);
    }
    inflight[Slot::Primary.index()].kept_cpu = Default::default();
    inflight[Slot::Primary.index()].answer_cpu = Vec::new();
}

/// Whether the zero-copy capture of wire slot `slot` still has a GPU write into that slot's
/// proxy region in flight. The pre-upscaler path (`crate::preupscale`) writes the same region and
/// must not start while this is so.
///
/// A capture whose fence has signalled is not busy, polled or not: once the post path stops running
/// (the model before the upscaler suppresses it) nothing else would ever poll it. Its bytes are given
/// up here (the region is about to be overwritten), so the post path never sends them later.
pub(crate) fn direct_slot_busy(direct: &mut [Option<DirectCapture>; 2], slot: Slot, device: &ash::Device) -> bool {
    let Some(d) = direct[slot.index()].as_mut() else { return false };
    if d.pending.is_none() {
        return false;
    }
    // SAFETY: a status query on the slot's own fence.
    if matches!(crate::note_vk(device.handle(), unsafe { device.get_fence_status(d.buf.fence) }), Ok(true)) {
        d.pending = None;
        return false;
    }
    true
}

/// `working_scale × (width, height)`, rounded to the nearest even number (several
/// paths in this crate and the model server implicitly assume even dimensions are safe, not
/// a hazard) and floored at 64px per axis -- upstream (DLSS5VKLayer) hit and fixed a
/// real GPU hang from a smaller probe swapchain (`0.2.6-3`'s changelog), and this
/// project has no reason to retest a smaller floor itself. Returns `(width, height)`
/// unchanged whenever `scale` is not a real, useful value (non-finite, non-positive,
/// or close enough to `1.0` that scaling would buy nothing) -- callers comparing the
/// result against `(width, height)` for equality get exactly the "skip the entire
/// `working_scale` code path" behavior every caller had before it existed.
/// The most pixels the model is ever asked to work on: 4K-equivalent. Above this the model
/// either cannot be built at all (VRAM with a game already resident, or the model's own limits --
/// a 5760x3240 request failed to build on a 12 GB card) or is so slow that every answer is stale
/// on arrival. A game rendering above it is simply scaled down for the model, and the answer is
/// blitted back up, exactly as `working_scale` below 1.0 already is -- so any game resolution
/// works. `NEURAL_FORGE_MAX_MODEL_PIXELS` overrides it.
const DEFAULT_MAX_MODEL_PIXELS: u64 = 3840 * 2160;

fn max_model_pixels() -> u64 {
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        neural_forge_protocol::env::var("NEURAL_FORGE_MAX_MODEL_PIXELS")
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&v| v >= 64 * 64)
            .unwrap_or(DEFAULT_MAX_MODEL_PIXELS)
    })
}

/// The scale the model raster is actually built at: the requested `working_scale`, never above
/// 1.0 (the compose path rejects an answer larger than the frame, so supersampling is not
/// available), and never so large that the model input exceeds [`max_model_pixels`].
fn effective_working_scale(width: u32, height: u32, requested: f32) -> f32 {
    let mut scale = if requested.is_finite() && requested > 0.0 { requested.min(1.0) } else { 1.0 };
    let frame_pixels = (u64::from(width) * u64::from(height)).max(1) as f64;
    let cap = max_model_pixels() as f64;
    if frame_pixels * f64::from(scale) * f64::from(scale) > cap {
        scale = (cap / frame_pixels).sqrt() as f32;
    }
    scale
}

fn scaled_dims(width: u32, height: u32, scale: f32) -> (u32, u32) {
    if !scale.is_finite() || scale <= 0.0 || (scale - 1.0).abs() < 0.01 {
        // Full size, but never odd: the model server (and the model) only take even dimensions, and an
        // odd-width window (measured: a 2493x1408 window) was rejected outright, silently
        // presenting every frame without the effect. Dropping one row or column hands the model
        // a raster one pixel smaller, and the answer is scaled back to the exact frame size.
        return (width & !1, height & !1);
    }
    let axis = |v: u32| {
        let scaled = ((v as f32 * scale).round()).max(64.0) as u32;
        (scaled / 2) * 2 // force even
    };
    (axis(width), axis(height))
}

/// The `vk::Format` [`build_model_scratch`] should create its scratch image as, for a
/// given `proxy_format`/`bgr_order` pair and whether the captured image is sRGB -- `None` when `working_scale`'s GPU-blit
/// mechanism does not (yet) support this proxy format at all. Restricted to the two
/// 8-bit formats: an HDR float16 proxy's blit-filtering and byte-layout behavior
/// differ enough from the 8-bit case that this first cut deliberately does not attempt
/// it (matches the same `is_8bit` gate several other advanced paths in this crate and
/// the model server already use).
///
/// The scratch has the captured image's sRGB-ness: a blit converts between formats, so an
/// `*_SRGB` frame blitted into a UNORM scratch arrives decoded to linear light, and the encode
/// (which decodes sRGB itself) then hands the model a frame decoded twice, crushed toward black.
/// sRGB to sRGB, the blit filters in linear light and stores sRGB again: at 1:1 the frame's own bytes.
fn model_scratch_format(proxy_format: u32, bgr_order: bool, srgb: bool) -> Option<vk::Format> {
    if !neural_forge_protocol::enums::proxy_format::is_8bit(proxy_format) {
        return None;
    }
    Some(match (bgr_order, srgb) {
        (true, false) => vk::Format::B8G8R8A8_UNORM,
        (false, false) => vk::Format::R8G8B8A8_UNORM,
        (true, true) => vk::Format::B8G8R8A8_SRGB,
        (false, true) => vk::Format::R8G8B8A8_SRGB,
    })
}

/// What the capture's model scratch needs to know of the image it is blitted from and of the device.
#[derive(Clone, Copy, Debug, Default)]
pub struct ScratchSource {
    /// The captured image is `*_SRGB` ([`crate::swapchain::is_srgb`]): the scratch is too ([`model_scratch_format`]).
    pub srgb: bool,
    /// The device may create images with `EXTENDED_USAGE` (its effective Vulkan version is 1.1 or later): what an
    /// sRGB scratch needs for the encode's storage view
    /// ([`crate::composition::encode_pass::storage_create_flags`]).
    pub extended_usage: bool,
}

/// Real per-frame NR compute (a model server round trip, plus
/// whatever GPU work either side does) does not run at anywhere close to swapchain
/// present rate -- measured on real hardware (the test machine, 2026-09-10, see
/// docs/history/development-before-neuralforge.md) at roughly 100-150ms end to end even once every other bottleneck
/// found that same session was fixed. The old synchronous path (this crate's entire capture path
/// before this) called that round trip, and blocked waiting for it, from *inside*
/// every single present call -- meaning the game's own presentation rate could never
/// exceed the round trip's, even though the actual GPU compute involved is only a
/// few milliseconds. That coupling, not any single slow operation, was the real
/// cause of a reported ~2.8 fps at 4K with NR on, confirmed by removing this
/// project's layer entirely and watching the same game return to 99% GPU utilization
/// and a normal framerate.
///
/// This function decouples the two: it captures and sends a new frame only when no
/// round trip is currently in flight, checks on any in-flight one *without blocking*
/// (see [`ShmClient::poll_async_request`]), and applies whatever answer arrives to
/// whichever frame happens to be current at that moment -- not necessarily the one
/// that was captured alongside it. Every other frame (which, once the pipeline is
/// running, is most of them) touches `image` not at all and returns `None`
/// immediately, at effectively zero cost. The tradeoff this accepts, deliberately,
/// on the maintainer's explicit decision ("do it if it gives us the most frames when
/// NR is on"): the visible NR enhancement updates at whatever rate the round trip
/// actually achieves, not every frame, and is very occasionally composited against a
/// slightly newer frame than the one it was computed from (a few frames of temporal
/// staleness at most, bounded by the round trip's own duration) -- a real quality
/// tradeoff, not a free lunch, but one that keeps the game's own rendering and
/// presentation running at its true native rate instead of being held hostage by a
/// cross-process IPC round trip on every single frame.
///
/// Ordering inside a single call matters and is deliberate: capturing a new frame
/// (when due) always happens *before* compositing an answer that arrived this same
/// frame, because compositing overwrites `image` -- capturing after that would
/// capture this function's own composited output instead of the game's real
/// rendering, feeding a corrupted "original" into the next cycle.
///
/// Polls whatever capture is already in flight -- [`DirectCapture`] when `use_direct`,
/// otherwise [`CapturePipeline`] -- and, if one just completed, gets its bytes into
/// `original_scratch` and the SHM proxy region, then returns `true`. If nothing
/// completed this call, tries to submit a new capture into whichever strategy is
/// active instead (`false` either way). Shared by both of `run`'s capture call sites
/// (the disabled-bootstrap one-shot and the main enabled path below) -- they differ
/// only in what they do with a successful result afterward (`inflight` bookkeeping),
/// not in how a capture gets started or consumed.
///
/// For [`CapturePipeline`], "gets its bytes into `original_scratch` and the SHM proxy
/// region" means what it always has: copy staging memory into `original_scratch`, then
/// [`ShmClient::write_proxy`] copies that into the proxy region. For [`DirectCapture`],
/// the GPU write already landed the bytes in the proxy region directly -- no
/// `write_proxy` call needed, that copy is exactly what importing the region as device
/// memory removes -- but `original_scratch` still needs its own stable copy (read back
/// out of the now-written proxy region), because `inflight.original` (and the frame
/// hold/white-point meter) need bytes that survive whatever capture starts next and
/// overwrites that region, which the live proxy region itself can't provide once it's
/// shared, imported memory.
///
/// `model`, when `Some((model_width, model_height, format))`, additionally requests a
/// scaled proxy at that resolution (`working_scale`) -- see [`ModelScratch`]'s own doc
/// comment for the mechanism. CapturePipeline and resident DirectCapture both
/// implement the resize/encode on the GPU. Imported-host DirectCapture stays at
/// the full raster; `run` selects it only when the requested sizes agree.
/// `original_scratch` is always the full-resolution capture regardless of `model` --
/// callers still swap it into `inflight[slot.index()].original` unchanged; `model_scratch`
/// receives the scaled bytes only when `model` was requested and actually available
/// this poll (a rebuild-in-progress or first-ever call can still miss a poll, in which
/// case this falls back to sending the full-resolution proxy that frame, same
/// bounded-staleness fail-open discipline as everywhere else in this module).
///
/// Returns [`CaptureStep::Captured`] on a successful capture+send this call,
/// [`CaptureStep::Pending`] while a capture is in flight or was just submitted, and
/// [`CaptureStep::Failed`] when the capture resources could not be built or a submission
/// failed -- a caller waiting for this frame's capture must stop waiting on `Failed`, since
/// nothing is in flight that could ever complete. `Captured::sent` is the proxy's *actual*
/// resolution, which the caller must record (`Inflight::proxy_dims`) to size the eventual
/// answer correctly. This is `model`'s own request dims only when a scaled send genuinely
/// happened; every fallback above (an unavailable/failed scratch, `use_direct`, no `model`
/// requested at all) correctly reports the full-resolution `(width, height)` instead,
/// because it actually sent that -- callers must not re-derive this from `model`
/// themselves, only ever trust this return value.
///
/// A completed capture is only sent when it was taken at this frame's own `(width, height,
/// proxy_format)` and, when `submitted_after` is `Some`, submitted no earlier than that
/// instant (the synchronous present passes its own start: a capture a previous present
/// left in flight is of an older frame). Anything else is dropped and a fresh capture is
/// submitted in its place.
///
/// A direct-capture setup failure clears `external_memory_host`, so the rest of this
/// device's life uses the always-correct [`CapturePipeline`] path: there is no per-call
/// fallback, and retrying the import every present would only fail the same way.
///
/// `zc_target`, when `Some` (the synchronous present's zero-copy compose, `use_direct`
/// only), is the device-local capture target a newly submitted direct capture also copies
/// the frame into. A completed capture that did so leaves `original_scratch` empty and
/// reports `gpu_original`: the frame's stable copy is on the GPU, and the per-frame CPU
/// copy out of the proxy region is skipped. Every other completion copies as before.
#[allow(clippy::too_many_arguments)]
fn poll_or_submit_capture(
    slot: Slot,
    use_direct: bool,
    external_memory_host: &mut bool,
    pipeline: &mut Option<CapturePipeline>,
    direct: &mut [Option<DirectCapture>; 2],
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue: vk::Queue,
    queue_family: u32,
    capture_image: vk::Image,
    capture_layout: vk::ImageLayout,
    width: u32,
    height: u32,
    proxy_format: u32,
    frame_bytes: u64,
    model: Option<(u32, u32, vk::Format, bool)>,
    encode_push: crate::composition::encode_pass::EncodePush,
    shm: &mut ShmClient,
    original_scratch: &mut Vec<u8>,
    model_scratch: &mut Vec<u8>,
    zc_target: Option<vk::Buffer>,
    submitted_after: Option<std::time::Instant>,
) -> CaptureStep {
    let usable = |w: u32, h: u32, f: u32, submitted: std::time::Instant| {
        (w, h, f) == (width, height, proxy_format) && submitted_after.is_none_or(|after| submitted >= after)
    };
    if use_direct {
        let Some((host_ptr, capacity)) = shm.proxy_region(slot) else { return CaptureStep::Failed };
        // SAFETY: `host_ptr`/`capacity` describe `shm`'s own live proxy region for
        // this slot, valid for as long as `shm` stays open (the life of this process,
        // since the mapping is never unmapped -- see
        // `neural_forge_protocol::mapping::Mapping::header`'s own doc comment on the
        // equivalent GUI/CLI mapping); nothing else writes to it except through
        // `ShmClient::write_proxy`, which this branch never calls, and slot 0's/slot
        // 1's regions are disjoint (`docs/PROTOCOL_V3_DESIGN.md`), so the other slot's own
        // `DirectCapture` never touches these same bytes. Only the frame's own bytes are
        // imported, rounded up to the driver's import alignment (as the answer import is),
        // not the whole region: every imported page may be pinned. `run` only chooses
        // `use_direct` when that alignment query succeeded and the region is aligned to it.
        let resident_model = model.filter(|(w, h, ..)| {
            crate::resident_frame::active(device.handle()) && ((*w, *h) != (width, height) || crate::resident_frame::encode(device.handle()))
        });
        let proxy_bytes = resident_model.map_or(frame_bytes, |(w, h, ..)| u64::from(w) * u64::from(h) * 4);
        let import_bytes = exchange_alignment(device, instance, physical_device)
            .map_or(capacity as u64, |alignment| proxy_bytes.div_ceil(alignment) * alignment)
            .min(capacity as u64);
        if !unsafe { ensure_direct_capture(&mut direct[slot.index()], device, instance, physical_device, queue_family, host_ptr, import_bytes) } {
            note_setup_failure();
            *external_memory_host = false;
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate::log!("[layer] zero-copy capture setup failed; using the staging-buffer capture for the rest of this device's life");
                crate::logging::flush();
            }
            return CaptureStep::Failed;
        }
        let d = direct[slot.index()].as_mut().expect("just ensured above");
        let polled = poll_direct_capture(d, device);
        if let Some(ms) = d.timer.as_mut().and_then(crate::gpu_timer::GpuTimer::take_reading) {
            shm.publish_capture_gpu_ms(ms);
        }
        if let Some((w, h, f, target, submitted)) = polled {
            if usable(w, h, f, submitted) {
                if target.is_some() && target == zc_target {
                    // The same submission wrote the frame into the capture target the compose
                    // reads, so there is nothing to copy out here.
                    original_scratch.clear();
                    shm.set_frame_info(slot, width, height, proxy_format, (width, height));
                    return CaptureStep::Captured(Captured {
                        sent: (width, height),
                        gpu_original: true,
                        copy_out: std::time::Duration::ZERO,
                        encoded: false,
                        from_model_scratch: false,
                    });
                }
                let t_copy = std::time::Instant::now();
                let n = capacity.min(frame_bytes as usize);
                original_scratch.clear();
                // SAFETY: `host_ptr` is `shm`'s own live proxy region, valid for at least
                // `capacity` bytes; `poll_direct_capture` returning `Some` just confirmed
                // this slot's fence signaled, making the GPU's writes to it visible to the
                // CPU (host-coherent memory backs every capture buffer in this module,
                // imported or not).
                original_scratch.extend_from_slice(unsafe { std::slice::from_raw_parts(host_ptr, n) });
                shm.set_frame_info(slot, width, height, proxy_format, (width, height));
                return CaptureStep::Captured(Captured {
                    sent: (width, height),
                    gpu_original: false,
                    copy_out: t_copy.elapsed(),
                    encoded: false,
                    from_model_scratch: false,
                });
            }
            // A capture of another frame size, or of an earlier frame: dropped, and a fresh
            // one submitted below in its place.
        }
        if d.pending.is_none() {
            if let Some((w, h, format, extended_usage)) = resident_model {
                if d.model.as_ref().is_none_or(|m| (m.width, m.height, m.format) != (w, h, format)) {
                    // The capture fence is retired above before replacing its scratch.
                    if let Some(old) = d.model.take() {
                        unsafe { old.destroy(device, d.encode.as_ref()) };
                    }
                    if d.encode.is_none() {
                        d.encode = crate::composition::encode_pass::EncodePass::new(device);
                    }
                    d.model = build_model_scratch(device, instance, physical_device, w, h, format, extended_usage, d.encode.as_ref(), false);
                }
                if d.model.is_none() {
                    return CaptureStep::Failed;
                }
            } else if let Some(old) = d.model.take() {
                unsafe { old.destroy(device, d.encode.as_ref()) };
            }
        }
        let submitted = submit_direct_capture(d, device, queue, capture_image, capture_layout, width, height, proxy_format, zc_target, encode_push);
        if submitted && d.buf.resident.is_some() && zc_target.is_some() {
            // Its signal is submitted already. The network waits for it on its
            // own compute queue, so this thread never polls the capture's GPU.
            let sent = d.model.as_ref().map_or((width, height), |m| (m.width, m.height));
            shm.set_frame_info(slot, sent.0, sent.1, proxy_format, (width, height));
            original_scratch.clear();
            return CaptureStep::Captured(Captured {
                sent,
                gpu_original: true,
                copy_out: std::time::Duration::ZERO,
                encoded: d.model.as_ref().is_some_and(|m| m.encode_set.is_some()),
                from_model_scratch: false,
            });
        }
        if submitted || d.pending.is_some() {
            CaptureStep::Pending
        } else {
            CaptureStep::Failed
        }
    } else {
        if !ensure_pipeline(pipeline, device, instance, physical_device, queue_family, frame_bytes) {
            note_setup_failure();
            return CaptureStep::Failed;
        }
        let p = pipeline.as_mut().expect("just ensured above");
        let t_copy = std::time::Instant::now();
        let (full, model_dims) = poll_pipeline_capture(p, slot, device, original_scratch, model_scratch);
        if let Some(ms) = p.slots[slot.index()].timer.as_mut().and_then(crate::gpu_timer::GpuTimer::take_reading) {
            shm.publish_capture_gpu_ms(ms);
        }
        if full.is_some_and(|(w, h, f, submitted)| usable(w, h, f, submitted)) {
            if let Some((mw, mh)) = model_dims {
                // Encode self-check, once per process: the untouched frame and the
                // GPU-encoded proxy are both sitting in CPU memory right here, so the
                // GPU's answer can be compared against the arithmetic it was supposed
                // to perform -- real-hardware verification of the encode that needs
                // nobody to look at a screen. Only possible when the proxy is
                // pixel-aligned with the frame, which means a working scale of exactly
                // 1.0; at any other scale it logs nothing rather than comparing
                // different rasters. See `composition::encode::compare_to_reference`
                // for what a given delta does and does not prove.
                static CHECKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if (mw, mh) == (width, height) && !CHECKED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    match crate::composition::encode::compare_to_reference(
                        original_scratch,
                        model_scratch,
                        encode_push.bgr_order != 0,
                        encode_push.white_point,
                        encode_push.reversible_mode,
                    ) {
                        Some((max_delta, mean_delta, pixels)) => crate::log!(
                            "[encode] self-check vs CPU reference: max_delta={max_delta} mean_delta={mean_delta:.4} over {pixels} px                              (white_point={} reversible_mode={} bgr_order={}) -- 0-2 is rounding, large means the GPU path is wrong",
                            encode_push.white_point,
                            encode_push.reversible_mode,
                            encode_push.bgr_order,
                        ),
                        None => crate::log!("[encode] self-check skipped: proxy and frame are different rasters"),
                    }
                    crate::logging::flush();
                }
                shm.set_frame_info(slot, mw, mh, proxy_format, (width, height));
                shm.write_proxy(slot, model_scratch);
                let encoded = p.slots[slot.index()].model.as_ref().is_some_and(|m| m.encode_set.is_some());
                return CaptureStep::Captured(Captured { sent: (mw, mh), gpu_original: false, copy_out: t_copy.elapsed(), encoded, from_model_scratch: true });
            }
            shm.set_frame_info(slot, width, height, proxy_format, (width, height));
            shm.write_proxy(slot, original_scratch);
            return CaptureStep::Captured(Captured {
                sent: (width, height),
                gpu_original: false,
                copy_out: t_copy.elapsed(),
                encoded: false,
                from_model_scratch: false,
            });
        }
        // Nothing completed, or what completed was of another frame size or an earlier frame
        // (dropped: its slot is free again and a fresh capture goes in below).
        let submitted = submit_pipeline_capture(
            p,
            slot,
            device,
            instance,
            physical_device,
            queue,
            capture_image,
            capture_layout,
            width,
            height,
            proxy_format,
            model,
            encode_push,
        );
        if submitted || p.slots[slot.index()].pending.is_some() {
            CaptureStep::Pending
        } else {
            CaptureStep::Failed
        }
    }
}

/// What one [`poll_or_submit_capture`] call achieved.
enum CaptureStep {
    /// A capture completed and was sent this call.
    Captured(Captured),
    /// A capture is in flight (possibly submitted by this very call).
    Pending,
    /// Setup or submission failed: nothing is in flight that could complete.
    Failed,
}

/// A capture [`poll_or_submit_capture`] completed and sent this call.
struct Captured {
    /// The proxy's actual resolution (see [`poll_or_submit_capture`]).
    sent: (u32, u32),
    /// The frame's stable copy is in the zero-copy capture target, not `original_scratch`.
    gpu_original: bool,
    /// How long getting the frame's bytes out onto the CPU took (zero when `gpu_original`).
    copy_out: std::time::Duration,
    /// The proxy sent went through the encode (the model scratch with its encode pass), which decides
    /// the composition mode for the answer to it (see `compose.comp`).
    encoded: bool,
    /// The proxy sent is `model_scratch` (the model scratch's download), not the full-resolution
    /// frame in `original_scratch` or the proxy region. A scratch that could not be built falls
    /// back to the full frame at the frame's own size, so this cannot be read off `sent`.
    from_model_scratch: bool,
}

/// The synchronous present's stage timings for the frame being composed, for the `[sync]` log.
#[derive(Clone, Copy)]
struct SyncTiming {
    /// Submitting the capture until its completion was observed (the capture's GPU time plus
    /// the polling granularity), without the CPU copy-out.
    capture_wait: std::time::Duration,
    /// The CPU copy of the captured frame (0 on a zero-copy frame).
    copy_out: std::time::Duration,
    /// The white meter.
    meter: std::time::Duration,
    /// Sending the request until the answer was seen.
    wait_answer: std::time::Duration,
    /// What the model server published as its own upload + evaluate + readback for that answer, so
    /// `wait_answer - server` is the handoff overhead.
    server: std::time::Duration,
    zero_copy: bool,
}

thread_local! {
    /// The synchronous present's stage timings for the frame being composed, consumed by the
    /// timing log after the compose.
    static SYNC_TIMING: std::cell::Cell<Option<SyncTiming>> = const { std::cell::Cell::new(None) };
}

/// The frame's white level, for the proxy encode's divisor (upstream's meter: `dlssnr.hlsl`
/// mode 4 plus `meter_reduce.comp`). The peak linear luminance of each tile of a 64x64 grid,
/// then the 90th percentile across tiles: not the frame's mean, which is scene brightness and would
/// hand a dark scene a divisor that blows it out, and not its maximum, which one specular hit
/// decides. Refused (`None`) unless enough of the frame is lit (20% of tiles above a tenth of
/// the brightest) to say where white is. Sampled 8x8 per tile: this runs on the CPU over the
/// captured frame, every few frames.
pub(crate) fn meter_white(frame: &[u8], width: u32, height: u32, bgr: bool) -> Option<f32> {
    const GRID: u32 = 64;
    const SAMPLES: u32 = 8;
    static LUT: std::sync::LazyLock<[f32; 256]> = std::sync::LazyLock::new(|| {
        std::array::from_fn(|i| {
            let c = i as f32 / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        })
    });
    if width < GRID || height < GRID || frame.len() < (width * height * 4) as usize {
        return None;
    }
    let (ri, bi) = if bgr { (2, 0) } else { (0, 2) };
    let mut peaks = Vec::with_capacity((GRID * GRID) as usize);
    for ty in 0..GRID {
        let (y0, y1) = (ty * height / GRID, (ty + 1) * height / GRID);
        for tx in 0..GRID {
            let (x0, x1) = (tx * width / GRID, (tx + 1) * width / GRID);
            let mut peak = 0.0f32;
            for sy in 0..SAMPLES {
                let y = y0 + (y1 - y0) * (2 * sy + 1) / (2 * SAMPLES);
                for sx in 0..SAMPLES {
                    let x = x0 + (x1 - x0) * (2 * sx + 1) / (2 * SAMPLES);
                    let o = ((y * width + x) * 4) as usize;
                    let l = 0.2126 * LUT[frame[o + ri] as usize] + 0.7152 * LUT[frame[o + 1] as usize] + 0.0722 * LUT[frame[o + bi] as usize];
                    peak = peak.max(l);
                }
            }
            peaks.push(peak);
        }
    }
    let top = peaks.iter().copied().fold(0.0f32, f32::max);
    if top <= 1e-6 {
        return None;
    }
    let lit = peaks.iter().filter(|&&p| p > top * 0.10).count();
    if lit * 5 < peaks.len() {
        return None;
    }
    peaks.sort_by(f32::total_cmp);
    let white = peaks[(peaks.len() - 1) * 9 / 10];
    (white > 1e-4).then_some(white)
}

/// Frame hold: the captured frame (and the proxy sent for it) that every present keeps working on
/// while `hold_frame` is on, so a settings change is judged against the same picture.
struct HeldFrame {
    /// What the frame's bytes are: they are shown again only to a present of the same.
    of: HeldOf,
    original: Vec<u8>,
    proxy: Vec<u8>,
    sent: (u32, u32),
    encoded: bool,
}
static HELD: std::sync::Mutex<Option<HeldFrame>> = std::sync::Mutex::new(None);

/// Drops the held frame unless the hold is on and it is of this present's frame (`of`).
fn drop_unfit_hold(held: &mut Option<HeldFrame>, hold_frame: bool, of: HeldOf) {
    if !hold_frame || held.as_ref().is_some_and(|h| h.of != of) {
        *held = None;
    }
}

/// The device and swapchain frame a held frame was captured from: its size, proxy format and channel order. A
/// present of anything else (another swapchain's format at the same size, another device) drops the held frame
/// rather than showing its bytes read as a different layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HeldOf {
    device: vk::Device,
    width: u32,
    height: u32,
    proxy_format: u32,
    bgr_order: bool,
}

/// The longest a present waits for its own frame's answer before going out untouched.
const SYNC_BUDGET: std::time::Duration = std::time::Duration::from_millis(250);

/// `NEURAL_FORGE_PIPELINED=1` restores the old pipelined present: never waits for the model,
/// higher frame rate, but each answer is applied to a later frame than the one it was computed
/// for, which ghosts whenever the camera moves.
fn pipelined_present() -> bool {
    #[cfg(test)]
    if TEST_PIPELINED.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| neural_forge_protocol::env::flag("NEURAL_FORGE_PIPELINED"))
}

/// Lets the pipelined-mode tests run that mode without touching the process environment.
#[cfg(test)]
static TEST_PIPELINED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Held by every test that depends on the present mode, so they never see each other's.
#[cfg(test)]
static TEST_MODE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
/// Lets the zero-copy tests run the same direct-capture present with the CPU copies, as the
/// reference the zero-copy output is compared against.
#[cfg(test)]
static TEST_NO_ZERO_COPY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Makes [`ensure_direct_capture`] fail, standing in for a driver that refuses the host
/// pointer import.
#[cfg(test)]
static TEST_FAIL_DIRECT_SETUP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    /// Makes [`build_model_scratch`] fail on this thread, standing in for a scratch allocation
    /// refused under VRAM pressure (the capture then sends the full-resolution frame). Per thread,
    /// so tests running alongside keep their scratches.
    static TEST_FAIL_MODEL_SCRATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The capture attempts (`poll_or_submit_capture` calls) the synchronous present made on this thread.
    static TEST_CAPTURE_ATTEMPTS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

fn zero_copy_allowed() -> bool {
    #[cfg(test)]
    return !TEST_NO_ZERO_COPY.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(test))]
    true
}

/// The zero-copy compose's answer-region guard ([`crate::composition::gpu::GpuCompose::wait_answer_region_reads`]),
/// checked before every request is handed to the model server: `true` when nothing on the GPU still
/// reads the region the model server is about to overwrite.
fn answer_region_free(gpu_compose: &mut Option<crate::composition::gpu::GpuCompose>, device: &ash::Device) -> bool {
    gpu_compose.as_mut().is_none_or(|gpu| gpu.wait_answer_region_reads(device))
}

/// Set when capture resource creation failed during the last [`run`]. The present hook reads
/// it with [`take_setup_failure`] to release this swapchain's primary claim: a claim held by
/// a swapchain that cannot drive the channel would keep every peer of equal or smaller area
/// from taking over.
static SETUP_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn note_setup_failure() {
    SETUP_FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    /// Why the last [`run`] on this thread presented its frame untouched (a
    /// `neural_forge_protocol::capture::reason` code), for a capture of that frame
    /// (`crate::series`): set on the present thread, read right after `run` returns.
    static UNTOUCHED: std::cell::Cell<u32> = const { std::cell::Cell::new(reason::NONE) };
}

thread_local! {
    /// The last [`run`] on this thread wrote the previous present's frame into its image (the delayed present of the
    /// model on a second GPU): a capture pairs it with that frame's original (`crate::series`).
    static PREVIOUS_FRAME: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    /// The last [`run`] on this thread composed an answer of the model's ([`showed_model`]).
    static MODEL_SHOWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the last [`run`] on this thread composed an answer the model gave. Not a frame shown as it was for want of
/// its answer, and not the server's echo of the frame while its network loads, which is composed like any answer. Cleared
/// by the read.
pub(crate) fn showed_model() -> bool {
    MODEL_SHOWN.with(|m| m.replace(false))
}

/// Whether the last [`run`] on this thread showed the previous present's frame ([`PREVIOUS_FRAME`]); cleared by the read.
pub(crate) fn presented_previous_frame() -> bool {
    // Read once: a present that never reaches `run` (a capture of an untouched frame) does not see an older one's.
    PREVIOUS_FRAME.with(|p| p.replace(false))
}

/// Records why this present goes out untouched and returns the no-compose result.
fn untouched(why: u32) -> Option<vk::Semaphore> {
    UNTOUCHED.with(|u| u.set(why));
    None
}

/// Why the last [`run`] on this thread presented its frame untouched.
pub(crate) fn untouched_reason() -> u32 {
    UNTOUCHED.with(std::cell::Cell::get)
}

/// Whether capture resource creation failed since the last call. Clears the flag.
pub fn take_setup_failure() -> bool {
    SETUP_FAILED.swap(false, std::sync::atomic::Ordering::Relaxed)
}

/// # Safety
/// `queue` must be the same queue `image`'s
/// presentation was requested on, with no concurrent use of it from another thread
/// for the duration of this call.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub unsafe fn run(
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue: vk::Queue,
    queue_family: u32,
    capture_image: vk::Image,
    capture_layout: vk::ImageLayout,
    image: vk::Image,
    width: u32,
    height: u32,
    proxy_format: u32,
    bgr_order: bool,
    scratch_source: ScratchSource,
    pipeline: &mut Option<CapturePipeline>,
    direct: &mut [Option<DirectCapture>; 2],
    external_memory_host: &mut bool,
    gpu_compose: &mut Option<crate::composition::gpu::GpuCompose>,
    shm: &mut ShmClient,
    original_scratch: &mut Vec<u8>,
    model_scratch: &mut Vec<u8>,
    inflight: &mut [Inflight; 2],
    bootstrap_complete: &mut bool,
    answer_scratch: &mut Vec<u8>,
    raw_answer_base: &mut Vec<u8>,
    raw_answer_generation: &mut u64,
    last_answer: &mut Vec<u8>,
    last_answer_dims: &mut (u32, u32),
    last_answer_encoded: &mut bool,
) -> Option<vk::Semaphore> {
    // Cheap enough to leave on every frame: this is what turns the bounded fence-wait
    // markers in `note_fence_wait` into a trail with frame boundaries in it, not just
    // an undated list of wait completions. See `breadcrumbs`' own doc comment.
    crate::breadcrumbs::mark("capture::run enter");
    UNTOUCHED.with(|u| u.set(reason::NOT_COMPOSED));
    PREVIOUS_FRAME.with(|p| p.set(false));
    MODEL_SHOWN.with(|m| m.set(false));
    let pipeline_start = std::time::Instant::now();
    // `composition_settings()` (and everything else below) only ever reads through an
    // already-open mapping -- nothing about it opens one. Every real path that DOES
    // open the mapping (`try_round_trip`/`begin_async_request`) lives later in this
    // same function, gated behind the `composition_settings()` check right below.
    // Real bug, found and fixed 2026-09-11 via a live `vkcube` bisection on
    // the test machine: on a brand-new process the mapping is never open yet, so this used
    // to return `None` here on literally every single frame, forever -- this function
    // was being called every present call (confirmed real, not theoretical) but never
    // actually captured or sent a single frame, because it always bailed out before
    // ever reaching the code that would open the mapping in the first place.
    // `ShmClient::open` is cheap to call unconditionally (an immediate no-op once
    // already open, see its own early return), so there's no real cost to calling it
    // here up front instead of leaving each caller to remember to.
    shm.open();
    // Decided fresh each call rather than cached: `vkGetPhysicalDeviceProperties2` is
    // a cheap, purely local query (the driver already has this value on hand, no real
    // round trip), so there's no need for a whole extra piece of per-device state just
    // to memoize something this inexpensive. Checked against the *actual* runtime
    // proxy-region pointer, not just its constant offset within the mapping --
    // `mmap`'s returned address alignment is not something this project can assume
    // beyond the page size POSIX guarantees, and a wrong guess here would silently
    // stop `poll_or_submit_capture` from ever completing a capture again for the rest
    // of this device's life (`ensure_direct_capture` failing is the only signal, and
    // this function has no per-call fallback to `CapturePipeline` once `use_direct` is
    // decided) rather than fail open onto the always-correct staging-buffer path.
    // Both slots' regions must independently satisfy the driver's alignment (they're
    // both just offsets within the same mapping, so in practice this only ever
    // differs if the mapping's own base address doesn't -- but "in practice" is
    // exactly the kind of assumption this project's own history says to verify, not
    // guess) -- `DirectCapture`/`CapturePipeline` are chosen once for the whole
    // device, never per-slot (see `direct_capture`'s own doc comment in `device.rs`),
    // so a single combined decision is what `run` actually needs here.
    let host_direct = *external_memory_host
        && Slot::ALL.into_iter().all(|slot| {
            shm.proxy_region(slot).is_some_and(|(ptr, capacity)| {
                min_imported_host_pointer_alignment(instance, physical_device).is_some_and(|alignment| {
                    let alignment = alignment as usize;
                    alignment != 0 && (ptr as usize).is_multiple_of(alignment) && capacity.is_multiple_of(alignment)
                })
            })
        });
    let settings = shm.composition_settings()?;
    let shared = crate::resident_frame::shared(device.handle());
    if shared {
        if settings.hold_frame || pipelined_present() || crate::preupscale::offload::active() {
            shm.set_layer_reason("Finished frame unavailable on a shared queue: frame hold, pipelined mode and a second GPU require a spare queue");
            return untouched(reason::NOT_COMPOSED);
        }
        if shm.layer_reason().starts_with("Finished frame unavailable on a shared queue:") {
            shm.set_layer_reason("");
        }
        if crate::resident_frame::busy(device.handle()) {
            shm.publish_frame_timing(std::time::Duration::ZERO, false);
            return untouched(reason::NO_ANSWER);
        }
        crate::resident_frame::set_present_queue(device.handle(), queue, !host_direct);
    }
    // SAFETY: the device's own compose and captures.
    if !unsafe { compose_for_family(gpu_compose, direct, device, queue_family) } {
        return None;
    }
    // "Off keeps the whole pass running... and simply presents the clean frame" --
    // `ShmHeader::apply_model`'s own doc comment -- and the model being permanently
    // unavailable is the same "nothing will ever consume a captured frame" case
    // `ShmClient::model_known_unavailable`'s own doc comment already covers. Either
    // way, paying for a capture+round-trip cycle nobody will use is pure waste;
    // skip the whole pipeline and let the caller present `image` untouched.
    // `neural_enabled` (the GUI's own "Enabled" toggle, `ShmHeader::enabled`) is
    // included here too -- a real bug, found 2026-09-11: `ShmHeader::neural_enabled()`
    // existed and the GUI wrote to it, but nothing in this crate ever read it back,
    // so turning "Enabled" off in the GUI had no effect on anything real at all.
    let bytes_per_pixel = neural_forge_protocol::enums::proxy_format::bytes_per_pixel(proxy_format) as u64;
    let frame_bytes = u64::from(width) * u64::from(height) * bytes_per_pixel;
    if frame_bytes == 0 || frame_bytes as usize > crate::shm::region_capacity() {
        return None;
    }

    let disabled = !settings.apply_model || !settings.neural_enabled || shm.model_known_unavailable();
    // Said on every change: a session's log otherwise shows presents without the model and no reason (#63: stretches
    // of a few seconds at 20 to 40 composited frames a second among 85 presented were the toggle key).
    if let Some(line) = effect_switch_line(settings.neural_enabled, settings.apply_model) {
        crate::log!("{line}");
    }
    if disabled {
        UNTOUCHED.with(|u| u.set(if shm.model_known_unavailable() { reason::MODEL_UNAVAILABLE } else { reason::EFFECT_OFF }));
        // The effect off: the delayed present's kept frames go (it starts afresh when the effect is back).
        #[cfg(target_arch = "x86_64")]
        if inflight[Slot::Primary.index()].delayed.is_some() || gpu_compose.as_ref().is_some_and(crate::composition::gpu::GpuCompose::has_delayed) {
            leave_delayed(device, gpu_compose, shm, inflight);
        }
    }
    // The model server cannot allocate its NGX images until it knows the game's actual
    // swapchain dimensions.  Waiting until the user enables NR often means GTA has
    // already consumed nearly all VRAM, making that first allocation fail forever.
    // Send exactly one frame while disabled to create the feature early, then discard
    // its answer.  This is deliberately one request per process, never a hidden
    // rendering loop while NR is switched off.
    if disabled {
        if shared {
            *bootstrap_complete = true;
            return None;
        }
        // The one-shot bootstrap only ever needs one wire slot -- deliberately always
        // slot 0, so it never depends on protocol v3's second slot existing at all.
        const SLOT: Slot = Slot::Primary;
        if *bootstrap_complete {
            return None;
        }
        if shm.has_pending_request(SLOT) {
            if shm.poll_async_request(SLOT) == Some(true) {
                *bootstrap_complete = true;
            }
            return None;
        }
        if crate::resident_frame::enabled(device.handle()) {
            crate::resident_frame::set_active(device.handle(), false);
        }
        // Same non-blocking capture strategy as the enabled path below, used here too
        // so this one-shot warm-up capture never costs a blocking fence wait either --
        // it just takes a call or two longer to land (irrelevant for a once-per-process
        // bootstrap) instead of stalling the present it happens on. Deliberately always
        // full-resolution, `model: None`, regardless of `working_scale`: its answer is
        // discarded either way, and if scaling is active the first *real* request will
        // still need its own `CreateFeature` at the scaled resolution -- this bootstrap
        // only helps avoid the VRAM-full failure mode, it does not need to guess the
        // eventual real resolution correctly to do that.
        if let CaptureStep::Captured(_) = poll_or_submit_capture(
            SLOT,
            host_direct,
            external_memory_host,
            pipeline,
            direct,
            device,
            instance,
            physical_device,
            queue,
            queue_family,
            capture_image,
            capture_layout,
            width,
            height,
            proxy_format,
            frame_bytes,
            None,
            crate::composition::encode_pass::EncodePush {
                white_point: settings.white_point,
                bgr_order: u32::from(bgr_order),
                reversible_mode: settings.reversible_mode,
            },
            shm,
            original_scratch,
            model_scratch,
            None,
            None,
        ) {
            if answer_region_free(gpu_compose, device) && shm.begin_async_request(SLOT) {
                inflight[SLOT.index()].dims = Some((width, height, proxy_format));
                inflight[SLOT.index()].proxy_dims = None;
            }
        }
        return None;
    }

    // `working_scale`: `(model_width, model_height)` equals `(width, height)` whenever
    // scaling is off or the current proxy format can't be scaled (see
    // `model_scratch_format`'s own doc comment) -- `model_request` is `None` in either
    // case, and every path below behaves exactly as it did before `working_scale`
    // existed. Computed once per call, shared by every slot below (the swapchain's
    // resolution and the settings are the same for all of them this frame).
    let (model_width, model_height) = scaled_dims(width, height, effective_working_scale(width, height, settings.working_scale));
    if crate::resident_frame::enabled(device.handle()) {
        let resident = !settings.hold_frame && !pipelined_present() && !crate::preupscale::offload::active();
        if resident != crate::resident_frame::active(device.handle()) {
            for slot in Slot::ALL {
                if shm.has_pending_request(slot) {
                    let _ = shm.poll_async_request(slot);
                }
            }
            if Slot::ALL.into_iter().any(|slot| shm.has_pending_request(slot)) {
                return None;
            }
            crate::resident_frame::set_active(device.handle(), resident);
        }
    }
    // Requested unconditionally, not only when the scale actually reduces the raster:
    // the scratch is now also where the proxy encode runs (leg 1's `ENCODE`), and the
    // encode has to happen at every working scale, including exactly 1.0. At 1.0 the
    // blit into it is 1:1 -- a device-local full-rate blit, which is what buys the
    // encode a storage image to dispatch over. `None` only when the proxy format
    // itself cannot be scratched at all, which is the same condition as before.
    let model_request =
        model_scratch_format(proxy_format, bgr_order, scratch_source.srgb).map(|format| (model_width, model_height, format, scratch_source.extended_usage));
    // Imported host capture needs the frame's exact raster. Resident capture
    // can resize and encode with its model scratch entirely on the GPU.
    let use_direct = crate::resident_frame::active(device.handle()) || (host_direct && (model_width, model_height) == (width, height));
    // A 10-bit frame, HDR10 (docs/NATIVE_BACKEND.md, "HDR on the finished frame (3.10.0)") or 10-bit SDR, is sent raw at the frame's
    // own size, and its answer composed at that size: a working scale below 1, the model pixel cap and an odd
    // size (rounded to even above) would need the scaled, 8-bit scratch, and the pipelined mode applies answers
    // to later frames through a path that keeps only 8-bit ones. Those present it untouched, said once.
    let pq10 = neural_forge_protocol::enums::proxy_format::is_ten_bit(proxy_format);
    if pq10 && ((model_width, model_height) != (width, height) || pipelined_present()) {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            if pipelined_present() {
                crate::log!("[layer] 10-bit frames (HDR10 or 10-bit SDR) present untouched: NEURAL_FORGE_PIPELINED composes only 8-bit frames");
            } else {
                crate::log!(
                    "[layer] 10-bit frames present untouched: the model would work at {model_width}x{model_height}, not the frame's {width}x{height} \
                     (a model resolution below 100%, the model pixel cap or an odd size), and 10-bit frames are only handled at the frame's own size"
                );
            }
            crate::logging::flush();
        }
        shm.publish_frame_timing(pipeline_start.elapsed(), false);
        return untouched(reason::NOT_COMPOSED);
    }
    // The zero-copy compose (see the synchronous present below) also imports slot 0's answer
    // region: the same live alignment check as the proxy regions above, with the import sized to
    // the frame rounded up to that alignment (not the whole region: fewer pinned pages).
    let answer_import = if use_direct {
        shm.answer_region(Slot::Primary).and_then(|(ptr, capacity)| {
            let alignment = exchange_alignment(device, instance, physical_device)?;
            let bytes =
                if crate::resident_frame::active(device.handle()) { u64::from(model_width) * u64::from(model_height) * bytes_per_pixel } else { frame_bytes };
            let bytes = bytes.div_ceil(alignment) * alignment;
            ((ptr as u64).is_multiple_of(alignment) && bytes <= capacity as u64).then_some((ptr, bytes))
        })
    } else {
        None
    };

    // Protocol v3 (`docs/PROTOCOL_V3_DESIGN.md`): the same poll-then-maybe-submit sequence
    // as before, just run once per wire slot instead of once total. Each slot is
    // completely independent -- slot 1 submitting a new capture never waits on slot
    // 0's own pending request, and vice versa, which is the entire point of having
    // two slots instead of one. If *both* slots answer within the same present call,
    // the second one processed simply overwrites `last_answer`/`raw_answer_base` --
    // the same "whichever is freshest wins" bounded-staleness tradeoff `run`'s own
    // doc comment already documents for a single slot, not a new one v3 introduces.
    // Set by the synchronous present when the model worked below the frame's size: the small
    // proxy it was shown is kept with the answer (`Inflight::answer_proxy`), and the composition
    // needs it for the transfer modes.
    let mut compose_small_proxy = false;
    // Set by the synchronous present while frame hold is on: the composition works on the held
    // frame (`raw_answer_base`) instead of the live swapchain image.
    let mut compose_held = false;
    // Set when this present reuses the previous answer (model interval above 1).
    let mut carried_answer = false;
    // Set by the synchronous present when this frame's answer went the zero-copy way: it is in
    // the answer region and the frame in the capture target, and neither was copied to the CPU.
    let mut zc_fresh = false;
    if pipelined_present() {
        for slot in Slot::ALL {
            // Poll whatever was sent on some earlier frame *before* touching anything
            // else -- `inflight[slot.index()]`'s current contents correspond to it, and must be
            // read (below) before a new capture this same frame (if one happens) is
            // allowed to replace them.
            let mut have_answer = false;
            // Captured *before* the submit branch below can overwrite
            // `inflight[slot.index()].proxy_dims` with a brand-new request's own dims -- reading
            // it again after that point would describe the wrong request. `(width,
            // height)` is a safe placeholder while `have_answer` is `false`; nothing below
            // reads `answer_dims` unless `have_answer` is `true`, at which point it was
            // always actually set from the branch just below.
            let mut answer_dims = (width, height);
            // The answered request's frame dims/format and whether its proxy was encoded, for the same reason.
            let mut answered = (None, false);
            let mut evaluated = false;
            if shm.has_pending_request(slot) && shm.poll_async_request(slot) == Some(true) {
                // The answer comes back at whatever resolution *this outstanding
                // request* was actually sent at (`inflight[slot.index()].proxy_dims`), not
                // necessarily this frame's own `(width, height)` -- see
                // `Inflight::proxy_dims`'s own doc comment. Falls back to the
                // swapchain's own `frame_bytes` when `proxy_dims` is `None`, the only
                // possibility before `working_scale` existed.
                answer_dims = inflight[slot.index()].proxy_dims.unwrap_or((width, height));
                answered = (inflight[slot.index()].dims, inflight[slot.index()].encoded);
                // Before this present's own request is posted.
                evaluated = shm.answer_evaluated(slot);
                let (aw, ah) = answer_dims;
                let answer_bytes = (u64::from(aw) * u64::from(ah) * bytes_per_pixel) as usize;
                answer_scratch.resize(answer_bytes, 0);
                shm.read_answer(slot, answer_scratch);
                // Preserve the exact game frame supplied to the model before the next
                // request replaces `inflight[slot.index()].original`; the temporal GPU path
                // uses it to carry only the model's enhancement delta onto current
                // frames.
                raw_answer_base.clear();
                raw_answer_base.extend_from_slice(&inflight[slot.index()].original);
                have_answer = true;
            }

            // Non-blocking capture (`docs/ASYNC_CAPTURE_DESIGN.md`, `docs/EXTERNAL_MEMORY_HOST_DESIGN.md`):
            // poll whatever capture is already in flight for this slot -- never a queue/
            // fence wait -- before deciding whether to submit a new one on it. Same
            // per-slot wire-protocol constraint as before: only start a new round trip on
            // this slot (and only bother keeping a just-finished capture's bytes at all)
            // when nothing is already outstanding on it. A capture that finishes while a
            // request is *already* in flight on this slot is still polled here (freeing
            // its GPU buffer for reuse) but its bytes are simply not consumed -- the same
            // bounded temporal-staleness tradeoff `run`'s own doc comment already
            // accepts, not a new one. `poll_or_submit_capture` never submits in the same
            // call it successfully polls, so a single check here (rather than the two
            // separate ones a poll-then-maybe-submit split would need) already correctly
            // skips submitting a redundant capture on the same call a round trip just
            // started.
            if !shm.has_pending_request(slot) {
                if let CaptureStep::Captured(captured) = poll_or_submit_capture(
                    slot,
                    use_direct,
                    external_memory_host,
                    pipeline,
                    direct,
                    device,
                    instance,
                    physical_device,
                    queue,
                    queue_family,
                    capture_image,
                    capture_layout,
                    width,
                    height,
                    proxy_format,
                    frame_bytes,
                    model_request,
                    crate::composition::encode_pass::EncodePush {
                        white_point: settings.white_point,
                        bgr_order: u32::from(bgr_order),
                        reversible_mode: settings.reversible_mode,
                    },
                    shm,
                    original_scratch,
                    model_scratch,
                    None,
                    None,
                ) {
                    let (sent_w, sent_h) = captured.sent;
                    if answer_region_free(gpu_compose, device) && shm.begin_async_request(slot) {
                        std::mem::swap(&mut inflight[slot.index()].original, original_scratch);
                        inflight[slot.index()].dims = Some((width, height, proxy_format));
                        // The proxy's *actual* sent dims, straight from
                        // `poll_or_submit_capture`'s own return -- not re-derived from
                        // `model_request` here, which would be wrong whenever that
                        // function fell back to full-resolution (a scratch build/resize
                        // failure, or `use_direct`) despite scaling being requested.
                        inflight[slot.index()].proxy_dims = (sent_w != width || sent_h != height).then_some((sent_w, sent_h));
                        inflight[slot.index()].encoded = captured.encoded;
                    }
                }
            }

            if have_answer && answered.0 == Some((width, height, proxy_format)) && neural_forge_protocol::enums::proxy_format::is_8bit(proxy_format) {
                // Retain the model's raw answer for continuous re-presentation below --
                // deliberately *not* run through `composition::gpu`/`composition::apply`'s
                // tone-map compositor. That compositor's `UpgradeToneMap` targets `original`'s
                // own luminance exactly whenever `original <= proxy`; this pipeline's `proxy
                // == original` (no real downscaled proxy exists yet -- see this crate's other
                // doc comments) makes that true on every pixel, which doesn't just dilute the
                // model's edit but actively fights it: a *stronger* raw answer gets *more*
                // aggressively cancelled by the same ratio-based rescale, confirmed by direct
                // measurement on the test machine 2026-09-12 (maxing every tuning parameter nearly
                // doubled the raw model's own delta from original, then the compositor's
                // output delta *dropped* below the unmodified baseline). No tuning knob fixes
                // that; it's this pipeline's proxy/original conflation actively working
                // against the model's answer, not merely muting it.
                last_answer.clear();
                last_answer.extend_from_slice(answer_scratch);
                // (Only slot 0 says whether the model ran.)
                if slot == Slot::Primary {
                    inflight[slot.index()].last_evaluated = evaluated;
                }
                *last_answer_dims = answer_dims;
                *last_answer_encoded = answered.1;
                *raw_answer_generation = raw_answer_generation.wrapping_add(1).max(1);
            }
        }

        // Re-present the most recently retained answer on *every* call, not only the
        // rare one a round trip happens to resolve on. Compositing only on that rare
        // frame (`image` left completely untouched every other frame, this function's
        // very first design) alternates "native" and "one processed frame" -- the
        // flicker this project has fought since v0.1.49/v0.1.50 (see this crate's other
        // doc comments) -- independently of whether that processed frame is stale.
        // Re-blitting the same held answer every frame instead removes the alternation:
        // displayed content is always "the model's edit," refreshed at the round trip's
        // own cadence rather than toggling against untouched frames in between.
        //
        // What that composite *does* with a stale answer against a moved current frame
        // changed 2026-09-17: `composition::gpu::record_temporal_delta_into_image` used
        // to carry the stale delta forward with a motion-based suppression mask
        // (`compose.comp`'s deleted `carry_delta` branch) -- this crate independently
        // arrived at the same reprojection-with-suppression technique DLSS5VKLayer's own
        // AGPL-3.0 source documents trying and measuring as a dead end. It now
        // re-anchors to the current frame with a plain ratio-transfer, no suppression,
        // matching upstream's own resolve function directly -- see
        // `ATTRIBUTION.md`/`docs/GHOSTING_PLAN.md`. The real fix for genuine motion-driven
        // staleness is still a downscaled-proxy-plus-motion-vector pipeline (this
        // crate's own doc comment on motion vectors being disabled), not attempted here.
    } else {
        // Synchronous present (the default): this frame is captured, the model answers *this*
        // frame, and the answer is composed onto *this* frame before it is presented -- the
        // way upstream works. An answer is therefore never applied to a frame the camera has
        // moved on from, which is what produced the ghosting (a pale copy of the old frame's
        // edges and text laid over the new one) in the pipelined mode.
        //
        // The wait is bounded: a frame whose answer is not back within `SYNC_BUDGET` is
        // presented untouched, and the late request is never waited on again, so a slow,
        // warming-up, restarted or missing model server can delay a frame by at most the budget and
        // can never hang the game.
        const SLOT: Slot = Slot::Primary;
        // Model interval: on the presents between model runs, carry the last answer onto this
        // frame instead of capturing and waiting (the pipelined mode's way, for one frame at a
        // time). With frame generation this spares the generated frames the model's wait.
        let present_no = inflight[SLOT.index()].presents;
        inflight[SLOT.index()].presents = present_no.wrapping_add(1);
        // An answer to carry is either the CPU pair or, after a zero-copy present, the GPU's.
        let answer_held = !last_answer.is_empty() || gpu_compose.as_ref().is_some_and(|gpu| gpu.holds_generation(*raw_answer_generation));
        // The delayed present of the model on a second GPU composes every frame's own answer: no carried ones.
        #[cfg(target_arch = "x86_64")]
        let offloaded = crate::preupscale::offload::active() && !settings.hold_frame;
        #[cfg(not(target_arch = "x86_64"))]
        let offloaded = false;
        #[cfg(target_arch = "x86_64")]
        if !offloaded
            && (inflight[SLOT.index()].delayed.is_some()
                || inflight[SLOT.index()].kept_cpu.iter().any(|k| !k.original.is_empty())
                || gpu_compose.as_ref().is_some_and(crate::composition::gpu::GpuCompose::has_delayed))
        {
            leave_delayed(device, gpu_compose, shm, inflight);
        }
        let carry = settings.model_interval > 1
            && !offloaded
            && !present_no.is_multiple_of(u64::from(settings.model_interval))
            && !settings.hold_frame
            && answer_held
            && inflight[SLOT.index()].dims == Some((width, height, proxy_format));
        if carry {
            carried_answer = true;
        }
        // No live model server (never started, stopped, killed, restarting): present untouched and
        // do not wait for anything. This is what keeps a missing model server from costing a stall.
        if !carry && !shm.server_alive() {
            shm.publish_frame_timing(pipeline_start.elapsed(), false);
            return untouched(reason::NO_MODEL_SERVER);
        }
        if !carry {
            let deadline = std::time::Instant::now() + SYNC_BUDGET;
            // The model on a second GPU: each frame composed one present late (`delayed_present`), before the left-over
            // rule below, which would discard the request every present makes for the next.
            #[cfg(target_arch = "x86_64")]
            if offloaded && (neural_forge_protocol::enums::proxy_format::is_8bit(proxy_format) || pq10) {
                let encode_push = crate::composition::encode_pass::EncodePush {
                    white_point: settings.white_point,
                    bgr_order: u32::from(bgr_order),
                    reversible_mode: settings.reversible_mode,
                };
                let t_delayed = std::time::Instant::now();
                // SAFETY: as this function's own contract.
                let delayed = unsafe {
                    delayed_present(
                        device,
                        instance,
                        physical_device,
                        queue,
                        queue_family,
                        capture_image,
                        capture_layout,
                        image,
                        width,
                        height,
                        proxy_format,
                        frame_bytes,
                        use_direct,
                        external_memory_host,
                        pipeline,
                        direct,
                        gpu_compose,
                        answer_import,
                        shm,
                        original_scratch,
                        model_scratch,
                        inflight,
                        model_request,
                        encode_push,
                        deadline,
                        pq10,
                        raw_answer_generation,
                        &settings,
                    )
                };
                if !matches!(delayed, Delayed::NotHere) {
                    crate::composition::pace::WAITS.note(took_paced_present(), t_delayed.elapsed());
                }
                match delayed {
                    Delayed::Composed(sem) => {
                        MODEL_SHOWN.with(|m| m.set(inflight[SLOT.index()].evaluated));
                        shm.publish_frame_timing(pipeline_start.elapsed(), true);
                        crate::preupscale::offload::note_present();
                        UNTOUCHED.with(|u| u.set(reason::NONE));
                        PREVIOUS_FRAME.with(|p| p.set(true));
                        return Some(sem);
                    }
                    Delayed::Shown(sem) => {
                        shm.publish_frame_timing(pipeline_start.elapsed(), false);
                        crate::preupscale::offload::note_present();
                        UNTOUCHED.with(|u| u.set(reason::NO_ANSWER));
                        PREVIOUS_FRAME.with(|p| p.set(true));
                        return Some(sem);
                    }
                    Delayed::Untouched(why, signalled) => {
                        shm.publish_frame_timing(pipeline_start.elapsed(), false);
                        crate::preupscale::offload::note_present();
                        UNTOUCHED.with(|u| u.set(why));
                        return signalled;
                    }
                    Delayed::NotHere => {
                        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            crate::log!(
                                "[offload] presents wait for their own answer here ({}): the game's GPU saves nothing on them",
                                if pq10 {
                                    "an HDR10 frame needs direct capture at its own size, which this swapchain does not give"
                                } else {
                                    "the delay could not be set up (its composition or kept frames could not be made), or frames could not be captured for it three times in a row"
                                }
                            );
                        }
                        crate::preupscale::offload::STATS.sync.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        crate::preupscale::offload::note_present();
                    }
                }
            }
            // Left over from a frame that ran out of time (or from pipelined mode): its answer
            // belongs to an old frame. Discard it when it lands; never block on it.
            for slot in Slot::ALL {
                if shm.has_pending_request(slot) && shm.poll_async_request(slot) == Some(false) && slot == SLOT {
                    shm.publish_frame_timing(pipeline_start.elapsed(), false);
                    return untouched(reason::NO_ANSWER);
                }
            }
            let encode_push = crate::composition::encode_pass::EncodePush {
                white_point: settings.white_point,
                bgr_order: u32::from(bgr_order),
                reversible_mode: settings.reversible_mode,
            };
            // Only 8-bit and HDR10 frames are composed (the present hook passes nothing else here): decided
            // before anything is captured or waited for.
            if !neural_forge_protocol::enums::proxy_format::is_8bit(proxy_format) && !pq10 {
                shm.publish_frame_timing(pipeline_start.elapsed(), false);
                return untouched(reason::UNSUPPORTED_FORMAT);
            }
            // Zero-copy compose (`docs/EXTERNAL_MEMORY_HOST_DESIGN.md`): with direct capture at the
            // model's own size, the frame and the answer stay on the GPU all the way into the
            // compose. The capture also copies the frame into a device-local target, the answer
            // region is imported, and neither crosses to the CPU -- no copy out of the proxy
            // region, no `read_answer`, no staging upload. Frame hold keeps the CPU copies (the held
            // frame lives on the CPU), and a present that cannot set this up keeps them too.
            let mut zc_target = None;
            if crate::resident_frame::active(device.handle()) {
                // Resident captures were handed off at submission, so no later
                // polling consumed their fences. Retire them here even when a
                // resize needs a new capture target before it can send a frame.
                if let Some(direct) = direct[SLOT.index()].as_mut() {
                    let _ = poll_direct_capture(direct, device);
                    if let Some(ms) = direct.timer.as_mut().and_then(crate::gpu_timer::GpuTimer::take_reading) {
                        shm.publish_capture_gpu_ms(ms);
                    }
                }
            }
            if let Some((answer_ptr, import_bytes)) = answer_import.filter(|_| !settings.hold_frame && zero_copy_allowed()) {
                if gpu_compose.is_none() {
                    *gpu_compose = crate::composition::gpu::GpuCompose::new(device, queue_family);
                }
                if let Some(gpu) = gpu_compose.as_mut() {
                    if gpu.ensure_answer_import(device, instance, physical_device, answer_ptr, import_bytes) {
                        let capture_idle = direct[SLOT.index()].as_ref().is_none_or(|d| d.pending.is_none());
                        zc_target = gpu.zero_copy_capture_target(
                            device,
                            instance,
                            physical_device,
                            queue,
                            frame_bytes,
                            u64::from(model_width) * u64::from(model_height) * 4,
                            capture_idle,
                        );
                    }
                }
            }
            let t_start = std::time::Instant::now();
            if crate::resident_frame::active(device.handle()) && zc_target.is_none() {
                return untouched(reason::NOT_COMPOSED);
            }
            let mut sent = None;
            let mut gpu_original = false;
            let mut encoded = false;
            let mut from_model_scratch = false;
            let mut copy_out = std::time::Duration::ZERO;
            // The held frame is copied out under the lock and the lock let go before the capture and
            // its polling below (up to the sync budget): nothing waits on another present's frame hold.
            let held_of = HeldOf { device: device.handle(), width, height, proxy_format, bgr_order };
            let holding = {
                let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
                drop_unfit_hold(&mut held, settings.hold_frame, held_of);
                if let Some(h) = held.as_ref() {
                    // Holding: the model is shown the held proxy again, no capture.
                    let t_copy = std::time::Instant::now();
                    original_scratch.clone_from(&h.original);
                    model_scratch.clone_from(&h.proxy);
                    shm.set_frame_info(SLOT, h.sent.0, h.sent.1, proxy_format, (width, height));
                    shm.write_proxy(SLOT, &h.proxy);
                    sent = Some(h.sent);
                    encoded = h.encoded;
                    copy_out = t_copy.elapsed();
                }
                held.is_some()
            };
            while sent.is_none() {
                #[cfg(test)]
                TEST_CAPTURE_ATTEMPTS.with(|n| n.set(n.get() + 1));
                match poll_or_submit_capture(
                    SLOT,
                    use_direct,
                    external_memory_host,
                    pipeline,
                    direct,
                    device,
                    instance,
                    physical_device,
                    queue,
                    queue_family,
                    capture_image,
                    capture_layout,
                    width,
                    height,
                    proxy_format,
                    frame_bytes,
                    model_request,
                    encode_push,
                    shm,
                    original_scratch,
                    model_scratch,
                    zc_target,
                    Some(t_start),
                ) {
                    CaptureStep::Captured(captured) => {
                        sent = Some(captured.sent);
                        gpu_original = captured.gpu_original;
                        encoded = captured.encoded;
                        from_model_scratch = captured.from_model_scratch;
                        copy_out = captured.copy_out;
                        break;
                    }
                    // Nothing is in flight and nothing will be: waiting out the budget would
                    // only cost this frame (and every later one) the whole budget for nothing.
                    CaptureStep::Failed => break,
                    CaptureStep::Pending if shared => return untouched(reason::NO_ANSWER),
                    CaptureStep::Pending => {}
                }
                if std::time::Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
            let Some((sent_w, sent_h)) = sent else {
                shm.publish_frame_timing(pipeline_start.elapsed(), false);
                return None;
            };
            let zero_copy = zc_target.is_some() && gpu_original && (crate::resident_frame::active(device.handle()) || (sent_w, sent_h) == (width, height));
            if settings.hold_frame && !holding {
                // Start holding this frame, with the proxy that was actually sent: the model scratch
                // (scaled, encoded), or the full frame when direct capture wrote it straight into
                // shared memory or the scratch could not be built.
                let t_copy = std::time::Instant::now();
                let proxy = if from_model_scratch { model_scratch.clone() } else { original_scratch.clone() };
                *HELD.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(HeldFrame { of: held_of, original: original_scratch.clone(), proxy, sent: (sent_w, sent_h), encoded });
                copy_out += t_copy.elapsed();
            }
            let t_captured = std::time::Instant::now();
            // The white meter: every 8th frame, smoothed (about a second to settle) so the proxy's
            // brightness never jumps from one frame to the next -- a jumping divisor would make the
            // model's input, and therefore its answer, flicker. Published whatever the source setting,
            // so the GUI can show it; only used when the source is Measured.
            {
                static METER_FRAME: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                // Not an HDR10 frame: the meter reads 8-bit code values, and the HDR path's SDR picture divides by
                // the reference white instead.
                if !holding
                    && !pq10
                    && !crate::resident_frame::active(device.handle())
                    && METER_FRAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed).is_multiple_of(8)
                {
                    let frame: &[u8] = if zero_copy {
                        // Zero-copy leaves `original_scratch` empty; the same frame is in the proxy
                        // region. SAFETY: the capture that wrote it was just seen complete (its fence,
                        // host-coherent memory), no request is out yet, and the model server only ever
                        // reads this region.
                        shm.proxy_region(SLOT).map_or(&[], |(ptr, capacity)| unsafe { std::slice::from_raw_parts(ptr, capacity.min(frame_bytes as usize)) })
                    } else {
                        original_scratch
                    };
                    if let Some(white) = meter_white(frame, width, height, compose_bgr_order(&encode_push)) {
                        shm.publish_measured_white(white);
                    }
                }
            }
            let t_metered = std::time::Instant::now();
            crate::resident_frame::set_busy(device.handle(), true);
            if !answer_region_free(gpu_compose, device) || !shm.begin_async_request(SLOT) {
                crate::resident_frame::set_busy(device.handle(), false);
                shm.publish_frame_timing(pipeline_start.elapsed(), false);
                return None;
            }
            inflight[SLOT.index()].dims = Some((width, height, proxy_format));
            inflight[SLOT.index()].proxy_dims = (sent_w != width || sent_h != height).then_some((sent_w, sent_h));
            let server_ms = loop {
                match shm.poll_async_request(SLOT) {
                    Some(true) => {
                        // Only this frame's own answer: the model server echoes the raster it answered.
                        // A mismatch is someone else's (or a stale) answer; present untouched. No echo
                        // at all is a model server from before 0.1.81, which is trusted as before.
                        if shm.answered_dims().is_some_and(|d| d != (sent_w, sent_h)) {
                            shm.publish_frame_timing(pipeline_start.elapsed(), false);
                            return untouched(reason::NO_ANSWER);
                        }
                        // An HDR10 frame the model was not run on comes back as its own raw words (the model
                        // server's echo), which are no SDR answer: never composed.
                        if (pq10 || crate::resident_frame::active(device.handle())) && !shm.answer_evaluated(SLOT) {
                            shm.publish_frame_timing(pipeline_start.elapsed(), false);
                            return untouched(reason::NO_ANSWER);
                        }
                        inflight[SLOT.index()].last_evaluated = shm.answer_evaluated(SLOT);
                        // Published before the answer, so it is this answer's.
                        break shm.server_stage_ms();
                    }
                    Some(false) if std::time::Instant::now() < deadline => std::thread::sleep(std::time::Duration::from_micros(100)),
                    // Out of time, or the model server is gone: this frame goes out untouched.
                    // Deliberately no breadcrumb dump here, unlike the bounded fence
                    // waits: a slow/warming-up/restarting model server routinely exceeds
                    // `SYNC_BUDGET` (see this function's own comment above), so this
                    // path is expected and already explained -- dumping on every
                    // occurrence would spam the log instead of flagging something
                    // unusual, which is what `breadcrumbs` exists for.
                    _ => {
                        shm.publish_frame_timing(pipeline_start.elapsed(), false);
                        return untouched(reason::NO_ANSWER);
                    }
                }
            };
            let t_answered = std::time::Instant::now();
            let answer_bytes = (u64::from(sent_w) * u64::from(sent_h) * bytes_per_pixel) as usize;
            if zero_copy {
                // The answer stays in the answer region and the frame in the capture target; the
                // compose copies both into its own device-local pair. An empty `last_answer` marks
                // the CPU pair invalid, so nothing can present a stale CPU answer, and
                // `raw_answer_base` is not read on this path.
                last_answer.clear();
                zc_fresh = true;
            } else {
                // Swapped rather than copied: these are full frames (15 MB at 1440p), and nothing reads
                // the scratch buffers again before the next capture refills them.
                last_answer.resize(answer_bytes, 0);
                shm.read_answer(SLOT, last_answer);
                std::mem::swap(raw_answer_base, original_scratch);
            }
            *last_answer_dims = (sent_w, sent_h);
            *last_answer_encoded = encoded;
            compose_small_proxy = (sent_w, sent_h) != (width, height) && model_scratch.len() >= answer_bytes;
            // The small proxy is kept with the answer it was shown for, as `raw_answer_base` keeps
            // the frame: `model_scratch` is overwritten by every later capture, including ones whose
            // request then fails, and a carried present composes this answer against its proxy.
            let answer_proxy = &mut inflight[SLOT.index()].answer_proxy;
            if compose_small_proxy {
                std::mem::swap(answer_proxy, model_scratch);
            } else {
                answer_proxy.clear();
            }
            compose_held = settings.hold_frame;
            let capture_total = t_captured - t_start;
            SYNC_TIMING.with(|t| {
                t.set(Some(SyncTiming {
                    capture_wait: capture_total.saturating_sub(copy_out),
                    copy_out,
                    meter: t_metered - t_captured,
                    wait_answer: t_answered - t_metered,
                    server: std::time::Duration::try_from_secs_f32(server_ms / 1000.0).unwrap_or_default(),
                    zero_copy,
                }))
            });
        }
        if carry {
            let answer_bytes = (u64::from(last_answer_dims.0) * u64::from(last_answer_dims.1) * bytes_per_pixel) as usize;
            compose_small_proxy = *last_answer_dims != (width, height) && inflight[SLOT.index()].answer_proxy.len() >= answer_bytes;
        } else {
            // A new answer: the composition uploads it (a carried one is already on the GPU).
            *raw_answer_generation = raw_answer_generation.wrapping_add(1).max(1);
        }
    }

    // After a zero-copy present the answer exists only on the GPU (see `zc_fresh`).
    let answer_on_gpu = zc_fresh || gpu_compose.as_ref().is_some_and(|gpu| gpu.holds_generation(*raw_answer_generation));
    if last_answer.is_empty() && !answer_on_gpu {
        return None;
    }
    // Which composition formula the answer below is eligible for: mode 2 (the
    // encoded-proxy ratio transfer) only when the capture leg really did encode the
    // proxy this answer came from, mode 1 otherwise. See `compose.comp`. Recorded with the
    // answer when its request was sent, not read from whatever the pipeline holds now.
    let proxy_encoded = *last_answer_encoded;
    // Cache each model server answer in device-local memory once, then copy that cached
    // frame to every presented swapchain image.  The prior path re-uploaded two 4K
    // CPU buffers and ran the compose shader on every present, which made the counter
    // read in the 50s while frame pacing felt like the teens.  This leaves only one
    // device-local transfer on ordinary presents and preserves the no-flicker held
    // answer policy.
    if gpu_compose.is_none() {
        *gpu_compose = crate::composition::gpu::GpuCompose::new(device, queue_family);
    }
    if let Some(gpu) = gpu_compose {
        let inputs = if answer_on_gpu {
            crate::composition::gpu::ComposeInputs::Gpu { fresh: zc_fresh }
        } else {
            crate::composition::gpu::ComposeInputs::Cpu {
                base: raw_answer_base,
                answer: last_answer,
                proxy_small: compose_small_proxy.then_some(inflight[Slot::Primary.index()].answer_proxy.as_slice()),
                held_original: compose_held.then_some(raw_answer_base.as_slice()),
            }
        };
        gpu.set_capture_srgb(scratch_source.srgb);
        let sem = gpu.present_temporal_delta_async(
            device,
            instance,
            physical_device,
            queue,
            width,
            height,
            last_answer_dims.0,
            last_answer_dims.1,
            inputs,
            *raw_answer_generation,
            bgr_order,
            image,
            crate::composition::gpu::ComposeParams {
                colour_strength: settings.colour_strength,
                transfer_strength: settings.transfer_strength,
                max_ratio: settings.max_ratio,
                // The guard exists for the pipelined mode's late answers; in the synchronous mode
                // the answer always matches the frame, and against a scaled-up proxy the guard
                // would read the enlargement's blur as motion.
                ghost_guard: if pipelined_present() || carried_answer { settings.ghost_guard } else { 0.0 },
                transfer: settings.transfer,
                model_small: false,
                white_point: settings.white_point,
                compare: settings.compare,
                colour_trust: settings.colour_trust,
                ratio_smooth: settings.ratio_smooth,
                debug_view: settings.debug_view,
                debug_scale: settings.debug_scale,
                proxy_encoded,
                reversible_mode: settings.reversible_mode,
                pq10: crate::hdr_present::Transfer::for_format(proxy_format),
            },
        );
        // Whatever the compose call read back from the slot it reused, published even when this
        // compose itself was refused.
        if let Some(ms) = gpu.take_compose_gpu_ms() {
            shm.publish_compose_gpu_ms(ms);
            // The reading is the reused slot's last compose: with the two slots alternating at a model interval of 2,
            // a carried frame's slot last composed a carried frame.
            if let Some(line) = compose_cost_line(carried_answer, ms) {
                crate::log!("{line}");
            }
        }
        if let Some(sem) = sem {
            if let Some(t) = SYNC_TIMING.with(|t| t.take()) {
                static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n % 300 == 5 {
                    let total = pipeline_start.elapsed();
                    // `gpu_capture`/`gpu_compose` are the latest published timestamp readings
                    // (`crate::gpu_timer`), not means: each lags its own submission by a capture
                    // or a compose, and is 0.00 until the first reading (or on a queue that
                    // cannot time). `capture_gpu` is the CPU-observed submit-to-completion time.
                    let (gpu_capture_ms, gpu_compose_ms) = shm.published_gpu_ms();
                    crate::log!(
                        "[sync] {width}x{height}{}: total={total:.1?} capture_gpu={:.1?} copy_out={:.1?} meter={:.1?} wait_answer={:.1?} server={:.1?} rest(readback+compose)={:.1?} zc={} gpu_capture={gpu_capture_ms:.2}ms gpu_compose={gpu_compose_ms:.2}ms",
                        if neural_forge_protocol::enums::proxy_format::is_pq10(proxy_format) {
                            " HDR10"
                        } else if pq10 {
                            " 10-bit SDR"
                        } else {
                            ""
                        },
                        t.capture_wait,
                        t.copy_out,
                        t.meter,
                        t.wait_answer,
                        t.server,
                        total.saturating_sub(t.capture_wait + t.copy_out + t.meter + t.wait_answer),
                        t.zero_copy,
                    );
                    crate::logging::flush();
                }
            }
            shm.publish_frame_timing(pipeline_start.elapsed(), true);
            MODEL_SHOWN.with(|m| m.set(inflight[Slot::Primary.index()].last_evaluated));
            return Some(sem);
        }
    }
    // The GPU compose refused this frame, or none could be built for this device: it goes out
    // untouched. A CPU write-back of the raw answer here would present it uncomposed.
    untouched(reason::NOT_COMPOSED)
}

/// Records "copy `image` (in `initial_layout`) into `buffer`, restore `initial_layout`"
/// into `cmd` -- reset, begin, both barriers, the copy, end. Does not submit or wait;
/// [`submit_pipeline_capture`] (the only caller now that the old fully-synchronous
/// single-shot capture path is gone -- see `docs/ASYNC_CAPTURE_DESIGN.md`) does that
/// itself, deliberately without waiting. Pulled out on its own so a future second
/// caller shares the exact same recorded commands rather than a copy that could
/// drift apart -- not, today, because there already is one.
/// `model`, when `Some((scratch_image, scratch_buffer, model_width, model_height))`,
/// additionally blits `image` (already in its read layout for the main copy below)
/// down into `scratch_image` at `(model_width, model_height)` -- `VK_FILTER_LINEAR`, a
/// hardware resize unit, not the CPU resample `working_scale` originally tried and
/// measured too slow for this thread (see `ModelScratch`'s own doc comment) -- then
/// copies `scratch_image` into `scratch_buffer`. That buffer's bytes become the SHM
/// proxy in place of `buffer`'s full-resolution ones; `buffer` is still always filled
/// at `(width, height)` exactly as before `working_scale` existed, since the
/// compositor's motion-mask reference must stay full-resolution.
///
/// `extra_dst`, when `Some`, receives a second copy of `image` at `(width, height)`: the
/// zero-copy compose's device-local capture target (see `composition::gpu::GpuCompose`'s
/// `zero_copy_capture_target`), which the compose that follows reads as the answer's base
/// instead of a CPU copy of the frame.
///
/// `timer`, when `Some`, brackets the work with the slot's GPU timestamp pair (see
/// [`crate::gpu_timer`]): the start right after the opening layout barrier, the end after the
/// closing one. The caller marks the timer submitted only once the submission succeeds.
#[allow(clippy::too_many_arguments)]
fn record_capture_commands(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    initial_layout: vk::ImageLayout,
    buffer: vk::Buffer,
    extra_dst: Option<vk::Buffer>,
    width: u32,
    height: u32,
    model: Option<(vk::Image, vk::Buffer, u32, u32)>,
    encode: Option<(&crate::composition::encode_pass::EncodePass, vk::DescriptorSet, crate::composition::encode_pass::EncodePush)>,
    timer: Option<&crate::gpu_timer::GpuTimer>,
    resident_model: bool,
) -> bool {
    // SAFETY: `cmd` was allocated from a pool created with `RESET_COMMAND_BUFFER`.
    if unsafe { device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()) }.is_err() {
        return false;
    }
    let begin_info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: `cmd` was just reset above.
    if unsafe { device.begin_command_buffer(cmd, &begin_info) }.is_err() {
        return false;
    }
    // The layout `image` is read in. A render-tap source is only ever captured while its
    // tracked layout is GENERAL, in which copies and blits may read it directly: it is read
    // there, with a plain dependency and no layout transition at all, so the game's own image
    // never has its layout rewritten by the layer -- even if the tracked layout were stale (a
    // render pass's implicit transition is not tracked), nothing is transitioned from it.
    // A swapchain image is presented in PRESENT_SRC_KHR, which a copy cannot read, so it goes
    // to TRANSFER_SRC_OPTIMAL and back.
    let read_layout = if initial_layout == vk::ImageLayout::GENERAL { vk::ImageLayout::GENERAL } else { vk::ImageLayout::TRANSFER_SRC_OPTIMAL };
    let to_transfer_src = barrier(image, initial_layout, read_layout, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_READ);
    // SAFETY: `cmd` is in the recording state; `image` is the caller's own, currently
    // `initial_layout` per every caller's own contract on the image it passes in.
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_transfer_src],
        );
    }
    if let Some(timer) = timer {
        // SAFETY: `cmd` is recording, outside any render pass, on the queue family the slot (and
        // its timer) was built for; the slot's previous submission was seen complete before
        // this re-record. Started here, after the barrier that waits for the queue's earlier
        // work, so the span is the capture's own (see `crate::gpu_timer`).
        unsafe { timer.record_start(device, cmd) };
    }
    let region = vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(0).base_array_layer(0).layer_count(1))
        .image_offset(vk::Offset3D::default())
        .image_extent(vk::Extent3D { width, height, depth: 1 });
    // SAFETY: `image` is in `read_layout` after the barrier above; `buffer` is sized to
    // at least `width*height*bytes_per_pixel` by whichever caller built it.
    unsafe {
        if !resident_model {
            device.cmd_copy_image_to_buffer(cmd, image, read_layout, buffer, &[region]);
        }
    }
    if let Some(extra_dst) = extra_dst {
        // Same source, same region, into device-local memory. The barrier after it is what a
        // later submission's read of this buffer needs: a pipeline barrier's second scope runs
        // on through every later command on the queue, so the compose that consumes this
        // capture sees the write without a barrier of its own (the same pattern as
        // `composition::gpu`'s cached buffer).
        let extra_ready = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(extra_dst)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        // SAFETY: `image` is still in `read_layout`; `extra_dst` is sized for at least
        // `width*height*4` bytes by whoever handed it over.
        unsafe {
            device.cmd_copy_image_to_buffer(cmd, image, read_layout, extra_dst, &[region]);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[extra_ready],
                &[],
            );
        }
    }
    if let Some((scratch_image, scratch_buffer, model_width, model_height)) = model {
        // `image` is still in `read_layout` from the copy above -- read from it
        // again for the blit, same source, no extra barrier needed on this side.
        // `scratch_image` starts from `UNDEFINED` every call: a blit fully overwrites
        // the whole image, so there is never any prior content worth preserving, and
        // `UNDEFINED` as `oldLayout` is valid regardless of the image's actual current
        // layout (the exact property that lets this skip tracking it across frames).
        let scratch_to_dst = barrier(
            scratch_image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::AccessFlags::empty(),
            vk::AccessFlags::TRANSFER_WRITE,
        );
        // SAFETY: `cmd` is recording; `scratch_image` is this slot's own, not aliased.
        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[scratch_to_dst],
            )
        };
        let blit = vk::ImageBlit::default()
            .src_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(0).base_array_layer(0).layer_count(1))
            .src_offsets([vk::Offset3D::default(), vk::Offset3D { x: width as i32, y: height as i32, z: 1 }])
            .dst_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(0).base_array_layer(0).layer_count(1))
            .dst_offsets([vk::Offset3D::default(), vk::Offset3D { x: model_width as i32, y: model_height as i32, z: 1 }]);
        // SAFETY: `image` is in `read_layout`; `scratch_image` was just
        // transitioned to `TRANSFER_DST_OPTIMAL`; both are 2D, single-mip, single-layer.
        unsafe { device.cmd_blit_image(cmd, image, read_layout, scratch_image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[blit], vk::Filter::LINEAR) };
        // The encode, in place over the scratch the blit just filled and before the
        // download below reads it -- this is leg 1's `ENCODE` step, and it is the whole
        // reason the proxy the model sees is not a bit-identical copy of the frame any
        // more (see `composition::encode`'s module doc comment).
        //
        // `GENERAL` is the only layout a storage image may be written through, so the
        // scratch goes `TRANSFER_DST -> GENERAL` for the dispatch and `GENERAL ->
        // TRANSFER_SRC` for the copy, rather than straight from one transfer layout to
        // the other. Both barriers carry the real stage/access pair for the direction
        // they guard, so the dispatch cannot start before the blit's writes are visible
        // and the copy cannot start before the dispatch's are.
        if let Some((pass, set, push)) = encode {
            let to_general = barrier(
                scratch_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            );
            // SAFETY: `cmd` is recording; `scratch_image` was just written by the blit
            // and is this slot's own, not aliased.
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_general],
                );
            }
            // SAFETY: `cmd` is recording; `set` was allocated by this same `pass` and
            // points at exactly this `scratch_image`, whose extent is
            // `model_width`x`model_height`.
            unsafe { pass.record(device, cmd, set, model_width, model_height, push) };
            let to_src = barrier(
                scratch_image,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
            );
            // SAFETY: `cmd` is recording; the dispatch above wrote `scratch_image`.
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[to_src],
                );
            }
        } else {
            let scratch_to_src = barrier(
                scratch_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
            );
            // SAFETY: `cmd` is recording; `scratch_image` was just written by the blit above.
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[scratch_to_src],
                )
            };
        }
        let scratch_region = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(0).base_array_layer(0).layer_count(1))
            .image_offset(vk::Offset3D::default())
            .image_extent(vk::Extent3D { width: model_width, height: model_height, depth: 1 });
        // SAFETY: `scratch_image` is `TRANSFER_SRC_OPTIMAL`; `scratch_buffer` was sized
        // for exactly `model_width*model_height*4` bytes by `build_model_scratch`.
        unsafe { device.cmd_copy_image_to_buffer(cmd, scratch_image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, scratch_buffer, &[scratch_region]) };
    }
    if resident_model {
        let (_, scratch_buffer, w, h) = model.expect("resident resize has a scratch");
        // Both destinations may have been filled at the full frame size above.
        // Replace their prefix with the very same encoded small proxy used by
        // the host path. The model and compose never read the remaining bytes.
        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)],
                &[],
                &[],
            );
            let copy = [vk::BufferCopy::default().size(u64::from(w) * u64::from(h) * 4)];
            device.cmd_copy_buffer(cmd, scratch_buffer, buffer, &copy);
            // At full size the compositor needs the original frame, already
            // copied above. Replacing it with the encoded proxy would encode
            // that proxy a second time in mode 2's ratio comparison.
            if let Some(target) = extra_dst.filter(|_| (w, h) != (width, height)) {
                device.cmd_copy_buffer(cmd, scratch_buffer, target, &copy);
            }
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ)],
                &[],
                &[],
            );
        }
    }
    // Restore `image` to exactly the layout this function found it in -- nothing is
    // guaranteed to touch `image` again this same frame, so leaving it in
    // `TRANSFER_DST_OPTIMAL` (a layout only valid mid-way through an image<->buffer
    // round trip) would be a real bug the moment the real present call, or the game's
    // own next use of a render-tap source, ran against it instead.
    let to_present = barrier(image, read_layout, initial_layout, vk::AccessFlags::TRANSFER_READ, vk::AccessFlags::empty());
    // The CPU reads `buffer` (the staging buffer, or the imported proxy region) and the model
    // scratch's buffer once the fence signals. A fence signal makes nothing available to the host
    // by itself: the copies' writes are made available to host reads here.
    let to_host = |buffer: vk::Buffer| {
        vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE)
    };
    let host_reads = [to_host(buffer), to_host(model.map_or(buffer, |(_, scratch_buffer, ..)| scratch_buffer))];
    let host_reads = &host_reads[..if model.is_some() { 2 } else { 1 }];
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_present],
        );
        device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[], host_reads, &[]);
    }
    if let Some(timer) = timer {
        // SAFETY: as for `record_start` above, which was recorded into this same `cmd`.
        unsafe { timer.record_end(device, cmd) };
    }
    unsafe { device.end_command_buffer(cmd) }.is_ok()
}

/// Phase 2 (`docs/ASYNC_CAPTURE_DESIGN.md`): two [`CaptureBuffer`] slots so a new capture
/// submission never has to wait on the previous one's fence first. `run` only ever
/// calls [`poll_pipeline_capture`] (non-blocking: did an earlier submission finish?)
/// and [`submit_pipeline_capture`] (non-blocking: start a new one if a slot is free)
/// against this -- no queue wait, no fence wait, on the per-present path. The one
/// place this module *does* block on a pipeline fence is [`ensure_pipeline`]'s resize
/// path, which is not on that path.
pub struct CapturePipeline {
    queue_family: u32,
    slots: [PipelineSlot; 2],
    /// The proxy encode's pipeline (see [`crate::composition::encode_pass`]), built
    /// once on first use and shared by both slots -- each slot owns only its own
    /// descriptor set, allocated from this pass's pool. `None` means the encode is
    /// unavailable on this device, in which case every proxy crosses to the model server
    /// unencoded exactly as it did before the encode existed.
    encode: Option<crate::composition::encode_pass::EncodePass>,
}

struct PipelineSlot {
    buf: CaptureBuffer,
    /// `working_scale`'s scratch (see [`ModelScratch`]), built and resized lazily by
    /// [`submit_pipeline_capture`] -- `None` until the first scaled request, same
    /// "only pay for what's used" discipline as everything else lazy in this module.
    model: Option<ModelScratch>,
    /// `Some((width, height, proxy_format, model_dims))` for a submission whose fence
    /// has not yet been confirmed signaled by [`poll_pipeline_capture`]; `model_dims`
    /// is `Some((model_width, model_height))` exactly when that submission also
    /// recorded a scaled blit into `model`. Nothing may reset or reuse
    /// `buf.cmd`/`buf.buffer`/`buf.memory`/`model` while this is `Some` -- the exact
    /// invariant whose violation caused the 2026-09-12 UB regression documented in
    /// this project's history (`docs/history/development-before-neuralforge.md`).
    pending: Option<PendingCapture>,
    /// This slot's GPU timestamp pair (see [`crate::gpu_timer`]), `None` when the queue family
    /// cannot write timestamps. Read by [`poll_pipeline_capture`] when it sees the fence
    /// signalled; built and destroyed with `buf`.
    timer: Option<crate::gpu_timer::GpuTimer>,
}

/// A submitted pipeline capture: `(width, height, proxy_format, model_dims, submitted_at)`.
type PendingCapture = (u32, u32, u32, Option<(u32, u32)>, std::time::Instant);

/// A completed pipeline capture's own `(width, height, proxy_format, submitted_at)`.
type CompletedCapture = (u32, u32, u32, std::time::Instant);

/// Builds both slots if `existing` is `None`; rebuilds both (same capacity/queue-
/// family-change trigger as [`ensure`]) if either is undersized or the queue family
/// changed. Unlike [`ensure`], a slot reaching this function may legitimately still
/// be `pending` -- draining it is this function's job, not a precondition callers
/// have to uphold, since the entire point of the pipeline is that callers never wait
/// on a pending slot themselves.
fn ensure_pipeline(
    existing: &mut Option<CapturePipeline>,
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue_family: u32,
    bytes: vk::DeviceSize,
) -> bool {
    if let Some(p) = existing.as_ref() {
        if p.queue_family == queue_family && p.slots.iter().all(|s| s.buf.capacity >= bytes) {
            return true;
        }
    } else {
        return build_pipeline(existing, device, instance, physical_device, queue_family, bytes);
    }
    // A rebuild is needed (capacity grew or the queue family changed -- the same two
    // triggers `ensure` already has). Resize/teardown is rare and not latency
    // sensitive, so this is one of the places in the pipeline that takes a real,
    // blocking wait -- never on the steady-state per-frame path. Bounded rather than
    // truly unbounded: see `crate::FENCE_WAIT_TIMEOUT`.
    let p = existing.as_ref().expect("checked above");
    for slot in &p.slots {
        if slot.pending.is_some() {
            // SAFETY: `slot.buf.fence` is this slot's own fence; waiting for it here,
            // before any destroy below touches the resources it guards, is exactly
            // what makes that destroy sound -- the "drain before rebuilding on a live
            // device" this pipeline's own design doc calls for.
            let wait = unsafe { device.wait_for_fences(&[slot.buf.fence], true, crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64) };
            if crate::note_fence_wait(device.handle(), wait, "capture::ensure_pipeline rebuild drain").is_err() {
                // A real device error, or the bounded wait above finally timed out.
                // Either way, leave the existing pipeline exactly as it was rather
                // than guess it's safe to destroy -- next frame's `ensure_pipeline`
                // call tries again.
                return false;
            }
        }
    }
    let p = existing.take().expect("checked above");
    for slot in &p.slots {
        // SAFETY: every slot's fence was just confirmed signaled above -- that same
        // fence also guards any blit/copy/dispatch this slot's `model` scratch was
        // involved in, since all of them are recorded into and submitted on the same
        // command buffer.
        unsafe {
            slot.buf.destroy(device);
            if let Some(model) = &slot.model {
                model.destroy(device, p.encode.as_ref());
            }
            if let Some(timer) = &slot.timer {
                timer.destroy(device);
            }
        }
    }
    // After every set allocated from it has been freed above.
    // SAFETY: same fence reasoning as the slots themselves.
    if let Some(pass) = &p.encode {
        unsafe { pass.destroy(device) };
    }
    build_pipeline(existing, device, instance, physical_device, queue_family, bytes)
}

fn build_pipeline(
    existing: &mut Option<CapturePipeline>,
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue_family: u32,
    bytes: vk::DeviceSize,
) -> bool {
    let Some(a) = build_capture_buffer(device, instance, physical_device, queue_family, bytes) else { return false };
    let Some(b) = build_capture_buffer(device, instance, physical_device, queue_family, bytes) else {
        // SAFETY: `a` was just built above; nothing has submitted work against it yet.
        unsafe { a.destroy(device) };
        return false;
    };
    let timer = || crate::gpu_timer::GpuTimer::new(device, instance, physical_device, queue_family);
    *existing = Some(CapturePipeline {
        queue_family,
        slots: [PipelineSlot { buf: a, model: None, pending: None, timer: timer() }, PipelineSlot { buf: b, model: None, pending: None, timer: timer() }],
        // Fail-open: `None` just means no encode, and the composition is told.
        encode: crate::composition::encode_pass::EncodePass::new(device),
    });
    true
}

/// Non-blocking: checks the given slot for a submission whose fence has actually
/// signaled (`vkGetFenceStatus`, never `vkWaitForFences`) and, if so, copies its bytes
/// into `out` (and, if this submission also requested a scaled proxy, into
/// `out_model` too) and frees the slot. Returns `(full_res_dims, model_dims)`:
/// `full_res_dims` is `Some((width, height, proxy_format))` -- unchanged meaning from
/// before `working_scale` existed, the caller's full-resolution-capture-completed
/// signal -- and `model_dims`, independent of it, is `Some((model_width,
/// model_height))` exactly when `out_model` was actually populated this call. `None`
/// for `full_res_dims` (both left untouched) if nothing is signaled yet, or if this
/// slot's fence reported a real error (left `pending` forever rather than guessed
/// safe to reuse).
///
/// Indexed by `slot`, not pooled: protocol v3 (`docs/PROTOCOL_V3_DESIGN.md`) dedicates
/// `pipeline.slots[0]` to wire slot 0's captures and `pipeline.slots[1]` to wire slot
/// 1's, one-to-one, rather than handing either wire slot whichever GPU buffer happens
/// to be free. That mapping is sound precisely because a caller only ever submits a
/// new capture into `pipeline.slots[slot.index()]` when wire slot `slot` itself has no
/// request outstanding (see `run`'s own orchestration) -- by the time that's true,
/// any earlier capture headed for this same wire slot has already been polled out
/// and sent, so this GPU slot is free too, not just "some" slot in a shared pool.
fn poll_pipeline_capture(
    pipeline: &mut CapturePipeline,
    slot: Slot,
    device: &ash::Device,
    out: &mut Vec<u8>,
    out_model: &mut Vec<u8>,
) -> (Option<CompletedCapture>, Option<(u32, u32)>) {
    let slot = &mut pipeline.slots[slot.index()];
    let Some((width, height, proxy_format, model_dims, submitted)) = slot.pending else { return (None, None) };
    // SAFETY: `slot.buf.fence` belongs to this slot; a status query never touches
    // command-buffer/buffer/memory state, so it's sound to call regardless of
    // whether the submission this fence guards has actually completed yet. The same
    // fence guards `slot.model`'s blit/copy too (recorded into and submitted on the
    // same command buffer), so one status query covers both.
    match crate::note_vk(device.handle(), unsafe { device.get_fence_status(slot.buf.fence) }) {
        Ok(true) => {
            let bytes_per_pixel = neural_forge_protocol::enums::proxy_format::bytes_per_pixel(proxy_format) as u64;
            let frame_bytes = (u64::from(width) * u64::from(height) * bytes_per_pixel) as usize;
            // SAFETY: `slot.buf.ptr` is a live host-coherent mapping of at least
            // `frame_bytes` bytes (`submit_pipeline_capture` only ever submits
            // into a slot `build_capture_buffer` already sized for this exact
            // `frame_bytes`); the fence just confirmed signaled means the GPU's
            // writes are visible to the CPU with no explicit flush/invalidate
            // needed (host-coherent memory, same as every other read of a
            // `CaptureBuffer::ptr` in this module).
            let captured = unsafe { std::slice::from_raw_parts(slot.buf.ptr, frame_bytes) };
            out.clear();
            out.extend_from_slice(captured);
            let model_result = match (model_dims, slot.model.as_ref()) {
                (Some((mw, mh)), Some(m)) if m.width == mw && m.height == mh => {
                    let model_bytes = (mw as usize) * (mh as usize) * 4;
                    if (m.capacity as usize) >= model_bytes {
                        // SAFETY: same reasoning as `captured` above -- `m.ptr` is a
                        // live host-coherent mapping of at least `model_bytes`
                        // (`build_model_scratch` sizes it to exactly `width*height*4`),
                        // and the fence just confirmed signaled covers this write too.
                        let model_captured = unsafe { std::slice::from_raw_parts(m.ptr, model_bytes) };
                        out_model.clear();
                        out_model.extend_from_slice(model_captured);
                        Some((mw, mh))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            slot.pending = None;
            if let Some(timer) = slot.timer.as_mut() {
                // The fence just confirmed signalled covers the timestamp writes too.
                timer.read_if_pending(device);
            }
            (Some((width, height, proxy_format, submitted)), model_result)
        }
        Ok(false) => (None, None), // still in flight -- leave `pending`, check again next call
        Err(_) => (None, None),    // real device error -- leave `pending`; never guess reuse is safe
    }
}

/// Non-blocking: records and submits a new capture into the given slot, if it's free
/// (`pending: None`). `false` (no new capture this frame) if it's still pending or
/// recording/submission itself failed -- the caller already treats that as "skip
/// capture this frame", the same fail-open discipline as every other path in this
/// module. Never waits, never touches a slot that is still `pending`. See
/// [`poll_pipeline_capture`]'s own doc comment for why an indexed, dedicated slot per
/// wire slot is sound (not a free-pool search like this function had before v3).
/// `model`, when `Some((model_width, model_height, format))`, additionally builds (or
/// resizes) this slot's [`ModelScratch`] and records the scaled blit into the same
/// command buffer -- see that type's own doc comment. A scratch build/resize failure
/// is not fatal to the capture itself: this function still records and submits the
/// full-resolution capture exactly as it would with `model: None`, just without the
/// scaled proxy this one frame (the caller's own fallback, described on
/// [`poll_or_submit_capture`], sends the full-resolution proxy instead).
#[allow(clippy::too_many_arguments)]
fn submit_pipeline_capture(
    pipeline: &mut CapturePipeline,
    slot: Slot,
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue: vk::Queue,
    image: vk::Image,
    initial_layout: vk::ImageLayout,
    width: u32,
    height: u32,
    proxy_format: u32,
    model: Option<(u32, u32, vk::Format, bool)>,
    encode_push: crate::composition::encode_pass::EncodePush,
) -> bool {
    // Split borrow: the slot is taken mutably while `encode` is read immutably, and
    // they are disjoint fields of the same struct.
    let CapturePipeline { slots, encode, .. } = pipeline;
    let encode = encode.as_ref();
    let slot = &mut slots[slot.index()];
    if slot.pending.is_some() {
        return false;
    }
    let model_dims = if let Some((model_width, model_height, format, extended_usage)) = model {
        let needs_rebuild = slot.model.as_ref().is_none_or(|m| (m.width, m.height, m.format) != (model_width, model_height, format));
        if needs_rebuild {
            if let Some(old) = slot.model.take() {
                // SAFETY: `slot.pending` is `None` here (checked above) -- this slot's
                // previous submission, if any, already had its fence confirmed
                // signaled by `poll_pipeline_capture` before `pending` was cleared, so
                // nothing submitted against the old scratch can still be in flight.
                unsafe { old.destroy(device, encode) };
            }
            slot.model = build_model_scratch(device, instance, physical_device, model_width, model_height, format, extended_usage, encode, true);
        }
        slot.model.as_ref().map(|m| (m.image, m.buffer, model_width, model_height))
    } else {
        None
    };
    // The encode runs only when this submission actually has a scratch with a set on
    // it; `encode_dispatch` is `None` otherwise and the proxy crosses unencoded.
    let encode_dispatch =
        slot.model.as_ref().filter(|_| model_dims.is_some()).and_then(|m| m.encode_set.map(|set| (set, encode.expect("a set only exists when the pass does"))));
    if !record_capture_commands(
        device,
        slot.buf.cmd,
        image,
        initial_layout,
        slot.buf.buffer,
        None,
        width,
        height,
        model_dims,
        encode_dispatch.map(|(set, pass)| (pass, set, encode_push)),
        slot.timer.as_ref(),
        false,
    ) {
        return false;
    }
    // SAFETY: `slot.buf.fence` is `pending: None` here -- either never used yet
    // (starts signaled, see `build_capture_buffer`) or its previous signal was
    // already confirmed and consumed by `poll_pipeline_capture` -- so resetting it
    // now cannot race an in-flight wait on it.
    if unsafe { device.reset_fences(&[slot.buf.fence]) }.is_err() {
        return false;
    }
    let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&slot.buf.cmd));
    // SAFETY: `slot.buf.cmd` was just recorded and ended by `record_capture_commands`
    // above. Deliberately not waited on here -- the entire point of this function:
    // the caller's present call returns immediately, and a later
    // `poll_pipeline_capture` call picks up the result once this fence actually
    // signals, exactly like `vkQueuePresentKHR` itself never waits on the work it
    // submits either.
    if crate::note_vk(device.handle(), unsafe { crate::shared_queue::submit(device, queue, &[submit], slot.buf.fence) }).is_err() {
        return false;
    }
    slot.pending = Some((width, height, proxy_format, model_dims.map(|(_, _, w, h)| (w, h)), std::time::Instant::now()));
    if let Some(timer) = slot.timer.as_mut() {
        timer.mark_submitted();
    }
    true
}

/// Waits for every capture the layer has submitted and not yet seen complete (the
/// pipeline's and the direct captures' pending slots). Only the layer's own fences: a
/// fence wait needs no queue synchronization, so this is legal from any hook on any
/// thread, unlike `vkDeviceWaitIdle`. Bounded by [`crate::FENCE_WAIT_TIMEOUT`]; `false`
/// if a wait failed or timed out. The slots stay pending, so the next poll consumes them
/// as usual.
pub fn wait_in_flight(pipeline: Option<&CapturePipeline>, direct: &[Option<DirectCapture>; 2], device: &ash::Device) -> bool {
    let mut fences: Vec<vk::Fence> = Vec::new();
    if let Some(p) = pipeline {
        fences.extend(p.slots.iter().filter(|s| s.pending.is_some()).map(|s| s.buf.fence));
    }
    fences.extend(direct.iter().flatten().filter(|d| d.pending.is_some()).map(|d| d.buf.fence));
    if fences.is_empty() {
        return true;
    }
    if crate::resident_frame::shared(device.handle()) && crate::shared_queue::presenting() {
        return fences.into_iter().all(|f| unsafe { device.get_fence_status(f) } == Ok(true));
    }
    // SAFETY: every fence is the layer's own and was submitted (a slot is only `pending`
    // after a successful submit), so the wait cannot hang on a never-submitted fence.
    let wait = unsafe { device.wait_for_fences(&fences, true, crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64) };
    crate::note_fence_wait(device.handle(), wait, "capture::wait_in_flight").is_ok()
}

/// One full-resolution capture of `image` (in `layout`) through the real capture pipeline,
/// waited on: its bytes. For tests outside this module that need to check what the capture
/// reads from an image.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn test_capture_once(
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue: vk::Queue,
    queue_family: u32,
    image: vk::Image,
    layout: vk::ImageLayout,
    width: u32,
    height: u32,
) -> Option<Vec<u8>> {
    let bytes = u64::from(width) * u64::from(height) * 4;
    let mut pipeline = None;
    if !ensure_pipeline(&mut pipeline, device, instance, physical_device, queue_family, bytes) {
        return None;
    }
    let p = pipeline.as_mut()?;
    let push = crate::composition::encode_pass::EncodePush { white_point: 1.0, bgr_order: 0, reversible_mode: 0 };
    let submitted = submit_pipeline_capture(
        p,
        Slot::Primary,
        device,
        instance,
        physical_device,
        queue,
        image,
        layout,
        width,
        height,
        neural_forge_protocol::enums::proxy_format::RGBA8,
        None,
        push,
    );
    // SAFETY: `queue` is the test's own; waiting for it idle completes the capture.
    unsafe { device.queue_wait_idle(queue) }.ok()?;
    let (mut out, mut model) = (Vec::new(), Vec::new());
    let (full, _) = poll_pipeline_capture(p, Slot::Primary, device, &mut out, &mut model);
    // SAFETY: the queue is idle, so nothing references the pipeline any more.
    unsafe { destroy_pipeline(pipeline, device) };
    (submitted && full.is_some()).then_some(out)
}

/// # Safety
/// Must only be called at device-destruction time, with no submitted work referencing
/// these handles still in flight -- same contract as [`destroy`].
pub unsafe fn destroy_pipeline(pipeline: Option<CapturePipeline>, device: &ash::Device) {
    if let Some(p) = pipeline {
        for slot in &p.slots {
            // SAFETY: forwarded from this function's own contract.
            unsafe {
                slot.buf.destroy(device);
                if let Some(model) = &slot.model {
                    model.destroy(device, p.encode.as_ref());
                }
                if let Some(timer) = &slot.timer {
                    timer.destroy(device);
                }
            }
        }
        // After every set allocated from it was freed by the loop above.
        // SAFETY: forwarded from this function's own contract.
        if let Some(pass) = &p.encode {
            unsafe { pass.destroy(device) };
        }
    }
}

/// Whether, and by how much, this device's driver requires host pointers imported via
/// `VK_EXT_external_memory_host` to be aligned (`VkPhysicalDeviceExternalMemoryHostPropertiesEXT::minImportedHostPointerAlignment`).
/// `None` if the query itself fails -- treated as "don't attempt import", the same
/// fail-open discipline as every other capability check in this module.
pub(crate) fn min_imported_host_pointer_alignment(instance: &ash::Instance, physical_device: vk::PhysicalDevice) -> Option<vk::DeviceSize> {
    let mut ext_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut ext_props);
    // SAFETY: `physical_device` belongs to `instance`; `props2` is a freshly built,
    // valid out-parameter with the EXT struct chained into its `pNext`.
    unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
    (ext_props.min_imported_host_pointer_alignment > 0).then_some(ext_props.min_imported_host_pointer_alignment)
}

fn exchange_alignment(device: &ash::Device, instance: &ash::Instance, physical_device: vk::PhysicalDevice) -> Option<u64> {
    if crate::resident_frame::active(device.handle()) {
        // The address is an identity, never imported or dereferenced.
        Some(1)
    } else {
        min_imported_host_pointer_alignment(instance, physical_device)
    }
}

/// The Phase 3 zero-copy capture path (`docs/EXTERNAL_MEMORY_HOST_DESIGN.md`): a single
/// [`CaptureBuffer`] whose device memory is *imported* directly from the live SHM
/// proxy region (`ShmClient::proxy_region`), so `vkCmdCopyImageToBuffer` writes
/// straight into shared memory -- no staging buffer, no CPU copy on the way there.
///
/// Deliberately one slot, not two like [`CapturePipeline`]: the imported memory *is*
/// the one shared proxy region every caller of `ShmClient::write_proxy` ultimately
/// writes to. Two of these submitted concurrently would be two unsynchronized GPU
/// writes to the exact same destination bytes -- a real write-write hazard, not just
/// wasted work -- so there is no second slot to hide capture latency behind here. The
/// tradeoff for a direct write is capping this at one in-flight capture at a time;
/// [`run`] only ever uses one of [`DirectCapture`] or [`CapturePipeline`] for a given
/// device, never both, precisely so nothing else can also be writing to the same
/// region through the other path.
pub struct DirectCapture {
    buf: CaptureBuffer,
    /// Same meaning as `PipelineSlot::pending`, for this capture's own single slot, plus the
    /// zero-copy capture target the submission also copied the frame into, if any.
    pending: Option<(u32, u32, u32, Option<vk::Buffer>, std::time::Instant)>,
    /// Same as `PipelineSlot::timer`, read by [`poll_direct_capture`].
    timer: Option<crate::gpu_timer::GpuTimer>,
    /// The queue family `buf`'s command pool serves: a capture on another family's queue rebuilds it.
    queue_family: u32,
    /// Reduced-resolution AMD capture reuses the existing resize/encode pass,
    /// with device-local scratch and no mapped frame allocation.
    model: Option<ModelScratch>,
    encode: Option<crate::composition::encode_pass::EncodePass>,
}

/// Builds (or rebuilds, on a capacity/queue-family change) the one slot
/// [`DirectCapture`] needs, importing `host_ptr`/`capacity` (the live SHM proxy
/// region) rather than allocating fresh device memory. `false` on any failure --
/// every caller already treats that as "fall back to `CapturePipeline`", never a
/// reason to stop trying on a later frame.
///
/// # Safety
/// `host_ptr` must be valid for `capacity` bytes for as long as `existing` holds
/// `Some` afterward, and nothing outside the resulting `DirectCapture`'s own command
/// buffer may write to those bytes while a capture against them is in flight.
unsafe fn ensure_direct_capture(
    existing: &mut Option<DirectCapture>,
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue_family: u32,
    host_ptr: *mut u8,
    capacity: vk::DeviceSize,
) -> bool {
    #[cfg(test)]
    if TEST_FAIL_DIRECT_SETUP.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    if let Some(d) = existing.as_ref() {
        if d.buf.capacity >= capacity
            && (d.buf.resident.is_none() || d.buf.capacity.div_ceil(65536) == capacity.div_ceil(65536))
            && d.buf.ptr == host_ptr
            && d.queue_family == queue_family
            && d.buf.resident.is_some() == crate::resident_frame::active(device.handle())
        {
            return true;
        }
        // A resize/pointer change (the mapping is only ever established once per
        // process in practice, but this mirrors `ensure_pipeline`'s own rebuild
        // discipline rather than assuming that), or a present on a queue of another
        // family than the command pool serves, needs the same drain-before-destroy
        // care: never touch a slot that might still be in flight.
        if d.pending.is_some() {
            if crate::resident_frame::shared(device.handle()) && unsafe { device.get_fence_status(d.buf.fence) } != Ok(true) {
                return false;
            }
            // SAFETY: `d.buf.fence` is this slot's own fence; waiting for it before
            // any destroy below touches the resources it guards is exactly what makes
            // that destroy sound. Bounded, like every other rebuild wait in this
            // module -- rare, not latency sensitive, but not worth risking forever
            // over: see `crate::FENCE_WAIT_TIMEOUT`.
            let wait = unsafe { device.wait_for_fences(&[d.buf.fence], true, crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64) };
            if crate::note_fence_wait(device.handle(), wait, "capture::ensure_direct_capture rebuild drain").is_err() {
                return false;
            }
        }
        let d = existing.take().expect("checked above");
        // SAFETY: the fence was just confirmed signaled above (or was never pending).
        unsafe {
            d.buf.destroy(device);
            if let Some(model) = &d.model {
                model.destroy(device, d.encode.as_ref());
            }
            if let Some(encode) = &d.encode {
                encode.destroy(device);
            }
            if let Some(timer) = &d.timer {
                timer.destroy(device);
            }
        }
    }
    // SAFETY: forwarded from this function's own contract.
    let Some(buf) = (unsafe { build_imported_capture_buffer(device, instance, physical_device, queue_family, host_ptr, capacity) }) else {
        return false;
    };
    let timer = crate::gpu_timer::GpuTimer::new(device, instance, physical_device, queue_family);
    *existing = Some(DirectCapture { buf, pending: None, timer, queue_family, model: None, encode: None });
    true
}

/// Makes `gpu_compose` one built for `queue_family`, the family of the present at hand. Its command pool
/// (and so every slot's command buffers) serves one family, and submitting them to a queue of another is
/// undefined (VUID-vkQueueSubmit-pCommandBuffers-00074). A compose built for another family is replaced by
/// a new one once its own work and the zero-copy captures (which may still be writing its capture target)
/// are drained. Its present semaphores, which presents may still wait on and which belong to no family,
/// move to the new compose. A compose not built yet is left to its first use. `false` when the drain or
/// the new compose failed: the old one is kept, and this present goes out untouched.
///
/// # Safety
/// `gpu_compose` and `direct` are `device`'s.
unsafe fn compose_for_family(
    gpu_compose: &mut Option<crate::composition::gpu::GpuCompose>,
    direct: &mut [Option<DirectCapture>; 2],
    device: &ash::Device,
    queue_family: u32,
) -> bool {
    let Some(old) = gpu_compose.as_ref().filter(|gpu| gpu.queue_family() != queue_family) else { return true };
    let was = old.queue_family();
    if !wait_in_flight(None, direct, device) || !old.wait_in_flight(device) {
        return false;
    }
    let Some(mut new) = crate::composition::gpu::GpuCompose::new(device, queue_family) else { return false };
    let mut old = gpu_compose.take().expect("checked above");
    *new.present_semaphores_mut() = std::mem::take(old.present_semaphores_mut());
    // The drained captures' bytes are in the shared region; the capture target they also wrote goes with the
    // old compose, so their completion copies them out of the region instead.
    for d in direct.iter_mut().flatten() {
        if let Some(pending) = d.pending.as_mut() {
            pending.3 = None;
        }
    }
    // SAFETY: every compose and capture that could use it was waited above, and its present semaphores moved.
    unsafe { old.destroy(device) };
    *gpu_compose = Some(new);
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
        crate::log!("[compose] presents moved to queue family {queue_family} (the compose was built for {was}): rebuilt for it");
        crate::logging::flush();
    }
    true
}

/// Non-blocking, mirrors [`poll_pipeline_capture`] -- except there is nothing to copy
/// out: a signaled fence here means the bytes are already sitting in the SHM proxy
/// region this slot's memory was imported from. Returns the completed submission's own
/// `(width, height, proxy_format, capture_target, submitted_at)`, or `None` if nothing is signaled yet (or
/// the fence reported a real error, left `pending` forever rather than guessed safe to reuse).
fn poll_direct_capture(direct: &mut DirectCapture, device: &ash::Device) -> Option<(u32, u32, u32, Option<vk::Buffer>, std::time::Instant)> {
    let dims = direct.pending?;
    // SAFETY: `direct.buf.fence` belongs to this slot; a status query never touches
    // command-buffer/buffer/memory state, so it's sound regardless of whether the
    // submission this fence guards has actually completed yet.
    match crate::note_vk(device.handle(), unsafe { device.get_fence_status(direct.buf.fence) }) {
        Ok(true) => {
            direct.pending = None;
            if let Some(timer) = direct.timer.as_mut() {
                // The fence just confirmed signalled covers the timestamp writes too.
                timer.read_if_pending(device);
            }
            Some(dims)
        }
        Ok(false) => None,
        Err(_) => None, // real device error -- leave `pending`; never guess reuse is safe
    }
}

/// Non-blocking, mirrors [`submit_pipeline_capture`] -- records and submits a new
/// capture into the one slot, if it's free (`pending: None`). `false` if it's still
/// pending or recording/submission itself failed. `original_dst`, when `Some`, is the
/// zero-copy capture target the same submission also copies the frame into (see
/// [`record_capture_commands`]).
#[allow(clippy::too_many_arguments)]
fn submit_direct_capture(
    direct: &mut DirectCapture,
    device: &ash::Device,
    queue: vk::Queue,
    image: vk::Image,
    initial_layout: vk::ImageLayout,
    width: u32,
    height: u32,
    proxy_format: u32,
    original_dst: Option<vk::Buffer>,
    encode_push: crate::composition::encode_pass::EncodePush,
) -> bool {
    if direct.pending.is_some() {
        return false;
    }
    // `working_scale` is not wired into the dma-buf path -- see `poll_or_submit_capture`'s
    // own doc comment on why.
    if !record_capture_commands(
        device,
        direct.buf.cmd,
        image,
        initial_layout,
        direct.buf.buffer,
        original_dst,
        width,
        height,
        direct.model.as_ref().map(|m| (m.image, m.buffer, m.width, m.height)),
        direct.model.as_ref().and_then(|m| m.encode_set).map(|set| (direct.encode.as_ref().expect("set owner"), set, encode_push)),
        direct.timer.as_ref(),
        direct.model.is_some(),
    ) {
        return false;
    }
    // SAFETY: `direct.buf.fence` is `pending: None` here -- either never used yet
    // (starts signaled) or its previous signal was already confirmed and consumed by
    // `poll_direct_capture` -- so resetting it now cannot race an in-flight wait.
    if unsafe { device.reset_fences(&[direct.buf.fence]) }.is_err() {
        return false;
    }
    let mut submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&direct.buf.cmd));
    let prior = direct.buf.resident.as_ref().and_then(|b| b.take_ready());
    let waits = [prior.unwrap_or_default()];
    let stages = [vk::PipelineStageFlags::TRANSFER];
    let signals = [direct.buf.resident.as_ref().map_or(vk::Semaphore::null(), |b| b.semaphore())];
    if prior.is_some() {
        submit = submit.wait_semaphores(&waits).wait_dst_stage_mask(&stages);
    }
    let signal_resident = direct.buf.resident.is_some() && !crate::resident_frame::same_queue(device.handle());
    if signal_resident {
        submit = submit.signal_semaphores(&signals);
    }
    // SAFETY: `direct.buf.cmd` was just recorded and ended above. Deliberately not
    // waited on -- same reasoning as `submit_pipeline_capture`.
    if crate::note_vk(device.handle(), unsafe { crate::shared_queue::submit(device, queue, &[submit], direct.buf.fence) }).is_err() {
        if prior.is_some() {
            direct.buf.resident.as_ref().unwrap().signalled(true);
        }
        return false;
    }
    if let Some(buffer) = &direct.buf.resident {
        buffer.signalled(signal_resident);
    }
    direct.pending = Some((width, height, proxy_format, original_dst, std::time::Instant::now()));
    if let Some(timer) = direct.timer.as_mut() {
        timer.mark_submitted();
    }
    true
}

/// # Safety
/// Must only be called at device-destruction time, with no submitted work referencing
/// these handles still in flight -- same contract as [`destroy`]. Never unmaps or
/// otherwise touches the imported host pointer itself -- that memory belongs to
/// `ShmClient`, not this buffer, exactly like every other Vulkan-object-only destroy
/// in this module.
pub unsafe fn destroy_direct_capture(direct: Option<DirectCapture>, device: &ash::Device) {
    if let Some(d) = direct {
        // SAFETY: forwarded from this function's own contract.
        unsafe {
            d.buf.destroy(device);
            if let Some(model) = &d.model {
                model.destroy(device, d.encode.as_ref());
            }
            if let Some(encode) = &d.encode {
                encode.destroy(device);
            }
            if let Some(timer) = &d.timer {
                timer.destroy(device);
            }
        }
    }
}

/// Builds a [`CaptureBuffer`] whose device memory is *imported* from `host_ptr`
/// (`VK_EXT_external_memory_host`) rather than freshly allocated -- `ptr` in the
/// result is `host_ptr` itself, not a separate `vkMapMemory` mapping, so a capture
/// submitted against it writes straight into whatever `host_ptr` already points at.
/// `None` on any failure, exactly like [`build_capture_buffer`].
///
/// # Safety
/// `host_ptr` must be valid for `bytes` bytes and already aligned/sized to whatever
/// `min_imported_host_pointer_alignment` the caller queried -- this function does not
/// re-check either, only the driver does (at `vkAllocateMemory`, where a violation is
/// a validation error, not proactively caught here).
unsafe fn build_imported_capture_buffer(
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue_family: u32,
    host_ptr: *mut u8,
    bytes: vk::DeviceSize,
) -> Option<CaptureBuffer> {
    let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    // SAFETY: `device` is the live device this capture serves; `pool_info` is valid.
    let Ok(pool) = (unsafe { device.create_command_pool(&pool_info, None) }) else { return None };
    let alloc_info = vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
    // SAFETY: `pool` was just created above.
    let cmd = match unsafe { crate::loader_data::allocate_commands(device, &alloc_info) } {
        Ok(bufs) => bufs[0],
        Err(_) => {
            // SAFETY: `pool` owns no other resources yet.
            unsafe { device.destroy_command_pool(pool, None) };
            return None;
        }
    };
    let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
    // SAFETY: starting signaled means the first use's own poll never reports pending
    // for a fence nothing has submitted work against yet.
    let fence = match unsafe { device.create_fence(&fence_info, None) } {
        Ok(f) => f,
        Err(_) => {
            // SAFETY: `pool` owns no other resources yet; freeing it also frees `cmd`.
            unsafe { device.destroy_command_pool(pool, None) };
            return None;
        }
    };

    // SAFETY: forwarded from this function's own contract.
    let resident = crate::resident_frame::acquire(device, instance, physical_device, host_ptr, bytes);
    let resident = match resident {
        Some(Ok(buffer)) => Some(buffer),
        Some(Err(_)) => {
            unsafe {
                device.destroy_fence(fence, None);
                device.destroy_command_pool(pool, None);
            }
            return None;
        }
        None => None,
    };
    let handles = resident
        .as_ref()
        .map(|b| (b.raw, b.memory))
        .or_else(|| unsafe { import_host_buffer(device, instance, physical_device, host_ptr, bytes, vk::BufferUsageFlags::empty()) });
    let Some((buffer, memory)) = handles else {
        // SAFETY: neither `fence` nor `pool` owns any other resource yet.
        unsafe {
            device.destroy_fence(fence, None);
            device.destroy_command_pool(pool, None);
        }
        return None;
    };

    // No `vkMapMemory` here, unlike `build_capture_buffer`: `host_ptr` already *is*
    // the address this imported memory refers to -- that is the entire point of a
    // host-pointer import, and re-mapping it would be redundant at best.
    Some(CaptureBuffer { pool, cmd, fence, buffer, memory, ptr: host_ptr, capacity: bytes, resident })
}

/// Imports `bytes` of host memory at `host_ptr` (`VK_EXT_external_memory_host`) and binds it
/// to a fresh `TRANSFER_SRC|TRANSFER_DST` buffer -- the query/buffer/import sequence shared by
/// [`build_imported_capture_buffer`] (the proxy region, written by a capture) and
/// `composition::gpu::GpuCompose`'s zero-copy compose (the answer region, read by a compose).
/// `None` on any failure, leaving nothing allocated. The memory is never mapped: `host_ptr`
/// already is the CPU's view of it, and freeing the returned memory never unmaps it.
///
/// # Safety
/// `host_ptr` must be valid for `bytes` bytes for as long as the returned memory lives, and
/// already aligned/sized to `min_imported_host_pointer_alignment` -- this function does not
/// re-check either, only the driver does (at `vkAllocateMemory`, where a violation is a
/// validation error, not proactively caught here).
pub(crate) unsafe fn import_host_buffer(
    device: &ash::Device,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    host_ptr: *mut u8,
    bytes: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
) -> Option<(vk::Buffer, vk::DeviceMemory)> {
    // Imported host memory has its own compatibility query -- separate from (and not
    // necessarily the same memory-type set as) `build_capture_buffer`'s own
    // HOST_VISIBLE|HOST_COHERENT search for a fresh allocation. Resolved by hand
    // (never `vk::ExtExternalMemoryHostFn::load`, which *panics* if the function
    // doesn't resolve -- found live, on real hardware: `vkEnumerateDeviceExtensionProperties`
    // and device creation both reporting the extension present does not guarantee
    // `vkGetDeviceProcAddr` resolves every one of its functions in this layered
    // context, and this whole module's fail-open discipline requires that to be a
    // normal "don't import" outcome, not an abort).
    // SAFETY: `device` is live; `name` is a valid, NUL-terminated C string.
    let get_memory_host_pointer_properties_ext = unsafe { instance.get_device_proc_addr(device.handle(), c"vkGetMemoryHostPointerPropertiesEXT".as_ptr()) };
    let get_memory_host_pointer_properties_ext = get_memory_host_pointer_properties_ext?;
    // SAFETY: a non-null `vkGetDeviceProcAddr(device, "vkGetMemoryHostPointerPropertiesEXT")`
    // result is guaranteed by the Vulkan spec to have this exact signature.
    let get_memory_host_pointer_properties_ext: vk::PFN_vkGetMemoryHostPointerPropertiesEXT =
        unsafe { std::mem::transmute(get_memory_host_pointer_properties_ext) };
    let mut host_props = vk::MemoryHostPointerPropertiesEXT::default();
    // SAFETY: `device` is live; `host_ptr` is valid for `bytes` bytes per this
    // function's own contract.
    let query_result = unsafe {
        get_memory_host_pointer_properties_ext(device.handle(), vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT, host_ptr.cast(), &mut host_props)
    };
    if query_result != vk::Result::SUCCESS {
        return None;
    }

    // A buffer that will be bound to *imported* memory must declare that up front:
    // VUID-vkBindBufferMemory-memory-02985 requires the external handle type used at
    // import time to already be set in the buffer's own `VkExternalMemoryBufferCreateInfo`
    // at creation -- found live, on real hardware, via `VK_LAYER_VALIDATE_SYNC=1`
    // (see docs/EXTERNAL_MEMORY_HOST_DESIGN.md), not caught by the local software ICD this
    // crate's tests otherwise run against.
    let mut external_info = vk::ExternalMemoryBufferCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
    let buf_info = vk::BufferCreateInfo::default()
        .size(bytes)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut external_info);
    // SAFETY: `buf_info` is valid.
    let buffer = unsafe { device.create_buffer(&buf_info, None) }.ok()?;
    // SAFETY: `buffer` was just created and is not yet bound to memory.
    let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
    // SAFETY: `physical_device` is the device this capture serves; `instance` is its
    // owning instance.
    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
    let wanted = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    // Only a memory type both the buffer itself (`reqs`) and the imported pointer
    // (`host_props`) agree on is actually usable here.
    let compatible = reqs.memory_type_bits & host_props.memory_type_bits;
    let Some(type_index) =
        (0..mem_props.memory_type_count).find(|&i| (compatible & (1 << i)) != 0 && mem_props.memory_types[i as usize].property_flags.contains(wanted))
    else {
        // SAFETY: `buffer` has no memory bound yet.
        unsafe { device.destroy_buffer(buffer, None) };
        return None;
    };

    let mut import_info =
        vk::ImportMemoryHostPointerInfoEXT::default().handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT).host_pointer(host_ptr.cast());
    let alloc = vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(type_index).push_next(&mut import_info);
    // SAFETY: `alloc` is valid; `type_index` was just confirmed to satisfy both
    // `reqs` and `host_props` above; `host_ptr`/`bytes` satisfy this function's own
    // safety contract on alignment/size.
    let memory = match unsafe { device.allocate_memory(&alloc, None) } {
        Ok(m) => m,
        Err(_) => {
            // SAFETY: same reasoning as the branch above.
            unsafe { device.destroy_buffer(buffer, None) };
            return None;
        }
    };
    // SAFETY: `buffer`/`memory` were each just created above, sized/typed to satisfy
    // each other by construction.
    if unsafe { device.bind_buffer_memory(buffer, memory, 0) }.is_err() {
        // SAFETY: `memory` is not yet bound to anything that would make freeing it
        // unsound; `buffer` has no memory bound.
        unsafe {
            device.free_memory(memory, None);
            device.destroy_buffer(buffer, None);
        }
        return None;
    }

    Some((buffer, memory))
}

#[cfg(test)]
pub(crate) use tests::{read_back_present_src, upload_present_src};

#[cfg(test)]
mod tests {

    #[test]
    fn resident_capture_shrink_uses_the_workers_exact_allocation_key() {
        let Some((_entry, instance, physical, device, _queue, family)) = test_device() else { return };
        crate::resident_frame::enable(device.handle(), vec![family]);
        crate::resident_frame::set_active(device.handle(), true);
        let identity = std::ptr::dangling_mut::<u8>();
        let mut direct = None;
        unsafe {
            assert!(ensure_direct_capture(&mut direct, &device, &instance, physical, family, identity, 131072));
            let old = direct.as_ref().unwrap().buf.resident.as_ref().unwrap().clone();
            assert!(ensure_direct_capture(&mut direct, &device, &instance, physical, family, identity, 65536));
            let worker = crate::resident_frame::acquire(&device, &instance, physical, identity, 65536).unwrap().unwrap();
            assert!(std::sync::Arc::ptr_eq(direct.as_ref().unwrap().buf.resident.as_ref().unwrap(), &worker));
            assert!(!std::sync::Arc::ptr_eq(&old, &worker));
            destroy_direct_capture(direct.take(), &device);
            drop(old);
            drop(worker);
            crate::resident_frame::forget(device.handle());
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    /// A held frame is shown again only to a present of the same device and frame: the same size alone (another
    /// swapchain's format, or the same format's other channel order) would read its bytes as another layout.
    #[test]
    fn a_held_frame_is_dropped_for_another_format_order_or_device() {
        use neural_forge_protocol::enums::proxy_format;
        let of = HeldOf { device: <vk::Device as vk::Handle>::from_raw(1), width: 64, height: 32, proxy_format: proxy_format::BGRA8, bgr_order: true };
        let held = || Some(HeldFrame { of, original: vec![1], proxy: vec![2], sent: (64, 32), encoded: false });
        let mut h = held();
        drop_unfit_hold(&mut h, true, of);
        assert!(h.is_some(), "the same frame keeps it");
        drop_unfit_hold(&mut h, false, of);
        assert!(h.is_none(), "the hold turned off drops it");
        for other in [
            HeldOf { proxy_format: proxy_format::RGBA8, bgr_order: false, ..of },
            HeldOf { bgr_order: false, ..of },
            HeldOf { device: <vk::Device as vk::Handle>::from_raw(2), ..of },
            HeldOf { width: 65, ..of },
        ] {
            let mut h = held();
            drop_unfit_hold(&mut h, true, other);
            assert!(h.is_none(), "{other:?}");
        }
    }

    /// Every present composes (and meters) in the run's channel order, the one the swapchain's format has --
    /// the delayed paths included. They once took `proxy_format == BGRA8`, which reads false for both
    /// `A2R10G10B10` runs (HDR10's proxy is `PQ10_BGR`, SDR's `RGBA8`): `b_low` 0, red and blue swapped.
    #[test]
    fn presents_compose_in_the_runs_channel_order() {
        use crate::swapchain::{is_bgr_order, proxy_format_for};
        use ash::vk::{ColorSpaceKHR as Cs, Format as F};
        use neural_forge_protocol::enums::proxy_format;
        for (format, colour_space, blue_low) in [
            (F::A2R10G10B10_UNORM_PACK32, Cs::HDR10_ST2084_EXT, true),
            (F::A2R10G10B10_UNORM_PACK32, Cs::SRGB_NONLINEAR, true),
            (F::A2B10G10R10_UNORM_PACK32, Cs::HDR10_ST2084_EXT, false),
            (F::B8G8R8A8_UNORM, Cs::SRGB_NONLINEAR, true),
            (F::R8G8B8A8_SRGB, Cs::SRGB_NONLINEAR, false),
        ] {
            // The push as the run builds it from the device's `is_bgr_order`.
            let push = crate::composition::encode_pass::EncodePush { white_point: 1.0, bgr_order: u32::from(is_bgr_order(format)), reversible_mode: 0 };
            assert_eq!(compose_bgr_order(&push), blue_low, "{format:?} {colour_space:?}");
            if format == F::A2R10G10B10_UNORM_PACK32 {
                assert_ne!(proxy_format_for(format, colour_space), proxy_format::BGRA8, "the proxy format cannot tell this order");
            }
        }
        // And no present outside the tests derives its order from the proxy format again (`paced_present`'s compose
        // and meter once did, after the other paths had moved to `compose_bgr_order`).
        let source = include_str!("capture.rs");
        let live = &source[..source.find("#[cfg(test)]\nmod tests {").expect("the tests module")];
        assert!(!live.contains("proxy_format == neural_forge_protocol::enums::proxy_format::BGRA8"), "a present takes its channel order from the proxy format");
    }

    fn kept(parity: usize, sent: bool, dims: (u32, u32, u32)) -> DelayedRequest {
        DelayedRequest {
            dims,
            parity,
            encoded: false,
            posted: std::time::Instant::now(),
            sent,
            cpu: false,
            proxy: (dims.0, dims.1),
            white_point: 1.0,
            reversible_mode: 0,
            raw_gpu: false,
            token: 0,
        }
    }

    /// The delayed present (the model on a second GPU): the previous frame is composed with its answer, shown as it was
    /// when the answer is missing (so no frame is dropped or shown twice), dropped after a stall, and nothing when the
    /// delay starts or the size changed.
    #[test]
    fn the_delayed_present_shows_each_kept_frame_once() {
        let d = (64, 64, 0);
        let fast = std::time::Duration::from_millis(16);
        let r = kept(1, true, d);
        assert_eq!(previous_frame(None, false, false, d, fast), Previous::None);
        assert_eq!(previous_frame(Some(r), true, true, d, fast), Previous::Answer(r));
        assert_eq!(previous_frame(Some(r), false, false, d, fast), Previous::Raw(r), "a late answer: the frame as it was");
        assert_eq!(previous_frame(Some(r), true, false, d, fast), Previous::Raw(r), "an answer for another frame");
        let unsent = kept(0, false, d);
        assert_eq!(previous_frame(Some(unsent), true, true, d, fast), Previous::Raw(unsent), "a frame never sent has no answer");
        assert_eq!(previous_frame(Some(r), true, true, (32, 32, 0), fast), Previous::None, "another size: the delay starts again");
        assert_eq!(previous_frame(Some(r), true, true, d, SYNC_BUDGET + fast), Previous::Stale);
    }

    /// A frame is kept when it is sent, or when it could not be (the answer before it is still out: it is shown in its
    /// turn); a frame that could have been captured and was not is never kept, so a capture that keeps failing does not
    /// leave the stream late with no model.
    #[test]
    fn a_frame_is_kept_only_when_sent_or_unsendable() {
        assert!(keeps_frame(true, true, 5));
        assert!(keeps_frame(false, false, 5), "the answer before is still out: kept as it is");
        assert!(keeps_frame(false, true, 0), "an isolated failed capture is kept as it is (no skip, no repeat)");
        assert!(keeps_frame(false, true, UNSENT_GIVE_WAY - 2));
        assert!(!keeps_frame(false, true, UNSENT_GIVE_WAY - 1), "captures that keep failing give way");
    }

    /// An answer at the Model resolution is the frame's: compared with the size the frame was sent at, not its own.
    #[test]
    fn an_answer_fits_the_size_its_frame_was_sent_at() {
        assert!(answer_fits(Some((1024, 768)), (1024, 768), false, false), "Half of 2048x1536");
        assert!(!answer_fits(Some((2048, 1536)), (1024, 768), false, false), "another frame's answer");
        assert!(answer_fits(None, (1024, 768), false, false), "a server that echoes no size");
        assert!(!answer_fits(Some((1024, 768)), (1024, 768), true, false), "an HDR10 frame echoed, not run");
        assert!(answer_fits(Some((1024, 768)), (1024, 768), true, true));
    }

    /// The pair a frame is kept in is never the one the frame waiting to be shown is in, whatever the presents count.
    #[test]
    fn the_kept_pair_never_collides_with_the_waiting_one() {
        let d = (64, 64, 0);
        assert_eq!(next_parity(None), 0);
        for p in 0..2 {
            assert_eq!(next_parity(Some(kept(p, true, d))), 1 - p);
            assert_eq!(next_parity(Some(kept(p, false, d))), 1 - p);
        }
    }
    use super::*;
    use crate::EXTERNAL_MEMORY_HOST_EXTENSION;
    use std::ffi::CStr;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    /// The shared `composition::gpu::test_device`, which also enforces
    /// `NEURAL_FORGE_REQUIRE_VULKAN=1`.
    fn test_device() -> Option<(ash::Entry, ash::Instance, vk::PhysicalDevice, ash::Device, vk::Queue, u32)> {
        crate::composition::gpu::test_device()
    }

    /// A standalone image standing in for a real swapchain image, already in
    /// `PRESENT_SRC_KHR` -- what `run`'s own contract requires of `image` on entry,
    /// same as any image `vkQueuePresentKHR`'s own precondition hasn't been violated
    /// on.
    fn make_present_src_image(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        queue: vk::Queue,
        pool: vk::CommandPool,
        width: u32,
        height: u32,
    ) -> (vk::Image, vk::DeviceMemory) {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::STORAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { device.create_image(&info, None) }.expect("failed to create the test's own target image");
        let reqs = unsafe { device.get_image_memory_requirements(image) };
        let type_index = (0..mem_props.memory_type_count)
            .find(|&i| {
                reqs.memory_type_bits & (1 << i) != 0 && mem_props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .expect("no suitable memory type for the test's own target image");
        let memory =
            unsafe { device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(type_index), None) }.unwrap();
        unsafe { device.bind_image_memory(image, memory, 0) }.unwrap();

        let alloc_info = vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        let cmd = unsafe { device.allocate_command_buffers(&alloc_info) }.unwrap()[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
        let begin_info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            device.begin_command_buffer(cmd, &begin_info).unwrap();
            let to_present = barrier(image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::PRESENT_SRC_KHR, vk::AccessFlags::empty(), vk::AccessFlags::empty());
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_present],
            );
            device.end_command_buffer(cmd).unwrap();
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd))], fence).unwrap();
            device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            device.destroy_fence(fence, None);
            device.free_command_buffers(pool, &[cmd]);
        }
        (image, memory)
    }

    fn scratch_path(tag: &str) -> String {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
        format!(
            "{}/capture-{}-{tag}-{n}/shm.bin",
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).unwrap().join("target/test-scratch").display(),
            std::process::id()
        )
    }

    /// Same shape as `test_device`, except the device is created with
    /// `VK_EXT_external_memory_host` enabled when (and only when) the physical device
    /// actually advertises it -- `None` if there's no Vulkan loader/ICD at all, or a
    /// separate flag saying whether the extension actually ended up enabled, so
    /// `direct_capture_writes_straight_into_imported_host_memory` can skip itself
    /// cleanly on a machine (this dev sandbox's software ICD, most likely) that
    /// doesn't support it, rather than fail for a reason that has nothing to do with
    /// this crate's own code.
    fn test_device_with_external_memory_host() -> Option<(ash::Entry, ash::Instance, vk::PhysicalDevice, ash::Device, vk::Queue, u32, bool)> {
        // SAFETY: same reasoning as `test_device`.
        let entry = unsafe { ash::Entry::load() }.ok()?;
        let (instance, surface) = crate::composition::gpu::test_instance(&entry)?;
        let physical_device = *unsafe { instance.enumerate_physical_devices() }.ok()?.first()?;
        let supported = unsafe { instance.enumerate_device_extension_properties(physical_device) }.is_ok_and(|extensions| {
            extensions.iter().any(|extension| {
                let name = unsafe { CStr::from_ptr(extension.extension_name.as_ptr()) };
                name == EXTERNAL_MEMORY_HOST_EXTENSION
            })
        });
        let queue_family = 0;
        let queue_info = [vk::DeviceQueueCreateInfo::default().queue_family_index(queue_family).queue_priorities(&[1.0])];
        let extension_names = crate::composition::gpu::test_device_extensions(
            &instance,
            physical_device,
            surface,
            if supported { &[EXTERNAL_MEMORY_HOST_EXTENSION] } else { &[] },
        );
        // With sync-fd semaphores where the driver has them (only a test that notes the device as having them uses it).
        let semaphore_fd = ash::khr::external_semaphore_fd::NAME;
        let mut extension_names = extension_names;
        if unsafe { instance.enumerate_device_extension_properties(physical_device) }
            .is_ok_and(|e| e.iter().any(|x| unsafe { CStr::from_ptr(x.extension_name.as_ptr()) } == semaphore_fd))
        {
            extension_names.push(semaphore_fd.as_ptr());
        }
        let device_create_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info).enabled_extension_names(&extension_names);
        let device = unsafe { instance.create_device(physical_device, &device_create_info, None) }.ok()?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        Some((entry, instance, physical_device, device, queue, queue_family, supported))
    }

    /// Like `make_present_src_image`, but also fills the image with a known solid
    /// color before transitioning it to `PRESENT_SRC_KHR` -- `make_present_src_image`
    /// itself leaves its image's contents undefined, fine for tests that only check
    /// *that* a copy happened, not *what* it copied. This test needs the latter: the
    /// whole point is confirming the imported-memory capture lands the *right* bytes,
    /// not just *some* bytes.
    fn make_filled_present_src_image(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        queue: vk::Queue,
        pool: vk::CommandPool,
        width: u32,
        height: u32,
        color: [f32; 4],
    ) -> (vk::Image, vk::DeviceMemory) {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::STORAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { device.create_image(&info, None) }.expect("failed to create the test's own target image");
        let reqs = unsafe { device.get_image_memory_requirements(image) };
        let type_index = (0..mem_props.memory_type_count)
            .find(|&i| {
                reqs.memory_type_bits & (1 << i) != 0 && mem_props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .expect("no suitable memory type for the test's own target image");
        let memory =
            unsafe { device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(type_index), None) }.unwrap();
        unsafe { device.bind_image_memory(image, memory, 0) }.unwrap();

        let alloc_info = vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        let cmd = unsafe { device.allocate_command_buffers(&alloc_info) }.unwrap()[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
        let begin_info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            device.begin_command_buffer(cmd, &begin_info).unwrap();
            let to_dst =
                barrier(image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_dst],
            );
            device.cmd_clear_color_image(cmd, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: color }, &[subresource()]);
            let to_present = barrier(
                image,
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
            device.destroy_fence(fence, None);
            device.free_command_buffers(pool, &[cmd]);
        }
        (image, memory)
    }

    /// The actual point of `docs/EXTERNAL_MEMORY_HOST_DESIGN.md`, exercised end to end
    /// against a real (if software) device: a capture submitted against a
    /// `DirectCapture` slot must land its bytes directly in the imported host
    /// pointer -- not a staging buffer, not something that merely runs without
    /// crashing, but the *exact* pixels the source image held. Skips itself (not a
    /// failure) if this machine's Vulkan device doesn't advertise
    /// `VK_EXT_external_memory_host` at all.
    #[test]
    fn direct_capture_writes_straight_into_imported_host_memory() {
        // Held so `TEST_FAIL_DIRECT_SETUP` (set by another test) is never seen here.
        let _mode = TEST_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some((_entry, instance, physical_device, device, queue, queue_family, supported)) = test_device_with_external_memory_host() else {
            eprintln!("direct_capture_writes_straight_into_imported_host_memory: no Vulkan loader/ICD, skipping");
            return;
        };
        if !supported {
            eprintln!("direct_capture_writes_straight_into_imported_host_memory: VK_EXT_external_memory_host not supported here, skipping");
            unsafe {
                device.destroy_device(None);
                instance.destroy_instance(None);
            }
            return;
        }
        let Some(alignment) = min_imported_host_pointer_alignment(&instance, physical_device) else {
            eprintln!("direct_capture_writes_straight_into_imported_host_memory: alignment query failed, skipping");
            unsafe {
                device.destroy_device(None);
                instance.destroy_instance(None);
            }
            return;
        };

        let (width, height) = (8u32, 8u32);
        let frame_bytes = (width * height * 4) as usize;
        // A real `mmap` (page-aligned, so a multiple of any real driver's alignment
        // requirement -- NVIDIA's own is 4096) standing in for the SHM proxy region
        // this path is actually meant to import; rounded up to `alignment` for
        // drivers that want more than a page.
        let region_len = frame_bytes.max(alignment as usize).div_ceil(alignment as usize) * alignment as usize;
        // SAFETY: a plain anonymous mapping, valid for the rest of this test; never
        // shared with another process, matching every other precondition
        // `ensure_direct_capture`'s own safety contract asks for.
        let host_ptr =
            unsafe { libc::mmap(std::ptr::null_mut(), region_len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
        assert_ne!(host_ptr, libc::MAP_FAILED, "mmap for the test's own host region failed");
        let host_ptr = host_ptr.cast::<u8>();
        assert_eq!(host_ptr as usize % alignment as usize, 0, "mmap must hand back at least page-aligned memory");

        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.expect("failed to create the test's own command pool");
        // An arbitrary, checkable, non-zero pattern -- chosen so every channel lands
        // on an *exact* u8 value (100/150/200/255), not a half-integer boundary like
        // 0.5*255=127.5, where real drivers can reasonably round either way and a
        // fixed `.round()` in this test would be guessing which.
        let color = [100.0 / 255.0, 150.0 / 255.0, 200.0 / 255.0, 1.0];
        let (image, image_memory) = make_filled_present_src_image(&device, &mem_props, queue, pool, width, height, color);

        let mut direct: Option<DirectCapture> = None;
        // SAFETY: `host_ptr` is valid for `region_len` bytes for the rest of this
        // test; nothing else writes to it. `region_len`, not `frame_bytes`, per
        // VUID-VkMemoryAllocateInfo-allocationSize-01745: the allocation itself must
        // be a multiple of `alignment` (4096 on this real NVIDIA driver) even though
        // the actual pixel copy below only ever touches the first `frame_bytes`.
        assert!(
            unsafe { ensure_direct_capture(&mut direct, &device, &instance, physical_device, queue_family, host_ptr, region_len as vk::DeviceSize) },
            "ensure_direct_capture should succeed with a supported, correctly aligned host pointer"
        );
        let d = direct.as_mut().unwrap();
        assert!(submit_direct_capture(
            d,
            &device,
            queue,
            image,
            vk::ImageLayout::PRESENT_SRC_KHR,
            width,
            height,
            neural_forge_protocol::enums::proxy_format::RGBA8,
            None,
            crate::composition::encode_pass::EncodePush { white_point: 1.0, bgr_order: 0, reversible_mode: 0 },
        ));
        // A real wait (not `poll_direct_capture`'s own non-blocking check) is correct
        // here: this test cares whether the capture is *correct*, not whether `run`'s
        // own present-hook discipline of never blocking holds -- that's
        // `run_never_blocks_on_a_slow_server_and_eventually_composites`'s job, not
        // this test's.
        crate::note_vk(device.handle(), unsafe { device.wait_for_fences(&[d.buf.fence], true, u64::MAX) }).expect("capture fence wait failed");
        assert_eq!(
            poll_direct_capture(d, &device).map(|(w, h, f, t, _)| (w, h, f, t)),
            Some((width, height, neural_forge_protocol::enums::proxy_format::RGBA8, None))
        );

        // SAFETY: the fence wait above confirms the GPU's writes to `host_ptr` are
        // complete and visible to the CPU (host-coherent memory).
        let captured = unsafe { std::slice::from_raw_parts(host_ptr, frame_bytes) };
        // `.round()`, not a bare `as u8` truncation: the real float->UNORM8 conversion
        // `vkCmdClearColorImage`/the copy actually perform rounds to nearest (found
        // live: 0.25 * 255 = 63.75, which truncation would wrongly expect as 63
        // against the real, correct 64).
        let expected: [u8; 4] =
            [(color[0] * 255.0).round() as u8, (color[1] * 255.0).round() as u8, (color[2] * 255.0).round() as u8, (color[3] * 255.0).round() as u8];
        for pixel in captured.as_chunks::<4>().0.iter() {
            assert_eq!(*pixel, expected, "every captured pixel must match the source image's own fill color, read straight out of the imported host pointer");
        }

        unsafe {
            device.device_wait_idle().unwrap();
            device.destroy_image(image, None);
            device.free_memory(image_memory, None);
            device.destroy_command_pool(pool, None);
            destroy_direct_capture(direct, &device);
            device.destroy_device(None);
            instance.destroy_instance(None);
            libc::munmap(host_ptr.cast(), region_len);
        }
    }

    /// The compose and the zero-copy capture serve the queue family their command pools were made for. A
    /// present on another family gets them rebuilt for it, after their work is drained: the compose's present
    /// semaphores (which presents may still wait on) move to the new compose, and a capture still pending
    /// forgets the old compose's capture target it also wrote. (Lavapipe has one family: the old objects are
    /// made to look as if they were built for another.)
    #[test]
    fn compose_and_direct_capture_are_rebuilt_for_another_queue_family() {
        let _mode = TEST_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some((_entry, instance, physical_device, device, queue, queue_family, supported)) = test_device_with_external_memory_host() else {
            eprintln!("compose_and_direct_capture_are_rebuilt_for_another_queue_family: no Vulkan loader/ICD, skipping");
            return;
        };
        let alignment = min_imported_host_pointer_alignment(&instance, physical_device).filter(|_| supported);
        let (width, height) = (8u32, 8u32);
        let frame_bytes = u64::from(width * height * 4);
        let region_len = alignment.map_or(0, |a| frame_bytes.max(a).div_ceil(a) * a) as usize;
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.unwrap();
        let (image, image_memory) = make_filled_present_src_image(&device, &mem_props, queue, pool, width, height, [0.5, 0.5, 0.5, 1.0]);

        let mut gpu = crate::composition::gpu::GpuCompose::new(&device, queue_family);
        // Only a key of the semaphore map (the swapchain image a present semaphore is for), never used as an image.
        let key = image;
        let semaphore = gpu
            .as_mut()
            .unwrap()
            .present_semaphores_mut()
            .get(key, || unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }.ok())
            .unwrap();
        let mut direct: [Option<DirectCapture>; 2] = [None, None];
        let mut host_ptr = std::ptr::null_mut::<u8>();
        if alignment.is_some() {
            // SAFETY: a plain anonymous mapping, valid until the end of this test.
            let ptr =
                unsafe { libc::mmap(std::ptr::null_mut(), region_len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
            assert_ne!(ptr, libc::MAP_FAILED);
            host_ptr = ptr.cast();
            // SAFETY: `host_ptr` is valid for `region_len` bytes for the rest of this test, written by nothing else.
            assert!(unsafe {
                ensure_direct_capture(&mut direct[0], &device, &instance, physical_device, queue_family, host_ptr, region_len as vk::DeviceSize)
            });
            // A capture in flight that also writes the compose's capture target.
            let target = gpu.as_mut().unwrap().zero_copy_capture_target(&device, &instance, physical_device, queue, frame_bytes, frame_bytes, true);
            assert!(target.is_some(), "the zero-copy capture target");
            let d = direct[0].as_mut().unwrap();
            assert!(submit_direct_capture(
                d,
                &device,
                queue,
                image,
                vk::ImageLayout::PRESENT_SRC_KHR,
                width,
                height,
                neural_forge_protocol::enums::proxy_format::RGBA8,
                target,
                crate::composition::encode_pass::EncodePush { white_point: 1.0, bgr_order: 0, reversible_mode: 0 },
            ));
        } else {
            eprintln!("compose_and_direct_capture_are_rebuilt_for_another_queue_family: no VK_EXT_external_memory_host, the compose only");
        }

        // The same family: kept as it is.
        assert!(unsafe { compose_for_family(&mut gpu, &mut direct, &device, queue_family) });
        assert_eq!(gpu.as_ref().unwrap().queue_family(), queue_family);
        gpu.as_mut().unwrap().pretend_queue_family(queue_family + 1);
        assert!(unsafe { compose_for_family(&mut gpu, &mut direct, &device, queue_family) });
        let rebuilt = gpu.as_mut().unwrap();
        assert_eq!(rebuilt.queue_family(), queue_family, "rebuilt for the present's family");
        assert_eq!(rebuilt.present_semaphores_mut().get(key, || None), Some(semaphore), "the present semaphore moved to the new compose");
        if let Some(d) = direct[0].as_mut() {
            assert_eq!(d.pending.map(|p| p.3), Some(None), "the pending capture forgets the old compose's capture target");
            // The zero-copy capture on another family: rebuilt for this one (the pending capture drained first).
            d.queue_family = queue_family + 1;
            // SAFETY: as above.
            assert!(unsafe {
                ensure_direct_capture(&mut direct[0], &device, &instance, physical_device, queue_family, host_ptr, region_len as vk::DeviceSize)
            });
            let d = direct[0].as_ref().unwrap();
            assert_eq!(d.queue_family, queue_family, "the zero-copy capture rebuilt for the present's family");
            assert!(d.pending.is_none());
        }

        unsafe {
            device.device_wait_idle().unwrap();
            if let Some(gpu) = gpu.take() {
                gpu.destroy(&device);
            }
            for d in direct {
                destroy_direct_capture(d, &device);
            }
            device.destroy_image(image, None);
            device.free_memory(image_memory, None);
            device.destroy_command_pool(pool, None);
            device.destroy_device(None);
            instance.destroy_instance(None);
            if !host_ptr.is_null() {
                libc::munmap(host_ptr.cast(), region_len);
            }
        }
    }

    /// Synchronous present (the default): with a model server that answers within the budget, the
    /// first present call captures, waits for that frame's own answer and composites it.
    #[test]
    fn synchronous_present_composites_the_same_frame_it_captured() {
        let _mode = TEST_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some((_entry, instance, physical_device, device, queue, queue_family)) = test_device() else {
            eprintln!("run_never_blocks_on_a_slow_server_and_eventually_composites: no Vulkan loader/ICD, skipping");
            return;
        };

        let path = scratch_path("sync");

        let _cleanup = RemoveScratch(path.clone());
        let mut shm = ShmClient::default();
        assert!(shm.test_open_at(&path), "test-only open_at should always succeed against a scratch path");
        let hdr_ptr = shm.test_header_ptr();
        // A live model server (matters for `poll_async_request`'s timeout budget: the long
        // "steady state" one, not the short "nobody's listening" one, since this test
        // deliberately answers slower than that short budget).
        unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) }
            .server_state
            .store(neural_forge_protocol::enums::server_state::RUNNING, AtomicOrdering::Relaxed);

        // A fake model server that only answers `SERVER_DELAY` after it sees a new request --
        // long enough that if `run` ever blocked waiting for it, a handful of calls
        // spaced much closer together than that would visibly take just as long.
        const SERVER_DELAY: Duration = Duration::from_millis(30);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);
        let server = std::thread::spawn(move || {
            // SAFETY: the mapping outlives this thread (joined before the test ends).
            let hdr = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
            let mut last_seen = 0u32;
            while !stop_clone.load(AtomicOrdering::Relaxed) {
                hdr.server_heartbeat.fetch_add(1, AtomicOrdering::Relaxed);
                let req = hdr.seq_req.load(AtomicOrdering::Relaxed);
                if req != 0 && req != last_seen {
                    last_seen = req;
                    std::thread::sleep(SERVER_DELAY);
                    hdr.answered_w.store(hdr.width.load(AtomicOrdering::Relaxed), AtomicOrdering::Relaxed);
                    hdr.answered_h.store(hdr.height.load(AtomicOrdering::Relaxed), AtomicOrdering::Relaxed);
                    hdr.seq_resp.store(req, AtomicOrdering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        });

        let (width, height) = (8u32, 8u32);
        let proxy_format = neural_forge_protocol::enums::proxy_format::RGBA8;
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.expect("failed to create the test's own command pool");
        let (image, image_memory) = make_present_src_image(&device, &mem_props, queue, pool, width, height);
        let mut pipeline: Option<CapturePipeline> = None;
        let mut direct: [Option<DirectCapture>; 2] = [None, None];
        let mut gpu_compose: Option<crate::composition::gpu::GpuCompose> = None;
        let mut original_scratch = Vec::new();
        let mut model_scratch = Vec::new();
        let mut answer_scratch = Vec::new();
        let mut raw_answer_base = Vec::new();
        let mut raw_answer_generation = 0u64;
        let mut last_answer = Vec::new();
        let mut last_answer_dims = (0u32, 0u32);
        let mut last_answer_encoded = false;
        let mut inflight: [Inflight; 2] = Default::default();
        let mut bootstrap_complete = false;

        let mut got_semaphore = false;
        let mut iteration = 0u32;
        let mut slow_calls: Vec<Duration> = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        // Real usage calls this once per present, indefinitely -- loop until either a
        // real composited result shows up or the deadline (comfortably several
        // `SERVER_DELAY`-long round trips) is exhausted, not a fixed iteration count.
        while Instant::now() < deadline {
            iteration += 1;
            let hdr_now = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
            let req_before = hdr_now.seq_req.load(AtomicOrdering::Relaxed);
            let call_start = Instant::now();
            // SAFETY: `image` is this test's own, currently `PRESENT_SRC_KHR`; `queue`
            // is used from this one thread only, exactly like `run`'s own contract
            // requires of the real present hook.
            let sem = unsafe {
                run(
                    &device,
                    &instance,
                    physical_device,
                    queue,
                    queue_family,
                    image,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    image,
                    width,
                    height,
                    proxy_format,
                    false,
                    ScratchSource::default(),
                    &mut pipeline,
                    &mut direct,
                    // This test's own device never enables `VK_EXT_external_memory_host`
                    // (see `test_device`'s minimal `DeviceCreateInfo`), so this must be
                    // `false` -- exercising `CapturePipeline`, the path this test
                    // actually validates. A `DirectCapture` equivalent needs its own
                    // test with the extension genuinely enabled, not this one lying
                    // about it.
                    &mut false,
                    &mut gpu_compose,
                    &mut shm,
                    &mut original_scratch,
                    &mut model_scratch,
                    &mut inflight,
                    &mut bootstrap_complete,
                    &mut answer_scratch,
                    &mut raw_answer_base,
                    &mut raw_answer_generation,
                    &mut last_answer,
                    &mut last_answer_dims,
                    &mut last_answer_encoded,
                )
            };
            let call_time = call_start.elapsed();
            // Skip the very first call: it pays real one-time setup cost this test
            // doesn't otherwise isolate (`CapturePipeline`/`GpuCompose` first-use
            // allocation, first-touch driver/shader-cache warmup).
            //
            // The real invariant this guards is "`run()` never synchronously waits
            // for the model server's own answer". A single call occasionally running long
            // is not, by itself, evidence of that: GitHub's shared runners saw calls
            // up to 466ms (nearly *double* `SERVER_DELAY`) with no code change
            // involved, purely from real scheduler/software-rasterizer contention on
            // that infra -- worse than this test's own fake model server thread's sleep, so
            // no fixed per-call ceiling can both reject that noise and still allow a
            // real hardware/local run through. What a genuine synchronous-wait
            // regression looks like instead is *every* call converging near
            // `SERVER_DELAY`, not one noisy outlier -- so tally slow calls across the
            // whole loop and judge the pattern, not any single sample, below.
            if iteration > 1 && call_time >= SERVER_DELAY * 9 / 10 {
                slow_calls.push(call_time);
            }
            if let Some(sem) = sem {
                // The present that composited is the one that asked, and it left nothing in
                // flight: the answer it composited can only be for the frame it captured. (The
                // pipelined mode always leaves the next request outstanding.)
                let req_after = hdr_now.seq_req.load(AtomicOrdering::Relaxed);
                assert!(req_after > req_before, "the compositing present must itself have sent the request");
                assert_eq!(hdr_now.seq_resp.load(AtomicOrdering::Relaxed), req_after, "no request may be left in flight");
                got_semaphore = true;
                // Stand in for what the real present call does: wait on the semaphore
                // before the image is considered final, exactly like
                // `composition::gpu::tests`' own async tests already establish.
                let wait_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
                let wait_stage = vk::PipelineStageFlags::ALL_COMMANDS;
                let submit = vk::SubmitInfo::default().wait_semaphores(std::slice::from_ref(&sem)).wait_dst_stage_mask(std::slice::from_ref(&wait_stage));
                unsafe {
                    device.queue_submit(queue, &[submit], wait_fence).unwrap();
                    device.wait_for_fences(&[wait_fence], true, u64::MAX).unwrap();
                    device.destroy_fence(wait_fence, None);
                }
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(got_semaphore, "synchronous present must composite the answer");
        let _ = iteration;

        // Model interval 2: the next present carries that answer instead of asking again -- no new
        // request, but still a composited frame -- and the one after asks again.
        let hdr_now = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
        hdr_now.model_interval.store(2, AtomicOrdering::Relaxed);
        let mut asked = Vec::new();
        for _ in 0..4 {
            let before = hdr_now.seq_req.load(AtomicOrdering::Relaxed);
            let sem = unsafe {
                run(
                    &device,
                    &instance,
                    physical_device,
                    queue,
                    queue_family,
                    image,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    image,
                    width,
                    height,
                    proxy_format,
                    false,
                    ScratchSource::default(),
                    &mut pipeline,
                    &mut direct,
                    &mut false,
                    &mut gpu_compose,
                    &mut shm,
                    &mut original_scratch,
                    &mut model_scratch,
                    &mut inflight,
                    &mut bootstrap_complete,
                    &mut answer_scratch,
                    &mut raw_answer_base,
                    &mut raw_answer_generation,
                    &mut last_answer,
                    &mut last_answer_dims,
                    &mut last_answer_encoded,
                )
            };
            assert!(sem.is_some(), "every present is composited, carried or not");
            let sem = sem.unwrap();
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
            asked.push(hdr_now.seq_req.load(AtomicOrdering::Relaxed) != before);
        }
        assert_eq!(asked.iter().filter(|&&a| a).count(), 2, "every other present asks the model: {asked:?}");
        assert!(asked.windows(2).all(|w| w[0] != w[1]), "asking and carrying alternate: {asked:?}");
        hdr_now.model_interval.store(1, AtomicOrdering::Relaxed);

        stop.store(true, AtomicOrdering::Relaxed);
        server.join().unwrap();

        // A capture pipeline slot can legitimately still be `pending` here (no guarantee
        // the *next* speculative capture submission already resolved) -- wait for the
        // whole device idle first, the same real teardown precondition
        // `destroy_private_resources` relies on in production, before either
        // `destroy` call below touches anything.
        unsafe { device.device_wait_idle() }.unwrap();
        // SAFETY: every semaphore this test waited on has a completed, waited-for
        // fence behind it (the explicit wait above); the idle wait just above
        // confirms every capture-pipeline slot's own fence too; nothing else touched
        // `image`.
        unsafe {
            device.destroy_image(image, None);
            device.free_memory(image_memory, None);
            device.destroy_command_pool(pool, None);
            destroy_pipeline(pipeline, &device);
            for slot in direct {
                destroy_direct_capture(slot, &device);
            }
            if let Some(gpu) = gpu_compose {
                gpu.destroy(&device);
            }
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }
    /// Copies `bytes` into `image` (any layout, contents discarded) and leaves it `PRESENT_SRC_KHR`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload_present_src(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        queue: vk::Queue,
        pool: vk::CommandPool,
        image: vk::Image,
        width: u32,
        height: u32,
        bytes: &[u8],
    ) {
        let (buffer, memory, ptr) = host_buffer(device, mem_props, bytes.len() as u64);
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
        one_shot(device, queue, pool, |cmd| unsafe {
            let to_dst =
                barrier(image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_dst],
            );
            device.cmd_copy_buffer_to_image(cmd, buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[full_region(width, height)]);
            let to_present = barrier(
                image,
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
        });
        unsafe {
            device.destroy_buffer(buffer, None);
            device.free_memory(memory, None);
        }
    }

    /// A swapchain-like image of `format` holding `words` (one 32-bit texel each), in `PRESENT_SRC_KHR`.
    #[allow(clippy::too_many_arguments)]
    fn make_words_present_src_image(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        queue: vk::Queue,
        pool: vk::CommandPool,
        width: u32,
        height: u32,
        format: vk::Format,
        words: &[u32],
    ) -> (vk::Image, vk::DeviceMemory) {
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
        let type_index = (0..mem_props.memory_type_count)
            .find(|&i| {
                reqs.memory_type_bits & (1 << i) != 0 && mem_props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .unwrap();
        let memory =
            unsafe { device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(type_index), None) }.unwrap();
        unsafe { device.bind_image_memory(image, memory, 0) }.unwrap();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (buffer, buffer_memory, ptr) = host_buffer(device, mem_props, bytes.len() as u64);
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
        one_shot(device, queue, pool, |cmd| unsafe {
            let to_dst =
                barrier(image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_dst],
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                .image_extent(vk::Extent3D { width, height, depth: 1 });
            device.cmd_copy_buffer_to_image(cmd, buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
            let to_present = barrier(
                image,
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
        });
        unsafe {
            device.destroy_buffer(buffer, None);
            device.free_memory(buffer_memory, None);
        }
        (image, memory)
    }

    /// An HDR10 present end to end (synchronous, the staging capture), in both channel orders: the frame's raw
    /// words reach the model server as `PQ10_*`, and its 8-bit answer to their SDR picture is composed back onto
    /// the frame in linear light (the CPU reference, within a code; untouched words where it did not change the
    /// picture). An answer the model was not run on (no `seq_eval`: the server's echo) leaves the frame untouched.
    #[test]
    fn an_hdr10_present_composes_the_sdr_answer_in_linear_light() {
        ten_bit_present_composes_in_linear_light(false, false);
    }

    /// [`an_hdr10_present_composes_the_sdr_answer_in_linear_light`] for a 10-bit SDR swapchain (#51): the words reach
    /// the model server as `SDR10_*`, and its answer to their 8-bit picture is composed back in linear light.
    #[test]
    fn a_10bit_sdr_present_composes_the_answer_in_linear_light() {
        ten_bit_present_composes_in_linear_light(true, false);
    }

    /// [`a_10bit_sdr_present_composes_the_answer_in_linear_light`] with the model on a second GPU: the delayed present
    /// composes the 10-bit SDR frame's answer with the sRGB transfer (the proxy's format), never as HDR10.
    #[test]
    fn a_delayed_10bit_sdr_present_composes_the_answer_in_linear_light() {
        ten_bit_present_composes_in_linear_light(true, true);
    }

    fn ten_bit_present_composes_in_linear_light(srgb: bool, offloaded: bool) {
        use crate::hdr_present::reference::{code_of, compose, compose_sdr10, pack, sdr, sdr10_8, sdr8, unpack};
        use neural_forge_protocol::enums::proxy_format::{PQ10_BGR, PQ10_RGB, SDR10_BGR, SDR10_RGB};
        let pic: fn(u32, bool) -> [u8; 3] = if srgb { sdr10_8 } else { |w, b| sdr8(w, b, 203.0) };
        let (_mode, _offloaded) =
            if offloaded { (None, Some(Offloaded::on())) } else { (Some(TEST_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner())), None) };
        // The delayed present composes on the GPU from a host-memory import of the answer region, so it needs the
        // extension; without it the CPU pairs would not take a 10-bit frame at all.
        let device_and_support = if offloaded {
            test_device_with_external_memory_host().map(|(e, i, p, d, q, f, supported)| ((e, i, p, d, q, f), supported))
        } else {
            test_device().map(|d| (d, false))
        };
        let Some(((_entry, instance, physical_device, device, queue, queue_family), supported)) = device_and_support else { return };
        if offloaded && !supported {
            unsafe {
                device.destroy_device(None);
                instance.destroy_instance(None);
            }
            return;
        }
        let (width, height) = (8u32, 8u32);
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.unwrap();
        // The 10-bit SDR picture is exact; the HDR10 one only away from a rounding step.
        let clear = |word: u32, b_low: bool| srgb || sdr(word, b_low, 203.0).iter().all(|v| ((v * 255.0).fract() - 0.5).abs() > 0.01);
        for (b_low, evaluated) in [(false, true), (true, true), (false, false)] {
            let (format, proxy_format) = match (b_low, srgb) {
                (true, false) => (vk::Format::A2R10G10B10_UNORM_PACK32, PQ10_BGR),
                (false, false) => (vk::Format::A2B10G10R10_UNORM_PACK32, PQ10_RGB),
                (true, true) => (vk::Format::A2R10G10B10_UNORM_PACK32, SDR10_BGR),
                (false, true) => (vk::Format::A2B10G10R10_UNORM_PACK32, SDR10_RGB),
            };
            let words: Vec<u32> =
                (0..width * height).map(|i| pack([code_of(5.0 + f64::from(i) * 1.5), code_of(90.0 - f64::from(i)), code_of(30.0)], i % 4, b_low)).collect();
            let (image, image_memory) = make_words_present_src_image(&device, &mem_props, queue, pool, width, height, format, &words);
            let path = scratch_path("hdr10");
            let _cleanup = RemoveScratch(path.clone());
            let mut shm = ShmClient::default();
            assert!(shm.test_open_at(&path));
            let hdr_ptr = shm.test_header_ptr();
            let header = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
            header.server_state.store(neural_forge_protocol::enums::server_state::RUNNING, AtomicOrdering::Relaxed);
            let proxy_addr = shm.proxy_region(Slot::Primary).unwrap().0 as usize;
            let answer_addr = shm.answer_region(Slot::Primary).unwrap().0 as usize;
            // A model server standing in for the native one: the SDR picture of each word, brightened by 20 codes
            // except on every fifth pixel.
            let seen_format = Arc::new(std::sync::atomic::AtomicU32::new(0));
            let stop = Arc::new(AtomicBool::new(false));
            let (stop_s, seen_s) = (Arc::clone(&stop), Arc::clone(&seen_format));
            let server = std::thread::spawn(move || {
                // SAFETY: the mapping outlives this thread (joined before the test ends).
                let hdr = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
                let mut last_seen = 0u32;
                while !stop_s.load(AtomicOrdering::Relaxed) {
                    hdr.server_heartbeat.fetch_add(1, AtomicOrdering::Relaxed);
                    let req = hdr.seq_req.load(AtomicOrdering::Acquire);
                    if req != 0 && req != last_seen {
                        last_seen = req;
                        let (w, h) = (hdr.width.load(AtomicOrdering::Relaxed), hdr.height.load(AtomicOrdering::Relaxed));
                        seen_s.store(hdr.proxy_format.load(AtomicOrdering::Relaxed), AtomicOrdering::Relaxed);
                        let n = (w * h) as usize;
                        // SAFETY: both regions hold the frame; the layer waits for `seq_resp` before reading the answer.
                        let proxy = unsafe { std::slice::from_raw_parts(proxy_addr as *const u8, n * 4) };
                        let answer = unsafe { std::slice::from_raw_parts_mut(answer_addr as *mut u8, n * 4) };
                        for i in 0..n {
                            let word = u32::from_le_bytes(proxy[i * 4..i * 4 + 4].try_into().unwrap());
                            let s = pic(word, b_low).map(|v| if i % 5 == 0 { v } else { v.saturating_add(20) });
                            answer[i * 4..i * 4 + 4].copy_from_slice(&[s[0], s[1], s[2], 255]);
                        }
                        hdr.answered_w.store(w, AtomicOrdering::Relaxed);
                        hdr.answered_h.store(h, AtomicOrdering::Relaxed);
                        if evaluated {
                            hdr.seq_eval.store(req, AtomicOrdering::Relaxed);
                        }
                        hdr.seq_resp.store(req, AtomicOrdering::Release);
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
            });
            let mut pipeline: Option<CapturePipeline> = None;
            let mut direct: [Option<DirectCapture>; 2] = [None, None];
            // The second GPU's delayed present composes on the GPU, from a host-memory import of the answer region.
            let mut external_memory_host = supported;
            let mut gpu_compose: Option<crate::composition::gpu::GpuCompose> = None;
            let (mut original_scratch, mut model_scratch, mut answer_scratch, mut raw_answer_base, mut last_answer) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut raw_answer_generation = 0u64;
            let mut last_answer_dims = (0u32, 0u32);
            let mut last_answer_encoded = false;
            let mut inflight: [Inflight; 2] = Default::default();
            let mut bootstrap_complete = false;
            let mut composed = None;
            let mut presents = 0;
            let deadline = Instant::now() + Duration::from_secs(5);
            // The delayed present shows each frame one present late, so it takes several: each one is given the frame's
            // own words again, and the last one composes the answer to the one before it.
            let word_bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            while Instant::now() < deadline && if offloaded { presents < 6 } else { composed.is_none() && (evaluated || presents < 6) } {
                presents += 1;
                if offloaded {
                    upload_present_src(&device, &mem_props, queue, pool, image, width, height, &word_bytes);
                }
                // SAFETY: as in `synchronous_present_composites_the_same_frame_it_captured`.
                composed = unsafe {
                    run(
                        &device,
                        &instance,
                        physical_device,
                        queue,
                        queue_family,
                        image,
                        vk::ImageLayout::PRESENT_SRC_KHR,
                        image,
                        width,
                        height,
                        proxy_format,
                        b_low,
                        ScratchSource::default(),
                        &mut pipeline,
                        &mut direct,
                        &mut external_memory_host,
                        &mut gpu_compose,
                        &mut shm,
                        &mut original_scratch,
                        &mut model_scratch,
                        &mut inflight,
                        &mut bootstrap_complete,
                        &mut answer_scratch,
                        &mut raw_answer_base,
                        &mut raw_answer_generation,
                        &mut last_answer,
                        &mut last_answer_dims,
                        &mut last_answer_encoded,
                    )
                };
                if offloaded {
                    if let Some(sem) = composed.take() {
                        let wait_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
                        let stage = vk::PipelineStageFlags::ALL_COMMANDS;
                        let submit = vk::SubmitInfo::default().wait_semaphores(std::slice::from_ref(&sem)).wait_dst_stage_mask(std::slice::from_ref(&stage));
                        unsafe {
                            device.queue_submit(queue, &[submit], wait_fence).unwrap();
                            device.wait_for_fences(&[wait_fence], true, u64::MAX).unwrap();
                            device.destroy_fence(wait_fence, None);
                        }
                    }
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            if let Some(sem) = composed {
                let wait_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
                let stage = vk::PipelineStageFlags::ALL_COMMANDS;
                let submit = vk::SubmitInfo::default().wait_semaphores(std::slice::from_ref(&sem)).wait_dst_stage_mask(std::slice::from_ref(&stage));
                unsafe {
                    device.queue_submit(queue, &[submit], wait_fence).unwrap();
                    device.wait_for_fences(&[wait_fence], true, u64::MAX).unwrap();
                    device.destroy_fence(wait_fence, None);
                }
            }
            stop.store(true, AtomicOrdering::Relaxed);
            server.join().unwrap();
            unsafe { device.device_wait_idle() }.unwrap();
            let out: Vec<u32> = read_back_present_src(&device, &mem_props, queue, pool, image, width, height)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect();
            // The delayed present's last frame is composed when it differs from the words it was given.
            let was_composed = if offloaded { out != words } else { composed.is_some() };
            assert_eq!(seen_format.load(AtomicOrdering::Relaxed), proxy_format, "the model server is told the frame is HDR10");
            if evaluated {
                assert!(was_composed, "the HDR10 present is composed (b_low {b_low})");
                for (i, (&o, &w)) in out.iter().zip(&words).enumerate().filter(|&(_, (_, &w))| clear(w, b_low)) {
                    if i % 5 == 0 {
                        assert_eq!(o, w, "pixel {i}: an unchanged picture keeps the frame's word");
                        continue;
                    }
                    let answer = pic(w, b_low).map(|v| v.saturating_add(20));
                    let composed = if srgb { compose_sdr10(w, w, answer, b_low) } else { compose(w, w, answer, b_low, 203.0) };
                    let (want, got) = (unpack(composed, b_low), unpack(o, b_low));
                    assert_eq!(got.1, want.1, "pixel {i}: alpha bits kept");
                    assert!(got.0.iter().zip(&want.0).all(|(g, w)| g.abs_diff(*w) <= 1), "pixel {i}: {:?} vs the reference's {:?}", got.0, want.0);
                    assert!(got.0.iter().zip(&unpack(w, b_low).0).all(|(g, b)| g > b), "pixel {i}: brightened");
                }
            } else {
                assert!(!was_composed, "an echo is never composed onto an HDR10 frame");
                assert!(header.seq_req.load(AtomicOrdering::Relaxed) > 1, "the frames were sent");
                assert_eq!(out, words, "the frame is untouched");
            }
            unsafe {
                device.destroy_image(image, None);
                device.free_memory(image_memory, None);
                destroy_pipeline(pipeline, &device);
                for slot in direct {
                    destroy_direct_capture(slot, &device);
                }
                if let Some(gpu) = gpu_compose {
                    gpu.destroy(&device);
                }
            }
        }
        unsafe {
            device.destroy_command_pool(pool, None);
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    /// Reads a `PRESENT_SRC_KHR` image back (leaving it `PRESENT_SRC_KHR`).
    pub(crate) fn read_back_present_src(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        queue: vk::Queue,
        pool: vk::CommandPool,
        image: vk::Image,
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        let bytes = u64::from(width * height * 4);
        let (buffer, memory, ptr) = host_buffer(device, mem_props, bytes);
        one_shot(device, queue, pool, |cmd| unsafe {
            let to_src = barrier(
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
            device.cmd_copy_image_to_buffer(cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &[full_region(width, height)]);
            let back = barrier(
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::empty(),
            );
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[back],
            );
        });
        let out = unsafe { std::slice::from_raw_parts(ptr, bytes as usize) }.to_vec();
        unsafe {
            device.destroy_buffer(buffer, None);
            device.free_memory(memory, None);
        }
        out
    }

    fn full_region(width: u32, height: u32) -> vk::BufferImageCopy {
        vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
            .image_extent(vk::Extent3D { width, height, depth: 1 })
    }

    fn host_buffer(device: &ash::Device, mem_props: &vk::PhysicalDeviceMemoryProperties, bytes: u64) -> (vk::Buffer, vk::DeviceMemory, *mut u8) {
        let info = vk::BufferCreateInfo::default().size(bytes).usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST);
        let buffer = unsafe { device.create_buffer(&info, None) }.unwrap();
        let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let wanted = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let type_index = (0..mem_props.memory_type_count)
            .find(|&i| reqs.memory_type_bits & (1 << i) != 0 && mem_props.memory_types[i as usize].property_flags.contains(wanted))
            .unwrap();
        let memory =
            unsafe { device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(type_index), None) }.unwrap();
        unsafe { device.bind_buffer_memory(buffer, memory, 0) }.unwrap();
        let ptr = unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }.unwrap().cast::<u8>();
        (buffer, memory, ptr)
    }

    fn one_shot(device: &ash::Device, queue: vk::Queue, pool: vk::CommandPool, record: impl FnOnce(vk::CommandBuffer)) {
        let alloc_info = vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        let cmd = unsafe { device.allocate_command_buffers(&alloc_info) }.unwrap()[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
        unsafe { device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }.unwrap();
        record(cmd);
        unsafe {
            device.end_command_buffer(cmd).unwrap();
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd))], fence).unwrap();
            device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            device.destroy_fence(fence, None);
            device.free_command_buffers(pool, &[cmd]);
        }
    }

    /// Removes a [`scratch_path`]'s directory when dropped, even when the test fails.
    struct RemoveScratch(String);
    impl Drop for RemoveScratch {
        fn drop(&mut self) {
            if let Some(dir) = std::path::Path::new(&self.0).parent() {
                let _ = std::fs::remove_dir_all(dir);
            }
        }
    }

    fn test_game_frame(width: u32, height: u32) -> Vec<u8> {
        (0..width * height)
            .flat_map(|i| {
                let t = (i * 37 % 200) as u8;
                [t + 30, 220 - t, t / 2 + 40, 255]
            })
            .collect()
    }

    /// Everything `run` keeps per device between presents.
    #[derive(Default)]
    struct RunState {
        pipeline: Option<CapturePipeline>,
        direct: [Option<DirectCapture>; 2],
        gpu_compose: Option<crate::composition::gpu::GpuCompose>,
        original_scratch: Vec<u8>,
        model_scratch: Vec<u8>,
        answer_scratch: Vec<u8>,
        raw_answer_base: Vec<u8>,
        raw_answer_generation: u64,
        last_answer: Vec<u8>,
        last_answer_dims: (u32, u32),
        last_answer_encoded: bool,
        inflight: [Inflight; 2],
        bootstrap_complete: bool,
    }

    /// Synchronous presents on the capture pipeline against a fake model server that answers each
    /// request at once while `answering` is set (echoing the raster it was sent) and leaves it
    /// unanswered otherwise. The answer is whatever the test wrote into the answer region. One
    /// image stands in for the swapchain image. [`PresentRig::finish`] tears everything down.
    struct PresentRig {
        _entry: ash::Entry,
        instance: ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: ash::Device,
        queue: vk::Queue,
        queue_family: u32,
        mem_props: vk::PhysicalDeviceMemoryProperties,
        pool: vk::CommandPool,
        image: vk::Image,
        image_memory: vk::DeviceMemory,
        width: u32,
        height: u32,
        shm: ShmClient,
        hdr_ptr: usize,
        answering: Arc<AtomicBool>,
        /// The server says its answers are the model's (`seq_eval`); else they read as its echo of the frame.
        evaluating: Arc<AtomicBool>,
        stop: Arc<AtomicBool>,
        server: Option<std::thread::JoinHandle<()>>,
        state: RunState,
        _cleanup: RemoveScratch,
    }

    impl PresentRig {
        fn new(tag: &str, width: u32, height: u32) -> Option<Self> {
            Self::new_with(tag, width, height, None)
        }

        /// [`Self::new`] whose server writes each answer itself: the proxy it was sent, through `answer` (the stand-in
        /// for the model).
        fn new_with(tag: &str, width: u32, height: u32, answer: Option<fn(&mut [u8])>) -> Option<Self> {
            let (entry, instance, physical_device, device, queue, queue_family) = test_device()?;
            let path = scratch_path(tag);
            let cleanup = RemoveScratch(path.clone());
            let mut shm = ShmClient::default();
            assert!(shm.test_open_at(&path), "test-only open_at should always succeed against a scratch path");
            let hdr_ptr = shm.test_header_ptr();
            // SAFETY: the mapping outlives every use of the header in this rig.
            let hdr = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
            hdr.server_state.store(neural_forge_protocol::enums::server_state::RUNNING, AtomicOrdering::Relaxed);
            let (answering, stop) = (Arc::new(AtomicBool::new(true)), Arc::new(AtomicBool::new(false)));
            let (answering_clone, stop_clone) = (Arc::clone(&answering), Arc::clone(&stop));
            let evaluating = Arc::new(AtomicBool::new(true));
            let evaluating_clone = Arc::clone(&evaluating);
            let first_seen = hdr.seq_req.load(AtomicOrdering::Relaxed);
            let regions = (shm.proxy_region(Slot::Primary).map_or(0, |(p, _)| p as usize), shm.answer_region(Slot::Primary).map_or(0, |(p, _)| p as usize));
            let server = std::thread::spawn(move || {
                // SAFETY: the mapping outlives this thread (joined in `finish`).
                let hdr = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
                let mut last_seen = first_seen;
                while !stop_clone.load(AtomicOrdering::Relaxed) {
                    hdr.server_heartbeat.fetch_add(1, AtomicOrdering::Relaxed);
                    let req = hdr.seq_req.load(AtomicOrdering::Relaxed);
                    if req != 0 && req != last_seen && answering_clone.load(AtomicOrdering::Relaxed) {
                        last_seen = req;
                        if let (Some(f), (proxy, answer)) = (answer, regions) {
                            let n = hdr.width.load(AtomicOrdering::Relaxed) as usize * hdr.height.load(AtomicOrdering::Relaxed) as usize * 4;
                            // SAFETY: both regions are mapped for the rig's life and hold the request's raster.
                            let (src, dst) =
                                unsafe { (std::slice::from_raw_parts(proxy as *const u8, n), std::slice::from_raw_parts_mut(answer as *mut u8, n)) };
                            dst.copy_from_slice(src);
                            f(dst);
                        }
                        hdr.answered_w.store(hdr.width.load(AtomicOrdering::Relaxed), AtomicOrdering::Relaxed);
                        hdr.answered_h.store(hdr.height.load(AtomicOrdering::Relaxed), AtomicOrdering::Relaxed);
                        if evaluating_clone.load(AtomicOrdering::Relaxed) {
                            hdr.seq_eval.store(req, AtomicOrdering::Relaxed);
                        }
                        hdr.seq_resp.store(req, AtomicOrdering::Release);
                    }
                    std::thread::sleep(Duration::from_micros(500));
                }
            });
            let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
            let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let pool = unsafe { device.create_command_pool(&pool_info, None) }.expect("the test's own command pool");
            let (image, image_memory) = make_present_src_image(&device, &mem_props, queue, pool, width, height);
            Some(Self {
                _entry: entry,
                instance,
                physical_device,
                device,
                queue,
                queue_family,
                mem_props,
                pool,
                image,
                image_memory,
                width,
                height,
                shm,
                hdr_ptr,
                answering,
                evaluating,
                stop,
                server: Some(server),
                state: RunState::default(),
                _cleanup: cleanup,
            })
        }

        fn hdr(&self) -> &neural_forge_protocol::ShmHeader {
            // SAFETY: the mapping lives as long as `self.shm`.
            unsafe { &*(self.hdr_ptr as *mut neural_forge_protocol::ShmHeader) }
        }

        fn upload(&self, bytes: &[u8]) {
            upload_present_src(&self.device, &self.mem_props, self.queue, self.pool, self.image, self.width, self.height, bytes);
        }

        fn read_back(&self) -> Vec<u8> {
            read_back_present_src(&self.device, &self.mem_props, self.queue, self.pool, self.image, self.width, self.height)
        }

        /// One present; `true` when it composited (its semaphore is waited on before returning).
        fn present(&mut self) -> bool {
            let s = &mut self.state;
            // SAFETY: `image` is this rig's own, `PRESENT_SRC_KHR`; `queue` is used from this one
            // thread only, as `run`'s contract asks of the present hook.
            let sem = unsafe {
                run(
                    &self.device,
                    &self.instance,
                    self.physical_device,
                    self.queue,
                    self.queue_family,
                    self.image,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    self.image,
                    self.width,
                    self.height,
                    neural_forge_protocol::enums::proxy_format::RGBA8,
                    false,
                    ScratchSource::default(),
                    &mut s.pipeline,
                    &mut s.direct,
                    &mut false,
                    &mut s.gpu_compose,
                    &mut self.shm,
                    &mut s.original_scratch,
                    &mut s.model_scratch,
                    &mut s.inflight,
                    &mut s.bootstrap_complete,
                    &mut s.answer_scratch,
                    &mut s.raw_answer_base,
                    &mut s.raw_answer_generation,
                    &mut s.last_answer,
                    &mut s.last_answer_dims,
                    &mut s.last_answer_encoded,
                )
            };
            let Some(sem) = sem else { return false };
            let wait_fence = unsafe { self.device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
            let stage = vk::PipelineStageFlags::ALL_COMMANDS;
            let submit = vk::SubmitInfo::default().wait_semaphores(std::slice::from_ref(&sem)).wait_dst_stage_mask(std::slice::from_ref(&stage));
            unsafe {
                self.device.queue_submit(self.queue, &[submit], wait_fence).unwrap();
                self.device.wait_for_fences(&[wait_fence], true, u64::MAX).unwrap();
                self.device.destroy_fence(wait_fence, None);
            }
            true
        }

        /// Uploads `frame` and presents it until a present composites (the first one normally does).
        fn present_until_composed(&mut self, frame: &[u8]) -> bool {
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                self.upload(frame);
                if self.present() {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            false
        }

        fn finish(mut self) {
            self.stop.store(true, AtomicOrdering::Relaxed);
            if let Some(server) = self.server.take() {
                server.join().unwrap();
            }
            let s = std::mem::take(&mut self.state);
            // SAFETY: the idle wait drains everything submitted; nothing is used afterwards.
            unsafe {
                self.device.device_wait_idle().unwrap();
                self.device.destroy_image(self.image, None);
                self.device.free_memory(self.image_memory, None);
                self.device.destroy_command_pool(self.pool, None);
                destroy_pipeline(s.pipeline, &self.device);
                for slot in s.direct {
                    destroy_direct_capture(slot, &self.device);
                }
                if let Some(gpu) = s.gpu_compose {
                    gpu.destroy(&self.device);
                }
                self.device.destroy_device(None);
                self.instance.destroy_instance(None);
            }
        }
    }

    /// The delayed present's offload switched on for one test (process-wide: under the present-mode lock).
    struct Offloaded<'a>(#[allow(dead_code)] std::sync::MutexGuard<'a, ()>);

    impl Offloaded<'_> {
        fn on() -> Self {
            let guard = TEST_MODE_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            crate::preupscale::offload::set_active_for_test(true);
            Self(guard)
        }
    }

    impl Drop for Offloaded<'_> {
        fn drop(&mut self) {
            crate::preupscale::offload::set_active_for_test(false);
        }
    }

    fn flat(width: u32, height: u32, c: [u8; 3]) -> Vec<u8> {
        (0..width * height).flat_map(|_| [c[0], c[1], c[2], 255]).collect()
    }

    fn colour_of(k: usize) -> [u8; 3] {
        [(40 + k * 7 % 170) as u8, (200 - k * 5 % 150) as u8, (60 + k * 11 % 120) as u8]
    }

    fn near(a: &[u8], c: [u8; 3], tol: i32) -> bool {
        a.chunks(4).all(|p| (0..3).all(|i| (i32::from(p[i]) - i32::from(c[i])).abs() <= tol))
    }

    /// The delayed present without the zero-copy pair (the Model resolution at Half, `delayed_present_cpu`): every
    /// present shows exactly the frame before it, composed, never the live one, through a late answer (shown as it was,
    /// in its turn) and changes of the Model resolution (Half, Full, Half).
    #[test]
    fn the_cpu_delayed_present_shows_each_frame_one_present_late() {
        let _offloaded = Offloaded::on();
        let (w, h) = (128u32, 96u32);
        let Some(mut rig) = PresentRig::new_with("delayed-cpu", w, h, Some(|_| {})) else {
            eprintln!("the_cpu_delayed_present_shows_each_frame_one_present_late: no Vulkan device, skipping");
            return;
        };
        rig.hdr().working_scale_bits.store(0.5f32.to_bits(), AtomicOrdering::Relaxed);
        let mut composed = 0;
        let mut checked = 0;
        let mut starts = 0;
        for k in 0..90usize {
            if k == 30 {
                rig.answering.store(false, AtomicOrdering::Relaxed);
            }
            if k == 31 {
                rig.answering.store(true, AtomicOrdering::Relaxed);
            }
            if k == 50 {
                rig.hdr().working_scale_bits.store(1.0f32.to_bits(), AtomicOrdering::Relaxed);
            }
            if k == 65 {
                rig.hdr().working_scale_bits.store(0.5f32.to_bits(), AtomicOrdering::Relaxed);
            }
            rig.upload(&flat(w, h, colour_of(k)));
            if rig.present() {
                let shown = rig.read_back();
                if near(&shown, colour_of(k), 3) {
                    // Where the delay starts, this present's own frame (once).
                    starts += 1;
                } else {
                    assert!(k > 0 && near(&shown, colour_of(k - 1), 3), "present {k} shows {:?}, not frame {}", &shown[..4], k.saturating_sub(1));
                    composed += 1;
                }
                checked += 1;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(starts <= 1, "the delay started {starts} times: a late answer or a change of the Model resolution restarted it");
        assert!(composed >= 70 && checked >= 70, "only {composed} of 90 presents were delayed");
        rig.finish();
    }

    /// The composition's cost is logged by kind of present, a line every 300 readings with their median and longest.
    #[test]
    fn the_compose_cost_is_said_by_kind_of_present() {
        let mut readings = Vec::new();
        for k in 0..COMPOSE_COST_FRAMES - 1 {
            assert_eq!(compose_cost(&mut readings, true, 1.0 + (k % 3) as f32), None);
        }
        assert_eq!(compose_cost(&mut readings, true, f32::NAN), None, "no reading");
        let line = compose_cost(&mut readings, true, 9.5).expect("the 300th reading");
        assert_eq!(line, "[compose] gpu_ms of presents carrying the last answer (model interval): median=2.000 max=9.500 (300 frames)");
        assert!(readings.is_empty(), "the next line starts afresh");
        // Throttled: the first three lines of a kind as they come, then one every ten minutes.
        let t0 = std::time::Instant::now();
        let mut said = (0, None);
        let due: Vec<bool> = (0..6u64).map(|k| compose_cost_due(&mut said, t0 + Duration::from_secs(5 * k))).collect();
        assert_eq!(due, [true, true, true, false, false, false]);
        assert!(!compose_cost_due(&mut said, t0 + Duration::from_secs(10) + COMPOSE_COST_EVERY - Duration::from_secs(1)));
        assert!(compose_cost_due(&mut said, t0 + Duration::from_secs(10) + COMPOSE_COST_EVERY));
        assert!(!compose_cost_due(&mut said, t0 + Duration::from_secs(20) + COMPOSE_COST_EVERY));
        let mut own = vec![0.9; COMPOSE_COST_FRAMES - 1];
        assert!(compose_cost(&mut own, false, 0.9).is_some_and(|l| l.contains("with their own answer: median=0.900 max=0.900")));
    }

    /// Every switch of the effect is in the log (#63): off and on by the toggle key or the app's switch, and by Apply
    /// model edit; nothing while it stays as it is, and nothing for a session that starts switched on.
    #[test]
    fn the_log_says_when_the_effect_is_switched_off_and_on() {
        let last = std::sync::atomic::AtomicU8::new(u8::MAX);
        assert_eq!(effect_switch_change(&last, true, true), None, "starts on: nothing to say");
        assert_eq!(effect_switch_change(&last, true, true), None);
        let off = effect_switch_change(&last, false, true).expect("switched off");
        assert!(off.contains("switched off") && off.contains("toggle key"), "{off}");
        assert_eq!(effect_switch_change(&last, false, true), None, "said once per change");
        assert!(effect_switch_change(&last, true, true).expect("switched on").contains("switched on"));
        assert!(effect_switch_change(&last, true, false).expect("apply model off").contains("Apply model edit"));
        let last = std::sync::atomic::AtomicU8::new(u8::MAX);
        assert!(effect_switch_change(&last, false, true).is_some(), "a session that starts switched off says so");
    }

    /// What the Status tab reads for the finished frame's size (#63: its line said "full size" at half): the frame's own
    /// size is published beside the raster the model is shown, at the Model resolution Half and back at Full.
    #[test]
    fn the_channel_says_the_frames_size_beside_the_models_raster() {
        let (w, h) = (256u32, 192u32);
        let Some(mut rig) = PresentRig::new_with("frame-size", w, h, Some(|_| {})) else {
            eprintln!("the_channel_says_the_frames_size_beside_the_models_raster: no Vulkan device, skipping");
            return;
        };
        let read = |hdr: &neural_forge_protocol::ShmHeader| {
            let l = |a: &std::sync::atomic::AtomicU32| a.load(AtomicOrdering::Relaxed);
            ((l(&hdr.frame_width), l(&hdr.frame_height)), (l(&hdr.layer_width), l(&hdr.layer_height)), (l(&hdr.answered_w), l(&hdr.answered_h)))
        };
        for (scale, model) in [(0.5f32, (w / 2, h / 2)), (1.0, (w, h)), (0.5, (w / 2, h / 2))] {
            rig.hdr().working_scale_bits.store(scale.to_bits(), AtomicOrdering::Relaxed);
            let mut composed = 0;
            for k in 0..8usize {
                rig.upload(&flat(w, h, colour_of(k)));
                composed += usize::from(rig.present());
                std::thread::sleep(Duration::from_millis(2));
            }
            assert!(composed >= 4, "scale {scale}: only {composed} of 8 presents composed");
            let (frame, sent, answered) = read(rig.hdr());
            assert_eq!(frame, (w, h), "scale {scale}: the frame's own size");
            assert_eq!(sent, model, "scale {scale}: the raster the model is shown");
            assert_eq!(answered, model, "scale {scale}: the size the model answered at");
        }
        rig.finish();
    }

    /// The model on a second GPU never lays one frame's answer on another frame (#63): with a bar that moves every
    /// present and an answer that depends on the picture (the stand-in turns it red), each delayed present shows
    /// exactly what the synchronous present composes for the frame before it, pixel for pixel, at the Model
    /// resolution Half (the CPU pairs) and Full. An answer laid on the next frame would leave the old bar's red
    /// where the bar no longer is.
    #[test]
    fn the_delayed_present_composes_each_frame_with_its_own_answer() {
        fn redden(answer: &mut [u8]) {
            for px in answer.as_chunks_mut::<4>().0 {
                px[0] = (u16::from(px[0]) * 3 / 2).min(255) as u8;
                px[1] = (u16::from(px[1]) * 3 / 4) as u8;
            }
        }
        let _offloaded = Offloaded::on();
        let (w, h) = (128u32, 96u32);
        let bar = |k: usize| -> Vec<u8> {
            let at = (k as u32 * 12) % (w - 16);
            (0..w * h).flat_map(|i| if (at..at + 16).contains(&(i % w)) { [150, 140, 120, 255] } else { [60, 70, 80, 255] }).collect()
        };
        for scale in [0.5f32, 1.0] {
            // What each frame composes to with its own answer: the synchronous present.
            crate::preupscale::offload::set_active_for_test(false);
            let Some(mut rig) = PresentRig::new_with("own-answer-sync", w, h, Some(redden)) else {
                eprintln!("the_delayed_present_composes_each_frame_with_its_own_answer: no Vulkan device, skipping");
                return;
            };
            rig.hdr().working_scale_bits.store(scale.to_bits(), AtomicOrdering::Relaxed);
            let mut own = Vec::new();
            for k in 0..24usize {
                rig.upload(&bar(k));
                own.push(rig.present().then(|| rig.read_back()));
                std::thread::sleep(Duration::from_millis(2));
            }
            rig.finish();
            assert!(own.iter().flatten().count() >= 20, "the synchronous present composed too few frames");
            let edit = own
                .iter()
                .flatten()
                .zip((0..24).map(bar))
                .map(|(o, f)| o.iter().zip(&f).map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs()).max().unwrap())
                .max()
                .unwrap();
            assert!(edit > 30, "the stand-in's answer changes the picture ({edit} of 255)");
            // The same frames, delayed.
            crate::preupscale::offload::set_active_for_test(true);
            let mut rig = PresentRig::new_with("own-answer-delayed", w, h, Some(redden)).expect("a device, as above");
            rig.hdr().working_scale_bits.store(scale.to_bits(), AtomicOrdering::Relaxed);
            let (mut checked, mut worst) = (0, 0);
            for k in 0..24usize {
                rig.upload(&bar(k));
                if rig.present() && k > 0 {
                    let shown = rig.read_back();
                    if let Some(want) = own[k - 1].as_ref().filter(|_| shown != bar(k)) {
                        let diff = shown.iter().zip(want).map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs()).max().unwrap();
                        worst = worst.max(diff);
                        assert!(diff <= 1, "scale {scale}: present {k} differs from frame {}'s own composition by {diff} of 255", k - 1);
                        checked += 1;
                    }
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            rig.finish();
            eprintln!("own answer, scale {scale}: {checked} delayed presents compared with the synchronous composition, worst difference {worst} of 255");
            assert!(checked >= 18, "scale {scale}: only {checked} delayed presents were compared");
        }
    }

    /// Which presents count as shown with the model ([`showed_model`], the GPU trial's frames): those composed with an
    /// answer it gave. Not the server's echoes while its network loads, though they are composed, and not a frame shown
    /// as it was because its answer did not come. Where the present waits for its own answer, and one present late.
    #[test]
    fn only_a_frame_with_the_models_answer_counts_as_shown_with_it() {
        for offloaded in [false, true] {
            let guard = Offloaded::on();
            crate::preupscale::offload::set_active_for_test(offloaded);
            for scale in [0.5f32, 1.0] {
                let (w, h) = (128u32, 96u32);
                let Some(mut rig) = PresentRig::new_with("shown-with-model", w, h, Some(|_| {})) else {
                    eprintln!("only_a_frame_with_the_models_answer_counts_as_shown_with_it: no Vulkan device, skipping");
                    return;
                };
                rig.hdr().working_scale_bits.store(scale.to_bits(), AtomicOrdering::Relaxed);
                let (mut echoes, mut model, mut raw) = (0, 0, 0);
                for k in 0..60usize {
                    rig.evaluating.store(k >= 20, AtomicOrdering::Relaxed);
                    rig.answering.store(!(40..=41).contains(&k), AtomicOrdering::Relaxed);
                    rig.upload(&flat(w, h, colour_of(k)));
                    let composed = rig.present();
                    let what = format!("offloaded {offloaded}, scale {scale}, present {k}");
                    match k {
                        0..20 => {
                            assert!(!showed_model(), "{what}: the network still loads, and its echo counts as the model's");
                            echoes += usize::from(composed);
                        }
                        // The last echoes may still be on their way.
                        20..24 => {}
                        // The frame whose answer does not come: where it is shown one present late, at the next one.
                        40 | 41 => {
                            if k == 40 + usize::from(offloaded) {
                                assert!(!showed_model(), "{what}: a frame without its answer counts as the model's");
                                raw += usize::from(composed);
                            }
                        }
                        // Its late answer is dropped, and the presents after it find their way back.
                        42..48 => {}
                        _ => {
                            assert_eq!(showed_model(), composed, "{what}");
                            model += usize::from(composed);
                        }
                    }
                    std::thread::sleep(Duration::from_millis(3));
                }
                assert!(echoes >= 10 && model >= 20, "offloaded {offloaded}, scale {scale}: {echoes} echoes and {model} answers composed");
                assert_eq!(raw, usize::from(offloaded), "the frame without its answer is shown as it was one present late, and left alone otherwise");
                rig.finish();
            }
            drop(guard);
        }
    }

    /// A frame whose answer did not come is shown as it was in a Replace mode below Full: the kept frame itself, never
    /// the enlarged half-size proxy (which would blur it).
    #[test]
    fn a_frame_without_its_answer_is_shown_as_it_was_in_a_replace_mode() {
        let _offloaded = Offloaded::on();
        let (w, h) = (128u32, 96u32);
        let Some(mut rig) = PresentRig::new_with("delayed-raw", w, h, Some(|_| {})) else {
            eprintln!("a_frame_without_its_answer_is_shown_as_it_was_in_a_replace_mode: no Vulkan device, skipping");
            return;
        };
        rig.hdr().working_scale_bits.store(0.5f32.to_bits(), AtomicOrdering::Relaxed);
        rig.hdr().reversible_mode.store(neural_forge_protocol::enums::reversible_mode::NEUTWO_REPLACE, AtomicOrdering::Relaxed);
        let frame = |k: usize| -> Vec<u8> { test_game_frame(w, h).chunks(4).flat_map(|p| [p[0].wrapping_add(k as u8 * 3), p[1], p[2], 255]).collect() };
        let mut seen = false;
        let mut seen_unsent = false;
        for k in 0..40usize {
            rig.answering.store(!(20..=21).contains(&k), AtomicOrdering::Relaxed);
            rig.upload(&frame(k));
            let presented = rig.present();
            if k == 22 && presented {
                // Frame 21 could not be sent (the answer to 20 was still out): kept on the GPU as it was, shown now.
                let shown = rig.read_back();
                let want = frame(21);
                let worst = shown.iter().zip(&want).map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs()).max().unwrap_or(0);
                assert!(worst <= 2, "the unsent frame 21 came back changed (worst {worst})");
                seen_unsent = true;
            }
            if k == 21 && presented {
                let shown = rig.read_back();
                let want = frame(20);
                let worst = shown.iter().zip(&want).map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs()).max().unwrap_or(0);
                assert!(worst <= 2, "the frame without its answer came back changed (worst {worst}): the enlarged proxy, not the frame");
                seen = true;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(seen, "present 21 was not delayed");
        assert!(seen_unsent, "present 22 was not delayed");
        rig.finish();
    }

    /// A kept frame's answer is composed with the white point its proxy was encoded with, not the one the next present
    /// has: the same frames with the white point changed in between come out as without the change.
    #[test]
    fn a_kept_frame_is_composed_with_its_own_white_point() {
        let _offloaded = Offloaded::on();
        let (w, h) = (128u32, 96u32);
        let run = |change: bool| -> Option<Vec<u8>> {
            let mut rig = PresentRig::new_with(
                if change { "delayed-white-b" } else { "delayed-white-a" },
                w,
                h,
                Some(|a| {
                    for p in a.chunks_mut(4) {
                        p[0] /= 2;
                        p[1] = p[1] / 2 + 20;
                    }
                }),
            )?;
            let hdr = rig.hdr();
            hdr.working_scale_bits.store(0.5f32.to_bits(), AtomicOrdering::Relaxed);
            hdr.white_point_source.store(neural_forge_protocol::enums::white_point_source::MANUAL, AtomicOrdering::Relaxed);
            hdr.white_point_bits.store(1.0f32.to_bits(), AtomicOrdering::Relaxed);
            let mut out = None;
            for k in 0..30usize {
                if change && k == 25 {
                    rig.hdr().white_point_bits.store(4.0f32.to_bits(), AtomicOrdering::Relaxed);
                }
                rig.upload(&test_game_frame(w, h));
                if rig.present() && k == 25 {
                    out = Some(rig.read_back());
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            rig.finish();
            out
        };
        let Some(a) = run(false) else {
            eprintln!("a_kept_frame_is_composed_with_its_own_white_point: no Vulkan device, skipping");
            return;
        };
        let b = run(true).expect("present 25 composes");
        let worst = a.iter().zip(&b).map(|(x, y)| (i32::from(*x) - i32::from(*y)).abs()).max().unwrap_or(0);
        assert!(worst <= 1, "the white point changed after the frame was sent changed its composite (worst {worst})");
    }

    /// The model scratch is rebuilt when the frame's channel order changes at the same size: the
    /// blit converts formats, so a scratch kept from an RGBA swapchain hands a BGRA one's proxy
    /// over in RGBA order (red and blue swapped against what the frame info says).
    #[test]
    fn model_scratch_is_rebuilt_when_the_channel_order_changes() {
        let Some((_entry, instance, physical_device, device, queue, queue_family)) = test_device() else {
            eprintln!("model_scratch_is_rebuilt_when_the_channel_order_changes: no Vulkan loader/ICD, skipping");
            return;
        };
        let (width, height) = (8u32, 8u32);
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.expect("the test's own command pool");
        // Exact u8 values in every channel, so the conversions round nowhere.
        let color = [100.0 / 255.0, 150.0 / 255.0, 200.0 / 255.0, 1.0];
        let (image, image_memory) = make_filled_present_src_image(&device, &mem_props, queue, pool, width, height, color);
        let mut pipeline = None;
        assert!(ensure_pipeline(&mut pipeline, &device, &instance, physical_device, queue_family, u64::from(width * height * 4)));
        let p = pipeline.as_mut().unwrap();
        // Without the encode: the bytes checked are the blit's, which the encode would rescale.
        if let Some(pass) = p.encode.take() {
            // SAFETY: nothing has been submitted against it.
            unsafe { pass.destroy(&device) };
        }
        let push = crate::composition::encode_pass::EncodePush { white_point: 1.0, bgr_order: 0, reversible_mode: 0 };
        let mut capture = |format: vk::Format, proxy_format: u32| -> Vec<u8> {
            assert!(submit_pipeline_capture(
                p,
                Slot::Primary,
                &device,
                &instance,
                physical_device,
                queue,
                image,
                vk::ImageLayout::PRESENT_SRC_KHR,
                width,
                height,
                proxy_format,
                Some((4, 4, format, false)),
                push
            ));
            unsafe { device.queue_wait_idle(queue) }.unwrap();
            let (mut full, mut model) = (Vec::new(), Vec::new());
            let (done, dims) = poll_pipeline_capture(p, Slot::Primary, &device, &mut full, &mut model);
            assert!(done.is_some() && dims == Some((4, 4)), "the capture and its scaled proxy completed");
            model
        };
        let rgba = capture(vk::Format::R8G8B8A8_UNORM, neural_forge_protocol::enums::proxy_format::RGBA8);
        assert!(rgba.as_chunks::<4>().0.iter().all(|px| *px == [100, 150, 200, 255]), "the RGBA scratch holds the frame in RGBA order: {:?}", &rgba[..4]);
        let bgra = capture(vk::Format::B8G8R8A8_UNORM, neural_forge_protocol::enums::proxy_format::BGRA8);
        assert!(bgra.as_chunks::<4>().0.iter().all(|px| *px == [200, 150, 100, 255]), "the same-size BGRA proxy is in BGRA order: {:?}", &bgra[..4]);
        // SAFETY: the queue is idle; nothing references any of these any more.
        unsafe {
            destroy_pipeline(pipeline, &device);
            device.destroy_image(image, None);
            device.free_memory(image_memory, None);
            device.destroy_command_pool(pool, None);
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    /// An image of `format` holding exactly `bytes` (no conversion: a buffer copy), in `PRESENT_SRC_KHR`.
    #[allow(clippy::too_many_arguments)]
    fn make_present_src_image_with_bytes(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        queue: vk::Queue,
        pool: vk::CommandPool,
        width: u32,
        height: u32,
        format: vk::Format,
        bytes: &[u8],
    ) -> (vk::Image, vk::DeviceMemory) {
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let memory_type = |bits: u32, flags: vk::MemoryPropertyFlags| {
            (0..mem_props.memory_type_count).find(|&i| bits & (1 << i) != 0 && mem_props.memory_types[i as usize].property_flags.contains(flags)).unwrap()
        };
        unsafe {
            let image = device.create_image(&image_info, None).unwrap();
            let reqs = device.get_image_memory_requirements(image);
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(reqs.size)
                .memory_type_index(memory_type(reqs.memory_type_bits, vk::MemoryPropertyFlags::empty()));
            let memory = device.allocate_memory(&alloc, None).unwrap();
            device.bind_image_memory(image, memory, 0).unwrap();
            let staging =
                device.create_buffer(&vk::BufferCreateInfo::default().size(bytes.len() as u64).usage(vk::BufferUsageFlags::TRANSFER_SRC), None).unwrap();
            let reqs = device.get_buffer_memory_requirements(staging);
            let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let alloc = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(memory_type(reqs.memory_type_bits, host));
            let staging_memory = device.allocate_memory(&alloc, None).unwrap();
            device.bind_buffer_memory(staging, staging_memory, 0).unwrap();
            let ptr = device.map_memory(staging_memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            device.unmap_memory(staging_memory);
            let cmd = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
                )
                .unwrap()[0];
            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            let to_dst =
                barrier(image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_dst],
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                .image_extent(vk::Extent3D { width, height, depth: 1 });
            device.cmd_copy_buffer_to_image(cmd, staging, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
            let to_present = barrier(
                image,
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
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd))], vk::Fence::null()).unwrap();
            device.queue_wait_idle(queue).unwrap();
            device.free_command_buffers(pool, &[cmd]);
            device.destroy_buffer(staging, None);
            device.free_memory(staging_memory, None);
            (image, memory)
        }
    }

    /// An sRGB frame reaches the model as its own bytes. The model scratch takes the frame's sRGB-ness
    /// (`model_scratch_format`): a blit from an `*_SRGB` frame into a UNORM scratch decoded it to linear
    /// light, and the encode (which decodes sRGB itself) then gave the model a frame decoded twice, crushed
    /// toward black. At 1:1, without the encode, the scratch holds exactly the frame's bytes; with the encode
    /// (its storage view over the sRGB scratch through `EXTENDED_USAGE`), the model gets exactly what it gets
    /// from a UNORM frame of the same bytes.
    #[test]
    fn an_srgb_frame_reaches_the_model_as_its_own_bytes() {
        let Some((_entry, instance, physical_device, device, queue, queue_family)) = test_device() else {
            eprintln!("an_srgb_frame_reaches_the_model_as_its_own_bytes: no Vulkan loader/ICD, skipping");
            return;
        };
        let (width, height) = (16u32, 8u32);
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.unwrap();
        // Every byte value 0..=255 in each colour channel somewhere (128 pixels, two each), alpha opaque.
        let bytes: Vec<u8> = (0..width * height).flat_map(|i| [(i * 2) as u8, (255 - i * 2) as u8, (i * 2 + 1) as u8, 255]).collect();
        let capture = |p: &mut CapturePipeline, image: vk::Image, proxy_format: u32, scratch: vk::Format| -> (Vec<u8>, bool) {
            assert!(submit_pipeline_capture(
                p,
                Slot::Primary,
                &device,
                &instance,
                physical_device,
                queue,
                image,
                vk::ImageLayout::PRESENT_SRC_KHR,
                width,
                height,
                proxy_format,
                Some((width, height, scratch, true)),
                crate::composition::encode_pass::EncodePush {
                    white_point: 1.0,
                    bgr_order: u32::from(proxy_format == neural_forge_protocol::enums::proxy_format::BGRA8),
                    reversible_mode: 0
                },
            ));
            unsafe { device.queue_wait_idle(queue) }.unwrap();
            let (mut full, mut model) = (Vec::new(), Vec::new());
            let (done, dims) = poll_pipeline_capture(p, Slot::Primary, &device, &mut full, &mut model);
            assert!(done.is_some() && dims == Some((width, height)), "the capture and its model scratch completed");
            assert_eq!(full, bytes, "the full-resolution capture is a raw copy");
            let encoded = p.slots[Slot::Primary.index()].model.as_ref().is_some_and(|m| m.encode_set.is_some());
            (model, encoded)
        };
        for (srgb_format, unorm_format, proxy_format) in [
            (vk::Format::B8G8R8A8_SRGB, vk::Format::B8G8R8A8_UNORM, neural_forge_protocol::enums::proxy_format::BGRA8),
            (vk::Format::R8G8B8A8_SRGB, vk::Format::R8G8B8A8_UNORM, neural_forge_protocol::enums::proxy_format::RGBA8),
        ] {
            let bgr = proxy_format == neural_forge_protocol::enums::proxy_format::BGRA8;
            let scratch = model_scratch_format(proxy_format, bgr, crate::swapchain::is_srgb(srgb_format)).unwrap();
            let (srgb_image, srgb_memory) = make_present_src_image_with_bytes(&device, &mem_props, queue, pool, width, height, srgb_format, &bytes);
            let (unorm_image, unorm_memory) = make_present_src_image_with_bytes(&device, &mem_props, queue, pool, width, height, unorm_format, &bytes);
            let mut pipeline = None;
            assert!(ensure_pipeline(&mut pipeline, &device, &instance, physical_device, queue_family, bytes.len() as u64));
            let p = pipeline.as_mut().unwrap();
            // With the encode: the same proxy as from the UNORM frame of the same bytes.
            let (from_srgb, encoded) = capture(p, srgb_image, proxy_format, scratch);
            assert!(encoded, "{srgb_format:?}: the encode runs over the sRGB scratch");
            let unorm_scratch = model_scratch_format(proxy_format, bgr, false).unwrap();
            let (from_unorm, encoded) = capture(p, unorm_image, proxy_format, unorm_scratch);
            assert!(encoded);
            assert!(
                from_srgb == from_unorm,
                "{srgb_format:?}: the encoded proxy differs from the UNORM frame's: {:?} vs {:?}",
                &from_srgb[..16],
                &from_unorm[..16]
            );
            // Without the encode: the scratch holds the frame's own bytes.
            if let Some(pass) = p.encode.take() {
                // SAFETY: the queue is idle.
                unsafe {
                    for slot in &mut p.slots {
                        if let Some(model) = slot.model.take() {
                            model.destroy(&device, Some(&pass));
                        }
                    }
                    pass.destroy(&device);
                }
            }
            let (raw, encoded) = capture(p, srgb_image, proxy_format, scratch);
            assert!(!encoded);
            assert!(raw == bytes, "{srgb_format:?}: the scratch is not the frame's bytes: {:?} vs {:?}", &raw[..16], &bytes[..16]);
            // SAFETY: the queue is idle; nothing references any of these any more.
            unsafe {
                destroy_pipeline(pipeline, &device);
                device.destroy_image(srgb_image, None);
                device.free_memory(srgb_memory, None);
                device.destroy_image(unorm_image, None);
                device.free_memory(unorm_memory, None);
            }
        }
        unsafe {
            device.destroy_command_pool(pool, None);
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    /// Resets [`TEST_FAIL_MODEL_SCRATCH`] when dropped, even when the test fails.
    struct ScratchFailure;
    impl ScratchFailure {
        fn on() -> Self {
            TEST_FAIL_MODEL_SCRATCH.with(|f| f.set(true));
            Self
        }
    }
    impl Drop for ScratchFailure {
        fn drop(&mut self) {
            TEST_FAIL_MODEL_SCRATCH.with(|f| f.set(false));
        }
    }

    /// Frame hold keeps the proxy the model was actually sent. When the model scratch cannot be
    /// built the capture sends the full frame, and the hold must keep that, not the (empty or
    /// stale) model scratch.
    #[test]
    fn frame_hold_keeps_the_full_frame_when_the_model_scratch_cannot_be_built() {
        let _mode = TEST_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (width, height) = (256u32, 192u32);
        let Some(mut rig) = PresentRig::new("hold-no-scratch", width, height) else {
            eprintln!("frame_hold_keeps_the_full_frame_when_the_model_scratch_cannot_be_built: no Vulkan loader/ICD, skipping");
            return;
        };
        rig.hdr().working_scale_bits.store(0.5f32.to_bits(), AtomicOrdering::Relaxed);
        rig.hdr().hold_frame.store(1, AtomicOrdering::Relaxed);
        let _failure = ScratchFailure::on();
        let frame = test_game_frame(width, height);
        let composed = rig.present_until_composed(&frame);
        let held = HELD.lock().unwrap_or_else(|e| e.into_inner()).take();
        rig.finish();
        assert!(composed, "the full-size fallback still composes");
        let held = held.expect("frame hold took the frame");
        assert_eq!(held.sent, (width, height), "without a scratch the full frame is sent");
        assert_eq!(held.original, frame, "the held frame is the captured one");
        assert_eq!(held.proxy, held.original, "the held proxy is what was sent: the full frame");
    }

    /// A carried answer (model interval 2) is composed against the small proxy it was computed
    /// from, even when a later capture refilled the model scratch with another frame whose request
    /// then went unanswered. The carried frame must come out exactly as without that failed present.
    #[test]
    fn a_carried_answer_is_composed_against_its_own_proxy() {
        let _mode = TEST_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (width, height) = (256u32, 192u32);
        let frame_a = test_game_frame(width, height);
        let frame_b: Vec<u8> = frame_a.iter().enumerate().map(|(i, &v)| if i % 4 == 3 { v } else { 255 - v }).collect();
        let carried = |failed_present_between: bool| -> Option<Vec<u8>> {
            let mut rig = PresentRig::new("carry-proxy", width, height)?;
            rig.hdr().working_scale_bits.store(0.5f32.to_bits(), AtomicOrdering::Relaxed);
            let (mw, mh) = scaled_dims(width, height, 0.5);
            // The model's answer: frame A's small proxy-sized pattern, brightened. Never rewritten.
            let answer: Vec<u8> = test_game_frame(mw, mh).iter().enumerate().map(|(i, &v)| if i % 4 == 3 { v } else { v.saturating_add(25) }).collect();
            let (ptr, capacity) = rig.shm.answer_region(Slot::Primary).expect("the answer region");
            assert!(capacity >= answer.len());
            // SAFETY: the region is the rig's own live mapping, `capacity` bytes long.
            unsafe { std::ptr::copy_nonoverlapping(answer.as_ptr(), ptr, answer.len()) };
            assert!(rig.present_until_composed(&frame_a), "frame A composes");
            if failed_present_between {
                rig.answering.store(false, AtomicOrdering::Relaxed);
                rig.upload(&frame_b);
                assert!(!rig.present(), "frame B's request goes unanswered");
                assert_eq!(untouched_reason(), reason::NO_ANSWER);
            }
            rig.hdr().model_interval.store(2, AtomicOrdering::Relaxed);
            // An odd present carries with model interval 2.
            rig.state.inflight[Slot::Primary.index()].presents = 1;
            rig.upload(&frame_a);
            let asked_before = rig.hdr().seq_req.load(AtomicOrdering::Relaxed);
            assert!(rig.present(), "the carried present composites");
            assert_eq!(rig.hdr().seq_req.load(AtomicOrdering::Relaxed), asked_before, "a carried present asks nothing");
            let out = rig.read_back();
            rig.finish();
            Some(out)
        };
        let Some(reference) = carried(false) else {
            eprintln!("a_carried_answer_is_composed_against_its_own_proxy: no Vulkan loader/ICD, skipping");
            return;
        };
        let after_failure = carried(true).expect("the device was there a moment ago");
        assert_ne!(reference, frame_a, "the carried answer changes the frame, or this test proves nothing");
        let differing = reference.iter().zip(&after_failure).filter(|(a, b)| a != b).count();
        assert_eq!(differing, 0, "a failed present in between changed {differing} bytes of the carried frame");
    }

    /// One present, from the test's side: what `run` returned, and the image after the returned
    /// semaphore (if any) was waited on.
    struct Presented {
        composed: bool,
        asked: bool,
        /// The present left no CPU copy of the frame or the answer behind: the zero-copy path.
        cpu_pair_empty: bool,
        image: Vec<u8>,
    }

    /// Drives the synchronous present with direct capture (`VK_EXT_external_memory_host` enabled
    /// on a real device) against a fake model server whose answer is the proxy with RGB inverted, from
    /// the same starting frame every time: `warm-up` presents until the first composite, then
    /// `presents` more with `model_interval`. `zero_copy: false` runs the identical present with
    /// the CPU copies, the reference. `scribble` overwrites the answer and proxy regions before
    /// every carried present, standing in for a late answer landing, or anything else that
    /// writes the shared regions between model runs. `hold` turns frame hold on. `None` when the
    /// device has no `VK_EXT_external_memory_host`.
    ///
    /// `path` is the shm file, shared by every sequence of one test: imported host memory may be
    /// backed with real pages that are held until the process exits (measured: about 250 MB of
    /// tmpfs per file on Intel ANV when the whole proxy region was imported), so each test uses
    /// one file and removes it.
    fn direct_present_sequence(path: &str, zero_copy: bool, model_interval: u32, presents: usize, scribble: bool, hold: bool) -> Option<Vec<Presented>> {
        let (_entry, instance, physical_device, device, queue, queue_family, supported) = test_device_with_external_memory_host()?;
        if !supported {
            unsafe {
                device.destroy_device(None);
                instance.destroy_instance(None);
            }
            return None;
        }
        TEST_NO_ZERO_COPY.store(!zero_copy, AtomicOrdering::Relaxed);
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                TEST_NO_ZERO_COPY.store(false, AtomicOrdering::Relaxed);
                *HELD.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
        }
        let _reset = Reset;

        let (width, height) = (16u32, 16u32);
        let frame_bytes = (width * height * 4) as usize;
        let mut shm = ShmClient::default();
        assert!(shm.test_open_at(path));
        let hdr_ptr = shm.test_header_ptr();
        let hdr = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
        // An earlier sequence on the same file may have left these set.
        hdr.model_interval.store(1, AtomicOrdering::Relaxed);
        hdr.seq_resp.store(hdr.seq_req.load(AtomicOrdering::Relaxed), AtomicOrdering::Relaxed);
        hdr.server_state.store(neural_forge_protocol::enums::server_state::RUNNING, AtomicOrdering::Relaxed);
        // The measured white point would depend on the meter's process-wide phase.
        hdr.white_point_source.store(neural_forge_protocol::enums::white_point_source::MANUAL, AtomicOrdering::Relaxed);
        hdr.hold_frame.store(u32::from(hold), AtomicOrdering::Relaxed);
        let proxy_region = shm.proxy_region(Slot::Primary).unwrap().0 as usize;
        let answer_region = shm.answer_region(Slot::Primary).unwrap().0 as usize;

        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);
        // Read before the thread starts, so a late-scheduled thread can't take the first
        // request as already seen.
        // SAFETY: the mapping outlives this read.
        let first_seen = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) }.seq_req.load(AtomicOrdering::Relaxed);
        let server = std::thread::spawn(move || {
            // SAFETY: the mapping outlives this thread (joined before the sequence returns).
            let hdr = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
            let mut last_seen = first_seen;
            while !stop_clone.load(AtomicOrdering::Relaxed) {
                hdr.server_heartbeat.fetch_add(1, AtomicOrdering::Relaxed);
                let req = hdr.seq_req.load(AtomicOrdering::Relaxed);
                if req != 0 && req != last_seen {
                    last_seen = req;
                    std::sync::atomic::fence(AtomicOrdering::Acquire);
                    // SAFETY: both regions are at least `frame_bytes` long, and the layer neither
                    // reads the answer nor writes the proxy while a request is outstanding.
                    let proxy = unsafe { std::slice::from_raw_parts(proxy_region as *const u8, frame_bytes) };
                    let answer = unsafe { std::slice::from_raw_parts_mut(answer_region as *mut u8, frame_bytes) };
                    for (a, p) in answer.as_chunks_mut::<4>().0.iter_mut().zip(proxy.as_chunks::<4>().0.iter()) {
                        a.copy_from_slice(&[255 - p[0], 255 - p[1], 255 - p[2], p[3]]);
                    }
                    hdr.server_eval_ms_bits.store(1.5f32.to_bits(), AtomicOrdering::Relaxed);
                    hdr.answered_w.store(hdr.width.load(AtomicOrdering::Relaxed), AtomicOrdering::Relaxed);
                    hdr.answered_h.store(hdr.height.load(AtomicOrdering::Relaxed), AtomicOrdering::Relaxed);
                    std::sync::atomic::fence(AtomicOrdering::Release);
                    hdr.seq_resp.store(req, AtomicOrdering::Relaxed);
                }
                std::thread::sleep(Duration::from_micros(500));
            }
        });

        let proxy_format = neural_forge_protocol::enums::proxy_format::RGBA8;
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.unwrap();
        let (image, image_memory) = make_present_src_image(&device, &mem_props, queue, pool, width, height);
        let game_frame = test_game_frame(width, height);
        let mut pipeline: Option<CapturePipeline> = None;
        let mut direct: [Option<DirectCapture>; 2] = [None, None];
        let mut gpu_compose: Option<crate::composition::gpu::GpuCompose> = None;
        let mut original_scratch = Vec::new();
        let mut model_scratch = Vec::new();
        let mut answer_scratch = Vec::new();
        let mut raw_answer_base = Vec::new();
        let mut raw_answer_generation = 0u64;
        let mut last_answer = Vec::new();
        let mut last_answer_dims = (0u32, 0u32);
        let mut last_answer_encoded = false;
        let mut inflight: [Inflight; 2] = Default::default();
        let mut bootstrap_complete = false;

        let mut out = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        while out.len() < presents + 1 && Instant::now() < deadline {
            if out.len() == 1 {
                hdr.model_interval.store(model_interval, AtomicOrdering::Relaxed);
            }
            let carrying = !out.is_empty() && model_interval > 1 && !inflight[0].presents.is_multiple_of(u64::from(model_interval));
            if scribble && carrying {
                // SAFETY: no request is outstanding (every present so far resolved its own).
                unsafe {
                    std::ptr::write_bytes(answer_region as *mut u8, 0x11, frame_bytes);
                    std::ptr::write_bytes(proxy_region as *mut u8, 0xee, frame_bytes);
                }
            }
            // The game draws its frame (the same one every time, so a carried answer still applies
            // in full rather than being faded out as motion).
            upload_present_src(&device, &mem_props, queue, pool, image, width, height, &game_frame);
            let before = hdr.seq_req.load(AtomicOrdering::Relaxed);
            // SAFETY: `image` is this test's own, currently `PRESENT_SRC_KHR`; one thread.
            let sem = unsafe {
                run(
                    &device,
                    &instance,
                    physical_device,
                    queue,
                    queue_family,
                    image,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    image,
                    width,
                    height,
                    proxy_format,
                    false,
                    ScratchSource::default(),
                    &mut pipeline,
                    &mut direct,
                    &mut true,
                    &mut gpu_compose,
                    &mut shm,
                    &mut original_scratch,
                    &mut model_scratch,
                    &mut inflight,
                    &mut bootstrap_complete,
                    &mut answer_scratch,
                    &mut raw_answer_base,
                    &mut raw_answer_generation,
                    &mut last_answer,
                    &mut last_answer_dims,
                    &mut last_answer_encoded,
                )
            };
            let Some(sem) = sem else {
                assert!(out.is_empty(), "every present after the first composite composes");
                std::thread::sleep(Duration::from_millis(2));
                continue;
            };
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
            assert!(direct[0].is_some() && pipeline.is_none(), "the sequence must run on direct capture");
            out.push(Presented {
                composed: true,
                asked: hdr.seq_req.load(AtomicOrdering::Relaxed) != before,
                cpu_pair_empty: last_answer.is_empty() && original_scratch.is_empty(),
                image: read_back_present_src(&device, &mem_props, queue, pool, image, width, height),
            });
        }
        assert_eq!(out.len(), presents + 1, "the sequence ran out of time");
        let alignment = min_imported_host_pointer_alignment(&instance, physical_device).unwrap();
        assert_eq!(
            direct[0].as_ref().map(|d| d.buf.capacity),
            Some((frame_bytes as u64).div_ceil(alignment) * alignment),
            "the direct capture imports the frame's own bytes, not the whole region"
        );
        if hold {
            assert!(
                HELD.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|h| h.original.len() == frame_bytes),
                "frame hold holds the frame on the CPU"
            );
            assert!(!last_answer.is_empty() && !raw_answer_base.is_empty(), "frame hold composes the CPU pair");
            assert!(!gpu_compose.as_ref().unwrap().holds_generation(raw_answer_generation), "frame hold never takes the zero-copy path");
        }

        stop.store(true, AtomicOrdering::Relaxed);
        server.join().unwrap();
        unsafe {
            device.device_wait_idle().unwrap();
            device.destroy_image(image, None);
            device.free_memory(image_memory, None);
            device.destroy_command_pool(pool, None);
            destroy_pipeline(pipeline, &device);
            for slot in direct {
                destroy_direct_capture(slot, &device);
            }
            if let Some(gpu) = gpu_compose {
                gpu.destroy(&device);
            }
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
        Some(out)
    }

    /// The delayed present across its paths (the model on a second GPU): zero-copy, then the CPU pairs (zero-copy
    /// refused), then zero-copy again, with an answer withheld and a stall of the game. Every present shows the frame
    /// before it, or, where the delay starts again (the first present, each switch of path, the stall), its own frame
    /// once.
    #[test]
    fn the_delayed_present_keeps_its_cadence_across_paths_and_stalls() {
        let _mode = TEST_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some((_entry, instance, physical_device, device, queue, queue_family, supported)) = test_device_with_external_memory_host() else {
            eprintln!("the_delayed_present_keeps_its_cadence_across_paths_and_stalls: no Vulkan device, skipping");
            return;
        };
        if !supported {
            unsafe {
                device.destroy_device(None);
                instance.destroy_instance(None);
            }
            eprintln!("the_delayed_present_keeps_its_cadence_across_paths_and_stalls: no VK_EXT_external_memory_host, skipping");
            return;
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                TEST_NO_ZERO_COPY.store(false, AtomicOrdering::Relaxed);
                crate::preupscale::offload::set_active_for_test(false);
            }
        }
        let _reset = Reset;
        crate::preupscale::offload::set_active_for_test(true);
        let path = scratch_path("delayed-paths");
        let _cleanup = RemoveScratch(path.clone());
        let (width, height) = (16u32, 16u32);
        let frame_bytes = (width * height * 4) as usize;
        let mut shm = ShmClient::default();
        assert!(shm.test_open_at(&path));
        let hdr_ptr = shm.test_header_ptr();
        let hdr = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
        hdr.model_interval.store(1, AtomicOrdering::Relaxed);
        hdr.server_state.store(neural_forge_protocol::enums::server_state::RUNNING, AtomicOrdering::Relaxed);
        hdr.white_point_source.store(neural_forge_protocol::enums::white_point_source::MANUAL, AtomicOrdering::Relaxed);
        let proxy_region = shm.proxy_region(Slot::Primary).unwrap().0 as usize;
        let answer_region = shm.answer_region(Slot::Primary).unwrap().0 as usize;
        let (stop, withhold) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let (stop_clone, withhold_clone) = (Arc::clone(&stop), Arc::clone(&withhold));
        let first_seen = hdr.seq_req.load(AtomicOrdering::Relaxed);
        let server = std::thread::spawn(move || {
            // SAFETY: the mapping outlives this thread (joined below).
            let hdr = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
            let mut last_seen = first_seen;
            while !stop_clone.load(AtomicOrdering::Relaxed) {
                hdr.server_heartbeat.fetch_add(1, AtomicOrdering::Relaxed);
                let req = hdr.seq_req.load(AtomicOrdering::Relaxed);
                if req != 0 && req != last_seen {
                    last_seen = req;
                    if withhold_clone.swap(false, AtomicOrdering::Relaxed) {
                        continue;
                    }
                    std::sync::atomic::fence(AtomicOrdering::Acquire);
                    // SAFETY: both regions hold the frame; the layer reads neither while the request is out.
                    unsafe { std::ptr::copy_nonoverlapping(proxy_region as *const u8, answer_region as *mut u8, frame_bytes) };
                    hdr.answered_w.store(hdr.width.load(AtomicOrdering::Relaxed), AtomicOrdering::Relaxed);
                    hdr.answered_h.store(hdr.height.load(AtomicOrdering::Relaxed), AtomicOrdering::Relaxed);
                    std::sync::atomic::fence(AtomicOrdering::Release);
                    hdr.seq_resp.store(req, AtomicOrdering::Relaxed);
                }
                std::thread::sleep(Duration::from_micros(300));
            }
        });
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.unwrap();
        let (image, image_memory) = make_present_src_image(&device, &mem_props, queue, pool, width, height);
        let mut s = RunState::default();
        let (mut own, mut previous, mut starts_allowed) = (0, 0, 1);
        let mut own_at = Vec::new();
        for k in 0..120usize {
            match k {
                30 => {
                    TEST_NO_ZERO_COPY.store(true, AtomicOrdering::Relaxed);
                    starts_allowed += 1;
                }
                50 => withhold.store(true, AtomicOrdering::Relaxed),
                70 => {
                    TEST_NO_ZERO_COPY.store(false, AtomicOrdering::Relaxed);
                    starts_allowed += 1;
                }
                90 => {
                    std::thread::sleep(Duration::from_millis(300));
                    starts_allowed += 1;
                }
                _ => {}
            }
            upload_present_src(&device, &mem_props, queue, pool, image, width, height, &flat(width, height, colour_of(k)));
            // SAFETY: `image` is this test's own, PRESENT_SRC_KHR; one thread.
            let sem = unsafe {
                run(
                    &device,
                    &instance,
                    physical_device,
                    queue,
                    queue_family,
                    image,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    image,
                    width,
                    height,
                    neural_forge_protocol::enums::proxy_format::RGBA8,
                    false,
                    ScratchSource::default(),
                    &mut s.pipeline,
                    &mut s.direct,
                    &mut true,
                    &mut s.gpu_compose,
                    &mut shm,
                    &mut s.original_scratch,
                    &mut s.model_scratch,
                    &mut s.inflight,
                    &mut s.bootstrap_complete,
                    &mut s.answer_scratch,
                    &mut s.raw_answer_base,
                    &mut s.raw_answer_generation,
                    &mut s.last_answer,
                    &mut s.last_answer_dims,
                    &mut s.last_answer_encoded,
                )
            };
            if let Some(sem) = sem {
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
            }
            let shown = read_back_present_src(&device, &mem_props, queue, pool, image, width, height);
            if k == 0 {
                // The first present opens the channel: nothing is delayed yet.
                continue;
            }
            if near(&shown, colour_of(k - 1), 3) {
                previous += 1;
            } else {
                assert!(near(&shown, colour_of(k), 3), "present {k} shows {:?}: neither frame {k} nor the frame before it", &shown[..4]);
                own += 1;
                own_at.push(k);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        // CPU path: its pairs were freed when the zero-copy path came back.
        assert!(s.inflight[0].kept_cpu.iter().all(|k| k.original.is_empty()), "the CPU pairs are freed on the zero-copy path");
        assert!(own <= starts_allowed, "{own} presents showed their own frame (at {own_at:?}); the delay starts only {starts_allowed} times");
        assert!(previous >= 110, "only {previous} of 120 presents showed the frame before them");
        stop.store(true, AtomicOrdering::Relaxed);
        server.join().unwrap();
        unsafe {
            device.device_wait_idle().unwrap();
            device.destroy_image(image, None);
            device.free_memory(image_memory, None);
            device.destroy_command_pool(pool, None);
            destroy_pipeline(s.pipeline.take(), &device);
            for slot in std::mem::take(&mut s.direct) {
                destroy_direct_capture(slot, &device);
            }
            if let Some(gpu) = s.gpu_compose.take() {
                gpu.destroy(&device);
            }
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    /// The delayed present with the relay (`composition::pace`): after a run of answered frames the presents hand their
    /// frames over and wait only for the answers, and every frame is still shown exactly one present late. A frame
    /// whose answer never comes is given up by the relay and goes out as it was kept, the presents take their waits
    /// back (the channel's own rules end the request that is still out), and the relay has the frames again once the
    /// answers come every frame. A stall of the game starts the delay again, as it does without the relay.
    #[test]
    fn the_delayed_present_with_the_relay_shows_each_frame_one_present_late() {
        relay_presents(false, false);
    }

    /// The same with the answers waited for on the GPU: the other device (a second device of the test driver) submits
    /// each frame's work and publishes that submission's sync fd before the answer is in; the present's compose and
    /// its next send wait on it, and the present itself for nothing but that submission. Every frame is still shown
    /// one present late, through the same withheld answer and stall.
    #[test]
    fn the_delayed_present_waits_for_the_answers_on_the_gpu_and_shows_each_frame_one_present_late() {
        relay_presents(true, false);
    }

    /// The relay's present (`paced_present`) of a 10-bit SDR frame composes its answer with the sRGB transfer, like the
    /// delayed present: each present shows exactly the frame before it, in its own colours (composed as HDR10 they
    /// would come out far off).
    #[test]
    fn the_delayed_present_with_the_relay_composes_a_10bit_sdr_frame_as_sdr() {
        relay_presents(false, true);
    }

    fn relay_presents(on_gpu: bool, sdr10: bool) {
        assert!(!(on_gpu && sdr10), "the 10-bit SDR run is the CPU-answer relay");
        // A 10-bit SDR frame (`A2B10G10R10`, `SDR10_RGB`): the colour's 8-bit values times four, as raw words.
        let words_of = |k: usize, width: u32, height: u32| -> Vec<u8> {
            let c = colour_of(k).map(|v| u32::from(v) * 4 + 2);
            (0..width * height).flat_map(|_| (c[0] | c[1] << 10 | c[2] << 20 | 3 << 30).to_le_bytes()).collect()
        };
        // What a shown frame holds, as the 8-bit picture `near` compares.
        let as_8bit = |shown: &[u8]| -> Vec<u8> {
            if !sdr10 {
                return shown.to_vec();
            }
            shown
                .chunks(4)
                .flat_map(|p| {
                    let w = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    [((w & 1023) >> 2) as u8, (((w >> 10) & 1023) >> 2) as u8, (((w >> 20) & 1023) >> 2) as u8, 255]
                })
                .collect()
        };
        let _mode = TEST_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some((_entry, instance, physical_device, device, queue, queue_family, supported)) = test_device_with_external_memory_host() else {
            eprintln!("the_delayed_present_with_the_relay_shows_each_frame_one_present_late: no Vulkan device, skipping");
            return;
        };
        if !supported {
            unsafe {
                device.destroy_device(None);
                instance.destroy_instance(None);
            }
            eprintln!("the_delayed_present_with_the_relay_shows_each_frame_one_present_late: no VK_EXT_external_memory_host, skipping");
            return;
        }
        struct Reset(vk::Device);
        impl Drop for Reset {
            fn drop(&mut self) {
                crate::preupscale::offload::set_active_for_test(false);
                crate::composition::pace::note_semaphore_fd(self.0, false);
            }
        }
        let _reset = Reset(device.handle());
        crate::preupscale::offload::set_active_for_test(true);
        let other = if on_gpu { crate::composition::pace::test_support::OtherDevice::open() } else { None };
        if on_gpu && other.is_none() {
            unsafe {
                device.destroy_device(None);
                instance.destroy_instance(None);
            }
            eprintln!("the_delayed_present_waits_for_the_answers_on_the_gpu: no sync-fd semaphores, skipping");
            return;
        }
        crate::composition::pace::note_semaphore_fd(device.handle(), on_gpu);
        let gated_before = crate::composition::pace::GATED_TOTAL.load(AtomicOrdering::Relaxed);
        let path = scratch_path(if on_gpu { "delayed-gated" } else { "delayed-paced" });
        let _cleanup = RemoveScratch(path.clone());
        let (width, height) = (16u32, 16u32);
        let frame_bytes = (width * height * 4) as usize;
        let mut shm = ShmClient::default();
        assert!(shm.test_open_at(&path));
        let hdr_ptr = shm.test_header_ptr();
        let hdr = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
        hdr.model_interval.store(1, AtomicOrdering::Relaxed);
        hdr.server_state.store(neural_forge_protocol::enums::server_state::RUNNING, AtomicOrdering::Relaxed);
        hdr.white_point_source.store(neural_forge_protocol::enums::white_point_source::MANUAL, AtomicOrdering::Relaxed);
        let proxy_region = shm.proxy_region(Slot::Primary).unwrap().0 as usize;
        let answer_region = shm.answer_region(Slot::Primary).unwrap().0 as usize;
        let sdr10_words = sdr10;
        let (stop, withhold) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let (stop_clone, withhold_clone) = (Arc::clone(&stop), Arc::clone(&withhold));
        // A server that gives up on a frame after its device's submission: the fd is published, the answer region is
        // not written (it still holds the answer before) and the request is never answered.
        let given_up = Arc::new(AtomicBool::new(false));
        let given_up_clone = Arc::clone(&given_up);
        let first_seen = hdr.seq_req.load(AtomicOrdering::Relaxed);
        // The other GPU: each request's frame comes back as its answer (no edit), a little later than it was asked.
        let server = std::thread::spawn(move || {
            // SAFETY: the mapping outlives this thread (joined below).
            let hdr = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
            let mut last_seen = first_seen;
            while !stop_clone.load(AtomicOrdering::Relaxed) {
                hdr.server_heartbeat.fetch_add(1, AtomicOrdering::Relaxed);
                let req = hdr.seq_req.load(AtomicOrdering::Relaxed);
                if req != 0 && req != last_seen {
                    last_seen = req;
                    if withhold_clone.swap(false, AtomicOrdering::Relaxed) {
                        continue;
                    }
                    std::sync::atomic::fence(AtomicOrdering::Acquire);
                    // Its device's submission of the frame, published before the answer is in. (This server writes the
                    // answer on the CPU; the fd it publishes is of an empty submission, so the frames here also check
                    // that a compose that ran before the answer was written would show.)
                    if let Some(other) = other.as_ref() {
                        let dims = (hdr.width.load(AtomicOrdering::Relaxed), hdr.height.load(AtomicOrdering::Relaxed));
                        if given_up_clone.swap(false, AtomicOrdering::Relaxed) {
                            // SAFETY: the layer reads the answer region only after the fd below (or not at all).
                            unsafe { std::ptr::write_bytes(answer_region as *mut u8, 0xff, frame_bytes / 2) };
                            crate::composition::pace::publish(
                                hdr_ptr,
                                0,
                                req,
                                crate::composition::pace::Submitted { fd: other.submit(), dims, evaluated: false },
                            );
                            continue;
                        }
                        // SAFETY: both regions hold the frame; the layer reads neither before the fd it gets below.
                        unsafe { std::ptr::copy_nonoverlapping(proxy_region as *const u8, answer_region as *mut u8, frame_bytes) };
                        crate::composition::pace::publish(hdr_ptr, 0, req, crate::composition::pace::Submitted { fd: other.submit(), dims, evaluated: false });
                        // Slower than the presents come: the next present finds the frame submitted, not answered.
                        std::thread::sleep(Duration::from_millis(9));
                    }
                    std::thread::sleep(Duration::from_millis(1));
                    // SAFETY: both regions hold the frame; the layer reads neither while the request is out.
                    unsafe { std::ptr::copy_nonoverlapping(proxy_region as *const u8, answer_region as *mut u8, frame_bytes) };
                    if sdr10_words {
                        // The model's answer to a 10-bit SDR frame is its 8-bit picture, and counts as run on it.
                        // SAFETY: as above.
                        let answer = unsafe { std::slice::from_raw_parts_mut(answer_region as *mut u8, frame_bytes) };
                        for px in answer.chunks_mut(4) {
                            let w = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                            px.copy_from_slice(&{
                                let c = crate::hdr_present::reference::sdr10_8(w, false);
                                [c[0], c[1], c[2], 255]
                            });
                        }
                        hdr.seq_eval.store(req, AtomicOrdering::Relaxed);
                    }
                    hdr.answered_w.store(hdr.width.load(AtomicOrdering::Relaxed), AtomicOrdering::Relaxed);
                    hdr.answered_h.store(hdr.height.load(AtomicOrdering::Relaxed), AtomicOrdering::Relaxed);
                    std::sync::atomic::fence(AtomicOrdering::Release);
                    hdr.seq_resp.store(req, AtomicOrdering::Relaxed);
                }
                std::thread::sleep(Duration::from_micros(300));
            }
            if let Some(other) = other {
                other.close();
            }
        });
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.unwrap();
        let (image, image_memory) = if sdr10 {
            let words: Vec<u32> = words_of(0, width, height).chunks(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
            make_words_present_src_image(&device, &mem_props, queue, pool, width, height, vk::Format::A2B10G10R10_UNORM_PACK32, &words)
        } else {
            make_present_src_image(&device, &mem_props, queue, pool, width, height)
        };
        let mut s = RunState::default();
        let (mut own, mut previous, mut starts_allowed) = (0, 0, 1);
        let mut own_at = Vec::new();
        // The presents whose frame the relay sent.
        let mut paced_at = Vec::new();
        // With the answers waited for on the GPU, two faults after the stall: a present that cannot keep its frame
        // once it has the gate (the gate goes back to the present's own wait), and one that cannot duplicate it while
        // the server gave up on that frame after its submit (the frame goes out as it was kept, not composed with the
        // answer before).
        let presents: usize = if on_gpu { 420 } else { 260 };
        let (mut keep_fault_at, mut dup_fault_at, mut timed_out_at) = (None, None, None);
        for k in 0..presents {
            match k {
                262 if on_gpu => PACED_FAULT_KEEP.with(|f| f.set(true)),
                300 if on_gpu => {
                    given_up.store(true, AtomicOrdering::Relaxed);
                    PACED_FAULT_DUP.with(|f| f.set(true));
                }
                // As at 300, but the relay waits longer for the frame before than the present does: the present that cannot
                // duplicate its gate finds that frame unresolved at its own budget, and sends nothing.
                363 if on_gpu => PACED_RELAY_BUDGET.with(|b| b.set(Some(Duration::from_millis(2000)))),
                364 if on_gpu => {
                    given_up.store(true, AtomicOrdering::Relaxed);
                    PACED_FAULT_DUP.with(|f| f.set(true));
                }
                365 if on_gpu => {
                    PACED_RELAY_BUDGET.with(|b| b.set(None));
                    std::thread::sleep(Duration::from_millis(2200));
                    starts_allowed += 1;
                }
                // As at 110: the channel ends the request that is still out; the delay starts again.
                312 if on_gpu => {
                    std::thread::sleep(Duration::from_millis(1200));
                    starts_allowed += 1;
                }
                // An answer that never comes, with the relay: given up after the frame's budget.
                100 => withhold.store(true, AtomicOrdering::Relaxed),
                // The channel ends the request that is still out after a second; the game stood still meanwhile, so
                // the delay starts again.
                110 => {
                    std::thread::sleep(Duration::from_millis(1200));
                    starts_allowed += 1;
                }
                // A stall of the game, with the relay.
                220 => {
                    std::thread::sleep(Duration::from_millis(300));
                    starts_allowed += 1;
                }
                _ => {}
            }
            upload_present_src(
                &device,
                &mem_props,
                queue,
                pool,
                image,
                width,
                height,
                &if sdr10 { words_of(k, width, height) } else { flat(width, height, colour_of(k)) },
            );
            let (keep_armed, dup_armed, waited_here) =
                (PACED_FAULT_KEEP.with(std::cell::Cell::get), PACED_FAULT_DUP.with(std::cell::Cell::get), GATE_WAITED_HERE.with(std::cell::Cell::get));
            // SAFETY: `image` is this test's own, PRESENT_SRC_KHR; one thread.
            let sem = unsafe {
                run(
                    &device,
                    &instance,
                    physical_device,
                    queue,
                    queue_family,
                    image,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    image,
                    width,
                    height,
                    if sdr10 { neural_forge_protocol::enums::proxy_format::SDR10_RGB } else { neural_forge_protocol::enums::proxy_format::RGBA8 },
                    false,
                    ScratchSource::default(),
                    &mut s.pipeline,
                    &mut s.direct,
                    &mut true,
                    &mut s.gpu_compose,
                    &mut shm,
                    &mut s.original_scratch,
                    &mut s.model_scratch,
                    &mut s.inflight,
                    &mut s.bootstrap_complete,
                    &mut s.answer_scratch,
                    &mut s.raw_answer_base,
                    &mut s.raw_answer_generation,
                    &mut s.last_answer,
                    &mut s.last_answer_dims,
                    &mut s.last_answer_encoded,
                )
            };
            if s.inflight[0].delayed.is_some_and(|r| r.token != 0) {
                paced_at.push(k);
            }
            if keep_armed && !PACED_FAULT_KEEP.with(std::cell::Cell::get) {
                keep_fault_at = Some(k);
                assert_eq!(GATE_WAITED_HERE.with(std::cell::Cell::get), waited_here + 1, "present {k}: the gate came back and was waited for here");
            }
            if dup_armed && !PACED_FAULT_DUP.with(std::cell::Cell::get) {
                if k < 350 {
                    dup_fault_at = Some(k);
                } else {
                    timed_out_at = Some(k);
                    // The frame before was not resolved in time: this frame was not sent (its token stays 0).
                    assert!(s.inflight[0].delayed.is_some_and(|r| r.token == 0), "present {k}: a frame sent after the one before timed out");
                }
            }
            if let Some(sem) = sem {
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
            }
            let shown = as_8bit(&read_back_present_src(&device, &mem_props, queue, pool, image, width, height));
            if k == 0 {
                // The first present opens the channel: nothing is delayed yet.
                continue;
            }
            if near(&shown, colour_of(k - 1), 3) {
                previous += 1;
            } else {
                assert!(near(&shown, colour_of(k), 3), "present {k} shows {:?}: neither frame {k} nor the frame before it", &shown[..4]);
                own += 1;
                own_at.push(k);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(own <= starts_allowed, "{own} presents showed their own frame (at {own_at:?}); the delay starts only {starts_allowed} times");
        assert!(previous >= presents - 10, "only {previous} of {presents} presents showed the frame before them");
        let first = *paced_at.first().expect("the relay took the frames");
        assert!(first > crate::composition::pace::PACE_AFTER as usize && first < 60, "after a run of answered frames: first at {first}");
        assert!(paced_at.iter().filter(|k| **k < 100).count() >= 40, "with the relay until the answer that never came: {paced_at:?}");
        assert!(!paced_at.iter().any(|k| (104..=110).contains(k)), "on the present's own waits after the lost answer: {paced_at:?}");
        assert!(paced_at.iter().any(|k| (150..220).contains(k)), "and with the relay again once the answers came back: {paced_at:?}");
        assert!(paced_at.iter().any(|k| *k > 252), "and again after the stall: {paced_at:?}");
        if on_gpu {
            assert!(keep_fault_at.is_some(), "a gated present could not keep its frame: {paced_at:?}");
            assert!(dup_fault_at.is_some(), "a gated present could not duplicate its gate: {paced_at:?}");
            assert!(timed_out_at.is_some(), "a present that could not duplicate its gate found the frame before unresolved: {paced_at:?}");
            PACED_FAULT_KEEP.with(|f| f.set(false));
            PACED_FAULT_DUP.with(|f| f.set(false));
        }
        let gated = crate::composition::pace::GATED_TOTAL.load(AtomicOrdering::Relaxed) - gated_before;
        if on_gpu {
            assert!(gated >= 100, "only {gated} composes waited for their answer on the GPU");
        } else {
            assert_eq!(gated, 0, "no sync fd, no wait on the GPU");
        }
        stop.store(true, AtomicOrdering::Relaxed);
        server.join().unwrap();
        unsafe {
            device.device_wait_idle().unwrap();
            device.destroy_image(image, None);
            device.free_memory(image_memory, None);
            device.destroy_command_pool(pool, None);
            destroy_pipeline(s.pipeline.take(), &device);
            for slot in std::mem::take(&mut s.direct) {
                destroy_direct_capture(slot, &device);
            }
            if let Some(gpu) = s.gpu_compose.take() {
                gpu.destroy(&device);
            }
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    /// The synchronous present's zero-copy compose (direct capture, answer region imported,
    /// no CPU copy of the frame or the answer) presents byte-for-byte what the same present
    /// with the CPU copies does -- every model frame, and with model interval 2 every carried
    /// frame too, even when the answer and proxy regions are overwritten between model runs
    /// (a late answer landing during carried frames must not reach the picture).
    #[test]
    fn synchronous_present_zero_copy_matches_cpu_path() {
        let _mode = TEST_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let path = scratch_path("zero-copy");
        let _cleanup = RemoveScratch(path.clone());
        let Some(cpu) = direct_present_sequence(&path, false, 1, 3, false, false) else {
            eprintln!("synchronous_present_zero_copy_matches_cpu_path: no Vulkan device with VK_EXT_external_memory_host, skipping");
            return;
        };
        let zc = direct_present_sequence(&path, true, 1, 3, false, false).unwrap();
        assert!(cpu.iter().all(|p| p.composed && p.asked && !p.cpu_pair_empty), "the reference keeps the CPU copies");
        assert!(zc.iter().all(|p| p.composed && p.asked && p.cpu_pair_empty), "every present takes the zero-copy path");
        for (i, (c, z)) in cpu.iter().zip(&zc).enumerate() {
            assert_eq!(z.image, c.image, "present {i}: zero-copy output differs from the CPU path");
        }
        assert!(cpu.iter().all(|p| p.image != test_game_frame(16, 16)), "the answer must actually change the picture, or this proves nothing");

        let cpu = direct_present_sequence(&path, false, 2, 6, false, false).unwrap();
        let zc = direct_present_sequence(&path, true, 2, 6, true, false).unwrap();
        let asked: Vec<bool> = zc.iter().map(|p| p.asked).collect();
        assert_eq!(asked, cpu.iter().map(|p| p.asked).collect::<Vec<_>>(), "both runs ask and carry on the same presents");
        assert!(asked.iter().filter(|&&a| !a).count() >= 2, "model interval 2 must carry: {asked:?}");
        assert!(zc.iter().all(|p| p.cpu_pair_empty), "carried presents stay zero-copy too");
        for (i, (c, z)) in cpu.iter().zip(&zc).enumerate() {
            assert_eq!(z.image, c.image, "present {i} (asked: {}): zero-copy output differs from the CPU path", c.asked);
        }
        assert!(cpu.iter().all(|p| p.image != test_game_frame(16, 16)), "a carried present must change the picture too, or it proves nothing about its answer");
    }

    /// Frame hold keeps the CPU path even when everything else would take the zero-copy one: the
    /// held frame lives on the CPU, and holding starts from the CPU copy of the capture.
    #[test]
    fn frame_hold_uses_the_cpu_path_where_zero_copy_is_available() {
        let _mode = TEST_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let path = scratch_path("zero-copy-hold");
        let _cleanup = RemoveScratch(path.clone());
        let Some(held) = direct_present_sequence(&path, true, 1, 2, false, true) else {
            eprintln!("frame_hold_uses_the_cpu_path_where_zero_copy_is_available: no Vulkan device with VK_EXT_external_memory_host, skipping");
            return;
        };
        assert!(held.iter().all(|p| p.composed && !p.cpu_pair_empty), "frame hold composes from the CPU copies");
    }

    /// Runs synchronous presents (the default mode) against a fake model server that answers at once,
    /// until `composes` of them have composed, and returns the GPU timings the layer published
    /// afterwards: `(capture, compose)` milliseconds. `direct` drives the direct capture
    /// (`VK_EXT_external_memory_host` enabled on `device`), otherwise the capture pipeline. Tears
    /// down everything it built, but not the device.
    #[allow(clippy::too_many_arguments)]
    fn published_gpu_ms_after_presents(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        queue: vk::Queue,
        queue_family: u32,
        direct_capture: bool,
        composes: usize,
        tag: &str,
    ) -> (f32, f32) {
        let path = scratch_path(tag);
        let _cleanup = RemoveScratch(path.clone());
        let mut shm = ShmClient::default();
        assert!(shm.test_open_at(&path));
        let hdr_ptr = shm.test_header_ptr();
        let hdr = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
        hdr.server_state.store(neural_forge_protocol::enums::server_state::RUNNING, AtomicOrdering::Relaxed);
        assert_eq!(shm.published_gpu_ms(), (0.0, 0.0), "nothing is published before the first reading");

        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);
        // Read before the thread starts, so a late-scheduled thread can't take the first
        // request as already seen.
        // SAFETY: the mapping outlives this read.
        let first_seen = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) }.seq_req.load(AtomicOrdering::Relaxed);
        let server = std::thread::spawn(move || {
            // SAFETY: the mapping outlives this thread (joined before the function returns).
            let hdr = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
            let mut last_seen = first_seen;
            while !stop_clone.load(AtomicOrdering::Relaxed) {
                hdr.server_heartbeat.fetch_add(1, AtomicOrdering::Relaxed);
                let req = hdr.seq_req.load(AtomicOrdering::Relaxed);
                if req != 0 && req != last_seen {
                    last_seen = req;
                    hdr.answered_w.store(hdr.width.load(AtomicOrdering::Relaxed), AtomicOrdering::Relaxed);
                    hdr.answered_h.store(hdr.height.load(AtomicOrdering::Relaxed), AtomicOrdering::Relaxed);
                    hdr.seq_resp.store(req, AtomicOrdering::Relaxed);
                }
                std::thread::sleep(Duration::from_micros(500));
            }
        });

        let (width, height) = (64u32, 64u32);
        let proxy_format = neural_forge_protocol::enums::proxy_format::RGBA8;
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.unwrap();
        let (image, image_memory) = make_present_src_image(device, &mem_props, queue, pool, width, height);
        let game_frame = test_game_frame(width, height);
        let mut pipeline: Option<CapturePipeline> = None;
        let mut direct: [Option<DirectCapture>; 2] = [None, None];
        let mut gpu_compose: Option<crate::composition::gpu::GpuCompose> = None;
        let (mut original_scratch, mut model_scratch, mut answer_scratch) = (Vec::new(), Vec::new(), Vec::new());
        let (mut raw_answer_base, mut raw_answer_generation) = (Vec::new(), 0u64);
        let (mut last_answer, mut last_answer_dims) = (Vec::new(), (0u32, 0u32));
        let mut last_answer_encoded = false;
        let mut inflight: [Inflight; 2] = Default::default();
        let mut bootstrap_complete = false;
        let mut external_memory_host = direct_capture;

        let mut composed = 0;
        let deadline = Instant::now() + Duration::from_secs(5);
        while composed < composes && Instant::now() < deadline {
            upload_present_src(device, &mem_props, queue, pool, image, width, height, &game_frame);
            // SAFETY: `image` is this test's own, currently `PRESENT_SRC_KHR`; one thread.
            let sem = unsafe {
                run(
                    device,
                    instance,
                    physical_device,
                    queue,
                    queue_family,
                    image,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    image,
                    width,
                    height,
                    proxy_format,
                    false,
                    ScratchSource::default(),
                    &mut pipeline,
                    &mut direct,
                    &mut external_memory_host,
                    &mut gpu_compose,
                    &mut shm,
                    &mut original_scratch,
                    &mut model_scratch,
                    &mut inflight,
                    &mut bootstrap_complete,
                    &mut answer_scratch,
                    &mut raw_answer_base,
                    &mut raw_answer_generation,
                    &mut last_answer,
                    &mut last_answer_dims,
                    &mut last_answer_encoded,
                )
            };
            let Some(sem) = sem else {
                std::thread::sleep(Duration::from_millis(2));
                continue;
            };
            composed += 1;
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
        }
        assert_eq!(composed, composes, "{tag}: the presents ran out of time");
        if direct_capture {
            assert!(direct[0].is_some() && pipeline.is_none(), "{tag}: must run on direct capture");
        } else {
            assert!(pipeline.is_some() && direct.iter().all(Option::is_none), "{tag}: must run on the capture pipeline");
        }
        let published = shm.published_gpu_ms();

        stop.store(true, AtomicOrdering::Relaxed);
        server.join().unwrap();
        unsafe {
            device.device_wait_idle().unwrap();
            device.destroy_image(image, None);
            device.free_memory(image_memory, None);
            device.destroy_command_pool(pool, None);
            destroy_pipeline(pipeline, device);
            for slot in direct {
                destroy_direct_capture(slot, device);
            }
            if let Some(gpu) = gpu_compose {
                gpu.destroy(device);
            }
        }
        published
    }

    /// The per-present GPU timestamps reach the header: after a few synchronous presents, on the
    /// capture pipeline and (where the device has `VK_EXT_external_memory_host`) on direct
    /// capture, both the capture and the compose timing are positive and finite. The compose
    /// is read back only when its async slot is reused, so this takes more composes than slots.
    #[test]
    fn gpu_timestamps_are_published_for_capture_and_compose() {
        let _mode = TEST_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some((_entry, instance, physical_device, device, queue, queue_family)) = test_device() else {
            eprintln!("gpu_timestamps_are_published_for_capture_and_compose: no Vulkan loader/ICD, skipping");
            return;
        };
        let valid_bits = unsafe { instance.get_physical_device_queue_family_properties(physical_device) }[queue_family as usize].timestamp_valid_bits;
        if valid_bits == 0 {
            eprintln!(
                "gpu_timestamps_are_published_for_capture_and_compose: queue family {queue_family} reports timestampValidBits 0, so the layer cannot time it; skipping"
            );
            unsafe {
                device.destroy_device(None);
                instance.destroy_instance(None);
            }
            return;
        }
        let composes = 4;
        let (capture_ms, compose_ms) =
            published_gpu_ms_after_presents(&instance, physical_device, &device, queue, queue_family, false, composes, "gpu-ms-pipeline");
        unsafe {
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
        assert!(capture_ms.is_finite() && capture_ms > 0.0, "pipeline capture GPU ms: {capture_ms}");
        assert!(compose_ms.is_finite() && compose_ms > 0.0, "compose GPU ms: {compose_ms}");
        assert!(capture_ms < 5_000.0 && compose_ms < 5_000.0, "a 64x64 frame cannot take seconds: {capture_ms} / {compose_ms}");

        let Some((_entry, instance, physical_device, device, queue, queue_family, supported)) = test_device_with_external_memory_host() else { return };
        if supported {
            let (capture_ms, compose_ms) =
                published_gpu_ms_after_presents(&instance, physical_device, &device, queue, queue_family, true, composes, "gpu-ms-direct");
            assert!(capture_ms.is_finite() && capture_ms > 0.0, "direct capture GPU ms: {capture_ms}");
            assert!(compose_ms.is_finite() && compose_ms > 0.0, "zero-copy compose GPU ms: {compose_ms}");
        } else {
            eprintln!("gpu_timestamps_are_published_for_capture_and_compose: no VK_EXT_external_memory_host, direct capture not timed here");
        }
        unsafe {
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    /// A completed capture is only sent for the frame it was taken of: one at another size, or
    /// (for the synchronous present) one submitted before this present began, is dropped and a
    /// fresh capture goes in its place.
    #[test]
    fn a_completed_capture_of_another_size_or_an_earlier_frame_is_not_sent() {
        let Some((_entry, instance, physical_device, device, queue, queue_family)) = test_device() else {
            eprintln!("a_completed_capture_of_another_size_or_an_earlier_frame_is_not_sent: no Vulkan loader/ICD, skipping");
            return;
        };
        let path = scratch_path("stale-capture");
        let _cleanup = RemoveScratch(path.clone());
        let mut shm = ShmClient::default();
        assert!(shm.test_open_at(&path));
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.unwrap();
        let (width, height) = (16u32, 16u32);
        let (image, image_memory) = make_present_src_image(&device, &mem_props, queue, pool, width, height);
        let proxy_format = neural_forge_protocol::enums::proxy_format::RGBA8;
        let frame_bytes = u64::from(width * height * 4);
        let mut pipeline: Option<CapturePipeline> = None;
        let mut direct: [Option<DirectCapture>; 2] = [None, None];
        let (mut original, mut model) = (Vec::new(), Vec::new());
        let mut step = |w: u32, h: u32, after: Option<Instant>| {
            let step = poll_or_submit_capture(
                Slot::Primary,
                false,
                &mut false,
                &mut pipeline,
                &mut direct,
                &device,
                &instance,
                physical_device,
                queue,
                queue_family,
                image,
                vk::ImageLayout::PRESENT_SRC_KHR,
                w,
                h,
                proxy_format,
                frame_bytes,
                None,
                crate::composition::encode_pass::EncodePush { white_point: 1.0, bgr_order: 0, reversible_mode: 0 },
                &mut shm,
                &mut original,
                &mut model,
                None,
                after,
            );
            unsafe { device.queue_wait_idle(queue) }.unwrap();
            match step {
                CaptureStep::Captured(c) => Some(c.sent),
                CaptureStep::Pending => None,
                CaptureStep::Failed => panic!("capture setup failed on lavapipe"),
            }
        };
        assert_eq!(step(8, 8, None), None, "submits an 8x8 capture");
        assert_eq!(step(width, height, None), None, "the 8x8 capture is not sent for a 16x16 frame");
        assert_eq!(step(width, height, None), Some((width, height)), "the replacement is");
        assert_eq!(step(width, height, None), None, "submits again");
        let present_began = Instant::now();
        assert_eq!(step(width, height, Some(present_began)), None, "a capture from before this present is not sent");
        assert_eq!(step(width, height, Some(present_began)), Some((width, height)), "the fresh one is");
        unsafe {
            device.device_wait_idle().unwrap();
            destroy_pipeline(pipeline, &device);
            device.destroy_image(image, None);
            device.free_memory(image_memory, None);
            device.destroy_command_pool(pool, None);
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    /// A capture setup that fails (here: the driver refusing the zero-copy host import) must
    /// not hold the synchronous present for its whole budget: nothing is in flight, so the
    /// frame goes out untouched at once. The failed import is latched, and the next presents
    /// capture through the staging-buffer pipeline and composite.
    #[test]
    fn a_failed_capture_setup_presents_at_once_and_falls_back_to_the_pipeline() {
        let _mode = TEST_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some((_entry, instance, physical_device, device, queue, queue_family, supported)) = test_device_with_external_memory_host() else {
            eprintln!("a_failed_capture_setup_presents_at_once_and_falls_back_to_the_pipeline: no Vulkan loader/ICD, skipping");
            return;
        };
        if !supported {
            eprintln!("a_failed_capture_setup_presents_at_once_and_falls_back_to_the_pipeline: VK_EXT_external_memory_host not supported here, skipping");
            unsafe {
                device.destroy_device(None);
                instance.destroy_instance(None);
            }
            return;
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                TEST_FAIL_DIRECT_SETUP.store(false, AtomicOrdering::Relaxed);
            }
        }
        let _reset = Reset;
        TEST_FAIL_DIRECT_SETUP.store(true, AtomicOrdering::Relaxed);

        let path = scratch_path("direct-setup-fails");
        let _cleanup = RemoveScratch(path.clone());
        let mut shm = ShmClient::default();
        assert!(shm.test_open_at(&path));
        let hdr_ptr = shm.test_header_ptr();
        let hdr = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
        hdr.server_state.store(neural_forge_protocol::enums::server_state::RUNNING, AtomicOrdering::Relaxed);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);
        let server = std::thread::spawn(move || {
            // SAFETY: the mapping outlives this thread (joined before the test ends).
            let hdr = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
            let mut last_seen = 0u32;
            while !stop_clone.load(AtomicOrdering::Relaxed) {
                hdr.server_heartbeat.fetch_add(1, AtomicOrdering::Relaxed);
                let req = hdr.seq_req.load(AtomicOrdering::Relaxed);
                if req != 0 && req != last_seen {
                    last_seen = req;
                    hdr.answered_w.store(hdr.width.load(AtomicOrdering::Relaxed), AtomicOrdering::Relaxed);
                    hdr.answered_h.store(hdr.height.load(AtomicOrdering::Relaxed), AtomicOrdering::Relaxed);
                    hdr.seq_resp.store(req, AtomicOrdering::Relaxed);
                }
                std::thread::sleep(Duration::from_micros(500));
            }
        });

        let (width, height) = (16u32, 16u32);
        let proxy_format = neural_forge_protocol::enums::proxy_format::RGBA8;
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.unwrap();
        let (image, image_memory) = make_present_src_image(&device, &mem_props, queue, pool, width, height);
        upload_present_src(&device, &mem_props, queue, pool, image, width, height, &test_game_frame(width, height));
        let mut pipeline: Option<CapturePipeline> = None;
        let mut direct: [Option<DirectCapture>; 2] = [None, None];
        let mut gpu_compose: Option<crate::composition::gpu::GpuCompose> = None;
        let (mut original_scratch, mut model_scratch, mut answer_scratch, mut raw_answer_base, mut last_answer) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut raw_answer_generation = 0u64;
        let mut last_answer_dims = (0u32, 0u32);
        let mut last_answer_encoded = false;
        let mut inflight: [Inflight; 2] = Default::default();
        let mut bootstrap_complete = false;
        let mut external_memory_host = true;

        let mut present = |external_memory_host: &mut bool| unsafe {
            run(
                &device,
                &instance,
                physical_device,
                queue,
                queue_family,
                image,
                vk::ImageLayout::PRESENT_SRC_KHR,
                image,
                width,
                height,
                proxy_format,
                false,
                ScratchSource::default(),
                &mut pipeline,
                &mut direct,
                external_memory_host,
                &mut gpu_compose,
                &mut shm,
                &mut original_scratch,
                &mut model_scratch,
                &mut inflight,
                &mut bootstrap_complete,
                &mut answer_scratch,
                &mut raw_answer_base,
                &mut raw_answer_generation,
                &mut last_answer,
                &mut last_answer_dims,
                &mut last_answer_encoded,
            )
        };
        // Presents before the fake model server's first heartbeat go out untouched without trying
        // to capture; the first present that tries is the one that meets the failed setup.
        let deadline = Instant::now() + Duration::from_secs(2);
        let (first, took) = loop {
            let started = Instant::now();
            let first = present(&mut external_memory_host);
            let took = started.elapsed();
            if !external_memory_host || Instant::now() >= deadline {
                break (first, took);
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        assert!(!external_memory_host, "a failed zero-copy import is latched off for the device");
        assert!(first.is_none(), "a present whose capture could not be set up goes out untouched");
        // That first attempt also paid one-time setup (the compose pipeline), which on a loaded
        // software rasterizer can itself take hundreds of milliseconds. A setup that keeps
        // failing on later presents pays nothing but the failed attempt: each gives up after it
        // rather than trying again until the budget runs out (counted, not timed, so a slow
        // machine cannot fail it).
        let _ = took;
        for _ in 0..3 {
            TEST_CAPTURE_ATTEMPTS.with(|n| n.set(0));
            assert!(present(&mut true).is_none());
            let attempts = TEST_CAPTURE_ATTEMPTS.with(std::cell::Cell::get);
            assert_eq!(attempts, 1, "a failed capture setup is given up at once, not retried until the {SYNC_BUDGET:?} budget runs out");
        }

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut composed = None;
        while composed.is_none() && Instant::now() < deadline {
            composed = present(&mut external_memory_host);
        }
        let sem = composed.expect("the staging-buffer pipeline must take over and composite");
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
        assert!(pipeline.is_some() && direct.iter().all(Option::is_none), "the fallback is the staging-buffer pipeline");

        stop.store(true, AtomicOrdering::Relaxed);
        server.join().unwrap();
        unsafe {
            device.device_wait_idle().unwrap();
            device.destroy_image(image, None);
            device.free_memory(image_memory, None);
            device.destroy_command_pool(pool, None);
            destroy_pipeline(pipeline, &device);
            for slot in direct {
                destroy_direct_capture(slot, &device);
            }
            if let Some(gpu) = gpu_compose {
                gpu.destroy(&device);
            }
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    /// The real point of the pipelined redesign, exercised end to end against a real
    /// (if software) Vulkan device: `run` must never block a present call waiting on
    /// the model server, even when the model server genuinely takes far longer than one frame to
    /// answer -- and once it does answer, the result must actually reach `image` via
    /// a real, verifiable composited write (not just "a semaphore came back").
    #[test]
    fn run_never_blocks_on_a_slow_server_and_eventually_composites() {
        let _mode = TEST_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        TEST_PIPELINED.store(true, std::sync::atomic::Ordering::Relaxed);
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                TEST_PIPELINED.store(false, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let _reset = Reset;
        let Some((_entry, instance, physical_device, device, queue, queue_family)) = test_device() else {
            eprintln!("run_never_blocks_on_a_slow_server_and_eventually_composites: no Vulkan loader/ICD, skipping");
            return;
        };

        let path = scratch_path("blocks");

        let _cleanup = RemoveScratch(path.clone());
        let mut shm = ShmClient::default();
        assert!(shm.test_open_at(&path), "test-only open_at should always succeed against a scratch path");
        let hdr_ptr = shm.test_header_ptr();
        // A live model server (matters for `poll_async_request`'s timeout budget: the long
        // "steady state" one, not the short "nobody's listening" one, since this test
        // deliberately answers slower than that short budget).
        unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) }
            .server_state
            .store(neural_forge_protocol::enums::server_state::RUNNING, AtomicOrdering::Relaxed);

        // A fake model server that only answers `SERVER_DELAY` after it sees a new request --
        // long enough that if `run` ever blocked waiting for it, a handful of calls
        // spaced much closer together than that would visibly take just as long.
        const SERVER_DELAY: Duration = Duration::from_millis(250);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);
        let server = std::thread::spawn(move || {
            // SAFETY: the mapping outlives this thread (joined before the test ends).
            let hdr = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
            let mut last_seen = 0u32;
            while !stop_clone.load(AtomicOrdering::Relaxed) {
                let req = hdr.seq_req.load(AtomicOrdering::Relaxed);
                if req != 0 && req != last_seen {
                    last_seen = req;
                    std::thread::sleep(SERVER_DELAY);
                    hdr.seq_resp.store(req, AtomicOrdering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        });

        let (width, height) = (8u32, 8u32);
        let proxy_format = neural_forge_protocol::enums::proxy_format::RGBA8;
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.expect("failed to create the test's own command pool");
        let (image, image_memory) = make_present_src_image(&device, &mem_props, queue, pool, width, height);
        let mut pipeline: Option<CapturePipeline> = None;
        let mut direct: [Option<DirectCapture>; 2] = [None, None];
        let mut gpu_compose: Option<crate::composition::gpu::GpuCompose> = None;
        let mut original_scratch = Vec::new();
        let mut model_scratch = Vec::new();
        let mut answer_scratch = Vec::new();
        let mut raw_answer_base = Vec::new();
        let mut raw_answer_generation = 0u64;
        let mut last_answer = Vec::new();
        let mut last_answer_dims = (0u32, 0u32);
        let mut last_answer_encoded = false;
        let mut inflight: [Inflight; 2] = Default::default();
        let mut bootstrap_complete = false;

        let mut got_semaphore = false;
        let mut iteration = 0u32;
        let mut slow_calls: Vec<Duration> = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        // Real usage calls this once per present, indefinitely -- loop until either a
        // real composited result shows up or the deadline (comfortably several
        // `SERVER_DELAY`-long round trips) is exhausted, not a fixed iteration count.
        while Instant::now() < deadline {
            iteration += 1;
            let call_start = Instant::now();
            // SAFETY: `image` is this test's own, currently `PRESENT_SRC_KHR`; `queue`
            // is used from this one thread only, exactly like `run`'s own contract
            // requires of the real present hook.
            let sem = unsafe {
                run(
                    &device,
                    &instance,
                    physical_device,
                    queue,
                    queue_family,
                    image,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    image,
                    width,
                    height,
                    proxy_format,
                    false,
                    ScratchSource::default(),
                    &mut pipeline,
                    &mut direct,
                    // This test's own device never enables `VK_EXT_external_memory_host`
                    // (see `test_device`'s minimal `DeviceCreateInfo`), so this must be
                    // `false` -- exercising `CapturePipeline`, the path this test
                    // actually validates. A `DirectCapture` equivalent needs its own
                    // test with the extension genuinely enabled, not this one lying
                    // about it.
                    &mut false,
                    &mut gpu_compose,
                    &mut shm,
                    &mut original_scratch,
                    &mut model_scratch,
                    &mut inflight,
                    &mut bootstrap_complete,
                    &mut answer_scratch,
                    &mut raw_answer_base,
                    &mut raw_answer_generation,
                    &mut last_answer,
                    &mut last_answer_dims,
                    &mut last_answer_encoded,
                )
            };
            let call_time = call_start.elapsed();
            // Skip the very first call: it pays real one-time setup cost this test
            // doesn't otherwise isolate (`CapturePipeline`/`GpuCompose` first-use
            // allocation, first-touch driver/shader-cache warmup).
            //
            // The real invariant this guards is "`run()` never synchronously waits
            // for the model server's own answer". A single call occasionally running long
            // is not, by itself, evidence of that: GitHub's shared runners saw calls
            // up to 466ms (nearly *double* `SERVER_DELAY`) with no code change
            // involved, purely from real scheduler/software-rasterizer contention on
            // that infra -- worse than this test's own fake model server thread's sleep, so
            // no fixed per-call ceiling can both reject that noise and still allow a
            // real hardware/local run through. What a genuine synchronous-wait
            // regression looks like instead is *every* call converging near
            // `SERVER_DELAY`, not one noisy outlier -- so tally slow calls across the
            // whole loop and judge the pattern, not any single sample, below.
            if iteration > 1 && call_time >= SERVER_DELAY * 9 / 10 {
                slow_calls.push(call_time);
            }
            if let Some(sem) = sem {
                got_semaphore = true;
                // Stand in for what the real present call does: wait on the semaphore
                // before the image is considered final, exactly like
                // `composition::gpu::tests`' own async tests already establish.
                let wait_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
                let wait_stage = vk::PipelineStageFlags::ALL_COMMANDS;
                let submit = vk::SubmitInfo::default().wait_semaphores(std::slice::from_ref(&sem)).wait_dst_stage_mask(std::slice::from_ref(&wait_stage));
                unsafe {
                    device.queue_submit(queue, &[submit], wait_fence).unwrap();
                    device.wait_for_fences(&[wait_fence], true, u64::MAX).unwrap();
                    device.destroy_fence(wait_fence, None);
                }
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(got_semaphore, "the pipeline must eventually composite a real answer within 5s of real time, not just avoid blocking forever");
        // A real synchronous-wait-on-the-model-server regression makes *every* call take
        // close to `SERVER_DELAY`; isolated scheduler noise makes at most a rare one.
        // `iteration` counts the exempted first call too, so this ratio is
        // deliberately conservative (slightly stricter than "out of every later
        // call") rather than needing a second counter just to be exact about it.
        assert!(
            slow_calls.len() * 10 < iteration as usize,
            "{}/{iteration} run() calls took close to the model server's own {SERVER_DELAY:?} answer \
             delay ({slow_calls:?}) -- an isolated slow call is real-world scheduler noise, but \
             this many looks like run() is actually waiting on the model server again",
            slow_calls.len()
        );

        stop.store(true, AtomicOrdering::Relaxed);
        server.join().unwrap();

        // A capture pipeline slot can legitimately still be `pending` here (no guarantee
        // the *next* speculative capture submission already resolved) -- wait for the
        // whole device idle first, the same real teardown precondition
        // `destroy_private_resources` relies on in production, before either
        // `destroy` call below touches anything.
        unsafe { device.device_wait_idle() }.unwrap();
        // SAFETY: every semaphore this test waited on has a completed, waited-for
        // fence behind it (the explicit wait above); the idle wait just above
        // confirms every capture-pipeline slot's own fence too; nothing else touched
        // `image`.
        unsafe {
            device.destroy_image(image, None);
            device.free_memory(image_memory, None);
            device.destroy_command_pool(pool, None);
            destroy_pipeline(pipeline, &device);
            for slot in direct {
                destroy_direct_capture(slot, &device);
            }
            if let Some(gpu) = gpu_compose {
                gpu.destroy(&device);
            }
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    #[test]
    fn working_scale_sends_a_genuinely_smaller_proxy_and_still_composites() {
        // Its presents run in whichever present mode is set, and clear frame hold.
        let _mode = TEST_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Confirms `working_scale`'s GPU-blit mechanism end to end on a real (or
        // software) Vulkan device: the proxy that actually reaches the wire is at the
        // scaled resolution (not the swapchain's own), and the whole pipeline still
        // reaches a real composited answer without crashing, hanging, or leaking --
        // the objective checkpoint `docs/GHOSTING_PLAN.md` step 1 calls for before this
        // lands on real hardware.
        let Some((_entry, instance, physical_device, device, queue, queue_family)) = test_device() else {
            eprintln!("working_scale_sends_a_genuinely_smaller_proxy_and_still_composites: no Vulkan loader/ICD, skipping");
            return;
        };

        let path = scratch_path("working_scale");

        let _cleanup = RemoveScratch(path.clone());
        let mut shm = ShmClient::default();
        assert!(shm.test_open_at(&path), "test-only open_at should always succeed against a scratch path");
        let hdr_ptr = shm.test_header_ptr();
        // SAFETY: `hdr_ptr` is this test's own live mapping, same technique the
        // sibling test above already uses.
        let hdr = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
        hdr.server_state.store(neural_forge_protocol::enums::server_state::RUNNING, AtomicOrdering::Relaxed);
        // 0.5 -- comfortably clear of `scaled_dims`' own 64px floor at this test's
        // resolution, so the assertions below are testing the scale factor, not the
        // floor.
        hdr.working_scale_bits.store(0.5f32.to_bits(), AtomicOrdering::Relaxed);

        // A fake model server that watches BOTH slots (protocol v3) and, on seeing a new
        // request, immediately asserts the proxy it was actually sent is at the
        // scaled resolution -- not the swapchain's own -- before answering. Any
        // mismatch fails the test from inside the model server thread via `sent_wrong_size`
        // rather than silently accepting whatever arrived, which a "does it
        // eventually composite" check alone would not catch.
        let (width, height) = (256u32, 192u32);
        let (expected_model_w, expected_model_h) = scaled_dims(width, height, 0.5);
        assert_ne!((expected_model_w, expected_model_h), (width, height), "0.5 at 256x192 must actually produce a smaller proxy, or this test proves nothing");
        let sent_wrong_size = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let (stop_clone, wrong_clone) = (Arc::clone(&stop), Arc::clone(&sent_wrong_size));
        let server = std::thread::spawn(move || {
            // SAFETY: the mapping outlives this thread (joined before the test ends).
            let hdr = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
            let mut last_seen = [0u32; 2];
            while !stop_clone.load(AtomicOrdering::Relaxed) {
                for slot in Slot::ALL {
                    let req = hdr.seq_req_slot(slot).load(AtomicOrdering::Relaxed);
                    if req != 0 && req != last_seen[slot.index()] {
                        last_seen[slot.index()] = req;
                        let (w, h) = (hdr.width_slot(slot).load(AtomicOrdering::Relaxed), hdr.height_slot(slot).load(AtomicOrdering::Relaxed));
                        if (w, h) != (expected_model_w, expected_model_h) {
                            wrong_clone.store(true, AtomicOrdering::Relaxed);
                        }
                        hdr.seq_resp_slot(slot).store(req, AtomicOrdering::Relaxed);
                    }
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        });

        let proxy_format = neural_forge_protocol::enums::proxy_format::RGBA8;
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.expect("failed to create the test's own command pool");
        let (image, image_memory) = make_present_src_image(&device, &mem_props, queue, pool, width, height);
        let mut pipeline: Option<CapturePipeline> = None;
        let mut direct: [Option<DirectCapture>; 2] = [None, None];
        let mut gpu_compose: Option<crate::composition::gpu::GpuCompose> = None;
        let mut original_scratch = Vec::new();
        let mut model_scratch = Vec::new();
        let mut answer_scratch = Vec::new();
        let mut raw_answer_base = Vec::new();
        let mut raw_answer_generation = 0u64;
        let mut last_answer = Vec::new();
        let mut last_answer_dims = (0u32, 0u32);
        let mut last_answer_encoded = false;
        let mut inflight: [Inflight; 2] = Default::default();
        let mut bootstrap_complete = false;

        let mut composited = false;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && !composited {
            // SAFETY: `image` is this test's own, currently `PRESENT_SRC_KHR`; `queue`
            // is used from this one thread only, exactly like `run`'s own contract.
            let sem = unsafe {
                run(
                    &device,
                    &instance,
                    physical_device,
                    queue,
                    queue_family,
                    image,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    image,
                    width,
                    height,
                    proxy_format,
                    false,
                    ScratchSource::default(),
                    &mut pipeline,
                    &mut direct,
                    &mut false,
                    &mut gpu_compose,
                    &mut shm,
                    &mut original_scratch,
                    &mut model_scratch,
                    &mut inflight,
                    &mut bootstrap_complete,
                    &mut answer_scratch,
                    &mut raw_answer_base,
                    &mut raw_answer_generation,
                    &mut last_answer,
                    &mut last_answer_dims,
                    &mut last_answer_encoded,
                )
            };
            if let Some(sem) = sem {
                let wait_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
                let wait_stage = vk::PipelineStageFlags::ALL_COMMANDS;
                let submit = vk::SubmitInfo::default().wait_semaphores(std::slice::from_ref(&sem)).wait_dst_stage_mask(std::slice::from_ref(&wait_stage));
                unsafe {
                    device.queue_submit(queue, &[submit], wait_fence).unwrap();
                    device.wait_for_fences(&[wait_fence], true, u64::MAX).unwrap();
                    device.destroy_fence(wait_fence, None);
                }
                composited = true;
            }
            assert!(
                !sent_wrong_size.load(AtomicOrdering::Relaxed),
                "the model server observed a proxy request at the wrong resolution -- working_scale did not shrink it"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(composited, "the scaled pipeline must eventually composite a real answer within 5s, same as the unscaled path already does");

        stop.store(true, AtomicOrdering::Relaxed);
        server.join().unwrap();

        unsafe { device.device_wait_idle() }.unwrap();
        // SAFETY: every semaphore this test waited on has a completed, waited-for
        // fence behind it; the idle wait just above confirms every capture-pipeline
        // slot's own fence (including any `ModelScratch` this run built) too.
        unsafe {
            device.destroy_image(image, None);
            device.free_memory(image_memory, None);
            device.destroy_command_pool(pool, None);
            destroy_pipeline(pipeline, &device);
            for slot in direct {
                destroy_direct_capture(slot, &device);
            }
            if let Some(gpu) = gpu_compose {
                gpu.destroy(&device);
            }
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }

    /// Measures, at a real GTA resolution, how much GPU-queue time one present's worth
    /// of `run`'s injected work actually costs -- the number behind the fps collapse.
    ///
    /// Not an assertion test and not a CI test: it needs a real GPU (a software ICD
    /// would report meaningless numbers) and is a benchmark, so it only runs when
    /// `NEURAL_FORGE_BENCH` is set in the environment, and only prints. The established
    /// way to use it (see `docs/HARDWARE_VALIDATION.md`) is to build the release test binary,
    /// copy it to the test machine, and run it there with `NEURAL_FORGE_BENCH=1
    /// <bin> capture_hot_path_cost_per_present --nocapture --exact`.
    ///
    /// Why this is the right metric: `run` submits its capture copy and its compose onto
    /// the *game's own present queue* (see `submit_pipeline_capture`/
    /// `present_temporal_delta_async`), so every present drags that work through the same
    /// queue timeline as the game's real rendering. Timing a `device_wait_idle` right
    /// after each `run` call drains exactly that injected work and nothing else (this
    /// harness submits no competing "game" workload), so the reported per-present drain
    /// time is a clean lower bound on what the layer steals from the game every frame.
    /// At the 8x8 size the correctness test above uses this is microseconds and invisible;
    /// at 2560x1440 it is the real cost the hot-path fix has to bring down.
    #[test]
    fn capture_hot_path_cost_per_present() {
        if !neural_forge_protocol::env::is_set("NEURAL_FORGE_BENCH") {
            eprintln!("capture_hot_path_cost_per_present: set NEURAL_FORGE_BENCH=1 to run this GPU benchmark, skipping");
            return;
        }
        let Some((_entry, instance, physical_device, device, queue, queue_family)) = test_device() else {
            eprintln!("capture_hot_path_cost_per_present: no Vulkan loader/ICD, skipping");
            return;
        };

        let path = scratch_path("bench");

        let _cleanup = RemoveScratch(path.clone());
        let mut shm = ShmClient::default();
        assert!(shm.test_open_at(&path));
        let hdr_ptr = shm.test_header_ptr();
        unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) }
            .server_state
            .store(neural_forge_protocol::enums::server_state::RUNNING, AtomicOrdering::Relaxed);

        // A fake model server that answers as fast as it can see the request -- the real
        // steady state, where the layer has a fresh answer nearly every present and so
        // submits capture+compose work on nearly every call. That is the worst case for
        // per-present cost, which is exactly what we want to measure.
        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);
        let server = std::thread::spawn(move || {
            let hdr = unsafe { &*(hdr_ptr as *mut neural_forge_protocol::ShmHeader) };
            let mut last = [0u32; 2];
            while !stop_clone.load(AtomicOrdering::Relaxed) {
                // A model server whose heartbeat stands still reads as dead, and `run` then returns
                // before capturing: without this the benchmark timed mostly no-op presents.
                hdr.server_heartbeat.fetch_add(1, AtomicOrdering::Relaxed);
                for slot in Slot::ALL {
                    let req = hdr.seq_req_slot(slot).load(AtomicOrdering::Relaxed);
                    if req != 0 && req != last[slot.index()] {
                        last[slot.index()] = req;
                        hdr.seq_resp_slot(slot).store(req, AtomicOrdering::Relaxed);
                    }
                }
                std::thread::sleep(Duration::from_micros(200));
            }
        });

        let (width, height) = (2560u32, 1440u32);
        let proxy_format = neural_forge_protocol::enums::proxy_format::BGRA8;
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.expect("bench command pool");
        let (image, image_memory) = make_present_src_image(&device, &mem_props, queue, pool, width, height);
        let mut pipeline: Option<CapturePipeline> = None;
        let mut direct: [Option<DirectCapture>; 2] = [None, None];
        let mut gpu_compose: Option<crate::composition::gpu::GpuCompose> = None;
        let mut original_scratch = Vec::new();
        let mut model_scratch = Vec::new();
        let mut answer_scratch = Vec::new();
        let mut raw_answer_base = Vec::new();
        let mut raw_answer_generation = 0u64;
        let mut last_answer = Vec::new();
        let mut last_answer_dims = (0u32, 0u32);
        let mut last_answer_encoded = false;
        let mut inflight: [Inflight; 2] = Default::default();
        let mut bootstrap_complete = false;

        let warmup = 30u32;
        let measured = 200u32;
        // Two separate costs the layer imposes per present, measured apart so the fix
        // targets the right one: `cpu` is the wall time of the `run` call itself (the
        // work done synchronously on the game's own present thread -- full-frame host
        // readback/`memcpy`s and command recording), `gpu` is the drain of the work
        // `run` submitted onto the game's queue. The game's real per-present budget
        // pays for both.
        let mut cpu: Vec<Duration> = Vec::with_capacity(measured as usize);
        let mut gpu: Vec<Duration> = Vec::with_capacity(measured as usize);
        let mut submitted = 0u32;
        for iteration in 0..(warmup + measured) {
            let c = Instant::now();
            // SAFETY: `image` is this harness's own, treated as `PRESENT_SRC_KHR`;
            // `queue` is used from this one thread only, exactly `run`'s contract.
            let sem = unsafe {
                run(
                    &device,
                    &instance,
                    physical_device,
                    queue,
                    queue_family,
                    image,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    image,
                    width,
                    height,
                    proxy_format,
                    false,
                    ScratchSource::default(),
                    &mut pipeline,
                    &mut direct,
                    &mut false,
                    &mut gpu_compose,
                    &mut shm,
                    &mut original_scratch,
                    &mut model_scratch,
                    &mut inflight,
                    &mut bootstrap_complete,
                    &mut answer_scratch,
                    &mut raw_answer_base,
                    &mut raw_answer_generation,
                    &mut last_answer,
                    &mut last_answer_dims,
                    &mut last_answer_encoded,
                )
            };
            let cpu_cost = c.elapsed();
            if sem.is_some() {
                submitted += 1;
            }
            // Drain exactly the work `run` just submitted onto the game's queue.
            let t = Instant::now();
            unsafe { device.device_wait_idle() }.unwrap();
            let gpu_cost = t.elapsed();
            if iteration >= warmup {
                cpu.push(cpu_cost);
                gpu.push(gpu_cost);
            }
            // A touch of spacing so the fake model server reliably flips a fresh answer
            // between presents, matching the steady state rather than starving itself.
            std::thread::sleep(Duration::from_millis(1));
        }

        let report = |label: &str, v: &mut Vec<Duration>| {
            v.sort_unstable();
            let mean = v.iter().sum::<Duration>() / v.len() as u32;
            println!("  {label}: mean={mean:?} p50={:?} p95={:?} max={:?}", v[v.len() / 2], v[v.len() * 95 / 100], *v.last().unwrap());
        };
        println!("capture_hot_path_cost_per_present @ {width}x{height} ({} samples, {submitted} composited a fresh answer):", cpu.len());
        report("cpu (run() on present thread)", &mut cpu);
        report("gpu (queue drain after run())", &mut gpu);

        stop.store(true, AtomicOrdering::Relaxed);
        server.join().unwrap();
        unsafe { device.device_wait_idle() }.unwrap();
        unsafe {
            device.destroy_image(image, None);
            device.free_memory(image_memory, None);
            device.destroy_command_pool(pool, None);
            destroy_pipeline(pipeline, &device);
            for slot in direct {
                destroy_direct_capture(slot, &device);
            }
            if let Some(gpu) = gpu_compose {
                gpu.destroy(&device);
            }
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }
}

#[cfg(test)]
mod model_size_tests {
    use super::*;

    #[test]
    fn scale_never_exceeds_one_and_bad_values_mean_one() {
        assert_eq!(effective_working_scale(1920, 1080, 1.5), 1.0);
        assert_eq!(effective_working_scale(1920, 1080, 0.0), 1.0);
        assert_eq!(effective_working_scale(1920, 1080, f32::NAN), 1.0);
        assert_eq!(effective_working_scale(1920, 1080, 0.5), 0.5);
    }

    #[test]
    fn any_resolution_is_brought_under_the_model_pixel_cap() {
        for (w, h) in [(1280, 720), (2560, 1440), (3840, 2160), (5760, 3240), (7680, 4320), (5120, 1440), (3440, 1440), (7680, 2160)] {
            for requested in [0.5f32, 0.75, 1.0, 1.5, 2.0] {
                let (mw, mh) = scaled_dims(w, h, effective_working_scale(w, h, requested));
                assert!(
                    u64::from(mw) * u64::from(mh) <= DEFAULT_MAX_MODEL_PIXELS + u64::from(mw) + u64::from(mh),
                    "{w}x{h} at {requested} gave a {mw}x{mh} model raster, over the cap"
                );
                assert!(mw <= w && mh <= h, "{w}x{h} at {requested}: model raster {mw}x{mh} is larger than the frame");
                assert!(mw >= 64 && mh >= 64 && mw % 2 == 0 && mh % 2 == 0);
            }
        }
    }

    fn frame_of(w: u32, h: u32, f: impl Fn(u32, u32) -> u8) -> Vec<u8> {
        (0..w * h)
            .flat_map(|i| {
                let v = f(i % w, i / w);
                [v, v, v, 255]
            })
            .collect()
    }

    #[test]
    fn the_white_meter_reads_the_scene_not_a_highlight_or_the_dark() {
        let (w, h) = (256u32, 128u32);
        // A dim scene: every tile peaks at sRGB 150 (linear ~0.305), with one specular dot at 255.
        let mut dim = frame_of(w, h, |_, _| 150);
        let o = ((10 * w + 10) * 4) as usize;
        dim[o..o + 3].copy_from_slice(&[255, 255, 255]);
        let white = meter_white(&dim, w, h, false).expect("a lit scene is measured");
        assert!((white - 0.305).abs() < 0.01, "the dim scene's white, not the highlight: {white}");
        // Nearly all black, one lit corner: not enough of the frame to say where white is.
        let dark = frame_of(w, h, |x, y| if x < 20 && y < 20 { 200 } else { 0 });
        assert_eq!(meter_white(&dark, w, h, false), None);
    }

    #[test]
    fn odd_frames_get_an_even_model_raster() {
        assert_eq!(scaled_dims(2493, 1408, effective_working_scale(2493, 1408, 1.0)), (2492, 1408));
        assert_eq!(scaled_dims(1365, 767, effective_working_scale(1365, 767, 1.0)), (1364, 766));
        for (w, h) in [(2493u32, 1408u32), (1365, 767), (3441, 1441)] {
            for scale in [0.5f32, 0.75, 1.0] {
                let (mw, mh) = scaled_dims(w, h, effective_working_scale(w, h, scale));
                assert!(mw % 2 == 0 && mh % 2 == 0, "{w}x{h} at {scale}: {mw}x{mh}");
                assert!(neural_forge_protocol::frame_dims_valid(mw, mh, neural_forge_protocol::enums::proxy_format::RGBA8));
            }
        }
    }

    #[test]
    fn a_frame_under_the_cap_is_left_alone() {
        assert_eq!(scaled_dims(2560, 1440, effective_working_scale(2560, 1440, 1.0)), (2560, 1440));
        assert_eq!(scaled_dims(3840, 2160, effective_working_scale(3840, 2160, 1.0)), (3840, 2160));
        // The 8K frame that would not build: brought down to 4K-equivalent.
        assert_eq!(scaled_dims(5760, 3240, effective_working_scale(5760, 3240, 1.5)), (3840, 2160));
    }
}
