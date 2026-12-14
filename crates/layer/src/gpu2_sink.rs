//! The finished-frame sink's output pool (`docs/FINISHED_FRAME_CONSUMER_DESIGN.md`): one generation's three
//! exported images, its two timelines, and the acquire/finish state machine the presenter drives. The state machine
//! is pure Rust (the released counter and fence states are passed in), so its rules test without a GPU or export.
// The presenter adapters of the finished-frame consumer call `Pool`; until they land nothing in production does.
#![allow(dead_code)]

use ash::vk;
use std::io;
use std::os::fd::{FromRawFd, OwnedFd};
use std::sync::Mutex;

/// The images of a pool: CONFIG's `image_count` and the three IMAGE packets.
pub const IMAGES: usize = 3;
/// The design's tuple usage (CONFIG's `usage`, queried and created exactly).
pub const USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
        | vk::ImageUsageFlags::TRANSFER_DST.as_raw()
        | vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw()
        | vk::ImageUsageFlags::SAMPLED.as_raw(),
);
const HANDLE: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
const SEM_HANDLE: vk::ExternalSemaphoreHandleTypeFlags = vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD;

fn subresource() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)
}

/// Whether the three actual allocations fit the caller's budget: priced exactly (a zero-size request passes),
/// refused when their total would pass it.
fn fits_budget(sizes: &[u64], budget: u64) -> bool {
    sizes.iter().fold(0u64, |a, &b| a.saturating_add(b)) <= budget
}

/// The memory type the pool's image allocates: the first allowed type that is device-local (the sink's
/// images live on the second GPU's memory), `None` when no allowed type is device-local.
fn pick_memory_type(bits: u32, properties: &vk::PhysicalDeviceMemoryProperties) -> Option<u32> {
    (0..properties.memory_type_count)
        .find(|&t| bits & (1 << t) != 0 && properties.memory_types[t as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
}

#[derive(Clone, Copy, Debug, Default)]
struct Slot {
    /// Offered to a frame (stays true across re-acquires).
    offered: bool,
    /// The offered frame's `finish` ran, so `release_value` is its real release sequence.
    finished: bool,
    /// Retired while its frame was still out: never offered again, never released.
    quarantined: bool,
    /// The sequence the offered frame's release carries (its FRAME's ready and release value).
    release_value: u64,
    /// The image's fence holds a submitted signal: only such a fence may hold the pool back (an image
    /// never submitted has an unsignalled fence for ever).
    fence_submitted: bool,
}

/// One pool's acquire/finish state machine, free of Vulkan: the rules test without a GPU or an export.
#[derive(Debug)]
pub struct Slots {
    slots: [Slot; IMAGES],
    /// The last finish's sequence: starts at 1, rises by exactly 1 per finish.
    sequence: u64,
}

impl Slots {
    fn new() -> Self {
        Self { slots: [Slot::default(); IMAGES], sequence: 0 }
    }

    /// A free image or none, never a wait. Free means never offered and never finished, or the released
    /// counter has reached the image's release value and its own submit fence is signalled. An image
    /// abandoned after a finished frame still waits for its release: the consumer may still read it.
    fn acquire(&mut self, released: u64, fence_done: impl Fn(usize) -> bool) -> Option<usize> {
        for (i, s) in self.slots.iter().copied().enumerate() {
            if s.quarantined {
                continue;
            }
            if (!s.offered && !s.finished) || (s.finished && released >= s.release_value && fence_done(i)) {
                self.slots[i].offered = true;
                // Out again for a new frame: the old release value must not free it twice.
                self.slots[i].finished = false;
                return Some(i);
            }
        }
        None
    }

    /// The sequence the next finish will carry (it rises by exactly 1 per finish).
    fn next_sequence(&self) -> u64 {
        self.sequence + 1
    }

    /// Takes the frame's release: the sequence rises by exactly 1 and this finish's FRAME carries it.
    fn finish(&mut self, index: usize) -> u64 {
        self.sequence = self.next_sequence();
        self.slots[index].finished = true;
        self.slots[index].release_value = self.sequence;
        self.slots[index].fence_submitted = true;
        self.sequence
    }

    /// "Acquired, then processing failed or was cancelled": the image is not offered anymore and a
    /// retire's quarantine lifts. A finished image keeps its release gate (the consumer may still read
    /// it). Whether the image was ever acquired is the answer.
    fn abandon(&mut self, index: usize) -> bool {
        let s = &mut self.slots[index];
        if !s.offered {
            return false;
        }
        s.offered = false;
        s.quarantined = false;
        true
    }

    /// Retires the generation: an image whose frame never finished is quarantined (the consumer never
    /// learned of it, so nothing will ever release it) until [`Slots::abandon`] lifts it.
    fn retire(&mut self) {
        for s in &mut self.slots {
            if s.offered && !s.finished {
                s.quarantined = true;
            }
        }
    }

    /// Whether every image is released: never offered and never finished, or finished with its release
    /// value reached. A quarantined image is not released; an abandoned finished one still is not until
    /// its release value is reached.
    fn all_released(&self, released: u64) -> bool {
        self.slots.iter().all(|s| (!s.offered && !s.finished) || (s.finished && !s.quarantined && released >= s.release_value))
    }

    /// Whether the image's fence holds a submitted signal (only such a fence may hold the pool back).
    fn fence_submitted(&self, index: usize) -> bool {
        self.slots[index].fence_submitted
    }

    /// The image's fence is about to be reset: until the next submit it holds no signal to wait for.
    fn fence_reset(&mut self, index: usize) {
        self.slots[index].fence_submitted = false;
    }
}

/// What FRAME needs from a finish (the protocol packet adds the session in the activation slice).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameInfo {
    pub index: u32,
    pub source_present: u64,
    pub sequence: u64,
    pub ready_value: u64,
    pub release_value: u64,
}

/// The barrier the caller records first in its own command buffer before it writes an image. Always from UNDEFINED and
/// without an ownership transfer, on a first use and after the consumer had it: the old frame is overwritten whole, and
/// Vulkan lets a queue family take an image back without an acquire when its contents are not needed. So an image whose
/// frame was abandoned half-way needs no record of who owned it last. The consumer's reads are over before this: `acquire`
/// saw its release on the host.
pub fn reacquire_barrier(image: vk::Image) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .image(image)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .src_access_mask(vk::AccessFlags::empty())
        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        .subresource_range(subresource())
}

/// One generation's pool: three dedicated OPAQUE_FD images, the ready and released timelines, one fence
/// per image's own submission.
pub struct Pool {
    device: ash::Device,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    family: u32,
    queue: vk::Queue,
    extent: vk::Extent2D,
    format: vk::Format,
    generation: u64,
    images: [vk::Image; IMAGES],
    memories: [vk::DeviceMemory; IMAGES],
    sizes: [u64; IMAGES],
    type_indices: [u32; IMAGES],
    fences: [vk::Fence; IMAGES],
    ready: vk::Semaphore,
    released: vk::Semaphore,
    /// Whether the timelines were created exportable (the GPU answered the OPAQUE_FD timeline query).
    pub timeline_export: bool,
    slots: Slots,
    retired: bool,
    destroyed: bool,
    /// The frame of the last finish that ran ([`Pool::last`]).
    last_finished: Mutex<Option<FrameInfo>>,
    /// Test seam: which driver step fails next (1: end, 2: reset, 3: submit in `finish`; 4: the released
    /// timeline counter read; 5: a fence status read), so the failure path runs on the real device.
    #[cfg(test)]
    fail_step: Option<u8>,
}

/// Destroys what a failed setup built (null entries are skipped).
///
/// # Safety
/// `device` is live; every non-null handle was built by [`Pool::new`] and is not yet destroyed.
unsafe fn destroy_partial(
    device: &ash::Device,
    images: &mut [vk::Image; IMAGES],
    memories: &mut [vk::DeviceMemory; IMAGES],
    semaphores: &mut [vk::Semaphore; 2],
    fences: &mut [vk::Fence; IMAGES],
) {
    // SAFETY: as the contract.
    unsafe {
        for f in fences {
            if *f != vk::Fence::null() {
                device.destroy_fence(*f, None);
                *f = vk::Fence::null();
            }
        }
        for s in semaphores {
            if *s != vk::Semaphore::null() {
                device.destroy_semaphore(*s, None);
                *s = vk::Semaphore::null();
            }
        }
        for (i, image) in images.iter_mut().enumerate() {
            if *image != vk::Image::null() {
                device.destroy_image(*image, None);
                *image = vk::Image::null();
            }
            if memories[i] != vk::DeviceMemory::null() {
                device.free_memory(memories[i], None);
                memories[i] = vk::DeviceMemory::null();
            }
        }
    }
}

impl Pool {
    /// Makes one generation's pool: the exact image tuple is queried first (a missing one returns a clear
    /// reason), then three dedicated OPAQUE_FD device-local images (refused when their actual allocations
    /// would pass `budget`), then the two exportable timelines and the fences. A failed setup leaves
    /// nothing behind. `queue` is the presenter's queue of `family` (the second device's presenter queue
    /// is `(family, index)`, see `Offload::present`); the caller holds whatever lock that queue needs
    /// while the pool submits on it. The GPU must be able to export the timelines as OPAQUE_FD (SYNC
    /// carries their FDs); one that cannot gets an `Err` naming it.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &ash::Device,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        family: u32,
        queue: vk::Queue,
        extent: vk::Extent2D,
        format: vk::Format,
        generation: u64,
        budget: u64,
    ) -> Result<Self, String> {
        Self::make(device, instance, physical, family, queue, extent, format, generation, budget, true)
    }

    /// The same pool where the GPU cannot export timelines: for the lavapipe test runs (their GPU answers
    /// the OPAQUE_FD timeline query with export=false), and for the presenter's sink target while the sink's
    /// consumer is in the same process as the pool.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_without_export(
        device: &ash::Device,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        family: u32,
        queue: vk::Queue,
        extent: vk::Extent2D,
        format: vk::Format,
        generation: u64,
        budget: u64,
    ) -> Result<Self, String> {
        Self::make(device, instance, physical, family, queue, extent, format, generation, budget, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn make(
        device: &ash::Device,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        family: u32,
        queue: vk::Queue,
        extent: vk::Extent2D,
        format: vk::Format,
        generation: u64,
        budget: u64,
        require_export: bool,
    ) -> Result<Self, String> {
        let mut external = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(HANDLE);
        let query = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(format)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(USAGE)
            .push_next(&mut external);
        let mut external_properties = vk::ExternalImageFormatProperties::default();
        let mut properties = vk::ImageFormatProperties2::default().push_next(&mut external_properties);
        // SAFETY: `physical` is of `instance`; `query` chains `external`.
        match unsafe { instance.get_physical_device_image_format_properties2(physical, &query, &mut properties) } {
            Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => {
                return Err(format!("image tuple unsupported: {format:?} {}x{} OPAQUE_FD {USAGE:?}", extent.width, extent.height));
            }
            Err(e) => return Err(format!("the image tuple query failed ({e:?})")),
            Ok(()) => {
                let p = properties.image_format_properties;
                if p.max_extent.width < extent.width || p.max_extent.height < extent.height || !p.sample_counts.contains(vk::SampleCountFlags::TYPE_1) {
                    return Err(format!("image tuple {format:?} {}x{} exceeds what OPAQUE_FD export supports", extent.width, extent.height));
                }
                let e = external_properties.external_memory_properties;
                if !e.external_memory_features.contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE) || !e.compatible_handle_types.contains(HANDLE) {
                    return Err("OPAQUE_FD image memory is not exportable for this tuple".into());
                }
            }
        }
        let mut timeline_feature = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
        let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut timeline_feature);
        // SAFETY: `physical` is of `instance`; `features2` chains `timeline_feature`.
        unsafe { instance.get_physical_device_features2(physical, &mut features2) };
        if timeline_feature.timeline_semaphore == 0 {
            return Err("the timelineSemaphore feature is absent".into());
        }
        // Whether the timelines can be exported (SYNC needs their FDs).
        let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let ext_query = vk::PhysicalDeviceExternalSemaphoreInfo::default().handle_type(SEM_HANDLE).push_next(&mut kind);
        let mut ext_props = vk::ExternalSemaphoreProperties::default();
        // SAFETY: `physical` is of `instance`; `ext_query` chains `kind`.
        unsafe { instance.get_physical_device_external_semaphore_properties(physical, &ext_query, &mut ext_props) };
        let timeline_export = ext_props.external_semaphore_features.contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE)
            && ext_props.compatible_handle_types.contains(SEM_HANDLE);
        if require_export && !timeline_export {
            return Err("the GPU cannot export timeline semaphores as OPAQUE_FD (SYNC carries their FDs)".into());
        }
        // SAFETY: `family` is a family of the device's, `physical` of `instance`.
        let memory_properties = unsafe { instance.get_physical_device_memory_properties(physical) };
        let mut images = [vk::Image::null(); IMAGES];
        let mut memories = [vk::DeviceMemory::null(); IMAGES];
        let mut semaphores = [vk::Semaphore::null(); 2];
        let mut fences = [vk::Fence::null(); IMAGES];
        let built = (|| unsafe {
            let mut sizes = [0u64; IMAGES];
            let mut type_indices = [0u32; IMAGES];
            for (i, image) in images.iter_mut().enumerate() {
                let mut export_image = vk::ExternalMemoryImageCreateInfo::default().handle_types(HANDLE);
                let info = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(USAGE)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .push_next(&mut export_image);
                *image = device.create_image(&info, None).map_err(|e| format!("creating the pool's image {i} failed ({e:?})"))?;
                let requirements = device.get_image_memory_requirements(*image);
                sizes[i] = requirements.size;
                if !fits_budget(&sizes, budget) && i + 1 == IMAGES {
                    return Err(format!("the pool's {} bytes of dedicated allocations pass the {budget}-byte budget", sizes.iter().sum::<u64>()));
                }
                let index = pick_memory_type(requirements.memory_type_bits, &memory_properties)
                    .ok_or_else(|| format!("no device-local memory type for the pool's image {i}"))?;
                type_indices[i] = index;
                let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(*image);
                let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(HANDLE);
                let allocation = vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(index)
                    .push_next(&mut dedicated)
                    .push_next(&mut export);
                memories[i] = device.allocate_memory(&allocation, None).map_err(|e| format!("allocating the pool's image {i} memory failed ({e:?})"))?;
                device.bind_image_memory(*image, memories[i], 0).map_err(|e| format!("binding the pool's image {i} memory failed ({e:?})"))?;
            }
            for (k, semaphore) in semaphores.iter_mut().enumerate() {
                let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
                let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(SEM_HANDLE);
                let mut info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
                if timeline_export {
                    info = info.push_next(&mut export);
                }
                *semaphore = device
                    .create_semaphore(&info, None)
                    .map_err(|e| format!("creating the pool's {} timeline failed ({e:?})", if k == 0 { "ready" } else { "released" }))?;
            }
            for fence in &mut fences {
                *fence = device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("creating a pool fence failed ({e:?})"))?;
            }
            Ok((sizes, type_indices))
        })();
        let (sizes, type_indices) = match built {
            Ok(built) => built,
            Err(e) => {
                // SAFETY: as the contract; the arrays hold what was built before the failure.
                unsafe { destroy_partial(device, &mut images, &mut memories, &mut semaphores, &mut fences) };
                return Err(e);
            }
        };
        Ok(Self {
            device: device.clone(),
            instance: instance.clone(),
            physical,
            family,
            queue,
            extent,
            format,
            generation,
            images,
            memories,
            sizes,
            type_indices,
            fences,
            ready: semaphores[0],
            released: semaphores[1],
            timeline_export,
            slots: Slots::new(),
            retired: false,
            destroyed: false,
            last_finished: Mutex::new(None),
            #[cfg(test)]
            fail_step: None,
        })
    }

    /// The generation this pool belongs to (CONFIG's `generation`).
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// CONFIG's image numbers: width, height, format and usage of the queried tuple.
    pub fn config_tuple(&self) -> (u32, u32, i32, u32) {
        (self.extent.width, self.extent.height, self.format.as_raw(), USAGE.as_raw())
    }

    /// IMAGE's numbers for one image: its allocation size and memory type index.
    pub fn image_allocation(&self, index: usize) -> (u64, u32) {
        (self.sizes[index], self.type_indices[index])
    }

    /// The total of the actual allocations (the budget's price).
    pub fn total_allocated(&self) -> u64 {
        self.sizes.iter().sum()
    }

    /// One image's dedicated memory as an OPAQUE_FD descriptor (IMAGE's descriptor).
    pub fn image_fd(&self, index: usize) -> io::Result<OwnedFd> {
        let loader = ash::khr::external_memory_fd::Device::new(&self.instance, &self.device);
        // SAFETY: `self.memories[index]` is live, dedicated to that image and exportable.
        let raw = unsafe {
            loader
                .get_memory_fd(&vk::MemoryGetFdInfoKHR::default().memory(self.memories[index]).handle_type(HANDLE))
                .map_err(|e| io::Error::other(format!("exporting the image {index} memory failed ({e:?})")))?
        };
        // SAFETY: `raw` was just returned by a successful export and is owned nowhere else.
        Ok(unsafe { OwnedFd::from_raw_fd(raw) })
    }

    /// SYNC's descriptors: the ready and the released timeline as OPAQUE_FD, in that order.
    pub fn sync_fds(&self) -> io::Result<(OwnedFd, OwnedFd)> {
        let loader = ash::khr::external_semaphore_fd::Device::new(&self.instance, &self.device);
        let export = |semaphore: vk::Semaphore| -> io::Result<OwnedFd> {
            // SAFETY: `semaphore` is live and was created exportable (the query said so).
            let raw = unsafe {
                loader
                    .get_semaphore_fd(&vk::SemaphoreGetFdInfoKHR::default().semaphore(semaphore).handle_type(SEM_HANDLE))
                    .map_err(|e| io::Error::other(format!("exporting a pool timeline failed ({e:?})")))?
            };
            // SAFETY: `raw` was just returned by a successful export and is owned nowhere else.
            Ok(unsafe { OwnedFd::from_raw_fd(raw) })
        };
        Ok((export(self.ready)?, export(self.released)?))
    }

    /// The frame of the last [`Pool::finish`] that ran, for the presenter's tests and the sink's diagnostics.
    pub fn last(&self) -> Option<FrameInfo> {
        *self.last_finished.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Which driver step fails next (the test seam's numbers, see [`Pool::fail_step`]).
    #[cfg(test)]
    pub(crate) fn set_fail_step(&mut self, step: Option<u8>) {
        self.fail_step = step;
    }

    /// The queue the pool submits on.
    pub fn queue(&self) -> vk::Queue {
        self.queue
    }

    /// The pool's three images, in index order: what a present's `pImageIndices` refers to, and what the
    /// caller copies its frame into ([`Pool::reacquire_barrier`]).
    pub fn images(&self) -> [vk::Image; IMAGES] {
        self.images
    }

    /// The released timeline (the consumer's; polled, never GPU-waited and never signalled here).
    pub fn released(&self) -> vk::Semaphore {
        self.released
    }

    /// Whether one of the pool's submits is done (its fence signalled). An unreadable status is an error
    /// (a lost device shows as this), never "not yet".
    pub fn fence_done(&self, index: usize) -> Result<bool, String> {
        #[cfg(test)]
        if self.fail_step == Some(5) {
            return Err(format!("the fence of image {index} could not be read (injected): the device may be lost"));
        }
        // SAFETY: `self.fences[index]` is live.
        unsafe { self.device.get_fence_status(self.fences[index]) }
            .map_err(|e| format!("the fence of image {index} could not be read ({e:?}): the device may be lost"))
    }

    /// A free image or none, never a wait; `Ok(None)` is "none free", an `Err` means the driver would not
    /// answer (a lost device shows as this, never as a slow "none free"). `Ok(None)` after retire.
    pub fn acquire(&mut self) -> Result<Option<usize>, String> {
        if self.retired || self.destroyed {
            return Ok(None);
        }
        #[cfg(test)]
        if self.fail_step == Some(4) {
            return Err("the released timeline could not be read (injected): the device may be lost".into());
        }
        // SAFETY: `self.released` and the fences are live.
        let released = unsafe { self.device.get_semaphore_counter_value(self.released) }
            .map_err(|e| format!("the released timeline could not be read ({e:?}): the device may be lost"))?;
        let mut done = [false; IMAGES];
        for (i, d) in done.iter_mut().enumerate() {
            *d = self.fence_done(i)?;
        }
        Ok(self.slots.acquire(released, |i| done[i]))
    }

    /// Records the release of `index` from `layout` (the composition leaves the image in PRESENT_SRC_KHR,
    /// written possibly by a compute shader or as a colour attachment) to VK_QUEUE_FAMILY_EXTERNAL in
    /// layout GENERAL into the caller's command buffer (begun and recorded by the caller), ends it,
    /// submits it with the caller's wait semaphores (consumed once) and the ready signal of the next
    /// sequence, and returns what FRAME needs. The sequence rises by exactly 1 per finish; when nothing
    /// was submitted (a failed end, reset or submit) it does not rise at all — the next finish uses that
    /// number — and the image stays reclaimable through [`Pool::abandon`].
    pub fn finish(
        &mut self,
        index: usize,
        layout: vk::ImageLayout,
        command: vk::CommandBuffer,
        waits: &[(vk::Semaphore, u64)],
        source_present: u64,
    ) -> Result<FrameInfo, String> {
        let sequence = self.slots.next_sequence();
        let barrier = vk::ImageMemoryBarrier::default()
            .image(self.images[index])
            .old_layout(layout)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(self.family)
            .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
            // The writes a composition leaves on the image: a transfer, a compute shader (VK_ACCESS_SHADER_WRITE),
            // a colour attachment.
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::empty())
            .subresource_range(subresource());
        // SAFETY: `command` is live and recording; `self.images[index]`, the fences and the queue are live.
        unsafe {
            self.device.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
            #[cfg(test)]
            if self.fail_step == Some(1) {
                return Err("ending the caller's command buffer failed (injected)".into());
            }
            self.device.end_command_buffer(command).map_err(|e| format!("ending the caller's command buffer failed ({e:?})"))?;
            #[cfg(test)]
            if self.fail_step == Some(2) {
                return Err("resetting the pool fence failed (injected)".into());
            }
            self.slots.fence_reset(index);
            self.device.reset_fences(&[self.fences[index]]).map_err(|e| format!("resetting the pool fence failed ({e:?})"))?;
            let wait_semaphores: Vec<vk::Semaphore> = waits.iter().map(|w| w.0).collect();
            let wait_values: Vec<u64> = waits.iter().map(|w| w.1).collect();
            let stages: Vec<vk::PipelineStageFlags> = waits.iter().map(|_| vk::PipelineStageFlags::ALL_COMMANDS).collect();
            let command_buffers = [command];
            let signaled = [self.ready];
            let signals = [sequence];
            let mut values = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_values).signal_semaphore_values(&signals);
            let submit = vk::SubmitInfo::default()
                .command_buffers(&command_buffers)
                .wait_semaphores(&wait_semaphores)
                .wait_dst_stage_mask(&stages)
                .signal_semaphores(&signaled)
                .push_next(&mut values);
            #[cfg(test)]
            if self.fail_step == Some(3) {
                return Err("submitting the finished frame failed (injected)".into());
            }
            self.device.queue_submit(self.queue, &[submit], self.fences[index]).map_err(|e| format!("submitting the finished frame failed ({e:?})"))?;
        }
        // Only a submitted frame moves the machine: nothing submitted leaves the sequence and the slot
        // where the failed finish found them.
        let sequence = self.slots.finish(index);
        let info = FrameInfo { index: index as u32, source_present, sequence, ready_value: sequence, release_value: sequence };
        *self.last_finished.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(info);
        Ok(info)
    }

    /// "Acquired, then processing failed or was cancelled" (the caller says its own work on the image is
    /// over): the image becomes free again, and a retire's quarantine lifts. An image that was finished
    /// still waits for the consumer's release. Its next use starts from UNDEFINED like every other
    /// ([`reacquire_barrier`]).
    pub fn abandon(&mut self, index: usize) -> Result<(), String> {
        if self.destroyed {
            return Err("the pool is already freed".into());
        }
        if !self.slots.abandon(index) {
            return Err(format!("image {index} was not acquired"));
        }
        Ok(())
    }

    /// The barrier the caller records first in its own command buffer to take `index` back.
    pub fn reacquire_barrier(&self, index: usize) -> vk::ImageMemoryBarrier<'static> {
        reacquire_barrier(self.images[index])
    }

    /// Retires the generation: no new offer, and an image whose frame never finished is quarantined.
    /// The pool is kept, never reused.
    pub fn retire(&mut self) {
        self.retired = true;
        self.slots.retire();
    }

    /// Frees the pool once every image is released and no submitted submit of ours is pending; otherwise
    /// says why it stays. Only a fence that was really submitted holds the pool back: an image never
    /// submitted has an unsignalled fence for ever, and a pool retired after one or two frames must not
    /// leak on it. A quarantined image that never finished and was not abandoned keeps the pool for good.
    /// An unreadable counter or fence is an error, not "not yet".
    pub fn reclaim(&mut self) -> Result<(), String> {
        if !self.retired {
            return Err("the pool is not retired".into());
        }
        if self.destroyed {
            return Err("the pool is already freed".into());
        }
        #[cfg(test)]
        if self.fail_step == Some(4) {
            return Err("the released timeline could not be read (injected): the device may be lost".into());
        }
        // SAFETY: `self.released` is live.
        let released = unsafe { self.device.get_semaphore_counter_value(self.released) }
            .map_err(|e| format!("the released timeline could not be read ({e:?}): the device may be lost"))?;
        if !self.slots.all_released(released) {
            return Err("images were not all released".into());
        }
        for i in 0..IMAGES {
            if self.slots.fence_submitted(i) && !self.fence_done(i)? {
                return Err("a submit of ours is pending".into());
            }
        }
        self.destroy();
        Ok(())
    }

    /// Destroys the images, memories, timelines and fences (every one of the pool's submits done).
    pub fn destroy(&mut self) {
        if self.destroyed {
            return;
        }
        // SAFETY: all handles are live and nothing of the device's is pending.
        unsafe {
            for f in self.fences {
                self.device.destroy_fence(f, None);
            }
            self.device.destroy_semaphore(self.ready, None);
            self.device.destroy_semaphore(self.released, None);
            for (i, image) in self.images.iter().enumerate() {
                self.device.destroy_image(*image, None);
                self.device.free_memory(self.memories[i], None);
            }
        }
        self.destroyed = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::composition::gpu::test_device;
    use std::os::fd::{AsRawFd, IntoRawFd};
    use std::time::{Duration, Instant};

    const EXTENT: vk::Extent2D = vk::Extent2D { width: 64, height: 48 };
    const FORMAT: vk::Format = vk::Format::B8G8R8A8_UNORM;

    fn new_pool(device: &ash::Device, instance: &ash::Instance, physical: vk::PhysicalDevice, family: u32, budget: u64) -> Pool {
        // SAFETY: `family` is a family of the device's.
        let queue = unsafe { device.get_device_queue(family, 0) };
        Pool::new_without_export(device, instance, physical, family, queue, EXTENT, FORMAT, 7, budget).expect("the pool builds on this GPU")
    }

    /// A device with the timeline feature and the three export extensions the pool's objects need
    /// (`test_device` enables neither). `None` where the GPU lacks them, so the test skips.
    fn sink_device() -> Option<(ash::Entry, ash::Instance, vk::PhysicalDevice, ash::Device, u32)> {
        // SAFETY: the loaded entry; the instance and device handles are created here. The entry is returned so its
        // library handle outlives them.
        let made = unsafe {
            let entry = ash::Entry::load().ok()?;
            let (instance, _surface) = crate::composition::gpu::test_instance(&entry)?;
            let physical = *instance.enumerate_physical_devices().ok()?.first()?;
            let names = [
                ash::khr::external_memory_fd::NAME.as_ptr(),
                ash::khr::external_semaphore_fd::NAME.as_ptr(),
                ash::khr::timeline_semaphore::NAME.as_ptr(),
                ash::khr::swapchain::NAME.as_ptr(),
            ];
            let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);
            let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&[1.0])];
            let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&names).push_next(&mut timeline);
            let device = instance.create_device(physical, &info, None).ok()?;
            (entry, instance, physical, device)
        };
        Some((made.0, made.1, made.2, made.3, 0))
    }

    // ---- the state machine, without Vulkan and without export ----

    #[test]
    fn sequence_starts_at_one_and_rises_by_exactly_one() {
        let mut s = Slots::new();
        assert_eq!(s.finish(0), 1);
        assert_eq!(s.finish(1), 2);
        assert_eq!(s.finish(2), 3);
        assert_eq!(s.finish(0), 4);
    }

    #[test]
    fn acquire_is_never_a_wait_and_frees_only_on_counter_and_fence() {
        let mut s = Slots::new();
        // Never offered: free at once, no counter or fence consulted.
        assert_eq!(s.acquire(0, |_| panic!("a never-offered image must not consult the fence")), Some(0));
        assert_eq!(s.acquire(0, |_| false), Some(1));
        assert_eq!(s.acquire(0, |_| false), Some(2));
        assert_eq!(s.acquire(0, |_| false), None, "all three are out");
        assert_eq!(s.finish(0), 1);
        // The counter short of the release value: held even with every fence done.
        assert_eq!(s.acquire(0, |_| true), None);
        // The fence short: held even with the counter past.
        assert_eq!(s.acquire(1, |_| false), None);
        // Both: free, and offered again (not twice).
        assert_eq!(s.acquire(1, |_| true), Some(0));
        assert_eq!(s.acquire(u64::MAX, |_| true), None);
    }

    #[test]
    fn retire_quarantines_an_unfinished_image_and_keeps_the_pool() {
        let mut s = Slots::new();
        assert_eq!(s.acquire(0, |_| true), Some(0));
        assert_eq!(s.acquire(0, |_| true), Some(1));
        assert_eq!(s.acquire(0, |_| true), Some(2));
        assert_eq!(s.finish(1), 1);
        assert_eq!(s.finish(2), 2);
        s.retire();
        // A late finish of the retired-unfinished image must not revive it.
        assert_eq!(s.finish(0), 3);
        assert_eq!(s.acquire(u64::MAX, |_| true), Some(1));
        assert_eq!(s.acquire(u64::MAX, |_| true), Some(2));
        assert_eq!(s.acquire(u64::MAX, |_| true), None, "a quarantined image never comes back");
        assert!(!s.all_released(u64::MAX), "a quarantined image is not released");
        // A finished image waits for its release value only.
        let mut t = Slots::new();
        assert_eq!(t.acquire(0, |_| true), Some(0));
        assert_eq!(t.finish(0), 1);
        assert!(!t.all_released(0));
        assert!(t.all_released(1));
    }

    #[test]
    fn budget_prices_the_actual_allocations_and_a_zero_request_passes() {
        assert!(fits_budget(&[0, 0, 0], 0));
        assert!(fits_budget(&[1 << 62, 1 << 62, 1 << 62], 3 << 62), "exactly the total passes");
        assert!(!fits_budget(&[1 << 62, 1 << 62, 1 << 62], (3 << 62) - 1), "one byte short is refused");
        assert!(fits_budget(&[1 << 63, 1 << 63, 1 << 63], u64::MAX), "a saturating total passes a maximal budget");
    }

    #[test]
    fn every_use_of_an_image_starts_from_undefined_without_an_ownership_transfer() {
        let b = reacquire_barrier(vk::Image::null());
        assert_eq!((b.old_layout, b.new_layout), (vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL));
        assert_eq!((b.src_queue_family_index, b.dst_queue_family_index), (vk::QUEUE_FAMILY_IGNORED, vk::QUEUE_FAMILY_IGNORED));
    }

    /// A second frame whose fence was reset but whose submit failed leaves a fence that never signals: it must not hold
    /// the retired pool back.
    #[test]
    fn a_fence_reset_for_a_submit_that_failed_does_not_hold_the_pool_back() {
        let mut s = Slots::new();
        assert_eq!(s.acquire(0, |_| true), Some(0));
        assert_eq!(s.finish(0), 1);
        assert_eq!(s.acquire(1, |_| true), Some(0));
        s.fence_reset(0);
        s.retire();
        assert!(s.abandon(0));
        assert!(s.all_released(1) && !s.fence_submitted(0));
    }

    // ---- the real device (lavapipe: images export, timelines do not) ----

    #[test]
    fn the_pool_refuses_a_tuple_the_gpu_lacks() {
        let Some((_e, instance, physical, device, family)) = sink_device() else { return };
        // SAFETY: `family` is a family of the device's.
        let queue = unsafe { device.get_device_queue(family, 0) };
        // A depth format with the COLOR usage: the exact tuple query must refuse it with a clear reason.
        let err = Pool::new(&device, &instance, physical, family, queue, EXTENT, vk::Format::D16_UNORM, 1, u64::MAX).err().expect("the tuple refusal");
        assert!(err.contains("unsupported") || err.contains("exceeds"), "a clear reason is required: {err}");
    }

    #[test]
    fn the_pool_refuses_past_the_budget_and_at_it_passes() {
        let Some((_e, instance, physical, device, family)) = sink_device() else { return };
        // SAFETY: `family` is a family of the device's.
        let queue = unsafe { device.get_device_queue(family, 0) };
        let total = {
            let pool = new_pool(&device, &instance, physical, family, u64::MAX);
            let total = pool.total_allocated();
            assert!(total > 0);
            total
        };
        let err = Pool::new_without_export(&device, &instance, physical, family, queue, EXTENT, FORMAT, 7, total - 1).err().expect("the budget refusal");
        assert!(err.contains("budget"), "the refusal names the budget: {err}");
        let pool = Pool::new_without_export(&device, &instance, physical, family, queue, EXTENT, FORMAT, 7, total).expect("exactly the allocations pass");
        assert_eq!(pool.total_allocated(), total);
    }

    #[test]
    fn pool_finish_acquire_and_reclaim_on_the_real_device() {
        let Some((_e, instance, physical, device, family)) = sink_device() else { return };
        let mut pool = new_pool(&device, &instance, physical, family, 64 << 20);
        assert_eq!(pool.generation(), 7);
        assert_eq!(pool.config_tuple(), (64, 48, FORMAT.as_raw(), USAGE.as_raw()));
        // Every image memory exports as an OPAQUE_FD (lavapipe has it), with its IMAGE numbers.
        for i in 0..IMAGES {
            let fd = pool.image_fd(i).unwrap();
            assert!(fd.as_raw_fd() >= 0);
            let (size, index) = pool.image_allocation(i);
            assert!(size > 0 && (index as usize) < 64);
        }
        let cp = unsafe {
            device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap()
        };
        // One fresh command buffer per use: a submitted one is pending until its fence signals, and
        // re-recording that is a validation error of its own.
        let commands = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(cp).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(6),
            )
        }
        .unwrap();
        let mut next = 0;
        let mut begin_next = |device: &ash::Device| unsafe {
            let command = commands[next];
            next += 1;
            device.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default()).unwrap();
            command
        };
        let consumer_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
        // The consumer's side of one release: an empty submission signalling `released`.
        let queue = pool.queue();
        let released = pool.released();
        let release_as_consumer = |value: u64, command: vk::CommandBuffer| unsafe {
            device.end_command_buffer(command).unwrap();
            let signals = [value];
            let command_buffers = [command];
            let signaled = [released];
            let mut values = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&signals);
            let submit = vk::SubmitInfo::default().command_buffers(&command_buffers).signal_semaphores(&signaled).push_next(&mut values);
            let fences = [consumer_fence];
            device.reset_fences(&fences).unwrap();
            let submits = [submit];
            device.queue_submit(queue, &submits, consumer_fence).unwrap();
            device.wait_for_fences(&[consumer_fence], true, u64::MAX).unwrap();
        };
        assert_eq!(pool.acquire().unwrap(), Some(0));
        let command = begin_next(&device);
        let info = pool.finish(0, vk::ImageLayout::GENERAL, command, &[], 42).unwrap();
        assert_eq!(info, FrameInfo { index: 0, source_present: 42, sequence: 1, ready_value: 1, release_value: 1 });
        // The other two are still free; their finishes raise the sequence by exactly one each. The second
        // frame releases from PRESENT_SRC_KHR, the layout the composition leaves the image in.
        assert_eq!(pool.acquire().unwrap(), Some(1));
        let command = begin_next(&device);
        let info1 = pool.finish(1, vk::ImageLayout::PRESENT_SRC_KHR, command, &[], 42).unwrap();
        assert_eq!((info1.index, info1.sequence, info1.release_value), (1, 2, 2));
        assert_eq!(pool.acquire().unwrap(), Some(2));
        let command = begin_next(&device);
        let info2 = pool.finish(2, vk::ImageLayout::GENERAL, command, &[], 42).unwrap();
        assert_eq!((info2.index, info2.sequence, info2.release_value), (2, 3, 3));
        // All three out and the consumer has released nothing: acquire is none, never a wait.
        assert_eq!(pool.acquire().unwrap(), None);
        // Reclaim refuses before retire; the released-and-quarantined path is its own test.
        let err = pool.reclaim().unwrap_err();
        assert!(err.contains("retired"), "{err}");
        // The consumer releases value 1: only image 0 is free, its own fence signalled too.
        release_as_consumer(1, begin_next(&device));
        assert_eq!(pool.acquire().unwrap(), Some(0));
        // Image 0's second frame finishes (the sequence rises on), and the last release (value 4)
        // frees the rest; with every submitted fence done the pool is freed.
        let command = begin_next(&device);
        let info3 = pool.finish(0, vk::ImageLayout::GENERAL, command, &[], 44).unwrap();
        assert_eq!((info3.sequence, info3.release_value), (4, 4));
        release_as_consumer(4, begin_next(&device));
        // The sync FDs: exported where the GPU has OPAQUE_FD timeline export, a reported skip otherwise.
        if pool.timeline_export {
            let (ready, released) = pool.sync_fds().unwrap();
            assert!(ready.as_raw_fd() >= 0 && released.as_raw_fd() >= 0);
        } else {
            eprintln!("SKIP sync FD export: the GPU reports OPAQUE_FD timeline export=false (ExternalSemaphoreProperties query)");
        }
        pool.retire();
        while !(0..IMAGES).all(|i| pool.fence_done(i).unwrap()) {
            std::thread::yield_now();
        }
        assert_eq!(pool.reclaim(), Ok(()));
        unsafe {
            device.destroy_fence(consumer_fence, None);
            device.destroy_command_pool(cp, None);
        };
    }

    #[test]
    fn a_quarantined_pool_is_kept_and_never_reused() {
        let Some((_e, instance, physical, device, family)) = sink_device() else { return };
        let mut pool = new_pool(&device, &instance, physical, family, 64 << 20);
        assert_eq!(pool.acquire().unwrap(), Some(0));
        pool.retire();
        // The frame never finished: nothing will release it, so reclaim refuses for good.
        let err = pool.reclaim().unwrap_err();
        assert!(err.contains("released"), "{err}");
        assert_eq!(pool.acquire().unwrap(), None, "retired: no new offer");
        // Freed anyway so the test destroys what it created.
        pool.destroy();
        assert_eq!(pool.reclaim().unwrap_err(), "the pool is already freed");
        assert_eq!(pool.abandon(0).unwrap_err(), "the pool is already freed");
    }

    /// A resize that lands mid-frame: the pool is retired with an image still out, the caller's work on
    /// it is cancelled, and the image becomes reclaimable instead of quarantined for good.
    #[test]
    fn an_abandoned_image_makes_a_retired_pool_reclaimable() {
        let Some((_e, instance, physical, device, family)) = sink_device() else { return };
        let mut pool = new_pool(&device, &instance, physical, family, 64 << 20);
        assert_eq!(pool.acquire().unwrap(), Some(0));
        pool.retire();
        assert!(pool.reclaim().unwrap_err().contains("released"), "quarantined until the caller says it is over");
        assert_eq!(pool.abandon(1).unwrap_err(), "image 1 was not acquired");
        pool.abandon(0).unwrap();
        // Image 0 was never submitted: its unsignalled fence must not hold the pool either.
        assert_eq!(pool.reclaim(), Ok(()), "a pool retired after one frame must not leak");
    }

    /// A finish that fails at any of its three driver steps leaves the sequence where it was (the next
    /// finish uses that number) and the image reclaimable through `abandon`: nothing was submitted, so
    /// the image is free again and only the real finish's fence holds the pool.
    #[test]
    fn a_failed_finish_does_not_advance_the_sequence_and_leaves_the_image_reclaimable() {
        let Some((_e, instance, physical, device, family)) = sink_device() else { return };
        let mut pool = new_pool(&device, &instance, physical, family, 64 << 20);
        let cp = unsafe {
            device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap()
        };
        let commands = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(cp).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(5),
            )
        }
        .unwrap();
        // Each of the three steps fails in turn: the sequence does not rise, the image is still out
        // (the finish never ran), and `abandon` frees it for the next attempt.
        for step in 1..=3u8 {
            // Each iteration re-acquires image 0: the previous attempt's `abandon` freed it again.
            assert_eq!(pool.acquire().unwrap(), Some(0));
            let command = commands[(step - 1) as usize];
            // SAFETY: fresh buffer, valid begin info.
            unsafe { device.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default()).unwrap() };
            pool.fail_step = Some(step);
            let err = pool.finish(0, vk::ImageLayout::GENERAL, command, &[], 9).unwrap_err();
            assert!(err.contains("injected"), "{err}");
            pool.fail_step = None;
            pool.abandon(0).unwrap();
        }
        // Nothing was ever submitted: the first real finish uses sequence 1.
        let command = commands[3];
        // SAFETY: fresh buffer, valid begin info.
        unsafe { device.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default()).unwrap() };
        let info = pool.finish(0, vk::ImageLayout::GENERAL, command, &[], 10).unwrap();
        assert_eq!(info.sequence, 1, "the failed finishes did not advance the sequence");
        // The consumer's side of one release: an empty submission signalling `released` to 1.
        let consumer_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
        let released = pool.released();
        let command = commands[4];
        // SAFETY: fresh buffer; the release submit is waited for below.
        unsafe {
            device.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default()).unwrap();
            device.end_command_buffer(command).unwrap();
            let signals = [1u64];
            let command_buffers = [command];
            let signaled = [released];
            let mut values = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&signals);
            let submit = vk::SubmitInfo::default().command_buffers(&command_buffers).signal_semaphores(&signaled).push_next(&mut values);
            let fences = [consumer_fence];
            device.reset_fences(&fences).unwrap();
            let submits = [submit];
            device.queue_submit(pool.queue(), &submits, consumer_fence).unwrap();
            device.wait_for_fences(&[consumer_fence], true, u64::MAX).unwrap();
        }
        pool.retire();
        while !pool.fence_done(0).unwrap() {
            std::thread::yield_now();
        }
        assert_eq!(pool.reclaim(), Ok(()));
        // SAFETY: nothing of the test is in use.
        unsafe {
            device.destroy_fence(consumer_fence, None);
            device.destroy_command_pool(cp, None);
        };
    }

    /// The frame is ready for the consumer only once the waits its delivery was given have gone by: the pool's
    /// submit carries them, so nothing of the frame is visible before them. The waits are named on a timeline the
    /// consumer signals on another queue of the same family, so the pool's submit really has to wait for it.
    #[test]
    fn the_finished_frame_is_ready_only_after_the_waits_it_was_given() {
        let Some((_e, instance, physical, _device, family)) = sink_device() else { return };
        // The consumer's own queue, beside the pool's: a wait on a value only a later submit signals would
        // otherwise wait for itself.
        let queues = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let count = queues.get(family as usize).map_or(0, |q| q.queue_count);
        if count < 2 {
            eprintln!("SKIP the waits test: family {family} offers {count} queue(s)");
            return;
        }
        // Its own device of the same family with two queues: `sink_device`'s asks for one.
        let (device, consumer_queue) = unsafe {
            let names = [
                ash::khr::external_memory_fd::NAME.as_ptr(),
                ash::khr::external_semaphore_fd::NAME.as_ptr(),
                ash::khr::timeline_semaphore::NAME.as_ptr(),
                ash::khr::swapchain::NAME.as_ptr(),
            ];
            let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);
            let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&[1.0, 1.0])];
            let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&names).push_next(&mut timeline);
            let device = instance.create_device(physical, &info, None).expect("a device with two queues");
            let queue = device.get_device_queue(family, 1);
            (device, queue)
        };
        let mut pool =
            Pool::new_without_export(&device, &instance, physical, family, unsafe { device.get_device_queue(family, 0) }, EXTENT, FORMAT, 7, 64 << 20).unwrap();
        let cp = unsafe {
            device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap()
        };
        let commands = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(cp).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(2),
            )
        }
        .unwrap();
        assert_eq!(pool.acquire().unwrap(), Some(0));
        let command = commands[0];
        // SAFETY: fresh buffer, valid begin info.
        unsafe { device.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default()).unwrap() };
        // The writer of the frame has not signed `released` past 5 yet, so the frame must not be ready.
        let released = pool.released();
        let waits = [(released, 5u64)];
        let info = pool.finish(0, vk::ImageLayout::GENERAL, command, &waits, 1).expect("the frame is delivered");
        assert_eq!(info.sequence, 1);
        let t = Instant::now();
        while t.elapsed() < Duration::from_millis(200) {
            if pool.fence_done(0).unwrap() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(!pool.fence_done(0).unwrap(), "the frame is ready before its waits went by");
        // The consumer signals the timeline the frame waits on, on its own queue: now the frame is ready.
        let consumer_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
        let command = commands[1];
        // SAFETY: fresh buffer; the release is waited for below.
        unsafe {
            device.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default()).unwrap();
            device.end_command_buffer(command).unwrap();
            let signals = [5u64];
            let signaled = [released];
            let command_buffers = [command];
            let mut values = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&signals);
            let mut submit = vk::SubmitInfo::default().command_buffers(&command_buffers).signal_semaphores(&signaled);
            submit = submit.push_next(&mut values);
            let submits = [submit];
            device.reset_fences(&[consumer_fence]).unwrap();
            device.queue_submit(consumer_queue, &submits, consumer_fence).unwrap();
            device.wait_for_fences(&[consumer_fence], true, u64::MAX).unwrap();
        }
        pool.retire();
        while !pool.fence_done(0).unwrap() {
            std::thread::yield_now();
        }
        assert_eq!(pool.reclaim(), Ok(()));
        // SAFETY: nothing of the test is in use.
        unsafe {
            device.destroy_fence(consumer_fence, None);
            device.destroy_command_pool(cp, None);
        };
    }

    /// A driver that will not answer shows as an `Err` from `acquire`/`reclaim`, never as a slow
    /// "none free"; "none free" is `Ok(None)`.
    #[test]
    fn an_unanswered_driver_is_an_error_not_a_none_free() {
        let Some((_e, instance, physical, device, family)) = sink_device() else { return };
        let mut pool = new_pool(&device, &instance, physical, family, 64 << 20);
        pool.fail_step = Some(4);
        assert!(pool.acquire().unwrap_err().contains("injected"), "the counter read error surfaces");
        pool.fail_step = Some(5);
        assert!(pool.acquire().unwrap_err().contains("injected"), "the fence read error surfaces");
        pool.fail_step = None;
        // "None free" is Ok(None), separate from an error.
        assert_eq!(pool.acquire().unwrap(), Some(0));
        assert_eq!(pool.acquire().unwrap(), Some(1));
        assert_eq!(pool.acquire().unwrap(), Some(2));
        assert_eq!(pool.acquire().unwrap(), None, "none free is Ok(None)");
        pool.retire();
        pool.abandon(0).unwrap();
        pool.abandon(1).unwrap();
        pool.abandon(2).unwrap();
        pool.fail_step = Some(4);
        assert!(pool.reclaim().unwrap_err().contains("injected"), "reclaim surfaces the same error");
        pool.fail_step = None;
        assert_eq!(pool.reclaim(), Ok(()), "nothing was ever submitted");
    }

    /// The memory type is the first allowed DEVICE_LOCAL one: a host-only type is refused with a reason.
    #[test]
    fn the_memory_type_must_be_device_local() {
        let mut properties = vk::PhysicalDeviceMemoryProperties { memory_type_count: 2, ..Default::default() };
        properties.memory_types[0].property_flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        properties.memory_types[1].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        assert_eq!(pick_memory_type(0b11, &properties), Some(1), "device-local wins over the first allowed type");
        assert_eq!(pick_memory_type(0b01, &properties), None, "a host-only type is refused");
        assert_eq!(pick_memory_type(0b10, &properties), Some(1));
        assert_eq!(pick_memory_type(0, &properties), None);
    }

    /// Production `Pool::new` refuses a GPU that cannot export timelines (with the reason), where the
    /// test constructor builds the same pool anyway (lavapipe).
    #[test]
    fn production_new_refuses_a_gpu_without_timeline_export() {
        let Some((_e, instance, physical, device, family)) = sink_device() else { return };
        // SAFETY: `family` is a family of the device's.
        let queue = unsafe { device.get_device_queue(family, 0) };
        let made = Pool::new(&device, &instance, physical, family, queue, EXTENT, FORMAT, 7, u64::MAX);
        match &made {
            Err(why) => assert!(why.contains("timeline"), "the reason names it: {why}"),
            Ok(pool) => assert!(pool.timeline_export, "where it builds, export is on"),
        }
        // The test constructor builds on lavapipe (export=false there), so the pool the other tests use exists.
        let pool = new_pool(&device, &instance, physical, family, u64::MAX);
        assert!(!pool.timeline_export || made.is_ok());
    }

    /// A pool retired after one frame: only image 0's fence was submitted, and only that fence may hold
    /// the pool back (images 1 and 2's fences are unsignalled for ever).
    #[test]
    fn only_a_submitted_fence_holds_the_pool_back() {
        let mut s = Slots::new();
        assert_eq!(s.acquire(0, |_| true), Some(0));
        assert_eq!(s.finish(0), 1);
        s.retire();
        assert!(s.all_released(1), "the finished image is released");
        assert!(s.fence_submitted(0) && !s.fence_submitted(1) && !s.fence_submitted(2));
    }

    /// `abandon`: an acquired image becomes free again; a retire's quarantine lifts when the caller's work
    /// is over; an image never acquired is refused; an abandoned finished image still waits for the
    /// consumer's release.
    #[test]
    fn abandon_frees_an_acquired_image_and_lifts_a_retire_quarantine() {
        let mut s = Slots::new();
        assert_eq!(s.acquire(0, |_| true), Some(0));
        assert!(s.abandon(0));
        assert_eq!(s.acquire(0, |_| true), Some(0), "free again, without a wait");
        assert!(!Slots::new().abandon(1), "an image never acquired is refused");
        // Retired mid-frame: the quarantine lifts when the caller says its work is over.
        let mut t = Slots::new();
        assert_eq!(t.acquire(0, |_| true), Some(0));
        t.retire();
        assert!(!t.all_released(u64::MAX), "quarantined: not released");
        assert!(t.abandon(0));
        assert!(t.all_released(u64::MAX), "reclaimable once abandoned");
        // Abandoned after a finished frame: the consumer may still read it.
        let mut u = Slots::new();
        assert_eq!(u.acquire(0, |_| true), Some(0));
        assert_eq!(u.finish(0), 1);
        assert!(u.abandon(0));
        assert!(!u.all_released(0), "the release still gates it");
        assert!(u.all_released(1));
        assert_eq!(u.acquire(1, |_| false), Some(1), "images 1 and 2 come free first");
        assert_eq!(u.acquire(1, |_| false), Some(2));
        assert_eq!(u.acquire(0, |_| false), None, "image 0 waits for its fence");
        assert_eq!(u.acquire(1, |_| true), Some(0), "and its fence is consulted");
    }

    #[test]
    fn offload_sink_additions_need_the_gpu_to_have_them() {
        use crate::preupscale::offload::SinkAdditions;
        let Some((_e, instance, physical, _device, _q, _family)) = test_device() else { return };
        let all = |_: &std::ffi::CStr| true;
        let none = |_: &std::ffi::CStr| false;
        // SAFETY: `physical` is of `instance`.
        match unsafe { crate::preupscale::offload::sink_additions(&instance, physical, all, true) } {
            SinkAdditions::Have(names, features) => {
                assert_eq!(names.len(), 3);
                assert_eq!(features.timeline_semaphore, vk::TRUE);
            }
            SinkAdditions::Missing(why) => panic!("lavapipe has the three extensions, the call said missing: {why}"),
            SinkAdditions::NotAsked => panic!("the sink asked"),
        }
        // "Not asked" is separate from "asked but missing", whose reason the caller logs.
        // SAFETY: as above.
        assert!(matches!(unsafe { crate::preupscale::offload::sink_additions(&instance, physical, all, false) }, SinkAdditions::NotAsked));
        // SAFETY: as above.
        assert!(
            matches!(unsafe { crate::preupscale::offload::sink_additions(&instance, physical, none, true) }, SinkAdditions::Missing(why) if why.contains("external_memory_fd")),
            "the GPU lacks them, and the reason names the first missing one"
        );
    }

    /// Two frames through real export: the image memory and both timelines cross to a second device on the
    /// same GPU, which signals "released" through the imported timeline; the image is re-acquired, finished
    /// again, and the pool reclaimed. Needs the GPU's OPAQUE_FD timeline export (lavapipe lacks it: SKIP with
    /// the reason). The manager runs it under the Khronos validation layer.
    #[test]
    fn two_frames_cross_to_a_second_device_with_real_export() {
        let Some((_entry, instance, physical, device, family)) = sink_device() else { return };
        // SAFETY: `family` is a family of the device's.
        let queue = unsafe { device.get_device_queue(family, 0) };
        let mut pool = match Pool::new(&device, &instance, physical, family, queue, EXTENT, FORMAT, 7, 64 << 20) {
            Ok(pool) => pool,
            Err(why) => {
                eprintln!("SKIP real-export frames: {why}");
                return;
            }
        };
        // A second device on the same instance and GPU: it imports the image memory and both timelines.
        let names = [
            ash::khr::external_memory_fd::NAME.as_ptr(),
            ash::khr::external_semaphore_fd::NAME.as_ptr(),
            ash::khr::timeline_semaphore::NAME.as_ptr(),
            ash::khr::swapchain::NAME.as_ptr(),
        ];
        let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&[1.0])];
        let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&names).push_next(&mut timeline);
        // SAFETY: valid create info; `timeline` and `names` outlive it.
        let device2 = unsafe { instance.create_device(physical, &info, None) }.unwrap();
        // SAFETY: `family` is a family of the device's.
        let queue2 = unsafe { device2.get_device_queue(family, 0) };
        let (ready_fd, released_fd) = pool.sync_fds().unwrap();
        // The image memory imports into the second device (the probe's pattern: an import chain in the
        // allocation), bound to a same-tuple image of its own.
        let (size, type_index) = pool.image_allocation(0);
        let fd = pool.image_fd(0).unwrap();
        let mut import = vk::ImportMemoryFdInfoKHR::default().handle_type(HANDLE).fd(fd.as_raw_fd());
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default();
        let image2;
        let memory2;
        // SAFETY: live device; valid create infos; `import` and `dedicated` outlive the calls. Vulkan owns
        // the fd once the allocation succeeds.
        unsafe {
            let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(HANDLE);
            let info = vk::ImageCreateInfo::default()
                .push_next(&mut external)
                .image_type(vk::ImageType::TYPE_2D)
                .format(FORMAT)
                .extent(vk::Extent3D { width: EXTENT.width, height: EXTENT.height, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(USAGE)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            image2 = device2.create_image(&info, None).unwrap();
            let requirements = device2.get_image_memory_requirements(image2);
            assert!(requirements.size <= size, "the exported allocation covers the second device's needs");
            dedicated = dedicated.image(image2);
            let allocation =
                vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(type_index).push_next(&mut dedicated).push_next(&mut import);
            memory2 = device2.allocate_memory(&allocation, None).unwrap();
            device2.bind_image_memory(image2, memory2, 0).unwrap();
        }
        let _ = fd.into_raw_fd();
        // Both timelines: timelines of the second device that import the pool's FDs (the probe's pattern).
        let sem_import = ash::khr::external_semaphore_fd::Device::new(&instance, &device2);
        let import_timeline = |fd: OwnedFd| {
            let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
            // SAFETY: live device; valid create info; `kind` outlives the call.
            let semaphore = unsafe { device2.create_semaphore(&info, None) }.unwrap();
            // SAFETY: the semaphore was just created as a timeline; `fd` is an OPAQUE_FD timeline export.
            unsafe {
                sem_import
                    .import_semaphore_fd(
                        &vk::ImportSemaphoreFdInfoKHR::default()
                            .semaphore(semaphore)
                            .handle_type(SEM_HANDLE)
                            .flags(vk::SemaphoreImportFlags::empty())
                            .fd(fd.as_raw_fd()),
                    )
                    .unwrap();
            }
            let _ = fd.into_raw_fd();
            semaphore
        };
        let released2 = import_timeline(released_fd);
        let ready2 = import_timeline(ready_fd);
        // The second device's side of a release: an empty submission signalling the imported `released`.
        let cp2 = unsafe {
            device2
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap()
        };
        let fence2 = unsafe { device2.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();
        let release_as_consumer = |value: u64| unsafe {
            let command = device2
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(cp2).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
                )
                .unwrap()[0];
            device2.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default()).unwrap();
            device2.end_command_buffer(command).unwrap();
            let signals = [value];
            let command_buffers = [command];
            let signaled = [released2];
            let mut values = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&signals);
            let submit = vk::SubmitInfo::default().command_buffers(&command_buffers).signal_semaphores(&signaled).push_next(&mut values);
            device2.reset_fences(&[fence2]).unwrap();
            device2.queue_submit(queue2, &[submit], fence2).unwrap();
            device2.wait_for_fences(&[fence2], true, u64::MAX).unwrap();
        };
        // The pool's side of the frames.
        let cp = unsafe {
            device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap()
        };
        let commands = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(cp).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(2),
            )
        }
        .unwrap();
        // Frame 1: acquire, finish (the release barrier goes out in GENERAL), the second device releases.
        assert_eq!(pool.acquire().unwrap(), Some(0));
        // What the presenter does first with every image, then a transition the composition would leave behind.
        let begin = |command: vk::CommandBuffer, barriers: &[vk::ImageMemoryBarrier]| unsafe {
            device.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default()).unwrap();
            for b in barriers {
                let all = vk::PipelineStageFlags::ALL_COMMANDS;
                device.cmd_pipeline_barrier(command, all, all, vk::DependencyFlags::empty(), &[], &[], &[*b]);
            }
        };
        begin(commands[0], &[pool.reacquire_barrier(0)]);
        let info = pool.finish(0, vk::ImageLayout::GENERAL, commands[0], &[], 100).unwrap();
        assert_eq!(info.sequence, 1);
        release_as_consumer(1);
        // The release crossed: image 0 is free again (the counter and the fence, never a wait).
        let mut waited = 0;
        while pool.acquire().unwrap() != Some(0) {
            std::thread::yield_now();
            waited += 1;
            assert!(waited < 100_000, "the release did not arrive");
        }
        // Frame 2: the same image again, finished from PRESENT_SRC_KHR; the second device releases value 2.
        let first = pool.reacquire_barrier(0);
        let composed = first.old_layout(vk::ImageLayout::GENERAL).new_layout(vk::ImageLayout::PRESENT_SRC_KHR);
        begin(commands[1], &[first, composed]);
        let info = pool.finish(0, vk::ImageLayout::PRESENT_SRC_KHR, commands[1], &[], 101).unwrap();
        assert_eq!(info.sequence, 2);
        release_as_consumer(2);
        // Retired and reclaimed: every image released (1 and 2 never offered, 0 released at 2), only
        // image 0's fence was submitted.
        pool.retire();
        while !pool.fence_done(0).unwrap() {
            std::thread::yield_now();
        }
        assert_eq!(pool.reclaim(), Ok(()));
        // SAFETY: nothing of the second device is in use; the pool's memory is freed by its reclaim above.
        unsafe {
            device2.destroy_semaphore(released2, None);
            device2.destroy_semaphore(ready2, None);
            device2.destroy_image(image2, None);
            device2.free_memory(memory2, None);
            device2.destroy_fence(fence2, None);
            device2.destroy_command_pool(cp2, None);
            device2.destroy_device(None);
            device.destroy_command_pool(cp, None);
        };
    }
}
