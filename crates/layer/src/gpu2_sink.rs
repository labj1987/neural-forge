//! The finished-frame sink's output pool (`docs/FINISHED_FRAME_CONSUMER_DESIGN.md`): one generation's three
//! exported images, its two timelines, and the acquire/finish state machine the presenter drives. The state machine
//! is pure Rust (the released counter and fence states are passed in), so its rules test without a GPU or export.
// The presenter adapters of the finished-frame consumer call `Pool`; until they land nothing in production does.
#![allow(dead_code)]

use ash::vk;
#[cfg(test)]
use neural_forge_protocol::finished_frame::Ready;
use neural_forge_protocol::finished_frame::{connect_producer, pick_v1_pair, recv, send, Config, End, Frame, Handshake, Image, Packet, Retire, Side, Sync};
use std::io;
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Test-only simulation of Ubuntu's driver without semaphore FD support. Never changes
/// production admission, and never hides any other extension or a Vulkan setup failure.
#[cfg(test)]
pub(crate) fn test_has_extension(listed: &[ash::vk::ExtensionProperties], name: &std::ffi::CStr) -> bool {
    if name == ash::khr::external_semaphore_fd::NAME && neural_forge_protocol::env::var("NEURAL_FORGE_TEST_HIDE_SEMAPHORE_FD").as_deref() == Some("1") {
        return false;
    }
    listed.iter().any(|e| e.extension_name_as_c_str() == Ok(name))
}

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
#[derive(Clone, Debug)]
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
        Self::with_export(device, instance, physical, family, queue, extent, format, generation, budget, true)
    }

    /// The same pool with local timelines, even on a GPU capable of exporting them: for
    /// the presenter's sink tests whose consumer uses the pool in the same process.
    #[cfg(test)]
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
        Self::with_export(device, instance, physical, family, queue, extent, format, generation, budget, false)
    }

    /// [`Self::new`], with exported or local timelines as the caller chooses.
    #[allow(clippy::too_many_arguments)]
    pub fn with_export(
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
        let timeline_export = require_export
            && ext_props.external_semaphore_features.contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE)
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

    /// The pool's image extent (a fresh generation's pool is built to the live swapchain's size).
    pub fn extent(&self) -> vk::Extent2D {
        self.extent
    }

    /// The pool's image format (a fresh generation's pool is built to the live swapchain's format).
    pub fn format(&self) -> vk::Format {
        self.format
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

    /// The ready timeline (ours; every finish signals it to the frame's sequence).
    pub fn ready(&self) -> vk::Semaphore {
        self.ready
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
        let (released, done) = self.availability()?;
        Ok(self.slots.acquire(released, |i| done[i]))
    }

    /// A non-reserving lookahead gate: a viewer holding every output image should not cause
    /// repeated host uploads. Reuse the exact acquire rules against a state snapshot.
    pub(crate) fn has_available(&self) -> Result<bool, String> {
        if self.retired || self.destroyed {
            return Ok(false);
        }
        let (released, done) = self.availability()?;
        Ok(self.slots.clone().acquire(released, |i| done[i]).is_some())
    }

    fn availability(&self) -> Result<(u64, [bool; IMAGES]), String> {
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
        Ok((released, done))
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

    /// Frees the pool once our own submits using it are done and its generation has been acknowledged (`acknowledged`:
    /// the consumer answered RETIRED, or its connection is gone); otherwise says why it stays. Only a fence that was
    /// really submitted holds the pool back: an image never submitted has an unsignalled fence for ever, and a pool
    /// retired after one or two frames must not leak on it. The consumer's release decides when an image may be reused,
    /// not when the pool is destroyed: the shared memory and the semaphore payload live on through the consumer's
    /// imports, and Vulkan keeps them alive while an import holds a reference. An unreadable counter or fence is an
    /// error, not "not yet".
    pub fn reclaim(&mut self, acknowledged: bool) -> Result<(), String> {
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
        // The counter read stays: an error on it is the device being gone, which ends the sink.
        let _released = unsafe { self.device.get_semaphore_counter_value(self.released) }
            .map_err(|e| format!("the released timeline could not be read ({e:?}): the device may be lost"))?;
        for i in 0..IMAGES {
            if self.slots.fence_submitted(i) && !self.fence_done(i)? {
                return Err("a submit of ours is pending".into());
            }
        }
        if !acknowledged {
            return Err("the generation was not acknowledged (no RETIRED, and the peer is still connected)".into());
        }
        self.destroy();
        Ok(())
    }

    /// Waits, bounded by `timeout`, for every submit of ours on the pool's fences to be done: only then may the pool's
    /// objects be destroyed. False on timeout; the caller then leaves the pool undestroyed.
    pub fn wait_submitted(&self, timeout: Duration) -> bool {
        let fences: Vec<vk::Fence> = (0..IMAGES).filter(|&i| self.slots.fence_submitted(i)).map(|i| self.fences[i]).collect();
        if fences.is_empty() {
            return true;
        }
        // SAFETY: the fences are live and belong to this device.
        unsafe { self.device.wait_for_fences(&fences, true, timeout.as_nanos() as u64) }.is_ok()
    }

    /// Whether `reclaim`'s error is the device being gone -- a counter or a fence that could not be read -- rather
    /// than "not yet": the session ends on it, as it does on a lost device.
    pub fn is_lost(why: &str) -> bool {
        why.contains("may be lost")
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

    pub(super) const EXTENT: vk::Extent2D = vk::Extent2D { width: 64, height: 48 };
    pub(super) const FORMAT: vk::Format = vk::Format::B8G8R8A8_UNORM;

    fn new_pool(device: &ash::Device, instance: &ash::Instance, physical: vk::PhysicalDevice, family: u32, budget: u64) -> Pool {
        // SAFETY: `family` is a family of the device's.
        let queue = unsafe { device.get_device_queue(family, 0) };
        let pool = Pool::new_without_export(device, instance, physical, family, queue, EXTENT, FORMAT, 7, budget).expect("the pool builds on this GPU");
        assert!(!pool.timeline_export, "local pool tests must not implicitly require semaphore FD support");
        pool
    }

    /// A local pool needs image-memory FDs and core timeline semaphores, but no semaphore FDs.
    pub(super) fn sink_device() -> Option<(ash::Entry, ash::Instance, vk::PhysicalDevice, ash::Device, u32)> {
        sink_device_with_export(false)
    }

    fn sink_device_with_export(export: bool) -> Option<(ash::Entry, ash::Instance, vk::PhysicalDevice, ash::Device, u32)> {
        let mut missing_semaphore_fd = false;
        let made = try_sink_device(export, &mut missing_semaphore_fd);
        if missing_semaphore_fd {
            println!("SKIP: sink device missing VK_KHR_external_semaphore_fd (semaphore FD export/import)");
            return None;
        }
        if made.is_none() {
            println!("SKIP: no device with timeline semaphores and the memory and semaphore file descriptors");
            assert_ne!(neural_forge_protocol::env::var("NEURAL_FORGE_REQUIRE_VULKAN").as_deref(), Some("1"), "the required Vulkan sink device could not start");
        }
        made
    }

    fn try_sink_device(export: bool, missing_semaphore_fd: &mut bool) -> Option<(ash::Entry, ash::Instance, vk::PhysicalDevice, ash::Device, u32)> {
        // SAFETY: the loaded entry; the instance and device handles are created here. The entry is returned so its
        // library handle outlives them.
        let made = unsafe {
            let entry = ash::Entry::load().ok()?;
            let (instance, _surface) = crate::composition::gpu::test_instance(&entry)?;
            let physical = *instance.enumerate_physical_devices().ok()?.first()?;
            let mut required = vec![ash::khr::external_memory_fd::NAME, ash::khr::swapchain::NAME];
            if export {
                required.push(ash::khr::external_semaphore_fd::NAME);
            }
            let listed = instance.enumerate_device_extension_properties(physical).ok()?;
            let missing: Vec<_> = required.iter().copied().filter(|n| !test_has_extension(&listed, n)).collect();
            if !missing.is_empty() {
                *missing_semaphore_fd = missing == [ash::khr::external_semaphore_fd::NAME];
                println!("sink device missing extension: {missing:?}");
                instance.destroy_instance(None);
                return None;
            }
            let names: Vec<_> = required.iter().map(|n| n.as_ptr()).collect();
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

    /// What the game's swapchain must be for the sink to take it: 8 bit BGRA8 or RGBA8 in sRGB nonlinear. An HDR, a
    /// 10 bit or an sRGB-encoded swapchain is refused before anything is activated.
    #[test]
    fn the_swapchain_formats_v1_carries_are_the_only_ones_the_sink_takes() {
        let srgb_nonlinear = vk::ColorSpaceKHR::SRGB_NONLINEAR;
        assert_eq!(v1_refusal(vk::Format::B8G8R8A8_UNORM, srgb_nonlinear), None);
        assert_eq!(v1_refusal(vk::Format::R8G8B8A8_UNORM, srgb_nonlinear), None);
        let srgb = v1_refusal(vk::Format::B8G8R8A8_SRGB, vk::ColorSpaceKHR::SRGB_NONLINEAR).expect("sRGB encoded is refused");
        assert!(srgb.contains("sRGB encoded"), "{srgb}");
        let ten = v1_refusal(vk::Format::A2B10G10R10_UNORM_PACK32, srgb_nonlinear).expect("10 bit is refused");
        assert!(ten.contains("10 bit"), "{ten}");
        let hdr = v1_refusal(vk::Format::B10G11R11_UFLOAT_PACK32, srgb_nonlinear).expect("HDR is refused");
        assert!(hdr.contains("HDR"), "{hdr}");
        assert!(v1_refusal(vk::Format::D16_UNORM, srgb_nonlinear).is_some(), "anything else is refused too");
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
        let err = pool.reclaim(true).unwrap_err();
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
        assert_eq!(pool.reclaim(true), Ok(()));
        unsafe {
            device.destroy_fence(consumer_fence, None);
            device.destroy_command_pool(cp, None);
        };
    }

    /// A quarantined image is never reused, and the pool goes with the acknowledgement of its generation: the
    /// consumer's release decides reuse, not destruction.
    #[test]
    fn a_quarantined_pool_is_never_reused_and_goes_on_acknowledgement() {
        let Some((_e, instance, physical, device, family)) = sink_device() else { return };
        let mut pool = new_pool(&device, &instance, physical, family, 64 << 20);
        assert_eq!(pool.acquire().unwrap(), Some(0));
        pool.retire();
        assert_eq!(pool.acquire().unwrap(), None, "retired: no new offer");
        // Not acknowledged: the pool stays, whatever the images.
        let err = pool.reclaim(false).unwrap_err();
        assert!(err.contains("not acknowledged"), "{err}");
        // Acknowledged, and nothing of ours was submitted: it goes, quarantined image and all.
        assert_eq!(pool.reclaim(true), Ok(()));
        assert_eq!(pool.reclaim(true).unwrap_err(), "the pool is already freed");
        assert_eq!(pool.abandon(0).unwrap_err(), "the pool is already freed");
    }

    /// A resize that lands mid-frame: the pool is retired with an image still out, and the caller's work on
    /// it is cancelled. The quarantined image was never reused, and the pool goes on acknowledgement.
    #[test]
    fn an_abandoned_image_makes_a_retired_pool_reclaimable() {
        let Some((_e, instance, physical, device, family)) = sink_device() else { return };
        let mut pool = new_pool(&device, &instance, physical, family, 64 << 20);
        assert_eq!(pool.acquire().unwrap(), Some(0));
        pool.retire();
        assert_eq!(pool.abandon(1).unwrap_err(), "image 1 was not acquired");
        pool.abandon(0).unwrap();
        // Image 0 was never submitted: nothing holds the pool but the acknowledgement.
        assert_eq!(pool.reclaim(true), Ok(()), "a pool retired after one frame must not leak");
    }

    /// A pool whose submit waits for a timeline value that has not arrived holds the pool: our own Vulkan objects
    /// are destroyed only once our submits using them are done. Once the value arrives the submit is done and the
    /// pool goes.
    #[test]
    fn a_pending_submit_holds_the_pool_until_it_is_done() {
        let Some((_e, instance, physical, _first, family)) = sink_device() else { return };
        // A device with two queues of the family: the pending submit sits on the first, and the second signals the
        // timeline it waits for -- a signal queued behind the wait on the same queue would never run.
        // SAFETY: the instance is live, the family is its own, and the timeline feature and the exports are enabled.
        let device = unsafe {
            let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);
            let names = [ash::khr::external_memory_fd::NAME.as_ptr(), ash::khr::swapchain::NAME.as_ptr()];
            let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&[1.0, 1.0])];
            let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&names).push_next(&mut timeline);
            instance.create_device(physical, &info, None).expect("the two-queue device builds")
        };
        let mut pool = new_pool(&device, &instance, physical, family, 64 << 20);
        let cp = unsafe {
            device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap()
        };
        let command = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(cp).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )
        }
        .unwrap()[0];
        // SAFETY: fresh buffer, valid begin info.
        unsafe { device.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default()).unwrap() };
        // The finish waits for a released value the consumer has not reached: the submit (and its fence) stays
        // pending. The released timeline is waited on, not signalled by the pool: the pool signals its own ready
        // timeline with the frame's sequence, and a jumped-to value there would make that signal go backwards.
        let released = pool.released();
        let info = pool.finish(0, vk::ImageLayout::GENERAL, command, &[(released, 999)], 1).unwrap();
        assert_eq!(info.sequence, 1);
        pool.retire();
        assert!(!pool.wait_submitted(Duration::from_millis(50)), "the pending submit holds the pool");
        let err = pool.reclaim(true).unwrap_err();
        assert!(err.contains("pending"), "{err}");
        // The released timeline arrives at the awaited value: the submit is done, and the pool goes.
        let signals = [999u64];
        let semaphores = [released];
        let mut signal = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&signals);
        let submit = [vk::SubmitInfo::default().signal_semaphores(&semaphores).push_next(&mut signal)];
        // SAFETY: the timeline is live on this device, and this test is the consumer.
        let other = unsafe { device.get_device_queue(family, 1) };
        unsafe {
            device.queue_submit(other, &submit, vk::Fence::null()).unwrap();
            device.queue_wait_idle(other).unwrap();
        }
        assert!(pool.wait_submitted(Duration::from_secs(5)), "the submit is done");
        assert_eq!(pool.reclaim(true), Ok(()));
        // SAFETY: nothing of the test is in use.
        unsafe { device.destroy_command_pool(cp, None) };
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
        assert_eq!(pool.reclaim(true), Ok(()));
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
            let names = [ash::khr::external_memory_fd::NAME.as_ptr(), ash::khr::swapchain::NAME.as_ptr()];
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
        assert_eq!(pool.reclaim(true), Ok(()));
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
        assert!(pool.reclaim(true).unwrap_err().contains("injected"), "reclaim surfaces the same error");
        pool.fail_step = None;
        assert_eq!(pool.reclaim(true), Ok(()), "nothing was ever submitted");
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
        let Some((_e, instance, physical, device, family)) = sink_device_with_export(true) else { return };
        // SAFETY: `family` is a family of the device's.
        let queue = unsafe { device.get_device_queue(family, 0) };
        let made = Pool::new(&device, &instance, physical, family, queue, EXTENT, FORMAT, 7, u64::MAX);
        match &made {
            Err(why) => assert!(why.contains("timeline"), "the reason names it: {why}"),
            Ok(pool) => assert!(pool.timeline_export, "where it builds, export is on"),
        }
        // The local constructor builds regardless of export capability. Production success
        // must still agree with the actual query, including on a card that can export.
        let pool = new_pool(&device, &instance, physical, family, u64::MAX);
        assert!(!pool.timeline_export || made.is_ok());
        let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let query = vk::PhysicalDeviceExternalSemaphoreInfo::default().handle_type(SEM_HANDLE).push_next(&mut kind);
        let mut properties = vk::ExternalSemaphoreProperties::default();
        // SAFETY: physical belongs to the live instance; query chains the timeline kind.
        unsafe { instance.get_physical_device_external_semaphore_properties(physical, &query, &mut properties) };
        let exportable = properties.external_semaphore_features.contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE)
            && properties.compatible_handle_types.contains(SEM_HANDLE);
        assert_eq!(made.is_ok(), exportable, "production pool admission follows the timeline export query");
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
        let Some((_entry, instance, physical, device, family)) = sink_device_with_export(true) else { return };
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
        assert_eq!(pool.reclaim(true), Ok(()));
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

// ---------------------------------------------------------------------------------------------------------------
// The session: one connection to one consumer, driven by the presenter thread and never blocking.

/// How long the session waits before reaching for a consumer that is not there.
const CONNECT_EVERY: Duration = Duration::from_millis(250);
/// How long the session waits at most after a refusal or a broken consumer before reaching again: the reaching is
/// doubled each time, up to this.
const BACKOFF_MAX: Duration = Duration::from_secs(5);
/// How many recent reasons `Session::say` remembers, so a reason that alternates with another is still said once.
const SAID_HISTORY: usize = 8;
/// The sink's budget: the live pool and one retired generation at most, and this many bytes of the second GPU's
/// memory between them. Above it the sink pauses (frames are dropped, the game keeps its pace) until a pool can be
/// freed.
pub const BUDGET: u64 = 256 << 20;

/// A descriptor for a packet type whose descriptors the GPU cannot export (SYNC on a GPU without timeline export):
/// the consumer in the test process reads the pool's timelines itself.
fn null_fd() -> OwnedFd {
    // SAFETY: `open` of a read-only file; the descriptor is owned here.
    std::fs::File::open("/dev/null").map(Into::into).unwrap_or_else(|_| unsafe { OwnedFd::from_raw_fd(libc::dup(0)) })
}

/// Where the sink's consumer listens (`NEURAL_FORGE_SECOND_GPU_SINK`), read once: an absolute path to the socket the
/// consumer made. Unset or blank is no sink at all, and nothing of the path is read again.
pub fn sink_path() -> Option<&'static str> {
    let mut state = path_slot().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if matches!(*state, Read::Unread) {
        let path = neural_forge_protocol::env::var("NEURAL_FORGE_SECOND_GPU_SINK");
        match &path {
            Some(p) => crate::log!("[present2] the finished frame goes to the consumer at {p} (NEURAL_FORGE_SECOND_GPU_SINK)"),
            None => crate::log!("[present2] NEURAL_FORGE_SECOND_GPU_SINK is not set: the finished frame has no consumer"),
        }
        crate::logging::flush();
        // Leaked once per read: the answer outlives the lock as a `&'static str`, and it is one path per process.
        *state = Read::Read(path.map(|p| -> &'static str { Box::leak(p.into_boxed_str()) }));
    }
    match *state {
        Read::Read(path) => path,
        Read::Unread => None,
    }
}

/// The slot, so a test can give the process the answer it wants: the variable is read once, and the tests each want
/// their own.
fn path_slot() -> &'static Mutex<Read> {
    static PATH: Mutex<Read> = Mutex::new(Read::Unread);
    &PATH
}

/// Whether the variable has been read yet.
enum Read {
    Unread,
    Read(Option<&'static str>),
}

/// [`sink_path`]'s answer for a test.
/// A test's turn at what the whole process shares (the sink's path, the presenter rig's instance, pools and counts): one
/// test at a time, however many threads run them. A thread may hold it more than once (a test with two rigs). The last
/// one given back leaves no sink path behind.
#[cfg(test)]
pub(crate) struct Turn;

#[cfg(test)]
static TURN: (Mutex<(Option<std::thread::ThreadId>, u32)>, std::sync::Condvar) = (Mutex::new((None, 0)), std::sync::Condvar::new());

#[cfg(test)]
impl Turn {
    pub(crate) fn take() -> Self {
        let me = std::thread::current().id();
        let held = TURN.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut held = TURN.1.wait_while(held, |h| h.0.is_some_and(|t| t != me)).unwrap_or_else(std::sync::PoisonError::into_inner);
        *held = (Some(me), held.1 + 1);
        Self
    }
}

#[cfg(test)]
impl Drop for Turn {
    fn drop(&mut self) {
        let mut held = TURN.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        held.1 -= 1;
        if held.1 == 0 {
            set_sink_path(None);
            held.0 = None;
            TURN.1.notify_all();
        }
    }
}

#[cfg(test)]
pub(crate) fn set_sink_path(path: Option<&'static str>) {
    *path_slot().lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Read::Read(path);
}

/// The second GPU's UUIDs for CONFIG and HELLO: `deviceUUID` and `driverUUID`, as the consumer compares them.
///
/// # Safety
/// `instance` is live and `physical` one of its devices.
pub(crate) unsafe fn uuids(instance: &ash::Instance, physical: vk::PhysicalDevice) -> (String, String) {
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id).push_next(&mut driver);
    // SAFETY: as the contract; the chain holds only what the device offers and outlives the call.
    unsafe { instance.get_physical_device_properties2(physical, &mut props) };
    let hex = |bytes: &[u8]| -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() };
    (hex(&id.device_uuid), hex(&id.driver_uuid))
}

/// Makes a fresh generation's pool on the second GPU, to the live swapchain's size and format.
type PoolMaker = Box<dyn Fn(u64, vk::Extent2D, vk::Format) -> Result<Arc<Mutex<Pool>>, String> + Send>;

/// A retired generation: its pool, the generation it was (RETIRED names it), whether the consumer acknowledged
/// that generation's RETIRE (or its connection is gone), and whether its "stays" was already logged.
struct Retired {
    pool: Arc<Mutex<Pool>>,
    generation: u64,
    acked: bool,
    stay_said: bool,
}

/// One consumer connection. The presenter thread drives it from [`Session::pump`], which never blocks and never waits
/// for the consumer. Losing the consumer is not a GPU error: the live pool is retired -- quarantining the images that
/// were offered and whose frame never finished -- and a fresh session and pool take its place.
pub struct Session {
    path: String,
    device_uuid: String,
    driver_uuid: String,
    /// Makes a fresh generation's pool on the second GPU (a reconnect, a resume after a pause, or the first
    /// generation after a failed one).
    maker: PoolMaker,
    /// The session's live pool: the one owner, adopted by the presenter after every pump. None while the session is
    /// paused (a refused resize, or a peer that left before its setup): frames are dropped before the upload.
    live: Option<Arc<Mutex<Pool>>>,
    /// The live swapchain's extent and format: what a fresh pool is built to (a resize followed by a reconnect must
    /// not make the old size).
    shape: (vk::Extent2D, vk::Format),
    /// Whether the connected peer was sent the pool's descriptors (IMAGE and SYNC): only a peer that held them
    /// quarantines its generation on the way out, and only a peer that did not gets no fresh pool.
    sent_setup: bool,
    /// How long the session waits before reaching for a consumer again after a refusal or a broken connection.
    backoff: Duration,
    /// Retired generations, reclaimed from the presenter thread: at most one, so two pools in all.
    retired: Vec<Retired>,
    /// Whether the connected consumer has HELLO'd: a resize before that has nothing to CONFIG.
    greeted: bool,
    /// The test seam's socket buffer, in bytes (0 leaves the kernel's default).
    #[cfg(test)]
    test_socket_buffer: i32,
    /// [`Session::force_ready`]: there is no consumer to offer the frames to.
    #[cfg(test)]
    forced: bool,
    socket: Option<OwnedFd>,
    hand: Handshake,
    session: u64,
    generation: u64,
    /// Whether a consumer is READY for the live generation: only then does a frame go out.
    ready: bool,
    /// Packets to send with their descriptors: an EAGAIN keeps the front and its FDs for the next pump.
    outbox: std::collections::VecDeque<(Packet, Vec<OwnedFd>)>,
    /// The earliest pump that reaches for a consumer again (no sleeping: the presenter polls).
    next_try: Instant,
    /// The earliest pump that tries again to make a pool that could not be made.
    next_pool: Instant,
    delivered: u64,
    dropped: u64,
    quarantined: u64,
    /// Whether the pool's timelines can be exported (SYNC carries their descriptors).
    pub exported: bool,
    /// Why the sink is not delivering now, for the Status line.
    reason: Option<String>,
    /// The recent reasons [`Session::say`] has said, newest last: a reason is logged once, even when it alternates
    /// with another (a refused consumer that comes back every backoff would otherwise fill the log).
    said: std::collections::VecDeque<String>,
}

impl Session {
    /// A session for `pool` (the first generation), reaching for the consumer at `path` every 250 ms.
    pub fn new(
        path: &str,
        device_uuid: String,
        driver_uuid: String,
        pool: Arc<Mutex<Pool>>,
        maker: impl Fn(u64, vk::Extent2D, vk::Format) -> Result<Arc<Mutex<Pool>>, String> + Send + 'static,
    ) -> Self {
        let (generation, exported, shape) = {
            let locked = pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            (locked.generation(), locked.timeline_export, (locked.extent(), locked.format()))
        };
        Self {
            path: path.to_string(),
            device_uuid,
            driver_uuid,
            maker: Box::new(maker),
            live: Some(pool),
            shape,
            sent_setup: false,
            backoff: CONNECT_EVERY,
            retired: Vec::new(),
            socket: None,
            hand: Handshake::new(Side::Producer),
            session: 0,
            generation,
            ready: false,
            outbox: std::collections::VecDeque::new(),
            greeted: false,
            #[cfg(test)]
            test_socket_buffer: 0,
            #[cfg(test)]
            forced: false,
            next_try: Instant::now(),
            next_pool: Instant::now(),
            delivered: 0,
            dropped: 0,
            quarantined: 0,
            exported,
            reason: None,
            said: std::collections::VecDeque::new(),
        }
    }

    /// The live generation's pool, when the session has one (None while paused: frames are dropped before the
    /// upload). The presenter adopts this after every pump: the session owns "the live pool".
    pub fn pool(&self) -> Option<Arc<Mutex<Pool>>> {
        self.live.clone()
    }

    /// Whether a frame may go out now: a consumer is connected and READY for the live generation.
    pub fn ready(&self) -> bool {
        self.ready
    }

    /// The session's numbers: delivered, dropped for want of a consumer, and pools a peer left quarantined.
    pub fn counts(&self) -> (u64, u64, u64) {
        (self.delivered, self.dropped, self.quarantined)
    }

    /// The socket buffer the next connection asks for, so a test can fill it with a handful of packets.
    #[cfg(test)]
    pub fn set_socket_buffer(&mut self, bytes: i32) {
        self.test_socket_buffer = bytes;
    }

    /// A test rig with no consumer: the generation is READY, so the frames go to the pool as they do with a
    /// consumer that never reads.
    #[cfg(test)]
    pub fn force_ready(&mut self) {
        self.ready = true;
        self.greeted = true;
        self.forced = true;
    }

    /// The rig's consumer closed (until [`Self::force_ready`]): no frame goes out.
    #[cfg(test)]
    pub fn force_closed(&mut self) {
        self.ready = false;
    }

    /// How many packets are queued and not yet sent (the EAGAIN tests read it).
    #[cfg(test)]
    pub fn queued(&self) -> usize {
        self.outbox.len()
    }

    /// The session's id on the wire (`HELLO`'s and CONFIG's `session`).
    #[cfg(test)]
    pub fn session(&self) -> u64 {
        self.session
    }

    /// The generation of the live pool (CONFIG's `generation`).
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The Status line's reason: why the sink is not delivering now, whatever [`Session::say`] last logged.
    pub fn reason(&self) -> Option<String> {
        self.reason.clone()
    }

    /// How long the session waits before reaching for a consumer again after a refusal (the tests read it).
    #[cfg(test)]
    pub fn backoff(&self) -> Duration {
        self.backoff
    }

    /// How many distinct reasons [`Session::say`] remembers (the tests read it).
    #[cfg(test)]
    pub fn said_count(&self) -> usize {
        self.said.len()
    }

    /// How often a reason containing `needle` was said (the tests read it: one reason, however often it comes back,
    /// is said once).
    #[cfg(test)]
    pub fn said_of(&self, needle: &str) -> usize {
        self.said.iter().filter(|s| s.contains(needle)).count()
    }

    /// One pump: reach for a consumer if there is nothing to reach for, send what is queued, take one packet if one is
    /// there, and free a retired generation that can be freed. Never blocks, never waits for the consumer.
    ///
    /// # Safety
    /// The second device is live and its queue is this thread's.
    pub unsafe fn pump(&mut self) -> Result<(), String> {
        if self.socket.is_none() && Instant::now() >= self.next_try {
            match connect_producer(&self.path) {
                Ok(fd) => {
                    #[cfg(test)]
                    if self.test_socket_buffer > 0 {
                        let bytes = self.test_socket_buffer;
                        // SAFETY: the socket was just connected and is live.
                        unsafe {
                            libc::setsockopt(
                                fd.as_raw_fd(),
                                libc::SOL_SOCKET,
                                libc::SO_SNDBUF,
                                &bytes as *const i32 as *const _,
                                std::mem::size_of::<i32>() as _,
                            );
                        }
                    }
                    self.socket = Some(fd);
                    // A new session: the generation rises, and the consumer's HELLO starts the setup again.
                    self.session += 1;
                    self.generation += 1;
                    self.hand = Handshake::new(Side::Producer);
                    self.ready = false;
                    self.greeted = false;
                    self.outbox.clear();
                    self.say(format!("connected to the consumer at {}", self.path));
                }
                // No consumer yet: reach again later, and say why once.
                Err(e) => {
                    self.next_try = Instant::now() + self.backoff;
                    self.say(format!("no consumer at {} yet ({e})", self.path));
                    return self.reclaim();
                }
            }
        }
        self.reclaim()?;
        // A pause ends when the retired generations are gone: a fresh pool of the current size takes the live
        // place, and a greeted consumer is CONFIGured again at the risen generation.
        if self.live.is_none() && self.retired.is_empty() && Instant::now() >= self.next_pool {
            match self.fresh_pool() {
                Ok(pool) => {
                    let (width, height, format, usage) = {
                        let locked = pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        self.shape = (locked.extent(), locked.format());
                        locked.config_tuple()
                    };
                    self.live = Some(pool);
                    if self.greeted {
                        if let Err(why) = self.setup(width, height, format, usage) {
                            self.say(format!("the fresh generation could not be set up ({why})"));
                        }
                    }
                }
                // Not at every frame: memory that is not there now is asked for again a little later.
                Err(why) => {
                    self.next_pool = Instant::now() + CONNECT_EVERY;
                    self.say(format!("a fresh pool could not be made ({why})"));
                }
            }
        }
        self.flush();
        let Some(socket) = self.socket_dup() else { return Ok(()) };
        // One packet per pump: the presenter's own work comes first, and a consumer that sends nothing costs it
        // nothing.
        match recv(&socket) {
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
            // The consumer went away: not a GPU error. Its offered images are quarantined, and a fresh session and
            // pool take the live one's place.
            Err(e) if matches!(e.kind(), io::ErrorKind::UnexpectedEof | io::ErrorKind::ConnectionReset) => {
                self.disconnect(format!("the consumer closed the connection ({e})"));
            }
            Err(e) => self.disconnect(format!("the connection failed ({e})")),
            Ok((packet, _fds)) => {
                if let Err(why) = self.deliver(packet) {
                    self.refuse(&why);
                    self.disconnect(why);
                }
            }
        }
        Ok(())
    }

    /// The connection's descriptor, duplicated so the session can hand it to `send`/`recv` while it holds `&mut self`.
    fn socket_dup(&self) -> Option<OwnedFd> {
        // SAFETY: `dup` on a live descriptor; the copy is owned here and closed when it drops.
        let socket = self.socket.as_ref()?;
        let raw = unsafe { libc::dup(socket.as_fd().as_raw_fd()) };
        (raw >= 0).then(|| unsafe { OwnedFd::from_raw_fd(raw) })
    }

    /// Sends the queued packets, keeping the front and its descriptors when the socket is full.
    fn flush(&mut self) {
        let Some(socket) = self.socket_dup() else { return };
        while let Some((packet, fds)) = self.outbox.front() {
            match send(&socket, packet, fds) {
                Ok(()) => {
                    self.outbox.pop_front();
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => return,
                Err(e) => {
                    self.disconnect(format!("sending to the consumer failed ({e})"));
                    return;
                }
            }
        }
    }

    /// Queues `packet` with its descriptors, after the handshake's own check.
    fn queue(&mut self, packet: Packet, fds: Vec<OwnedFd>) -> Result<(), String> {
        self.hand.sent(&packet).map_err(|e| format!("handshake: {e}"))?;
        self.outbox.push_back((packet, fds));
        Ok(())
    }

    /// What one received packet means, in the v1 order the handshake enforces.
    fn deliver(&mut self, packet: Packet) -> Result<(), String> {
        self.hand.received(&packet).map_err(|e| format!("handshake: {e}"))?;
        match packet {
            Packet::Hello(m) => {
                if m.device_uuid != self.device_uuid || m.driver_uuid != self.driver_uuid {
                    return Err(format!(
                        "the consumer is on another GPU (device {} driver {}, this one is {} {})",
                        m.device_uuid, m.driver_uuid, self.device_uuid, self.driver_uuid
                    ));
                }
                // A paused session (a refused resize) has no live pool: this peer is about to be sent descriptors,
                // so a fresh generation is made now, of the live swapchain's size.
                if self.live.is_none() {
                    let pool = self.fresh_pool()?;
                    {
                        let locked = pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        self.shape = (locked.extent(), locked.format());
                    }
                    self.live = Some(pool);
                }
                self.greeted = true;
                // A greeted consumer ends the reaching back: the backoff is for the consumer that is not there.
                self.backoff = CONNECT_EVERY;
                let (width, height, format, usage) = self.live.as_ref().unwrap().lock().unwrap_or_else(std::sync::PoisonError::into_inner).config_tuple();
                // The pool's own format and colour space must be in the consumer's lists: a consumer that takes only
                // R8G8B8A8 cannot take a B8G8R8A8 pool's frames.
                if !m.formats.contains(&format) || pick_v1_pair(&[format], &m.color_spaces).is_none() {
                    return Err(format!("the consumer takes no v1 pair for format {format} at {width}x{height}"));
                }
                // Generations retired before this HELLO never got a RETIRE on the wire (a resize before the greeting
                // puts nothing out, and the handshake only knows generations whose CONFIG it sent): this consumer
                // never saw them, so it acknowledges them all, and the next pump frees them.
                for r in &mut self.retired {
                    r.acked = true;
                }
                self.setup(width, height, format, usage)?;
            }
            // A READY for a generation retired meanwhile says nothing about the live one (a game that makes its
            // swapchain twice at its start): the live generation's own follows.
            Packet::Ready(m) if m.h.ids().1 == self.generation => {
                self.ready = true;
                self.say("the consumer is ready".into());
            }
            Packet::Ready(_) => {}
            Packet::Retired(m) => {
                // The consumer answered the RETIRE of that generation: its pool may be freed once our submits
                // using it are done. A RETIRED for a generation the sink does not have is a broken consumer.
                let (_, generation) = m.h.ids();
                let mut answered = false;
                for r in &mut self.retired {
                    if r.generation == generation {
                        r.acked = true;
                        answered = true;
                    }
                }
                if !answered {
                    return Err(format!("the consumer answered the RETIRE of generation {generation}, which the sink does not have"));
                }
                self.reclaim()?;
            }
            Packet::End(m) => return Err(format!("the consumer ended the session ({})", m.reason)),
            Packet::Error(m) => return Err(format!("the consumer refused the session ({})", m.reason)),
            other => return Err(format!("the consumer sent {other:?} outside the setup")),
        }
        Ok(())
    }

    /// CONFIG, the three IMAGEs and SYNC for the live generation.
    fn setup(&mut self, width: u32, height: u32, format: i32, usage: u32) -> Result<(), String> {
        let (session, generation) = (self.session, self.generation);
        let ids = move |t: &'static str| neural_forge_protocol::finished_frame::header(t, session, generation);
        let config = Packet::Config(Config::new(ids("CONFIG"), self.device_uuid.clone(), self.driver_uuid.clone(), width, height, format, usage));
        self.queue(config, Vec::new())?;
        let live = self.live.as_ref().unwrap().clone();
        let mut images = Vec::new();
        for index in 0..IMAGES {
            let (size, kind) = live.lock().unwrap_or_else(std::sync::PoisonError::into_inner).image_allocation(index);
            let packet = Packet::Image(Image { h: ids("IMAGE"), index: index as u32, allocation_size: size, memory_type_index: kind });
            let fd = live.lock().unwrap_or_else(std::sync::PoisonError::into_inner).image_fd(index).map_err(|e| format!("exporting an image failed ({e})"))?;
            images.push((packet, vec![fd]));
        }
        for (packet, fds) in images {
            self.queue(packet, fds)?;
        }
        let sync = if self.exported {
            let (ready, released) =
                live.lock().unwrap_or_else(std::sync::PoisonError::into_inner).sync_fds().map_err(|e| format!("exporting the timelines failed ({e})"))?;
            vec![ready, released]
        } else {
            // The non-export path exists only on the test rig (`Pool::new` requires timeline export): SYNC has no
            // descriptors to carry, and the in-process consumer releases the pool's timeline itself.
            vec![null_fd(), null_fd()]
        };
        self.queue(Packet::Sync(Sync { h: ids("SYNC") }), sync)?;
        #[cfg(test)]
        if !self.exported {
            // The test rig's consumer sends no READY: the session records it itself, once SYNC has gone.
            self.hand.received(&Packet::Ready(Ready { h: ids("READY") })).map_err(|e| format!("handshake: {e}"))?;
            self.ready = true;
        }
        self.sent_setup = true;
        Ok(())
    }

    /// FRAME for a finished frame, once a consumer is READY. A frame with no consumer is dropped before the upload
    /// never happens, so it is not counted here.
    pub fn frame(&mut self, info: FrameInfo) {
        if !self.ready {
            return;
        }
        #[cfg(test)]
        if self.forced {
            return;
        }
        let packet = Packet::Frame(Frame {
            h: neural_forge_protocol::finished_frame::header("FRAME", self.session, self.generation),
            index: info.index,
            source_present: info.source_present,
            sequence: info.sequence,
            ready_value: info.ready_value,
            release_value: info.release_value,
        });
        match self.queue(packet, Vec::new()) {
            Ok(()) => self.delivered += 1,
            // The image is filled and nobody will ever release it: a fresh session and pool, never a pool that fills up.
            Err(why) => self.disconnect(format!("a frame could not be offered to the consumer ({why})")),
        }
    }

    /// A frame dropped for want of a READY consumer: counted, and the pool's image is handed back.
    pub fn drop_frame(&mut self) {
        self.dropped += 1;
    }

    /// Puts `pool` in the live generation's place after a resize: the old one is retired (its offered images
    /// quarantined if their frame never finished), and a CONFIG of a higher generation goes out without waiting for
    /// RETIRED. When the budget cannot take the new generation (a generation is still retired, or the bytes do not
    /// fit), the sink pauses instead: the new pool (which never saw a submit) is dropped, the live generation is
    /// retired, frames are dropped before the upload, and the next pump makes a pool of the current size as soon as
    /// the retired generation is gone.
    pub fn replace(&mut self, pool: Arc<Mutex<Pool>>) -> Result<(), String> {
        let bytes = pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner).total_allocated();
        self.reclaim()?;
        let live_bytes = self.live.as_ref().map(|p| p.lock().unwrap_or_else(std::sync::PoisonError::into_inner).total_allocated()).unwrap_or(0);
        let retired_bytes: u64 = self.retired.iter().map(|r| r.pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner).total_allocated()).sum();
        if !self.retired.is_empty() || bytes + live_bytes + retired_bytes > BUDGET {
            let why = format!(
                "the sink's budget is full ({} retired generation(s), {:.0} MiB of {:.0} MiB)",
                self.retired.len(),
                (bytes + live_bytes + retired_bytes) as f64 / (1u64 << 20) as f64,
                BUDGET as f64 / (1u64 << 20) as f64
            );
            // The pool that could not take its place never saw a submit of ours: it is destroyed at once (dropping it
            // frees nothing). The resume makes the size it had, not the one being left.
            {
                let mut refused = pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                self.shape = (refused.extent(), refused.format());
                refused.retire();
                refused.destroy();
            }
            self.sent_setup = false;
            if let Some(old) = self.live.take() {
                let left = self.generation;
                old.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retire();
                self.retired.push(Retired { pool: old, generation: left, acked: false, stay_said: false });
                if self.greeted {
                    // RETIRE ends the generation being left, so the consumer knows why no CONFIG follows.
                    let last_sequence =
                        self.retired.last().unwrap().pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner).last().map(|f| f.sequence).unwrap_or(0);
                    self.queue(
                        Packet::Retire(Retire { h: neural_forge_protocol::finished_frame::header("RETIRE", self.session, left), last_sequence }),
                        Vec::new(),
                    )?;
                }
            }
            self.ready = false;
            self.say(format!("the sink pauses: {why}"));
            return Ok(());
        }
        // The wire's generation is the session's counter, and CONFIG must raise it within the session.
        let left = self.generation;
        let left_over = self.live.take();
        self.live = Some(pool);
        if let Some(old) = left_over {
            old.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retire();
            self.retired.push(Retired { pool: old, generation: left, acked: false, stay_said: false });
        }
        self.shape = {
            let locked = self.live.as_ref().unwrap().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            (locked.extent(), locked.format())
        };
        self.generation = left + 1;
        if self.greeted {
            // RETIRE ends the generation being left, and only then may a CONFIG of a higher generation go.
            let last_sequence =
                self.retired.last().unwrap().pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner).last().map(|f| f.sequence).unwrap_or(0);
            self.queue(Packet::Retire(Retire { h: neural_forge_protocol::finished_frame::header("RETIRE", self.session, left), last_sequence }), Vec::new())?;
            let (width, height, format, usage) = self.live.as_ref().unwrap().lock().unwrap_or_else(std::sync::PoisonError::into_inner).config_tuple();
            self.ready = false;
            self.setup(width, height, format, usage)?;
        }
        Ok(())
    }

    /// Ends the session for the game's exit: END if the socket takes it, then nothing waits for the consumer. The
    /// pools go with the device's teardown, which frees what is safe to free.
    pub fn end(&mut self) {
        if let Some(socket) = &self.socket {
            let packet = Packet::End(End {
                h: neural_forge_protocol::finished_frame::header("END", self.session, self.generation),
                reason: "the game ended".to_string(),
            });
            let _ = send(socket, &packet, &[]);
        }
        self.socket = None;
        self.outbox.clear();
    }

    /// Frees a retired generation whose submits are done and whose generation the consumer acknowledged (or whose
    /// connection is gone). A pool that cannot be freed yet stays (and keeps the sink's budget), which is why the
    /// sink pauses rather than fails; the "stays" is logged once per pool. A counter or fence that could not be read
    /// is the device being gone, and ends the sink.
    fn reclaim(&mut self) -> Result<(), String> {
        let mut kept = Vec::new();
        for mut r in std::mem::take(&mut self.retired) {
            let acked = r.acked || self.socket.is_none();
            let freed = r.pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner).reclaim(acked);
            match freed {
                Ok(()) => {}
                Err(why) if Pool::is_lost(&why) => return Err(why),
                Err(why) => {
                    if !r.stay_said {
                        crate::log!("[present2] the retired generation's pool stays: {why}");
                        r.stay_said = true;
                    }
                    r.acked = acked;
                    kept.push(r);
                }
            }
        }
        self.retired = kept;
        Ok(())
    }

    /// A fresh generation's pool, of the live swapchain's size and format.
    fn fresh_pool(&mut self) -> Result<Arc<Mutex<Pool>>, String> {
        let generation = self.generation + 1;
        let (extent, format) = self.shape;
        let pool = (self.maker)(generation, extent, format)?;
        self.generation = generation;
        Ok(pool)
    }

    /// Tells the consumer why it is refused, if the socket takes it: a viewer on the wrong GPU can then say so itself.
    fn refuse(&self, why: &str) {
        let Some(socket) = &self.socket else { return };
        // Before CONFIG the terminal packet carries 0/0.
        let (session, generation) = if self.sent_setup { (self.session, self.generation) } else { (0, 0) };
        let reason: String = why.chars().filter(char::is_ascii).take(neural_forge_protocol::finished_frame::REASON_MAX_BYTES).collect();
        let h = neural_forge_protocol::finished_frame::header("ERROR", session, generation);
        // The design's codes: 2 another GPU, 3 a format this pool is not, 1 anything else.
        let code = match why {
            w if w.starts_with("the consumer is on another GPU") => 2,
            w if w.starts_with("the consumer takes no v1 pair") => 3,
            _ => 1,
        };
        let _ = send(socket, &Packet::Error(neural_forge_protocol::finished_frame::Error { h, code, reason }), &[]);
    }

    /// The consumer is gone (or another GPU's): the reaching backs off (doubled, up to [`BACKOFF_MAX`]), and only a
    /// peer that was sent the pool's descriptors leaves its generation retired with its offered images quarantined --
    /// a peer refused before its setup never held them, and the live pool stays for the next consumer. A fresh pool
    /// is made when the next consumer HELLOs. Never a GPU error.
    fn disconnect(&mut self, why: String) {
        self.say(why);
        self.socket = None;
        self.outbox.clear();
        self.ready = false;
        self.greeted = false;
        self.hand = Handshake::new(Side::Producer);
        self.backoff = (self.backoff * 2).min(BACKOFF_MAX);
        self.next_try = Instant::now() + self.backoff;
        let sent = std::mem::replace(&mut self.sent_setup, false);
        if sent {
            if let Some(old) = self.live.take() {
                old.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retire();
                self.retired.push(Retired { pool: old, generation: self.generation, acked: false, stay_said: false });
                self.quarantined += 1;
            }
        }
    }

    /// The game's end: END if the socket takes it, then every pool destroyed -- the live one and any retired
    /// generation -- once our own submits using them are done, bounded by [`crate::FENCE_WAIT_TIMEOUT`]; a pool whose
    /// submits are still pending is left undestroyed and logged, never destroyed under a live submit. The consumer is
    /// never waited for, and the descriptors it holds outlive the pool through its own file descriptors.
    pub fn shutdown(&mut self) {
        self.end();
        let pools: Vec<Arc<Mutex<Pool>>> = self.live.take().into_iter().chain(self.retired.drain(..).map(|r| r.pool)).collect();
        for pool in pools {
            let mut locked = pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if locked.wait_submitted(crate::FENCE_WAIT_TIMEOUT) {
                locked.destroy();
            } else {
                crate::log!(
                    "[present2] a pool was not destroyed at the game's end: a submit of ours was pending past {} s",
                    crate::FENCE_WAIT_TIMEOUT.as_secs()
                );
            }
        }
    }

    /// Says `why` and logs it once: a recent reason is never logged twice, so a consumer that never comes -- or one
    /// that alternates reasons -- does not fill the log. [`Session::reason`] still reports it.
    fn say(&mut self, why: String) {
        self.reason = Some(why.clone());
        if self.said.iter().any(|s| *s == why) {
            return;
        }
        if self.said.len() == SAID_HISTORY {
            self.said.pop_front();
        }
        self.said.push_back(why.clone());
        crate::log!("[present2] the finished-frame sink: {why}");
        crate::logging::flush();
    }
}

/// Why the game's swapchain cannot go to a v1 consumer, answered before anything is activated. v1 carries 8 bit
/// BGRA8 or RGBA8 in sRGB nonlinear and nothing else ([`pick_v1_pair`]), so an HDR, 10 bit or sRGB-encoded swapchain is
/// refused here: the game keeps its normal window, and the second GPU shows nothing.
pub fn v1_refusal(format: vk::Format, color_space: vk::ColorSpaceKHR) -> Option<String> {
    let f = format.as_raw();
    let c = color_space.as_raw();
    if pick_v1_pair(&[f], &[c]).is_some() {
        return None;
    }
    let kind = match format {
        vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB | vk::Format::A8B8G8R8_SRGB_PACK32 => "sRGB encoded",
        vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32 => "10 bit",
        vk::Format::B10G11R11_UFLOAT_PACK32 | vk::Format::R16G16B16A16_SFLOAT => "HDR",
        _ => "not 8 bit BGRA8 or RGBA8",
    };
    Some(format!("{kind} swapchain (format {f}, colour space {c}), and v1 carries 8 bit BGRA8 or RGBA8 in sRGB nonlinear only"))
}

#[cfg(test)]
mod session_tests {
    use super::*;
    use crate::gpu2_sink::tests::{sink_device, EXTENT, FORMAT};
    use crate::preupscale::offload::{sink_additions, SinkAdditions};
    use neural_forge_protocol::finished_frame::{accept_consumer, listen_consumer, recv, send, Hello, Packet};
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;

    /// A consumer in this process: a listener at a path of its own, and the socket it accepts.
    struct Peer {
        dir: PathBuf,
        listener: OwnedFd,
        socket: Option<OwnedFd>,
    }

    static PEERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    impl Peer {
        fn new() -> Self {
            let n = PEERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("nf-sink-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
            let path = dir.join("consumer.sock");
            let listener = listen_consumer(path.to_str().unwrap()).expect("the consumer listens");
            Self { dir, listener, socket: None }
        }

        /// The same consumer with a socket buffer that holds a handful of packets: the producer's sends report
        /// EAGAIN, which must keep the packet and its descriptors.
        fn small() -> Self {
            let peer = Self::new();
            // SAFETY: `listener` is the peer's own socket.
            for name in [libc::SO_RCVBUF, libc::SO_SNDBUF] {
                let value: libc::c_int = 2048;
                let rc = unsafe {
                    libc::setsockopt(peer.listener.as_raw_fd(), libc::SOL_SOCKET, name, &value as *const _ as *const _, std::mem::size_of::<libc::c_int>() as _)
                };
                assert_eq!(rc, 0, "the consumer's socket buffer could not be shrunk");
            }
            peer
        }

        /// The same path with a fresh listener: the next consumer.
        fn reopen(&mut self) {
            let _ = std::fs::remove_file(self.dir.join("consumer.sock"));
            self.listener = listen_consumer(self.dir.join("consumer.sock").to_str().unwrap()).expect("the consumer listens again");
            self.socket = None;
        }

        fn path(&self) -> String {
            self.dir.join("consumer.sock").to_str().unwrap().to_string()
        }

        /// Waits, without sleeping, for the producer to connect.
        fn accept(&mut self, session: &mut Session) -> OwnedFd {
            loop {
                if let Some(socket) = self.socket.as_ref() {
                    // SAFETY: the consumer's own socket is live.
                    return unsafe { OwnedFd::from_raw_fd(libc::dup(socket.as_raw_fd())) };
                }
                match accept_consumer(&self.listener) {
                    Ok(socket) => {
                        let copy = unsafe { OwnedFd::from_raw_fd(libc::dup(socket.as_raw_fd())) };
                        self.socket = Some(socket);
                        return copy;
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                    Err(e) => panic!("the consumer could not accept: {e}"),
                }
                // SAFETY: the test's device is live and this thread is the presenter.
                unsafe { session.pump() }.expect("no consumer is not a GPU error");
                std::thread::yield_now();
            }
        }

        /// One packet the producer sent, or `None` when it sent nothing yet (never waits).
        fn read(&self, session: &mut Session, socket: &OwnedFd) -> Option<(Packet, Vec<OwnedFd>)> {
            for _ in 0..200 {
                if let Ok(pair) = recv(socket) {
                    return Some(pair);
                }
                // SAFETY: as above.
                unsafe { session.pump() }.expect("the session goes on");
                std::thread::yield_now();
            }
            None
        }

        /// The consumer's READY for the live generation, where the session waits for it (a GPU that exports timelines).
        fn ready(&self, session: &mut Session, socket: &OwnedFd) {
            if session.exported {
                let h = neural_forge_protocol::finished_frame::header("READY", session.session(), session.generation());
                self.say(socket, Packet::Ready(Ready { h }));
            }
            for _ in 0..200 {
                if session.ready() {
                    return;
                }
                // SAFETY: as above.
                unsafe { session.pump() }.expect("the session goes on");
            }
            panic!("the session never got READY");
        }

        fn read_until(&self, session: &mut Session, socket: &OwnedFd, want: impl Fn(&Packet) -> bool, what: &str) -> (Packet, Vec<OwnedFd>) {
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                if let Some((packet, fds)) = self.read(session, socket) {
                    if want(&packet) {
                        return (packet, fds);
                    }
                }
                assert!(Instant::now() < deadline, "the consumer never saw {what}");
            }
        }

        /// The kinds of the next `n` packets, in the order the consumer receives them.
        fn kinds(&self, session: &mut Session, socket: &OwnedFd, n: usize) -> Vec<String> {
            let mut out = Vec::new();
            for _ in 0..n {
                let (packet, fds) = match self.read(session, socket) {
                    Some(pair) => pair,
                    None => break,
                };
                drop(fds);
                let kind = match packet {
                    Packet::Hello(_) => "HELLO",
                    Packet::Config(_) => "CONFIG",
                    Packet::Image(_) => "IMAGE",
                    Packet::Sync(_) => "SYNC",
                    Packet::Ready(_) => "READY",
                    Packet::Frame(_) => "FRAME",
                    Packet::Retire(_) => "RETIRE",
                    Packet::Retired(_) => "RETIRED",
                    Packet::End(_) => "END",
                    Packet::Error(_) => "ERROR",
                };
                out.push(kind.to_string());
            }
            out
        }

        /// The peer dies: its end of the stream closes, which the producer sees as the end of the connection.
        fn kill(&mut self) {
            self.socket = None;
        }

        fn say(&self, socket: &OwnedFd, packet: Packet) {
            send(socket, &packet, &[]).expect("the consumer's packet goes out");
        }
    }

    impl Drop for Peer {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(self.dir.join("consumer.sock"));
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// A session on the test GPU, with a maker that builds the next generation's pool the same way.
    fn make_session(path: &str, device: &ash::Device, instance: &ash::Instance, physical: vk::PhysicalDevice, family: u32, generation: u64) -> Session {
        let queue = unsafe { device.get_device_queue(family, 0) };
        let pool = Pool::new_without_export(device, instance, physical, family, queue, EXTENT, FORMAT, generation, BUDGET).expect("the pool builds");
        let maker = {
            let (device, instance, physical) = (device.clone(), instance.clone(), physical);
            move |generation: u64, extent: vk::Extent2D, format: vk::Format| {
                let queue = unsafe { device.get_device_queue(family, 0) };
                Pool::new_without_export(&device, &instance, physical, family, queue, extent, format, generation, BUDGET)
                    .map(|p| Arc::new(Mutex::new(p)))
                    .map_err(|why| why.to_string())
            }
        };
        Session::new(path, "a".repeat(32), "b".repeat(32), Arc::new(Mutex::new(pool)), maker)
    }

    fn hello(device_uuid: &str, driver_uuid: &str, session: u64, generation: u64) -> Packet {
        Packet::Hello(Hello {
            h: neural_forge_protocol::finished_frame::header("HELLO", session, generation),
            device_uuid: device_uuid.to_string(),
            driver_uuid: driver_uuid.to_string(),
            formats: vec![126, 44, 37],
            color_spaces: vec![0],
        })
    }

    fn gpu() -> Option<(ash::Entry, ash::Instance, vk::PhysicalDevice, ash::Device, u32)> {
        sink_device()
    }

    /// The variable is read once per process: unset means no path, and the offload device asks for nothing.
    #[test]
    fn the_variable_unset_leaves_the_device_and_the_session_alone() {
        let _turn = Turn::take();
        set_sink_path(None);
        assert_eq!(sink_path(), None, "no variable, no consumer");
        // The offload device's additions follow the variable alone (`offload::make_for` passes it).
        let Some((_entry, instance, physical, _device, _family)) = gpu() else { return };
        let names = [ash::khr::external_memory_fd::NAME, ash::khr::external_semaphore_fd::NAME, ash::khr::timeline_semaphore::NAME];
        let offered = |n: &std::ffi::CStr| names.iter().any(|x| x.to_str() == Ok(n.to_str().unwrap()));
        // SAFETY: the instance is live and `physical` one of its devices.
        let asked = unsafe { sink_additions(&instance, physical, offered, sink_path().is_some()) };
        assert!(matches!(asked, SinkAdditions::NotAsked), "nothing is asked for when the variable is unset");
        set_sink_path(Some("/nowhere/nf-sink.sock"));
        assert_eq!(sink_path(), Some("/nowhere/nf-sink.sock"), "the answer is the variable's, read once");
    }

    /// No consumer at the path: the session reaches every 250 ms, never blocks, never fails, and no frame goes out.
    #[test]
    fn no_consumer_keeps_the_session_waiting_and_no_frame_goes_out() {
        let Some((_entry, instance, physical, device, family)) = gpu() else { return };
        let path = "/nowhere/nf-sink.sock";
        let mut session = make_session(path, &device, &instance, physical, family, 1);
        for _ in 0..40 {
            // SAFETY: the test's device is live and this thread is the presenter.
            unsafe { session.pump() }.expect("no consumer is not a GPU error");
        }
        assert!(!session.ready(), "no peer, no READY");
        assert!(session.reason().expect("the session said why").contains("no consumer"));
        assert_eq!(session.counts(), (0, 0, 0), "nothing delivered, nothing dropped by the session");
        session.frame(FrameInfo { index: 0, source_present: 1, sequence: 1, ready_value: 1, release_value: 1 });
        assert_eq!(session.counts().0, 0, "a frame with no READY consumer is not delivered");
        assert_eq!(session.queued(), 0, "and it is not even queued for the next consumer");
    }

    /// A consumer that connects late: HELLO, CONFIG, the three IMAGEs and SYNC cross, READY makes it deliver, and
    /// FRAME carries the pool's own numbers.
    #[test]
    fn a_consumer_that_connects_late_gets_the_generation_and_then_the_frames() {
        let Some((_entry, instance, physical, device, family)) = gpu() else { return };
        let mut peer = Peer::new();
        let path = peer.path();
        let mut session = make_session(&path, &device, &instance, physical, family, 1);
        let socket = peer.accept(&mut session);
        let generation = session.generation();
        // HELLO is the one packet that uses session/generation 0.
        peer.say(&socket, hello(&"a".repeat(32), &"b".repeat(32), 0, 0));
        let _ = generation;
        let (config, _) = peer.read_until(&mut session, &socket, |p| matches!(p, Packet::Config(_)), "CONFIG");
        let Packet::Config(c) = config else { unreachable!() };
        assert_eq!((c.width, c.height, c.format, c.color_space), (EXTENT.width, EXTENT.height, 44, 0), "the pool's own tuple");
        let mut fds = Vec::new();
        for index in 0..3u32 {
            let (packet, got) = peer.read_until(&mut session, &socket, |p| matches!(p, Packet::Image(_)), "IMAGE");
            let Packet::Image(i) = packet else { unreachable!() };
            assert_eq!(i.index, index);
            assert!(i.allocation_size > 0 && i.memory_type_index < 64);
            assert_eq!(got.len(), 1, "IMAGE carries the image's memory");
            fds.extend(got);
        }
        let (sync, sync_fds) = peer.read_until(&mut session, &socket, |p| matches!(p, Packet::Sync(_)), "SYNC");
        assert!(matches!(sync, Packet::Sync(_)));
        assert_eq!(sync_fds.len(), 2, "SYNC carries both timelines");
        drop(fds);
        assert_eq!(session.ready(), !session.exported, "READY is the consumer's word, not SYNC's");
        peer.ready(&mut session, &socket);
        let pool = session.pool().expect("the session has a live pool");
        assert_eq!(pool.lock().unwrap().acquire().unwrap(), Some(0));
        // v1 requires both timeline values to be the frame's sequence.
        let info = FrameInfo { index: 0, source_present: 7, sequence: 1, ready_value: 1, release_value: 1 };
        session.frame(info);
        let (frame, none) = peer.read_until(&mut session, &socket, |p| matches!(p, Packet::Frame(_)), "FRAME");
        assert!(none.is_empty(), "FRAME carries no descriptor");
        let Packet::Frame(f) = frame else { unreachable!() };
        assert_eq!((f.index, f.source_present, f.sequence, f.ready_value), (0, 7, 1, 1));
        assert_eq!(session.counts().0, 1, "one frame delivered");
        // A frame with the consumer gone is dropped, not delivered, and the peer's pool is quarantined.
        drop(socket);
        peer.kill();
        let before = session.generation();
        let deadline = Instant::now() + Duration::from_secs(10);
        while session.counts().2 == 0 && Instant::now() < deadline {
            // SAFETY: the test's device is live and this thread is the presenter.
            unsafe { session.pump() }.expect("a lost consumer is not a GPU error");
            std::thread::yield_now();
        }
        session.drop_frame();
        assert_eq!(session.counts(), (1, 1, 1), "delivered, dropped, and the peer's pool quarantined");
        assert!(session.pool().is_none(), "a peer that held the pool's descriptors leaves the session without one");
        // The next consumer gets a new session, the quarantined generation ended on the wire, and a fresh
        // generation's CONFIG at a risen generation.
        peer.reopen();
        let socket = peer.accept(&mut session);
        assert!(session.generation() > before, "a new session rose");
        peer.say(&socket, hello(&"a".repeat(32), &"b".repeat(32), 0, 0));
        let (config, _) = peer.read_until(&mut session, &socket, |p| matches!(p, Packet::Config(_)), "the fresh generation's CONFIG");
        let text = format!("{config:?}");
        assert!(text.contains(&format!("generation: {}", session.generation())), "{text}");
    }

    /// A consumer on another GPU is refused, and the session goes on with a fresh pool of a new generation.
    #[test]
    fn a_consumer_on_another_gpu_is_refused_and_the_live_pool_stays() {
        let Some((_entry, instance, physical, device, family)) = gpu() else { return };
        let mut peer = Peer::new();
        let path = peer.path();
        let mut session = make_session(&path, &device, &instance, physical, family, 1);
        let socket = peer.accept(&mut session);
        let old = session.pool().expect("the session has a live pool");
        peer.say(&socket, hello(&"c".repeat(32), &"b".repeat(32), 0, 0));
        // SAFETY: as above.
        unsafe { session.pump() }.expect("the refusal is not a GPU error");
        assert!(!session.ready());
        assert!(session.reason().expect("the session said why").contains("another GPU"));
        // The refusal came before any descriptor was sent: the peer never held the pool, so the pool stays.
        let now = session.pool().expect("the live pool stays");
        assert!(Arc::ptr_eq(&old, &now), "a peer refused before its setup never held the pool's descriptors");
        let old_gen = old.lock().unwrap().generation();
        let now_gen = now.lock().unwrap().generation();
        assert_eq!(old_gen, now_gen, "the same pool, never a fresh one");
    }

    /// A consumer that takes only R8G8B8A8 is refused for a B8G8R8A8 pool: the pool's own format must be in the
    /// consumer's lists (`pick_v1_pair` alone would have accepted the pair).
    #[test]
    fn a_consumer_taking_another_format_is_refused() {
        let Some((_entry, instance, physical, device, family)) = gpu() else { return };
        let mut peer = Peer::new();
        let path = peer.path();
        let mut session = make_session(&path, &device, &instance, physical, family, 1);
        let socket = peer.accept(&mut session);
        let old = session.pool().expect("the session has a live pool");
        peer.say(
            &socket,
            Packet::Hello(neural_forge_protocol::finished_frame::Hello {
                h: neural_forge_protocol::finished_frame::header("HELLO", 0, 0),
                device_uuid: "a".repeat(32),
                driver_uuid: "b".repeat(32),
                formats: vec![37],
                color_spaces: vec![0],
            }),
        );
        // SAFETY: the test's device is live and this thread is the presenter.
        unsafe { session.pump() }.expect("the refusal is not a GPU error");
        assert!(session.reason().expect("the session said why").contains("no v1 pair"));
        let now = session.pool().expect("the live pool stays");
        assert!(Arc::ptr_eq(&old, &now), "nothing was sent, so no fresh generation was made");
        assert_eq!(session.counts().2, 0, "nothing quarantined");
    }

    /// A refused consumer that comes back is backed off (doubled each refusal, reset by a greeting) and its reason
    /// is said once.
    #[test]
    fn a_refused_consumer_is_backed_off_and_its_reason_said_once() {
        let Some((_entry, instance, physical, device, family)) = gpu() else { return };
        let mut peer = Peer::new();
        let path = peer.path();
        let mut session = make_session(&path, &device, &instance, physical, family, 1);
        let mut socket = peer.accept(&mut session);
        for expected in [500u64, 1000, 2000] {
            peer.say(&socket, hello(&"c".repeat(32), &"b".repeat(32), 0, 0));
            // SAFETY: the test's device is live and this thread is the presenter.
            unsafe { session.pump() }.expect("the refusal is not a GPU error");
            assert_eq!(session.backoff(), Duration::from_millis(expected), "each refusal reaches again later");
            peer.reopen();
            socket = peer.accept(&mut session);
        }
        assert_eq!(session.said_of("another GPU"), 1, "the same reason is said once, however often it comes back");
    }

    /// A RETIRED for a generation the sink does not have is a broken consumer: the session ends it.
    #[test]
    fn a_retired_for_another_generation_ends_the_session() {
        let Some((_entry, instance, physical, device, family)) = gpu() else { return };
        let mut peer = Peer::new();
        let path = peer.path();
        let mut session = make_session(&path, &device, &instance, physical, family, 1);
        let socket = peer.accept(&mut session);
        peer.say(&socket, hello(&"a".repeat(32), &"b".repeat(32), 0, 0));
        peer.read_until(&mut session, &socket, |p| matches!(p, Packet::Config(_)), "CONFIG");
        session.replace(fresh_pool(&device, &instance, physical, family, 9)).expect("the resize fits");
        let generation = session.generation() + 99;
        peer.say(
            &socket,
            Packet::Retired(neural_forge_protocol::finished_frame::Retired {
                h: neural_forge_protocol::finished_frame::header("RETIRED", session.session(), generation),
                last_sequence: 0,
            }),
        );
        // SAFETY: the test's device is live and this thread is the presenter.
        unsafe { session.pump() }.expect("a broken consumer is not a GPU error");
        // The handshake refuses a RETIRED without a matching RETIRE; the session's own generation match is the
        // second line of the same refusal.
        assert!(
            session.reason().expect("the session said why").contains("RETIRED without a matching RETIRE"),
            "{}",
            session.reason().expect("the session said why")
        );
    }

    /// The game's exit with a consumer that never answers: END goes out if the socket takes it, the pools are
    /// destroyed, and nothing waits for the consumer.
    #[test]
    fn the_game_s_exit_ends_the_session_without_waiting_for_the_consumer() {
        let Some((_entry, instance, physical, device, family)) = gpu() else { return };
        let mut peer = Peer::new();
        let path = peer.path();
        let mut session = make_session(&path, &device, &instance, physical, family, 1);
        let socket = peer.accept(&mut session);
        let (end, _) = {
            session.shutdown();
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Ok((packet, _)) = recv(&socket) {
                    break (packet, ());
                }
                assert!(Instant::now() < deadline, "END never arrived");
                std::thread::yield_now();
            }
        };
        let Packet::End(e) = end else { panic!("the consumer got {end:?}") };
        assert_eq!(e.reason, "the game ended");
        // A session with no consumer at all ends just as fast.
        let mut alone = make_session("/nowhere/nf-sink.sock", &device, &instance, physical, family, 9);
        alone.shutdown();
    }

    /// A second pool of the same GPU and a higher generation, for the resize tests.
    fn fresh_pool(device: &ash::Device, instance: &ash::Instance, physical: vk::PhysicalDevice, family: u32, generation: u64) -> Arc<Mutex<Pool>> {
        fresh_pool_at(device, instance, physical, family, generation, EXTENT, FORMAT)
    }

    /// A pool of the given size and format, for the maker's contract (a fresh generation takes the live swapchain's).
    fn fresh_pool_at(
        device: &ash::Device,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        family: u32,
        generation: u64,
        extent: vk::Extent2D,
        format: vk::Format,
    ) -> Arc<Mutex<Pool>> {
        let queue = unsafe { device.get_device_queue(family, 0) };
        Arc::new(Mutex::new(Pool::new_without_export(device, instance, physical, family, queue, extent, format, generation, BUDGET).expect("the pool builds")))
    }

    /// A resize: the old generation is retired, the session CONFIGs the higher generation without waiting for
    /// RETIRED. A second resize while the first generation is still retired pauses the sink (the new pool never saw
    /// a submit and is dropped); once the retired generations are acknowledged and their submits are done, the next
    /// pump makes a fresh generation and CONFIGs it.
    #[test]
    fn a_resize_retires_the_old_generation_and_a_pause_resumes_on_acknowledgement() {
        let Some((_entry, instance, physical, device, family)) = gpu() else { return };
        let mut peer = Peer::new();
        let path = peer.path();
        let first = fresh_pool(&device, &instance, physical, family, 1);
        let maker = {
            let (device, instance, physical) = (device.clone(), instance.clone(), physical);
            move |generation: u64, extent: vk::Extent2D, format: vk::Format| Ok(fresh_pool_at(&device, &instance, physical, family, generation, extent, format))
        };
        let mut session = Session::new(&path, "a".repeat(32), "b".repeat(32), first.clone(), maker);
        let socket = peer.accept(&mut session);
        let second = fresh_pool(&device, &instance, physical, family, 2);
        let first_generation = session.generation();
        // A resize before the consumer greets itself puts nothing on the wire: the old generation is retired with
        // no RETIRE, and the consumer's HELLO acknowledges it (it never saw that generation).
        session.replace(second.clone()).expect("the second generation fits");
        assert_eq!(session.generation(), first_generation + 1, "the generation rose without waiting for RETIRED");
        peer.say(&socket, hello(&"a".repeat(32), &"b".repeat(32), 0, 0));
        // The unheard-of retired generation is acknowledged by the greeting: the next pump frees it, and the live
        // generation is configured with no RETIRE before it.
        assert_eq!(peer.kinds(&mut session, &socket, 5), vec!["CONFIG", "IMAGE", "IMAGE", "IMAGE", "SYNC"]);
        // Where the GPU exports timelines a new generation waits for its consumer's READY; where it cannot (the test
        // rig) the session is READY at once.
        assert_eq!(session.ready(), !session.exported, "the generation's READY follows SYNC");
        assert_eq!(session.counts().2, 0, "the acknowledged unheard-of generation is not quarantined");
        // A second resize retires the live generation and raises the wire's generation.
        session.replace(fresh_pool(&device, &instance, physical, family, 3)).expect("the second resize fits");
        let (retire_live, _) = peer.read_until(&mut session, &socket, |p| matches!(p, Packet::Retire(_)), "the live generation's RETIRE");
        assert_eq!(peer.kinds(&mut session, &socket, 5), vec!["CONFIG", "IMAGE", "IMAGE", "IMAGE", "SYNC"]);
        // A third resize while that generation is still retired pauses the sink: the session says why, the live
        // generation is retired, and no CONFIG follows.
        let bigger = vk::Extent2D { width: 96, height: 80 };
        let refused = fresh_pool_at(&device, &instance, physical, family, 4, bigger, vk::Format::B8G8R8A8_UNORM);
        session.replace(refused.clone()).expect("the resize pauses, it does not fail");
        assert!(refused.lock().unwrap().destroyed, "the refused pool is freed, not leaked");
        assert!(session.reason().expect("the session said why").contains("budget"), "the pause names the budget");
        assert_eq!(session.generation(), first_generation + 2, "the paused sink does not rise to a new generation");
        assert!(session.pool().is_none(), "a paused session has no live pool");
        let (retire_paused, _) = peer.read_until(&mut session, &socket, |p| matches!(p, Packet::Retire(_)), "the paused generation's RETIRE");
        // The consumer answers both RETIREs: their generations are acknowledged, and the pools go with them.
        let answer = |retire: &Packet| match retire {
            Packet::Retire(r) => Packet::Retired(neural_forge_protocol::finished_frame::Retired {
                h: neural_forge_protocol::finished_frame::header("RETIRED", session.session(), r.h.ids().1),
                last_sequence: r.last_sequence,
            }),
            other => panic!("not a RETIRE: {other:?}"),
        };
        peer.say(&socket, answer(&retire_live));
        peer.say(&socket, answer(&retire_paused));
        // SAFETY: the test's device is live and this thread is the presenter.
        for _ in 0..20 {
            unsafe { session.pump() }.expect("no consumer is not a GPU error");
        }
        assert_eq!(session.generation(), first_generation + 3, "the resumed generation rose");
        let resumed = session.pool().expect("the resumed session has a live pool");
        assert_eq!(resumed.lock().unwrap().extent(), bigger, "the resume makes the size of the resize that was refused");
        assert_eq!(peer.kinds(&mut session, &socket, 5), vec!["CONFIG", "IMAGE", "IMAGE", "IMAGE", "SYNC"]);
    }

    /// The consumer's READY for a generation that a resize retired meanwhile does not make the new one deliverable: its
    /// frames would come before its own READY.
    #[test]
    fn a_ready_for_the_retired_generation_does_not_start_the_new_one() {
        let Some((_entry, instance, physical, device, family)) = gpu() else { return };
        let mut peer = Peer::new();
        let path = peer.path();
        let mut session = make_session(&path, &device, &instance, physical, family, 1);
        if !session.exported {
            println!("SKIP: without timeline export the session needs no READY");
            return;
        }
        let socket = peer.accept(&mut session);
        peer.say(&socket, hello(&"a".repeat(32), &"b".repeat(32), 0, 0));
        assert_eq!(peer.kinds(&mut session, &socket, 5), vec!["CONFIG", "IMAGE", "IMAGE", "IMAGE", "SYNC"]);
        let old = session.generation();
        session.replace(fresh_pool(&device, &instance, physical, family, 2)).expect("the resize fits");
        let ready = |session: &Session, generation: u64| {
            Packet::Ready(Ready { h: neural_forge_protocol::finished_frame::header("READY", session.session(), generation) })
        };
        peer.say(&socket, ready(&session, old));
        assert_eq!(peer.kinds(&mut session, &socket, 6), vec!["RETIRE", "CONFIG", "IMAGE", "IMAGE", "IMAGE", "SYNC"]);
        for _ in 0..20 {
            // SAFETY: the test's device is live and this thread is the presenter.
            unsafe { session.pump() }.expect("a late READY is no error");
        }
        assert!(!session.ready(), "the old generation's READY is not the new one's");
        peer.ready(&mut session, &socket);
        assert!(session.ready());
    }

    /// A consumer that dies while holding an image: not a GPU error. Its generation is quarantined, a fresh
    /// generation is live, and the next consumer gets that generation's CONFIG.
    #[test]
    fn a_peer_that_dies_holding_an_image_is_quarantined_and_the_next_peer_takes_its_place() {
        let Some((_entry, instance, physical, device, family)) = gpu() else { return };
        let mut peer = Peer::new();
        let path = peer.path();
        let mut session = make_session(&path, &device, &instance, physical, family, 1);
        let socket = peer.accept(&mut session);
        peer.say(&socket, hello(&"a".repeat(32), &"b".repeat(32), 0, 0));
        let mut held = Vec::new();
        for _ in 0..5 {
            let (_, fds) = peer.read_until(&mut session, &socket, |_| true, "a setup packet");
            held.extend(fds);
        }
        assert_eq!(held.len(), 5, "the three images and the two timelines are the consumer's now");
        peer.ready(&mut session, &socket);
        let before = session.generation();
        drop(socket);
        peer.kill();
        let deadline = Instant::now() + Duration::from_secs(10);
        while session.counts().2 == 0 && Instant::now() < deadline {
            // SAFETY: the test's device is live and this thread is the presenter.
            unsafe { session.pump() }.expect("a lost consumer is not a GPU error");
            std::thread::yield_now();
        }
        assert_eq!(session.counts(), (0, 0, 1), "nothing delivered, nothing dropped: one generation quarantined");
        assert!(session.pool().is_none(), "a peer that held the pool's descriptors leaves the session without one");
        assert!(!session.ready(), "a quarantined generation does not deliver");
        // The next consumer connects to the same path: a new session rises, and the fresh generation is CONFIGured.
        drop(held);
        peer.reopen();
        let socket = peer.accept(&mut session);
        assert!(session.generation() > before, "a new session rose");
        peer.say(&socket, hello(&"a".repeat(32), &"b".repeat(32), 0, 0));
        let (config, _) = peer.read_until(&mut session, &socket, |p| matches!(p, Packet::Config(_)), "the new generation's CONFIG");
        let text = format!("{config:?}");
        assert!(text.contains(&format!("generation: {}", session.generation())), "{text}");
    }

    /// A full socket: EAGAIN keeps every packet and its descriptors, and each goes out exactly once, in order.
    #[test]
    fn a_full_socket_holds_the_packets_and_their_descriptors_until_the_consumer_reads() {
        let Some((_entry, instance, physical, device, family)) = gpu() else { return };
        let mut peer = Peer::small();
        let path = peer.path();
        let mut session = make_session(&path, &device, &instance, physical, family, 1);
        session.set_socket_buffer(2048);
        let socket = peer.accept(&mut session);
        peer.say(&socket, hello(&"a".repeat(32), &"b".repeat(32), 0, 0));
        let mut kinds: Vec<&'static str> = Vec::new();
        let mut fds = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        while kinds.len() < 5 && Instant::now() < deadline {
            if let Some((packet, got)) = peer.read(&mut session, &socket) {
                match packet {
                    Packet::Config(_) => kinds.push("CONFIG"),
                    Packet::Image(_) => {
                        for fd in &got {
                            // SAFETY: the descriptor came from the session's own export.
                            assert!(unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GETFD) } >= 0, "an EAGAIN send closed a descriptor");
                        }
                        kinds.push("IMAGE");
                    }
                    Packet::Sync(_) => kinds.push("SYNC"),
                    other => panic!("unexpected packet {other:?}"),
                }
                fds.extend(got);
            }
            std::thread::yield_now();
        }
        assert_eq!(kinds, vec!["CONFIG", "IMAGE", "IMAGE", "IMAGE", "SYNC"], "nothing lost, nothing sent twice, in order");
        drop(fds);
        assert!(session.queued() == 0, "the setup went out");
        peer.ready(&mut session, &socket);
        // The smallest socket buffer the kernel allows (4608 bytes) holds only a handful of packets, so the frames
        // queue and the session keeps the front and its descriptors until the consumer reads.
        for sequence in 1..=60u64 {
            session.frame(FrameInfo { index: 0, source_present: sequence, sequence, ready_value: sequence, release_value: sequence });
        }
        for _ in 0..20 {
            // SAFETY: the test's device is live and this thread is the presenter.
            unsafe { session.pump() }.expect("a full socket is not a GPU error");
        }
        assert!(session.queued() > 0, "the socket took every frame: nothing was held by EAGAIN");
        let mut seen: Vec<u64> = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        while seen.len() < 60 && Instant::now() < deadline {
            if let Some((Packet::Frame(f), _)) = peer.read(&mut session, &socket) {
                seen.push(f.sequence);
            }
            std::thread::yield_now();
        }
        assert_eq!(seen, (1..=60u64).collect::<Vec<_>>(), "every frame went out once, in order");
        assert_eq!(session.counts().0, 60, "delivered counts every frame that went out");
        assert_eq!(session.queued(), 0);
    }

    /// A counter that cannot be read is the device being gone, and ends the sink rather than waiting for a
    /// retired generation that will never be released.
    #[test]
    fn a_lost_device_ends_the_sink_rather_than_waiting_for_it() {
        let Some((_entry, instance, physical, device, family)) = gpu() else { return };
        let first = fresh_pool(&device, &instance, physical, family, 1);
        let mut session = Session::new("/nowhere/nf-sink.sock", "a".repeat(32), "b".repeat(32), first.clone(), {
            let (device, instance, physical) = (device.clone(), instance.clone(), physical);
            move |generation: u64, extent: vk::Extent2D, format: vk::Format| Ok(fresh_pool_at(&device, &instance, physical, family, generation, extent, format))
        });
        session.replace(fresh_pool(&device, &instance, physical, family, 2)).expect("the resize fits");
        first.lock().unwrap().set_fail_step(Some(4));
        // SAFETY: the test's device is live and this thread is the presenter.
        let why = unsafe { session.pump() }.unwrap_err();
        assert!(Pool::is_lost(&why), "a lost device ends the sink: {why}");
        assert!(why.contains("may be lost"));
    }
}
