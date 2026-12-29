//! Device-local arenas and coherent staging, following Linux nrvk.hpp.
//! Every explicit allocation is budgeted using Vulkan's actual requirements.
use crate::device::Context;
use ash::vk;
use std::{ptr::NonNull, sync::Arc};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocationStats {
    pub allocated: u64,
    pub freed: u64,
    pub live_bytes: u64,
    pub peak_bytes: u64,
}
#[derive(Debug)]
pub(crate) struct Ledger {
    limit: u64,
    stats: AllocationStats,
}
impl Ledger {
    pub(crate) fn new(limit: u64) -> Self {
        Self { limit, stats: AllocationStats::default() }
    }
    fn check(&self, bytes: u64, free: u64) -> Result<(), String> {
        if bytes == 0 {
            return Err("zero-size AMD allocation".into());
        }
        if self.stats.live_bytes.checked_add(bytes).is_none_or(|n| n > self.limit) {
            return Err(format!("AMD memory limit: {} live + {bytes} requested exceeds {} bytes", self.stats.live_bytes, self.limit));
        }
        if bytes > free {
            return Err(format!("not enough free Vulkan heap memory: {bytes} requested, {free} bytes free"));
        }
        Ok(())
    }
    fn allocated(&mut self, bytes: u64) {
        self.stats.allocated = self.stats.allocated.saturating_add(bytes);
        self.stats.live_bytes += bytes;
        self.stats.peak_bytes = self.stats.peak_bytes.max(self.stats.live_bytes);
    }
    fn freed(&mut self, bytes: u64) {
        self.stats.freed = self.stats.freed.saturating_add(bytes);
        self.stats.live_bytes -= bytes;
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HeapBudget {
    pub budget: u64,
    pub usage: u64,
    pub device_local: bool,
}
impl HeapBudget {
    pub fn free(self) -> u64 {
        self.budget.saturating_sub(self.usage)
    }
}
/// Query before logical-device creation as well as during a run. Budgets are
/// driver estimates, not an allocation/lifetime proof or an enforced ceiling.
/// # Safety
/// `physical` belongs to this live instance and supports VK_EXT_memory_budget.
pub unsafe fn heap_budgets(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Vec<HeapBudget> {
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    // SAFETY: caller supplies the matching live instance and extension support.
    unsafe { instance.get_physical_device_memory_properties2(physical, &mut props) };
    let memory = props.memory_properties;
    (0..memory.memory_heap_count as usize)
        .map(|i| HeapBudget {
            budget: budget.heap_budget[i],
            usage: budget.heap_usage[i],
            device_local: memory.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
        })
        .collect()
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryKind {
    Device,
    Staging,
}
fn memory_type(memory: &vk::PhysicalDeviceMemoryProperties, bits: u32, kind: MemoryKind) -> Result<u32, String> {
    let want = match kind {
        MemoryKind::Device => vk::MemoryPropertyFlags::DEVICE_LOCAL,
        MemoryKind::Staging => vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    };
    (0..memory.memory_type_count)
        .find(|&i| {
            let flags = memory.memory_types[i as usize].property_flags;
            bits & (1 << i) != 0 && flags.contains(want) && (kind != MemoryKind::Device || !flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE))
        })
        .ok_or_else(|| format!("AMD network has no suitable {kind:?} memory type (device arenas must not be host-visible)"))
}
/// The colour kernel mirrors nearest samples; temporal history/default motion
/// use clamped linear samples. NGX motion can select clamped nearest instead
/// (nr_runtime.cpp's linear_sampler and RuntimeConfig::motion_point).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampling {
    Colour,
    Temporal,
    /// RuntimeConfig::motion_point: nearest, clamped, unlike mirrored colour.
    Point,
}

impl Context {
    pub fn allocation_stats(&self) -> AllocationStats {
        self.allocations.lock().unwrap().stats
    }
    /// Driver-reported heap budget, separate from explicit allocation counts.
    pub fn heap_budgets(&self) -> Vec<HeapBudget> {
        // SAFETY: live borrowed physical device; extension was checked at admission.
        unsafe { heap_budgets(&self.instance, self.physical) }
    }
    fn allocate(self: &Arc<Self>, req: vk::MemoryRequirements, ty: u32) -> Result<Memory, String> {
        if self.stalled() {
            return Err("AMD queue stalled; no more allocations permitted".into());
        }
        // Serialize check+allocate so two builders cannot both consume the same limit.
        let mut ledger = self.allocations.lock().unwrap();
        let heap = self.support.memory.memory_types[ty as usize].heap_index as usize;
        let budgets = self.heap_budgets();
        ledger.check(req.size, budgets[heap].free())?;
        let info = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
        // SAFETY: queried requirements and a compatible memory type; checked heap/limit.
        let raw = unsafe { self.device.allocate_memory(&info, None) }.map_err(|e| format!("AMD vkAllocateMemory: {e}"))?;
        ledger.allocated(req.size);
        Ok(Memory { ctx: self.clone(), raw, bytes: req.size })
    }
    pub fn buffer(self: &Arc<Self>, bytes: u64, kind: MemoryKind) -> Result<Buffer, String> {
        if bytes == 0 {
            return Err("AMD buffer size must be nonzero".into());
        }
        let mut buffer = Buffer { ctx: self.clone(), raw: vk::Buffer::null(), bytes, memory: None, mapped: None };
        let info = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: immutable local create info and live device.
        buffer.raw = unsafe { self.device.create_buffer(&info, None) }.map_err(|e| e.to_string())?;
        // SAFETY: the new unbound buffer is live.
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer.raw) };
        let ty = memory_type(&self.support.memory, req.memory_type_bits, kind)?;
        buffer.memory = Some(self.allocate(req, ty)?);
        let memory = buffer.memory.as_ref().unwrap();
        // SAFETY: memory covers the queried requirements at aligned offset zero.
        unsafe { self.device.bind_buffer_memory(buffer.raw, memory.raw, 0) }.map_err(|e| e.to_string())?;
        if kind == MemoryKind::Staging {
            // SAFETY: coherent host-visible allocation; this owner maps it once.
            let mapped = unsafe { self.device.map_memory(memory.raw, 0, bytes, vk::MemoryMapFlags::empty()) }.map_err(|e| e.to_string())?;
            buffer.mapped = NonNull::new(mapped.cast());
            // SAFETY: the freshly mapped range is writable, exclusive, and bytes long.
            unsafe { std::ptr::write_bytes(mapped.cast::<u8>(), 0, bytes as usize) };
        }
        Ok(buffer)
    }
    /// Image is left UNDEFINED. The frame recorder performs the first transition;
    /// allocating an image never submits work or waits on a render thread.
    pub fn image(self: &Arc<Self>, extent: [u32; 2], format: vk::Format, sampled: bool, storage: bool) -> Result<Image, String> {
        self.image_with_sampling(extent, format, sampled.then_some(Sampling::Colour), storage)
    }
    /// Temporal reconstruction merges taps assuming linear interpolation. Its
    /// sampler must be selected here, before immutable descriptors retain it.
    pub fn image_with_sampling(self: &Arc<Self>, extent: [u32; 2], format: vk::Format, sampling: Option<Sampling>, storage: bool) -> Result<Image, String> {
        if extent.contains(&0) {
            return Err("AMD image extent must be nonzero".into());
        }
        let mut usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        if sampling.is_some() {
            usage |= vk::ImageUsageFlags::SAMPLED;
        }
        if storage {
            usage |= vk::ImageUsageFlags::STORAGE;
        }
        if matches!(
            format,
            vk::Format::D16_UNORM
                | vk::Format::X8_D24_UNORM_PACK32
                | vk::Format::D32_SFLOAT
                | vk::Format::S8_UINT
                | vk::Format::D16_UNORM_S8_UINT
                | vk::Format::D24_UNORM_S8_UINT
                | vk::Format::D32_SFLOAT_S8_UINT
        ) {
            return Err("AMD network image must have a colour format".into());
        }
        // SAFETY: live physical device and scalar query arguments. An unsupported
        // combination is rejected before vkCreateImage's valid-usage contract.
        let limits = unsafe {
            self.instance.get_physical_device_image_format_properties(
                self.physical,
                format,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                usage,
                vk::ImageCreateFlags::empty(),
            )
        }
        .map_err(|e| format!("AMD image format/usage is unsupported: {e}"))?;
        if extent[0] > limits.max_extent.width || extent[1] > limits.max_extent.height || !limits.sample_counts.contains(vk::SampleCountFlags::TYPE_1) {
            return Err("AMD image exceeds the device format limits".into());
        }
        if sampling == Some(Sampling::Temporal) {
            // SAFETY: live physical device and scalar format query.
            let properties = unsafe { self.instance.get_physical_device_format_properties(self.physical, format) };
            if !properties.optimal_tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR) {
                return Err("AMD temporal image format does not support linear sampling".into());
            }
        }
        let mut image =
            Image { ctx: self.clone(), raw: vk::Image::null(), view: vk::ImageView::null(), sampler: vk::Sampler::null(), extent, format, usage, memory: None };
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: extent[0], height: extent[1], depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: format/usage/extent support checked above; local create info, live device.
        image.raw = unsafe { self.device.create_image(&info, None) }.map_err(|e| e.to_string())?;
        // SAFETY: fresh live image is not bound yet.
        let req = unsafe { self.device.get_image_memory_requirements(image.raw) };
        let ty = (0..self.support.memory.memory_type_count)
            .find(|&i| {
                req.memory_type_bits & (1 << i) != 0
                    && self.support.memory.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .ok_or("no device-local image memory")?;
        image.memory = Some(self.allocate(req, ty)?);
        // SAFETY: fresh compatible allocation meets every queried requirement at zero.
        unsafe { self.device.bind_image_memory(image.raw, image.memory.as_ref().unwrap().raw, 0) }.map_err(|e| e.to_string())?;
        if sampling.is_some() || storage {
            let vi = vk::ImageViewCreateInfo::default().image(image.raw).format(format).view_type(vk::ImageViewType::TYPE_2D).subresource_range(colour_range());
            // SAFETY: shader-visible image usage, matching format/range and live memory.
            // Transfer-only fixtures have no view: Vulkan forbids one without
            // shader/attachment usage on the image.
            image.view = unsafe { self.device.create_image_view(&vi, None) }.map_err(|e| e.to_string())?;
        }
        if let Some(sampling) = sampling {
            let (filter, address) = match sampling {
                Sampling::Colour => (vk::Filter::NEAREST, vk::SamplerAddressMode::MIRRORED_REPEAT),
                Sampling::Temporal => (vk::Filter::LINEAR, vk::SamplerAddressMode::CLAMP_TO_EDGE),
                Sampling::Point => (vk::Filter::NEAREST, vk::SamplerAddressMode::CLAMP_TO_EDGE),
            };
            let si = vk::SamplerCreateInfo::default()
                .mag_filter(filter)
                .min_filter(filter)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(address)
                .address_mode_v(address)
                .address_mode_w(address);
            // SAFETY: no optional feature is used by this sampler.
            image.sampler = unsafe { self.device.create_sampler(&si, None) }.map_err(|e| e.to_string())?;
        }
        Ok(image)
    }
}
pub(crate) fn colour_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)
}
struct Memory {
    ctx: Arc<Context>,
    raw: vk::DeviceMemory,
    bytes: u64,
}
impl Drop for Memory {
    fn drop(&mut self) {
        if self.ctx.stalled() {
            return;
        } // Pending commands may still read it. Retain for host device teardown.
          // SAFETY: Buffer/Image destroys its bound objects first; caller drained recordings.
        unsafe { self.ctx.device.free_memory(self.raw, None) };
        self.ctx.allocations.lock().unwrap().freed(self.bytes);
    }
}
/// Does not wait on drop. Every recording that references raw must be completed
/// and reset before the owner drops it. After a timeout, allocation is retained.
pub struct Buffer {
    pub(crate) ctx: Arc<Context>,
    pub(crate) raw: vk::Buffer,
    pub(crate) bytes: u64,
    memory: Option<Memory>,
    mapped: Option<NonNull<u8>>,
}
// SAFETY: handles and the mapping address are immutable after construction.
// Host slices require exclusive &mut access and an unsafe no-GPU-use contract;
// no safe method dereferences the mapping through a shared reference. Context
// serializes allocation accounting/setup submits and supports any caller thread.
// As with network::Buffer, allocation/destruction may run on any device thread.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}
impl Buffer {
    pub fn raw(&self) -> vk::Buffer {
        self.raw
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    /// # Safety
    /// No pending GPU access or other host access to this staging allocation.
    pub unsafe fn mapped_mut(&mut self) -> Result<&mut [u8], String> {
        let ptr = self.mapped.ok_or("device-local AMD buffers cannot be mapped")?;
        // SAFETY: caller guarantees exclusive access; buffer owns its mapped bytes.
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr(), self.bytes as usize) })
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        if self.ctx.stalled() {
            return;
        }
        // SAFETY: caller drains uses, buffer holds its allocation until after this destructor.
        unsafe {
            if self.mapped.is_some() {
                self.ctx.device.unmap_memory(self.memory.as_ref().unwrap().raw);
            }
            self.ctx.device.destroy_buffer(self.raw, None);
        }
    }
}
pub struct Image {
    pub(crate) ctx: Arc<Context>,
    pub(crate) raw: vk::Image,
    pub(crate) view: vk::ImageView,
    pub(crate) sampler: vk::Sampler,
    pub(crate) extent: [u32; 2],
    pub(crate) format: vk::Format,
    pub(crate) usage: vk::ImageUsageFlags,
    memory: Option<Memory>,
}
impl Image {
    pub fn raw(&self) -> vk::Image {
        self.raw
    }
    pub fn view(&self) -> vk::ImageView {
        self.view
    }
    pub fn sampler(&self) -> vk::Sampler {
        self.sampler
    }
    pub fn extent(&self) -> [u32; 2] {
        self.extent
    }
    pub fn format(&self) -> vk::Format {
        self.format
    }
}
impl Drop for Image {
    fn drop(&mut self) {
        if self.ctx.stalled() {
            return;
        }
        // SAFETY: caller drained uses; descriptors/views die before image and allocation.
        unsafe {
            self.ctx.device.destroy_sampler(self.sampler, None);
            self.ctx.device.destroy_image_view(self.view, None);
            self.ctx.device.destroy_image(self.raw, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn limit_covers_all_live_allocations_and_checked_overflow() {
        let mut l = Ledger::new(100);
        l.check(60, 80).unwrap();
        l.allocated(60);
        assert!(l.check(41, u64::MAX).unwrap_err().contains("limit"));
        assert!(l.check(40, 39).unwrap_err().contains("free"));
        l.check(40, 40).unwrap();
        l.allocated(40);
        l.freed(60);
        assert!(l.check(u64::MAX, u64::MAX).is_err());
        l.freed(40);
        assert_eq!(l.stats, AllocationStats { allocated: 100, freed: 100, live_bytes: 0, peak_bytes: 100 });
    }
    #[test]
    fn arenas_never_fall_back_to_bar() {
        let mut m = vk::PhysicalDeviceMemoryProperties { memory_type_count: 3, ..Default::default() };
        m.memory_types[0].property_flags =
            vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        m.memory_types[1].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        m.memory_types[2].property_flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        assert_eq!(memory_type(&m, 7, MemoryKind::Device).unwrap(), 1);
        assert!(memory_type(&m, 1, MemoryKind::Device).is_err());
        assert_eq!(memory_type(&m, 4, MemoryKind::Staging).unwrap(), 2);
        assert_eq!(HeapBudget { budget: 4, usage: 5, device_local: true }.free(), 0);
    }
}

#[cfg(test)]
mod lavapipe_tests {
    use super::*;
    use crate::device::{Features, Support};
    use std::sync::{atomic::AtomicBool, Mutex};
    struct Fixture {
        _entry: ash::Entry,
        instance: ash::Instance,
        device: Option<ash::Device>,
        ctx: Option<Arc<Context>>,
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            self.ctx.take();
            // SAFETY: the fixture is used serially and test locals have dropped.
            // Wait even on a test failure before destroying its private device.
            unsafe {
                if let Some(device) = &self.device {
                    let _ = device.device_wait_idle();
                    device.destroy_device(None);
                }
                self.instance.destroy_instance(None);
            }
        }
    }
    fn fixture() -> Fixture {
        assert!(std::env::var("VK_DRIVER_FILES").is_ok_and(|p| p.ends_with("/lvp_icd.json")), "this ignored test requires VK_DRIVER_FILES at lavapipe only");
        // SAFETY: loads the system Vulkan loader; the test's explicit ICD restricts enumeration.
        let entry = unsafe { ash::Entry::load() }.unwrap();
        let app = vk::ApplicationInfo::default().application_name(c"Neural Forge AMD resource test").api_version(vk::API_VERSION_1_3);
        // SAFETY: local valid create-info, no window system.
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }.unwrap();
        let mut owner = Fixture { _entry: entry, instance, device: None, ctx: None };
        // SAFETY: instance is live, queries write local storage.
        unsafe {
            let physical = owner.instance.enumerate_physical_devices().unwrap()[0];
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut p = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
            owner.instance.get_physical_device_properties2(physical, &mut p);
            let properties = p.properties;
            assert_eq!(driver.driver_id, vk::DriverId::MESA_LLVMPIPE);
            assert!(crate::device::Support::query(&owner._entry, &owner.instance, physical).is_err(), "lavapipe must never pass product admission");
            let queues = owner.instance.get_physical_device_queue_family_properties(physical);
            let family = queues.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).unwrap() as u32;
            let priorities = [1.];
            let qi = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities)];
            let mut sync = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
            let extensions = [c"VK_EXT_memory_budget".as_ptr()];
            let ci = vk::DeviceCreateInfo::default().queue_create_infos(&qi).enabled_extension_names(&extensions).push_next(&mut sync);
            owner.device = Some(owner.instance.create_device(physical, &ci, None).unwrap());
            let device = owner.device.as_ref().unwrap();
            // A private fixture exercises the resource code without weakening
            // RDNA4 admission or adding any production fallback.
            owner.ctx = Some(Arc::new(Context {
                instance: owner.instance.clone(),
                physical,
                device: device.clone(),
                queue: device.get_device_queue(family, 0),
                family,
                support: Support {
                    properties,
                    driver: "lavapipe fixture".into(),
                    features: Features::default(),
                    memory: owner.instance.get_physical_device_memory_properties(physical),
                    queues,
                },
                queue_mutex: Mutex::new(()),
                queue_lock: None,
                queue_user: std::ptr::null_mut(),
                init_dispatchable: None,
                init_user: std::ptr::null_mut(),
                timeout_ns: 5_000_000_000,
                stalled: AtomicBool::new(false),
                allocations: Mutex::new(Ledger::new(32 << 20)),
                pipeline_robustness: false,
                pipeline_cache: std::sync::RwLock::new(vk::PipelineCache::null()),
            }));
        }
        owner
    }
    #[test]
    #[ignore = "GPU resource test: explicit lavapipe ICD and validation, --test-threads=1"]
    fn sampled_depth_crop_scale_repeat_and_source_preservation() {
        use crate::{
            frame_image::{self, Region},
            sampled_image::DepthCopy,
        };
        let owner = fixture();
        let ctx = owner.ctx.as_ref().unwrap();
        let copier = DepthCopy::new(ctx).unwrap();
        for format in [vk::Format::D32_SFLOAT, vk::Format::D24_UNORM_S8_UINT, vk::Format::D32_SFLOAT_S8_UINT] {
            let size = [23, 19];
            let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
            let mut source = Image {
                ctx: ctx.clone(),
                raw: vk::Image::null(),
                view: vk::ImageView::null(),
                sampler: vk::Sampler::null(),
                extent: size,
                format,
                usage,
                memory: None,
            };
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(if format == vk::Format::D32_SFLOAT {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
                })
                .level_count(1)
                .layer_count(1);
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width: size[0], height: size[1], depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage);
            // SAFETY: private lavapipe-only fixture; all uses finish/reset via
            // submit before locals drop. No product admission is weakened.
            unsafe {
                source.raw = ctx.device.create_image(&info, None).unwrap();
                let req = ctx.device.get_image_memory_requirements(source.raw);
                let ty = memory_type(&ctx.support.memory, req.memory_type_bits, MemoryKind::Staging).unwrap();
                source.memory = Some(ctx.allocate(req, ty).unwrap());
                ctx.device.bind_image_memory(source.raw, source.memory.as_ref().unwrap().raw, 0).unwrap();
                let region = Region { origin: [3, 2], size: [17, 13], ..Region::whole(source.raw, format, size) };
                let mut recording = copier.prepare(region, usage, [11, 7]).unwrap();
                let mut stage = ctx.buffer(23 * 19 * 4, MemoryKind::Staging).unwrap();
                let copy = |aspect, size: [u32; 2]| {
                    vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1))
                        .image_extent(vk::Extent3D { width: size[0], height: size[1], depth: 1 })
                };
                for frame in 0..3 {
                    // Exactly representable fractions for floats, full 24-bit
                    // gradient for D24. Different contents prove serial reuse.
                    let words: Vec<u32> = (0..23 * 19)
                        .map(|i| {
                            let n = (i * 7919 + frame * 104729) & 0xffffff;
                            if format == vk::Format::D24_UNORM_S8_UINT {
                                n
                            } else {
                                (n as f32 / 16777216.).to_bits()
                            }
                        })
                        .collect();
                    stage.mapped_mut().unwrap().copy_from_slice(bytemuck::cast_slice(&words));
                    ctx.submit(|cmd| {
                        let barrier = [vk::ImageMemoryBarrier2::default()
                            .image(source.raw)
                            .subresource_range(range)
                            .old_layout(if frame == 0 { vk::ImageLayout::UNDEFINED } else { vk::ImageLayout::GENERAL })
                            .new_layout(vk::ImageLayout::GENERAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                            .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
                        ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barrier));
                        if frame == 0 && format != vk::Format::D32_SFLOAT {
                            ctx.device.cmd_clear_depth_stencil_image(
                                cmd,
                                source.raw,
                                vk::ImageLayout::GENERAL,
                                &vk::ClearDepthStencilValue { depth: 0., stencil: 91 },
                                &[range],
                            );
                            let b = [vk::MemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
                            ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
                        }
                        ctx.device.cmd_copy_buffer_to_image(cmd, stage.raw, source.raw, vk::ImageLayout::GENERAL, &[copy(vk::ImageAspectFlags::DEPTH, size)]);
                        recording.record(cmd)?;
                        let out = recording.region();
                        frame_image::barrier(&ctx.device, cmd, out.image, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                        ctx.device.cmd_copy_image_to_buffer(
                            cmd,
                            out.image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            stage.raw,
                            &[copy(vk::ImageAspectFlags::COLOR, out.size)],
                        );
                        frame_image::barrier(&ctx.device, cmd, out.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
                        let host = [vk::MemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                        ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
                        Ok(())
                    })
                    .unwrap();
                    let output: &[f32] = bytemuck::cast_slice(stage.mapped_mut().unwrap());
                    for y in 0..7 {
                        for x in 0..11 {
                            let sx = ((x as f32 + 0.5) * 17. / 11.).floor() as usize + 3;
                            let sy = ((y as f32 + 0.5) * 13. / 7.).floor() as usize + 2;
                            let word = words[sy * 23 + sx];
                            let expected = if format == vk::Format::D24_UNORM_S8_UINT { word as f32 / 16777215. } else { f32::from_bits(word) };
                            assert!((output[y * 11 + x] - expected).abs() <= 1e-7, "{format:?}, frame {frame}, pixel {x},{y}");
                        }
                    }
                    ctx.submit(|cmd| {
                        ctx.device.cmd_copy_image_to_buffer(cmd, source.raw, vk::ImageLayout::GENERAL, stage.raw, &[copy(vk::ImageAspectFlags::DEPTH, size)]);
                        let b = [vk::MemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                        ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
                        Ok(())
                    })
                    .unwrap();
                    let read: &[u32] = bytemuck::cast_slice(stage.mapped_mut().unwrap());
                    for (actual, expected) in read.iter().zip(&words) {
                        // X8 bits of a D24 plane are unspecified.
                        let mask = if format == vk::Format::D24_UNORM_S8_UINT { 0xffffff } else { u32::MAX };
                        assert_eq!(actual & mask, expected & mask, "source depth changed");
                    }
                    if format != vk::Format::D32_SFLOAT {
                        ctx.submit(|cmd| {
                            ctx.device.cmd_copy_image_to_buffer(
                                cmd,
                                source.raw,
                                vk::ImageLayout::GENERAL,
                                stage.raw,
                                &[copy(vk::ImageAspectFlags::STENCIL, size)],
                            );
                            let b = [vk::MemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                            ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
                            Ok(())
                        })
                        .unwrap();
                        assert!(stage.mapped_mut().unwrap()[..23 * 19].iter().all(|&v| v == 91), "source stencil changed");
                    }
                }
                // Recreate a fresh view for the SAME handle and verify the old
                // recording remains usable/owned; there is no handle-keyed cache.
                let second = copier.prepare(region, usage, [11, 7]).unwrap();
                assert_eq!(second.region().size, recording.region().size);
                assert!(recording.record(vk::CommandBuffer::null()).is_err());
            }
        }
        assert_eq!(ctx.allocation_stats().live_bytes, 0);
    }
    #[test]
    #[ignore = "GPU resource test: explicit lavapipe ICD and validation, --test-threads=1"]
    fn sampled_descriptor_rebinding_retains_new_view_and_keeps_old_set_immutable() {
        use crate::{
            frame_image,
            kernel::{Binding, Kernel, Pipeline},
            sampled_image::SampledView,
        };
        let owner = fixture();
        let ctx = owner.ctx.as_ref().unwrap();
        {
            let a = Arc::new(ctx.image_with_sampling([23, 19], vk::Format::R32G32_SFLOAT, Some(Sampling::Temporal), false).unwrap());
            let b = ctx.image([23, 19], vk::Format::R32G32_SFLOAT, true, false).unwrap();
            let output = Arc::new(ctx.image([11, 7], vk::Format::R32_SFLOAT, false, true).unwrap());
            let pipeline = Pipeline::depth_copy(ctx).unwrap();
            let original = Kernel::new(
                &pipeline,
                vec![Binding::Image(a.clone(), vk::ImageLayout::GENERAL), Binding::StorageImage(output.clone(), vk::ImageLayout::GENERAL)],
            )
            .unwrap();
            let region = crate::frame_image::Region { origin: [3, 2], size: [17, 13], ..crate::frame_image::Region::whole(b.raw, b.format, b.extent) };
            // SAFETY: private images outlive both kernels; submit completes and
            // frees every referencing command buffer before any owner drops.
            unsafe {
                let view = SampledView::new(ctx, region, b.usage, Sampling::Temporal).unwrap();
                let weak = Arc::downgrade(&view);
                let rebound = original.with_sampled_view(&a, &view).unwrap();
                drop(view);
                assert!(weak.upgrade().is_some(), "descriptor must retain its view/sampler");
                let mut readback = ctx.buffer(11 * 7 * 4, MemoryKind::Staging).unwrap();
                ctx.submit(|cmd| {
                    for image in [a.as_ref(), &b, output.as_ref()] {
                        frame_image::barrier(&ctx.device, cmd, image.raw, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
                    }
                    for (image, value) in [(a.as_ref(), 2.), (&b, 4.)] {
                        ctx.device.cmd_clear_color_image(
                            cmd,
                            image.raw,
                            vk::ImageLayout::GENERAL,
                            &vk::ClearColorValue { float32: [value; 4] },
                            &[colour_range()],
                        );
                    }
                    Ok(())
                })
                .unwrap();
                // Execute the original AGAIN after the rebound set: no mutation
                // of the descriptor or old bindings is allowed by the adapter.
                for (kernel, expected) in [(&original, 2.), (&rebound, 4.), (&original, 2.)] {
                    ctx.submit(|cmd| {
                        crate::commands::transfer_to_consumers(&ctx.device, cmd);
                        kernel.record(cmd, &[11, 7, 17, 13, 3, 2], [2, 1, 1])?;
                        frame_image::barrier(&ctx.device, cmd, output.raw, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                        let copy = vk::BufferImageCopy::default()
                            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                            .image_extent(vk::Extent3D { width: 11, height: 7, depth: 1 });
                        ctx.device.cmd_copy_image_to_buffer(cmd, output.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, readback.raw, &[copy]);
                        frame_image::barrier(&ctx.device, cmd, output.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
                        let host = [vk::MemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                        ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
                        Ok(())
                    })
                    .unwrap();
                    let pixels: &[f32] = bytemuck::cast_slice(readback.mapped_mut().unwrap());
                    assert!(pixels.iter().all(|&pixel| pixel == expected));
                }
                drop(rebound);
                assert!(weak.upgrade().is_none(), "retired set must release its private view/sampler");
            }
        }
        assert_eq!(ctx.allocation_stats().live_bytes, 0);
    }
    #[test]
    #[ignore = "GPU resource test: explicit lavapipe ICD and validation, --test-threads=1"]
    fn pipeline_cache_roundtrip_replacement_and_bad_files() {
        let owner = fixture();
        let ctx = owner.ctx.as_ref().unwrap();
        let work = tempfile::Builder::new().prefix("amd-cache-test-").tempdir_in(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.tracker")).unwrap();
        let path = work.path().join("pipelines.bin");
        assert!(!ctx.load_pipeline_cache(&path).unwrap(), "missing starts fresh");
        let saved = ctx.save_pipeline_cache(&path).unwrap();
        assert!(saved >= 32);
        assert!(ctx.load_pipeline_cache(&path).unwrap(), "same device/driver cache reused");
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[16] ^= 1;
        std::fs::write(&path, &bytes).unwrap();
        assert!(!ctx.load_pipeline_cache(&path).unwrap(), "different UUID discarded");
        std::fs::write(&path, [0; 7]).unwrap();
        assert!(!ctx.load_pipeline_cache(&path).unwrap(), "truncated discarded");
        let file = std::fs::File::create(&path).unwrap();
        file.set_len((64 << 20) + 1).unwrap();
        assert!(!ctx.load_pipeline_cache(&path).unwrap(), "oversized discarded before reading");
        assert!(ctx.save_pipeline_cache(&path).unwrap() >= 32, "atomic overwrite repairs the file");
    }
    #[test]
    #[ignore = "GPU resource test: explicit lavapipe ICD and validation, --test-threads=1"]
    fn staged_copy_odd_image_and_cleanup() {
        let owner = fixture();
        let ctx = owner.ctx.as_ref().unwrap();
        let input: Vec<u8> = (0..(17 * 13 * 16)).map(|i| ((i * 31 + i / 7) & 255) as u8).collect();
        {
            let history = ctx.image_with_sampling([17, 13], vk::Format::R16G16B16A16_SFLOAT, Some(Sampling::Temporal), true).unwrap();
            assert_ne!(history.sampler(), vk::Sampler::null());
            let before = ctx.allocation_stats();
            assert!(matches!(
                ctx.image_with_sampling([17, 13], vk::Format::R32_UINT, Some(Sampling::Temporal), true),
                Err(error) if error.contains("linear sampling")
            ));
            assert_eq!(ctx.allocation_stats(), before, "unsupported linear format allocated memory");
        }
        {
            let source = ctx.buffer(input.len() as u64, MemoryKind::Staging).unwrap();
            let mut readback = ctx.buffer(input.len() as u64, MemoryKind::Staging).unwrap();
            let image = ctx.image([17, 13], vk::Format::R32G32B32A32_SFLOAT, false, false).unwrap();
            assert_eq!(image.view(), vk::ImageView::null(), "transfer-only card fixtures must not create a shader view");
            // SAFETY: fixture owns exclusive access, resources remain live and drained on each call.
            unsafe {
                ctx.upload(&source, 0, &input).unwrap();
                let mut downloaded = vec![0; input.len()];
                ctx.download(&source, 0, &mut downloaded).unwrap();
                assert_eq!(downloaded, input);
                ctx.submit(|cmd| {
                    let transition = |before, after, ss, sa, ds, da| {
                        let b = [vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(ss)
                            .src_access_mask(sa)
                            .dst_stage_mask(ds)
                            .dst_access_mask(da)
                            .old_layout(before)
                            .new_layout(after)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(image.raw)
                            .subresource_range(colour_range())];
                        ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
                    };
                    transition(
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::PipelineStageFlags2::TOP_OF_PIPE,
                        vk::AccessFlags2::empty(),
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_WRITE,
                    );
                    let r = vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                        .image_extent(vk::Extent3D { width: 17, height: 13, depth: 1 });
                    ctx.device.cmd_copy_buffer_to_image(cmd, source.raw, image.raw, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[r]);
                    transition(
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_READ,
                    );
                    ctx.device.cmd_copy_image_to_buffer(cmd, image.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, readback.raw, &[r]);
                    let b = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                        .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                    ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
                    Ok(())
                })
                .unwrap();
                assert_eq!(readback.mapped_mut().unwrap(), input);
            }
            let before = ctx.allocation_stats();
            ctx.allocations.lock().unwrap().limit = before.live_bytes;
            assert!(ctx.buffer(16, MemoryKind::Staging).unwrap_err_string().contains("limit"));
            assert_eq!(ctx.allocation_stats(), before, "rejected allocation changed accounting");
        }
        let stats = ctx.allocation_stats();
        assert_eq!(stats.live_bytes, 0);
        assert_eq!(stats.allocated, stats.freed);
        assert!(stats.peak_bytes > input.len() as u64 * 2);
    }
    #[test]
    #[ignore = "GPU resource test: explicit lavapipe ICD and validation, --test-threads=1"]
    fn frame_region_half_conversion_preserves_input_and_target_border() {
        use crate::frame_image::{self, Region};
        let owner = fixture();
        let ctx = owner.ctx.as_ref().unwrap();
        let source = ctx.image([23, 19], vk::Format::R16G16B16A16_SFLOAT, false, false).unwrap();
        let target = ctx.image([29, 21], vk::Format::R16G16B16A16_SFLOAT, false, false).unwrap();
        let internal = ctx.image([17, 13], vk::Format::R32G32B32A32_SFLOAT, false, false).unwrap();
        let source_region = Region { origin: [3, 2], size: [17, 13], ..Region::whole(source.raw, source.format, source.extent) };
        let target_region = Region { origin: [5, 4], size: [17, 13], ..Region::whole(target.raw, target.format, target.extent) };
        let private = Region::whole(internal.raw, internal.format, internal.extent);
        frame_image::validate_transfer(ctx, source_region, private, vk::Filter::NEAREST).unwrap();
        frame_image::validate_transfer(ctx, private, target_region, vk::Filter::NEAREST).unwrap();
        let words: Vec<u16> = (0..23 * 19 * 4).map(|i| half::f16::from_f32((i % 127) as f32 / 128.).to_bits()).collect();
        let mut stage = ctx.buffer((29 * 21 * 8) as u64, MemoryKind::Staging).unwrap();
        let image_copy = |size: [u32; 2]| {
            vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                .image_extent(vk::Extent3D { width: size[0], height: size[1], depth: 1 })
        };
        // SAFETY: private lavapipe images/staging, every submit is waited and
        // its recording freed. No AMD graph or cooperative shader is created.
        unsafe {
            stage.mapped_mut().unwrap()[..words.len() * 2].copy_from_slice(bytemuck::cast_slice(&words));
            ctx.submit(|cmd| {
                for image in [&source, &target, &internal] {
                    frame_image::barrier(&ctx.device, cmd, image.raw, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
                }
                ctx.device.cmd_copy_buffer_to_image(cmd, stage.raw, source.raw, vk::ImageLayout::GENERAL, &[image_copy(source.extent)]);
                ctx.device.cmd_clear_color_image(cmd, target.raw, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [-16.; 4] }, &[colour_range()]);
                frame_image::transfer(ctx, cmd, source_region, private, vk::Filter::NEAREST);
                frame_image::transfer(ctx, cmd, private, target_region, vk::Filter::NEAREST);
                frame_image::barrier(&ctx.device, cmd, target.raw, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                ctx.device.cmd_copy_image_to_buffer(cmd, target.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, stage.raw, &[image_copy(target.extent)]);
                let b = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
                Ok(())
            })
            .unwrap();
            let result: &[u16] = bytemuck::cast_slice(stage.mapped_mut().unwrap());
            for y in 0..21 {
                for x in 0..29 {
                    for c in 0..4 {
                        let expected = if (5..22).contains(&x) && (4..17).contains(&y) {
                            words[((y - 4 + 2) * 23 + x - 5 + 3) * 4 + c]
                        } else {
                            half::f16::from_f32(-16.).to_bits()
                        };
                        assert_eq!(result[(y * 29 + x) * 4 + c], expected, "target at {x},{y},{c}");
                    }
                }
            }
            ctx.submit(|cmd| {
                frame_image::barrier(&ctx.device, cmd, source.raw, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                ctx.device.cmd_copy_image_to_buffer(cmd, source.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, stage.raw, &[image_copy(source.extent)]);
                let b = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
                Ok(())
            })
            .unwrap();
            assert_eq!(&stage.mapped_mut().unwrap()[..words.len() * 2], bytemuck::cast_slice::<u16, u8>(&words), "adapter changed the input");
        }
    }
    #[test]
    #[ignore = "GPU resource test: explicit lavapipe ICD and validation, --test-threads=1"]
    fn srgb_raw_twins_preserve_encoded_values_alpha_subrects_and_target_border() {
        use crate::frame_image::{self, ColourAdapter, Region};
        let owner = fixture();
        let ctx = owner.ctx.as_ref().unwrap();
        for format in [vk::Format::R8G8B8A8_SRGB, vk::Format::B8G8R8A8_SRGB, vk::Format::A8B8G8R8_SRGB_PACK32] {
            let source = ctx.image([23, 19], format, false, false).unwrap();
            let target = ctx.image([29, 21], format, false, false).unwrap();
            let internal = ctx.image([17, 13], vk::Format::R32G32B32A32_SFLOAT, false, false).unwrap();
            let adapter = ColourAdapter::new(ctx, internal.extent, format).unwrap();
            let input = Region { origin: [3, 2], size: internal.extent, ..Region::whole(source.raw, format, source.extent) };
            let output = Region { origin: [5, 4], size: internal.extent, ..Region::whole(target.raw, format, target.extent) };
            let private = Region::whole(internal.raw, internal.format, internal.extent);
            adapter.validate(ctx, input, private, true).unwrap();
            adapter.validate(ctx, output, private, false).unwrap();
            assert!(frame_image::validate_transfer(ctx, input, private, vk::Filter::NEAREST).is_err(), "sRGB blit would decode the input");
            let bytes: Vec<u8> = (0..23 * 19 * 4).map(|i| ((i * 73 + i / 7) & 255) as u8).collect();
            let mut stage = ctx.buffer(17 * 13 * 16, MemoryKind::Staging).unwrap();
            let copy = |size: [u32; 2]| {
                vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                    .image_extent(vk::Extent3D { width: size[0], height: size[1], depth: 1 })
            };
            let host_read = |cmd| {
                let b = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                // SAFETY: called inside the fixture's open recording.
                unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b)) };
            };
            // SAFETY: private lavapipe images and coherent staging, each submit
            // is waited and its recording freed. No AMD neural shader runs.
            unsafe {
                stage.mapped_mut().unwrap()[..bytes.len()].copy_from_slice(&bytes);
                ctx.submit(|cmd| {
                    for image in [&source, &target, &internal, adapter.twin.as_ref()] {
                        frame_image::barrier(&ctx.device, cmd, image.raw, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
                    }
                    ctx.device.cmd_copy_buffer_to_image(cmd, stage.raw, source.raw, vk::ImageLayout::GENERAL, &[copy(source.extent)]);
                    // Byte sentinel, avoiding any sRGB clear conversion.
                    Ok(())
                })
                .unwrap();
                stage.mapped_mut().unwrap()[..29 * 21 * 4].fill(85);
                ctx.submit(|cmd| {
                    ctx.device.cmd_copy_buffer_to_image(cmd, stage.raw, target.raw, vk::ImageLayout::GENERAL, &[copy(target.extent)]);
                    adapter.record(ctx, cmd, input, private, true);
                    frame_image::barrier(&ctx.device, cmd, internal.raw, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                    ctx.device.cmd_copy_image_to_buffer(cmd, internal.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, stage.raw, &[copy(internal.extent)]);
                    frame_image::barrier(&ctx.device, cmd, internal.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
                    host_read(cmd);
                    Ok(())
                })
                .unwrap();
                let floats: &[f32] = bytemuck::cast_slice(stage.mapped_mut().unwrap());
                for y in 0..13 {
                    for x in 0..17 {
                        for c in 0..4 {
                            let stored_c = if format == vk::Format::B8G8R8A8_SRGB && c < 3 { 2 - c } else { c };
                            let expected = f32::from(bytes[((y + 2) * 23 + x + 3) * 4 + stored_c]) / 255.;
                            assert!((floats[(y * 17 + x) * 4 + c] - expected).abs() < 1e-7, "{format:?} decoded or swizzled {x},{y},{c}");
                        }
                    }
                }
                ctx.submit(|cmd| {
                    adapter.record(ctx, cmd, output, private, false);
                    frame_image::barrier(&ctx.device, cmd, target.raw, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                    ctx.device.cmd_copy_image_to_buffer(cmd, target.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, stage.raw, &[copy(target.extent)]);
                    host_read(cmd);
                    Ok(())
                })
                .unwrap();
                let result = stage.mapped_mut().unwrap();
                for y in 0..21 {
                    for x in 0..29 {
                        for c in 0..4 {
                            let expected = if (5..22).contains(&x) && (4..17).contains(&y) { bytes[((y - 4 + 2) * 23 + x - 5 + 3) * 4 + c] } else { 85 };
                            assert_eq!(result[(y * 29 + x) * 4 + c], expected, "{format:?} target {x},{y},{c}");
                        }
                    }
                }
                ctx.submit(|cmd| {
                    frame_image::barrier(&ctx.device, cmd, source.raw, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                    ctx.device.cmd_copy_image_to_buffer(cmd, source.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, stage.raw, &[copy(source.extent)]);
                    host_read(cmd);
                    Ok(())
                })
                .unwrap();
                assert_eq!(&stage.mapped_mut().unwrap()[..bytes.len()], &bytes, "sRGB adapter changed source bits");
            }
        }
        assert_eq!(ctx.allocation_stats().live_bytes, 0);
    }
    #[test]
    #[ignore = "GPU resource test: explicit lavapipe ICD and validation, --test-threads=1"]
    fn streamed_upload_crosses_stage_boundary_and_cleans_up() {
        let owner = fixture();
        let ctx = owner.ctx.as_ref().unwrap();
        ctx.allocations.lock().unwrap().limit = 64 << 20;
        let bytes = (16 << 20) + 4096;
        let value = |i: usize| ((i.wrapping_mul(73) ^ (i >> 3) ^ (i >> 11)) & 255) as u8;
        {
            // lavapipe's heap is host-visible; keep product admission and its
            // device-arena rejection intact, and exercise copies on staging.
            let buffer = ctx.buffer(bytes as u64, MemoryKind::Staging).unwrap();
            let mut pieces = Vec::new();
            // SAFETY: private fixture buffer, no executable recordings survive
            // submit, and the explicit ICD is lavapipe.
            unsafe {
                ctx.upload_with(&buffer, 0, bytes, |at, stage| {
                    pieces.push((at, stage.len()));
                    for (i, byte) in stage.iter_mut().enumerate() {
                        *byte = value(at + i);
                    }
                    Ok(())
                })
                .unwrap();
                assert_eq!(pieces, [(0, 16 << 20), (16 << 20, 4096)]);
                let mut readback = vec![0; bytes];
                ctx.download(&buffer, 0, &mut readback).unwrap();
                assert!(readback.iter().enumerate().all(|(i, &byte)| byte == value(i)));
                let live = ctx.allocation_stats().live_bytes;
                let error = ctx.upload_with(&buffer, 0, 4, |_, _| Err("producer failed".into())).unwrap_err();
                assert_eq!(error, "producer failed");
                assert_eq!(ctx.allocation_stats().live_bytes, live, "failed fill leaked staging memory");
                assert!(ctx.upload_with(&buffer, 3, 4, |_, _| panic!("invalid range reached fill")).is_err());
            }
        }
        let stats = ctx.allocation_stats();
        assert_eq!(stats.live_bytes, 0);
        assert_eq!(stats.allocated, stats.freed);
        assert!(stats.peak_bytes >= bytes as u64 + (16 << 20));
    }

    // Avoid a Debug requirement on Vulkan resource owners in error assertions.
    trait ErrorText {
        fn unwrap_err_string(self) -> String;
    }
    impl ErrorText for Result<Buffer, String> {
        fn unwrap_err_string(self) -> String {
            match self {
                Err(e) => e,
                Ok(_) => panic!("allocation unexpectedly succeeded"),
            }
        }
    }
}
