//! Vulkan ownership on a device borrowed from the game, through its next loader.
//! The graph never creates or destroys the application's instance or device.
use ash::vk::{self, Handle};
use std::ffi::c_void;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc,
};

pub type InitDispatchable = unsafe extern "C" fn(*mut c_void, vk::Device, *mut c_void);
pub type QueueLock = unsafe extern "C" fn(*mut c_void, i32);

/// # Safety
/// The returned table borrows the supplied live device and its next loader.
unsafe fn load_device(mut lookup: impl FnMut(&std::ffi::CStr) -> *const c_void, device: vk::Device) -> ash::Device {
    // SAFETY: the caller retains the device and next loader. Promoted aliases
    // have the identical ABI; other missing entries remain ash's guarded stubs.
    unsafe {
        ash::Device::load_with(
            |name| {
                let core = lookup(name);
                if !core.is_null() {
                    return core;
                }
                match name.to_bytes() {
                    b"vkCmdPipelineBarrier2" => lookup(c"vkCmdPipelineBarrier2KHR"),
                    b"vkCmdWriteTimestamp2" => lookup(c"vkCmdWriteTimestamp2KHR"),
                    b"vkGetBufferDeviceAddress" => lookup(c"vkGetBufferDeviceAddressKHR"),
                    _ => core,
                }
            },
            device,
        )
    }
}

pub struct Open {
    pub gipa: vk::PFN_vkGetInstanceProcAddr,
    pub instance: vk::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: vk::Device,
    pub queue_family: u32,
    pub queue_index: u32,
    pub frame_family: u32,
    pub fence_timeout_ms: u32,
    pub init_dispatchable: Option<InitDispatchable>,
    pub init_user: *mut c_void,
    pub queue_lock: Option<QueueLock>,
    pub queue_user: *mut c_void,
    pub buffer_device_address_ext: bool,
}

pub struct Context {
    pub(crate) device: ash::Device,
    pub(crate) instance: ash::Instance,
    pub(crate) physical: vk::PhysicalDevice,
    pub(crate) properties: vk::PhysicalDeviceProperties,
    pub(crate) sm_count: u32,
    pub(crate) launch: super::launch::Api,
    pub(crate) kernel_directory: std::sync::OnceLock<std::path::PathBuf>,
    memory: vk::PhysicalDeviceMemoryProperties,
    families: Vec<u32>,
    queue: vk::Queue,
    timeout: u64,
    init: Option<InitDispatchable>,
    init_user: *mut c_void,
    lock: Option<QueueLock>,
    lock_user: *mut c_void,
    bda_ext: Option<ash::ext::buffer_device_address::Device>,
    stalled: AtomicBool,
    allocated: AtomicU64,
    freed: AtomicU64,
    live_bytes: AtomicU64,
}

/// Explicit Vulkan memory allocations. Driver/module overhead is measured
/// independently with the physical device's heap budget during GPU comparisons.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocationStats {
    pub allocated: u64,
    pub freed: u64,
    pub live_bytes: u64,
}

// SAFETY: handles and loader tables are immutable; callbacks must be valid on
// every caller thread (Open's contract). Queue access takes the supplied lock.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    /// # Safety
    /// All handles belong together and outlive every resource returned by this
    /// context. gipa is the next loader, not the layer's exported trampoline.
    /// The device enabled the network's requirements. Callbacks and their user
    /// pointers remain valid on every caller thread. The queue is otherwise
    /// exclusive, or queue_lock serializes every other user of that queue.
    pub unsafe fn borrow(info: &Open) -> Result<Arc<Self>, String> {
        // SAFETY: caller supplies a live next loader and matching handles.
        let instance = unsafe {
            ash::Instance::load_with(|name| (info.gipa)(info.instance, name.as_ptr()).map_or(std::ptr::null(), |f| f as *const c_void), info.instance)
        };
        let lookup = |name: &std::ffi::CStr| {
            // SAFETY: the instance and device are borrowed under this contract.
            unsafe { instance.get_device_proc_addr(info.device, name.as_ptr()) }.map_or(std::ptr::null(), |f| f as *const c_void)
        };
        let offered = unsafe { instance.enumerate_device_extension_properties(info.physical) }.map_err(|e| e.to_string())?;
        let has = |name: &std::ffi::CStr| offered.iter().any(|e| e.extension_name_as_c_str().ok() == Some(name));
        let kind = super::launch::Kind::choose(has(c"VK_NV_cuda_kernel_launch"), has(c"VK_NVX_binary_import"))?;
        let launch = super::launch::Api::load(kind, lookup)?;
        // SAFETY: loader and logical device are the caller's live pair.
        let device = unsafe { load_device(lookup, info.device) };
        let mut sm = vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut sm);
        // SAFETY: physical belongs to instance; properties is a writable chain.
        unsafe { instance.get_physical_device_properties2(info.physical, &mut properties) };
        let properties = properties.properties;
        if sm.shader_sm_count == 0 {
            return Err("zero neural SM count".into());
        }
        // SAFETY: physical and queue index are supplied by the owner.
        let memory = unsafe { instance.get_physical_device_memory_properties(info.physical) };
        let queue = unsafe { device.get_device_queue(info.queue_family, info.queue_index) };
        let bda_ext = info.buffer_device_address_ext.then(|| ash::ext::buffer_device_address::Device::new(&instance, &device));
        let mut families = vec![info.queue_family];
        if info.frame_family != info.queue_family {
            families.push(info.frame_family);
        }
        let ctx = Arc::new(Self {
            device,
            instance,
            physical: info.physical,
            properties,
            sm_count: sm.shader_sm_count,
            launch,
            kernel_directory: std::sync::OnceLock::new(),
            memory,
            families,
            queue,
            timeout: u64::from(info.fence_timeout_ms) * 1_000_000,
            init: info.init_dispatchable,
            init_user: info.init_user,
            lock: info.queue_lock,
            lock_user: info.queue_user,
            bda_ext,
            stalled: AtomicBool::new(false),
            allocated: AtomicU64::new(0),
            freed: AtomicU64::new(0),
            live_bytes: AtomicU64::new(0),
        });
        ctx.initialize(queue.as_raw() as *mut c_void);
        Ok(ctx)
    }

    pub fn stalled(&self) -> bool {
        self.stalled.load(Ordering::Acquire)
    }
    /// Read after construction/drop has finished; concurrent allocations can
    /// otherwise produce a snapshot spanning more than one allocator operation.
    pub fn allocation_stats(&self) -> AllocationStats {
        AllocationStats {
            allocated: self.allocated.load(Ordering::Relaxed),
            freed: self.freed.load(Ordering::Relaxed),
            live_bytes: self.live_bytes.load(Ordering::Relaxed),
        }
    }
    pub(crate) fn allocated(&self, bytes: u64) {
        self.allocated.fetch_add(1, Ordering::Relaxed);
        self.live_bytes.fetch_add(bytes, Ordering::Relaxed);
    }
    pub(crate) fn freed(&self, bytes: u64) {
        self.freed.fetch_add(1, Ordering::Relaxed);
        self.live_bytes.fetch_sub(bytes, Ordering::Relaxed);
    }
    pub fn properties(&self) -> vk::PhysicalDeviceProperties {
        self.properties
    }
    pub fn physical_device(&self) -> vk::PhysicalDevice {
        self.physical
    }
    pub fn instance(&self) -> &ash::Instance {
        &self.instance
    }
    fn initialize(&self, object: *mut c_void) {
        if let Some(init) = self.init {
            // SAFETY: callback validity and loader ownership are borrow's contract.
            unsafe { init(self.init_user, self.device.handle(), object) };
        }
    }
    pub fn queue_family(&self) -> u32 {
        self.families[0]
    }
    pub fn frame_family(&self) -> u32 {
        *self.families.last().unwrap()
    }
    pub(crate) fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Result<u32, String> {
        (0..self.memory.memory_type_count)
            .find(|&i| bits & (1 << i) != 0 && self.memory.memory_types[i as usize].property_flags.contains(flags))
            .ok_or_else(|| format!("no memory type for {flags:?}"))
    }
    fn buffer_info(&self, bytes: u64, usage: vk::BufferUsageFlags) -> vk::BufferCreateInfo<'_> {
        let info = vk::BufferCreateInfo::default().size(bytes.max(16)).usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        if self.families.len() > 1 {
            info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.families)
        } else {
            info
        }
    }
    pub fn buffer(self: &Arc<Self>, bytes: u64, usage: vk::BufferUsageFlags, flags: vk::MemoryPropertyFlags) -> Result<Buffer, String> {
        let mut buffer = self.unbound(bytes, usage)?;
        // SAFETY: buffer belongs to this device; requirement query is read only.
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer.raw) };
        let mut allocate_flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(self.memory_type(req.memory_type_bits, flags)?);
        let info = if self.bda_ext.is_none() { info.push_next(&mut allocate_flags) } else { info };
        // SAFETY: flags and type match the buffer's queried requirements.
        buffer.memory = unsafe { self.device.allocate_memory(&info, None) }.map_err(|e| e.to_string())?;
        buffer.allocated_bytes = req.size;
        self.allocated(req.size);
        // SAFETY: fresh allocation covers the buffer and satisfies its alignment.
        unsafe { self.device.bind_buffer_memory(buffer.raw, buffer.memory, 0) }.map_err(|e| e.to_string())?;
        if flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            // SAFETY: host-visible allocation is mapped once for its whole range.
            buffer.mapped = unsafe { self.device.map_memory(buffer.memory, 0, req.size, vk::MemoryMapFlags::empty()) }.map_err(|e| e.to_string())?.cast();
        }
        buffer.address = self.address(buffer.raw);
        Ok(buffer)
    }
    pub(crate) fn address(&self, buffer: vk::Buffer) -> u64 {
        let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        // SAFETY: buffer is bound and was created with device-address usage.
        unsafe {
            match &self.bda_ext {
                Some(ext) => ext.get_buffer_device_address(&info),
                None => self.device.get_buffer_device_address(&info),
            }
        }
    }
    fn unbound(self: &Arc<Self>, bytes: u64, usage: vk::BufferUsageFlags) -> Result<Buffer, String> {
        // SAFETY: info borrows only this context's immutable family list.
        let raw = unsafe { self.device.create_buffer(&self.buffer_info(bytes, usage), None) }.map_err(|e| e.to_string())?;
        Ok(Buffer {
            ctx: self.clone(),
            raw,
            memory: vk::DeviceMemory::null(),
            mapped: std::ptr::null_mut(),
            bytes: bytes.max(16),
            address: 0,
            allocated_bytes: 0,
        })
    }
    pub fn requirements(self: &Arc<Self>, bytes: u64, usage: vk::BufferUsageFlags) -> Result<vk::MemoryRequirements, String> {
        let buffer = self.unbound(bytes, usage)?;
        // SAFETY: fresh buffer is live; its guard destroys it after the query.
        Ok(unsafe { self.device.get_buffer_memory_requirements(buffer.raw) })
    }
    /// Every placement must come from Arena::plan with this device's requirements.
    pub fn arena(self: &Arc<Self>, bytes: u64, types: u32, usage: vk::BufferUsageFlags, placements: &[(usize, u64, u64)]) -> Result<BufferArena, String> {
        let mut arena = BufferArena { ctx: self.clone(), buffers: Vec::new(), memory: vk::DeviceMemory::null(), bytes };
        if bytes == 0 {
            return Ok(arena);
        }
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let memory_type = self.memory_type(types, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let info = vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(memory_type);
        let info = if self.bda_ext.is_none() { info.push_next(&mut flags) } else { info };
        // SAFETY: common memory type and checked arena bounds come from the plan.
        arena.memory = unsafe { self.device.allocate_memory(&info, None) }.map_err(|e| e.to_string())?;
        self.allocated(bytes);
        for &(id, offset, size) in placements {
            let mut buffer = self.unbound(size, usage)?;
            // SAFETY: live buffer; querying before binding is required by Vulkan.
            let req = unsafe { self.device.get_buffer_memory_requirements(buffer.raw) };
            if !offset.is_multiple_of(req.alignment)
                || offset.checked_add(req.size).is_none_or(|end| end > bytes)
                || (1 << memory_type) & req.memory_type_bits == 0
            {
                return Err("invalid activation arena placement".into());
            }
            // SAFETY: offset and requirements were checked; overlapping lifetimes
            // are prohibited by the accepted arena planner and execution contract.
            unsafe { self.device.bind_buffer_memory(buffer.raw, arena.memory, offset) }.map_err(|e| e.to_string())?;
            buffer.address = self.address(buffer.raw);
            arena.buffers.push((id, buffer));
        }
        let whole = self.unbound(bytes, usage)?;
        // SAFETY: whole is a live, unbound buffer of the arena's size.
        let req = unsafe { self.device.get_buffer_memory_requirements(whole.raw) };
        if req.size > bytes || req.memory_type_bits & (1 << memory_type) == 0 {
            return Err("arena clear buffer requirements differ".into());
        }
        // SAFETY: checked requirements fit the arena allocation at offset zero.
        unsafe { self.device.bind_buffer_memory(whole.raw, arena.memory, 0) }.map_err(|e| e.to_string())?;
        // SAFETY: this fresh arena is not published or recorded elsewhere. The
        // guard retains the clear buffer and allocation if the wait times out.
        unsafe {
            self.submit(|cmd| {
                self.device.cmd_fill_buffer(cmd, whole.raw, 0, vk::WHOLE_SIZE, 0);
                Ok(())
            })
        }?;
        Ok(arena)
    }
    pub fn commands(self: &Arc<Self>, family: u32, level: vk::CommandBufferLevel) -> Result<Commands, String> {
        let mut owner = Commands { ctx: self.clone(), pool: vk::CommandPool::null(), raw: vk::CommandBuffer::null() };
        // SAFETY: family was selected by the layer; this pool is used serially.
        owner.pool =
            unsafe { self.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None) }.map_err(|e| e.to_string())?;
        // SAFETY: live pool owns this one newly allocated command buffer.
        owner.raw = unsafe {
            self.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(owner.pool).level(level).command_buffer_count(1))
        }
        .map_err(|e| e.to_string())?[0];
        self.initialize(owner.raw.as_raw() as *mut c_void);
        Ok(owner)
    }
    /// # Safety
    /// The recording references only live resources and is valid for this queue.
    /// Captured resources must remain alive after a timeout (their guards use
    /// stalled()). All other queue users obey borrow's synchronization contract.
    pub unsafe fn submit(self: &Arc<Self>, record: impl FnOnce(vk::CommandBuffer) -> Result<(), String>) -> Result<(), String> {
        if self.stalled() {
            return Err("the network's queue stalled earlier; it takes no more work".into());
        }
        let commands = self.commands(self.queue_family(), vk::CommandBufferLevel::PRIMARY)?;
        // SAFETY: fresh primary, no render pass, synchronous recording closure.
        unsafe { self.device.begin_command_buffer(commands.raw, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }
            .map_err(|e| e.to_string())?;
        record(commands.raw)?;
        // SAFETY: closure left the valid command buffer recording.
        unsafe { self.device.end_command_buffer(commands.raw) }.map_err(|e| e.to_string())?;
        // SAFETY: a fresh unsignalled fence belongs to this device.
        let fence = unsafe { self.device.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(|e| e.to_string())?;
        let buffers = [commands.raw];
        if let Some(lock) = self.lock {
            // SAFETY: callback validity is borrow's contract.
            unsafe { lock(self.lock_user, 1) };
        }
        // SAFETY: queue is locked, primary is executable, fence is unsignalled.
        let result = unsafe { self.device.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&buffers)], fence) };
        if let Some(lock) = self.lock {
            // SAFETY: release the same callback lock on success and failure.
            unsafe { lock(self.lock_user, 0) };
        }
        let result = result.and_then(|()| {
            // SAFETY: this submission alone owns the fence; waiting never touches
            // the shared queue or resources still written by the application.
            unsafe { self.device.wait_for_fences(&[fence], true, self.timeout) }
        });
        if result.is_err() {
            self.stalled.store(true, Ordering::Release);
        }
        if !self.stalled() {
            // SAFETY: the fence signalled; no pending submission references it.
            unsafe { self.device.destroy_fence(fence, None) };
        }
        result.map_err(|e| format!("network queue submit/wait: {e:?}"))
    }
}

pub struct Buffer {
    ctx: Arc<Context>,
    pub(crate) raw: vk::Buffer,
    memory: vk::DeviceMemory,
    pub(crate) mapped: *mut u8,
    pub(crate) bytes: u64,
    pub(crate) address: u64,
    pub(crate) allocated_bytes: u64,
}
// SAFETY: only the graph's serialized owner accesses mapped memory. Buffer
// allocation and destruction may run on any thread of the borrowed device.
unsafe impl Send for Buffer {}
impl Drop for Buffer {
    fn drop(&mut self) {
        if self.ctx.stalled() {
            return;
        }
        // SAFETY: owner drains all commands before drop. Aliased arena buffers
        // own no memory; the arena destroys all of them before its allocation.
        unsafe {
            if !self.mapped.is_null() {
                self.ctx.device.unmap_memory(self.memory);
            }
            self.ctx.device.destroy_buffer(self.raw, None);
            if self.memory != vk::DeviceMemory::null() {
                self.ctx.device.free_memory(self.memory, None);
                self.ctx.freed(self.allocated_bytes);
            }
        }
    }
}
pub struct BufferArena {
    ctx: Arc<Context>,
    pub(crate) buffers: Vec<(usize, Buffer)>,
    memory: vk::DeviceMemory,
    pub bytes: u64,
}
impl Drop for BufferArena {
    fn drop(&mut self) {
        self.buffers.clear();
        if !self.ctx.stalled() && self.memory != vk::DeviceMemory::null() {
            // SAFETY: all bound buffers were destroyed first; work is drained.
            unsafe { self.ctx.device.free_memory(self.memory, None) };
            self.ctx.freed(self.bytes);
        }
    }
}
pub struct Commands {
    ctx: Arc<Context>,
    pool: vk::CommandPool,
    pub(crate) raw: vk::CommandBuffer,
}
impl Drop for Commands {
    fn drop(&mut self) {
        if !self.ctx.stalled() {
            // SAFETY: command recording owner drains before release; on a
            // timeout every related handle is retained for device destruction.
            unsafe { self.ctx.device.destroy_command_pool(self.pool, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    static BARRIERS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static TIMESTAMPS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    unsafe extern "system" fn barrier(_: vk::CommandBuffer, _: *const vk::DependencyInfo<'_>) {
        BARRIERS.fetch_add(1, Ordering::Relaxed);
    }
    unsafe extern "system" fn address(_: vk::Device, _: *const vk::BufferDeviceAddressInfo<'_>) -> u64 {
        0x4000
    }
    unsafe extern "system" fn timestamp(_: vk::CommandBuffer, _: vk::PipelineStageFlags2, _: vk::QueryPool, _: u32) {
        TIMESTAMPS.fetch_add(1, Ordering::Relaxed);
    }

    #[test]
    fn a_loader_exporting_only_promoted_khr_names_remains_callable() {
        let lookup = |name: &std::ffi::CStr| match name.to_bytes() {
            b"vkCmdPipelineBarrier2KHR" => barrier as vk::PFN_vkCmdPipelineBarrier2 as *const c_void,
            b"vkGetBufferDeviceAddressKHR" => address as vk::PFN_vkGetBufferDeviceAddress as *const c_void,
            b"vkCmdWriteTimestamp2KHR" => timestamp as vk::PFN_vkCmdWriteTimestamp2 as *const c_void,
            _ => std::ptr::null(),
        };
        // SAFETY: this CPU-only table contains the three stand-ins above. Null
        // handles never reach Vulkan or a driver, and no other entry is called.
        unsafe {
            let device = load_device(lookup, vk::Device::null());
            let before = BARRIERS.load(Ordering::Relaxed);
            device.cmd_pipeline_barrier2(vk::CommandBuffer::null(), &vk::DependencyInfo::default());
            assert_eq!(BARRIERS.load(Ordering::Relaxed), before + 1);
            assert_eq!(device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default()), 0x4000);
            let before = TIMESTAMPS.load(Ordering::Relaxed);
            device.cmd_write_timestamp2(vk::CommandBuffer::null(), vk::PipelineStageFlags2::BOTTOM_OF_PIPE, vk::QueryPool::null(), 0);
            assert_eq!(TIMESTAMPS.load(Ordering::Relaxed), before + 1);
        }
    }
}
