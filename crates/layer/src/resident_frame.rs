//! Device-local finished-frame exchange. The SHM address is an identity only:
//! capture, network and composition retain the same allocation on one VkDevice.
//! Weak entries do not prolong its life. Each recording owner retains a lease
//! through completion and command-buffer retirement, just like its other buffers.
use ash::vk;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, Weak};

#[derive(Default)]
struct Exchange {
    devices: HashMap<vk::Device, Vec<u32>>,
    active: HashMap<vk::Device, bool>,
    buffers: HashMap<(vk::Device, usize, u64), Weak<Buffer>>,
    shared: HashMap<vk::Device, Shared>,
}
struct Shared {
    busy: bool,
    queue: vk::Queue,
    same_queue: bool,
    encode_allowed: bool,
    encode: bool,
}
static EXCHANGE: LazyLock<Mutex<Exchange>> = LazyLock::new(|| Mutex::new(Exchange::default()));

pub(crate) struct Buffer {
    device: ash::Device,
    allocation: crate::preupscale::native::OwnBuffer,
    pub(crate) raw: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) bytes: u64,
    ready: vk::Semaphore,
    pending: AtomicBool,
}
impl Buffer {
    pub(crate) fn semaphore(&self) -> vk::Semaphore {
        self.ready
    }
    pub(crate) fn signalled(&self) {
        self.pending.store(!same_queue(self.device.handle()), Ordering::Release);
    }
    /// The next submitted consumer takes the signal exactly once. Call only
    /// after recording succeeds, immediately before its externally synchronized
    /// queue submission. A failed submit retires the whole frame path.
    pub(crate) fn take_ready(&self) -> Option<vk::Semaphore> {
        self.pending.swap(false, Ordering::AcqRel).then_some(self.ready)
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: every holder retires its GPU work and recordings before
        // dropping its lease; the final holder therefore owns idle resources.
        unsafe {
            self.device.destroy_semaphore(self.ready, None);
            self.allocation.destroy(&self.device);
        }
    }
}

/// Called for an admitted AMD or shared-queue device. Queue families are
/// valid physical families, including capture and compute.
pub(crate) fn enable(device: vk::Device, families: Vec<u32>) {
    let mut families = families;
    families.sort_unstable();
    families.dedup();
    EXCHANGE.lock().unwrap().devices.insert(device, families);
}
pub(crate) fn enabled(device: vk::Device) -> bool {
    EXCHANGE.lock().unwrap().devices.contains_key(&device)
}
/// Shared-queue frames cannot wait for completion in the present call. One
/// request owns the worker until its recordings have completed and retired.
pub(crate) fn enable_shared(device: vk::Device, queue: vk::Queue, encode_allowed: bool) {
    EXCHANGE.lock().unwrap().shared.insert(device, Shared { busy: false, queue, same_queue: false, encode_allowed, encode: false });
}
pub(crate) fn set_present_queue(device: vk::Device, queue: vk::Queue, encode: bool) {
    let mut exchange = EXCHANGE.lock().unwrap();
    if let Some(shared) = exchange.shared.get_mut(&device) {
        shared.same_queue = shared.queue == queue;
        shared.encode = shared.encode_allowed && encode;
    }
}
pub(crate) fn same_queue(device: vk::Device) -> bool {
    EXCHANGE.lock().unwrap().shared.get(&device).is_some_and(|s| s.same_queue)
}
pub(crate) fn encode(device: vk::Device) -> bool {
    EXCHANGE.lock().unwrap().shared.get(&device).is_some_and(|s| s.encode)
}
pub(crate) fn shared(device: vk::Device) -> bool {
    EXCHANGE.lock().unwrap().shared.contains_key(&device)
}
pub(crate) fn busy(device: vk::Device) -> bool {
    EXCHANGE.lock().unwrap().shared.get(&device).is_some_and(|s| s.busy)
}
pub(crate) fn set_busy(device: vk::Device, busy: bool) {
    if let Some(pending) = EXCHANGE.lock().unwrap().shared.get_mut(&device) {
        pending.busy = busy;
    }
}
pub(crate) fn active(device: vk::Device) -> bool {
    EXCHANGE.lock().unwrap().active.get(&device).copied().unwrap_or(false)
}
/// Change only when no SHM request is pending. Old GPU compositions own their
/// leases independently, so changing a request's transport cannot free them.
pub(crate) fn set_active(device: vk::Device, active: bool) {
    EXCHANGE.lock().unwrap().active.insert(device, active);
}
/// Device teardown, after capture, worker and composition have been retired.
pub(crate) fn forget(device: vk::Device) {
    let mut exchange = EXCHANGE.lock().unwrap();
    exchange.devices.remove(&device);
    exchange.active.remove(&device);
    exchange.shared.remove(&device);
    exchange.buffers.retain(|(d, _, _), _| *d != device);
}

/// None means the device uses the normal host exchange. An enabled device
/// returns Some, including allocation failure; it must never silently use a
/// host frame after the callers have chosen the resident exchange.
pub(crate) fn acquire(
    device: &ash::Device,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    identity: *mut u8,
    bytes: u64,
) -> Option<Result<Arc<Buffer>, vk::Result>> {
    let mut exchange = EXCHANGE.lock().unwrap();
    if !exchange.active.get(&device.handle()).copied().unwrap_or(false) {
        return None;
    }
    let families = exchange.devices.get(&device.handle())?;
    let bytes = bytes.div_ceil(65536) * 65536;
    let key = (device.handle(), identity as usize, bytes);
    if let Some(buffer) = exchange.buffers.get(&key).and_then(Weak::upgrade) {
        return Some(if buffer.bytes >= bytes { Ok(buffer) } else { Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) });
    }
    // SAFETY: the caller supplies the live device and its physical device.
    let result = unsafe {
        (|| {
            let allocation = crate::preupscale::native::OwnBuffer::with_families(
                device,
                instance,
                physical,
                bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                families,
            )
            .ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            let ready = match device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) {
                Ok(s) => s,
                Err(e) => {
                    allocation.destroy(device);
                    return Err(e);
                }
            };
            Ok(Arc::new(Buffer {
                device: device.clone(),
                raw: allocation.buffer,
                memory: allocation.memory,
                allocation,
                bytes,
                ready,
                pending: AtomicBool::new(false),
            }))
        })()
    };
    if let Ok(buffer) = &result {
        exchange.buffers.retain(|_, b| b.strong_count() != 0);
        exchange.buffers.insert(key, Arc::downgrade(buffer));
    }
    Some(result)
}
