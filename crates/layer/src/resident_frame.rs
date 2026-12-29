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
    stalled: AtomicBool,
}
impl Buffer {
    pub(crate) fn semaphore(&self) -> vk::Semaphore {
        self.ready
    }
    pub(crate) fn signalled(&self, pending: bool) {
        self.pending.store(pending, Ordering::Release);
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
        if self.stalled.load(Ordering::Acquire) {
            return;
        }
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
/// Completion could not be proved. Every outstanding lease keeps its Vulkan
/// handles until the driver tears down the device, even after the weak map is removed.
pub(crate) fn retain_stalled(device: vk::Device) {
    let exchange = EXCHANGE.lock().unwrap();
    for ((d, _, _), buffer) in &exchange.buffers {
        if *d == device {
            if let Some(buffer) = buffer.upgrade() {
                buffer.stalled.store(true, Ordering::Release);
            }
        }
    }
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
                stalled: AtomicBool::new(false),
            }))
        })()
    };
    if let Ok(buffer) = &result {
        exchange.buffers.retain(|_, b| b.strong_count() != 0);
        exchange.buffers.insert(key, Arc::downgrade(buffer));
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;
    thread_local! { static DESTROYED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
    unsafe extern "system" fn semaphore(_: vk::Device, _: vk::Semaphore, _: *const vk::AllocationCallbacks<'_>) {
        DESTROYED.with(|n| n.set(n.get() + 1));
    }
    unsafe extern "system" fn buffer(_: vk::Device, _: vk::Buffer, _: *const vk::AllocationCallbacks<'_>) {
        DESTROYED.with(|n| n.set(n.get() + 1));
    }
    unsafe extern "system" fn memory(_: vk::Device, _: vk::DeviceMemory, _: *const vk::AllocationCallbacks<'_>) {
        DESTROYED.with(|n| n.set(n.get() + 1));
    }
    fn lease(handle: vk::Device) -> Arc<Buffer> {
        // Mock dispatch only; no command buffer records stand-in handles.
        let device = unsafe {
            ash::Device::load_with(
                |n| match n.to_bytes() {
                    b"vkDestroySemaphore" => semaphore as *const () as *const _,
                    b"vkDestroyBuffer" => buffer as *const () as *const _,
                    b"vkFreeMemory" => memory as *const () as *const _,
                    _ => std::ptr::null(),
                },
                handle,
            )
        };
        Arc::new(Buffer {
            device: device.clone(),
            allocation: crate::preupscale::native::OwnBuffer { buffer: vk::Buffer::from_raw(1), memory: vk::DeviceMemory::from_raw(2) },
            raw: vk::Buffer::from_raw(1),
            memory: vk::DeviceMemory::from_raw(2),
            bytes: 65536,
            ready: vk::Semaphore::from_raw(3),
            pending: AtomicBool::new(false),
            stalled: AtomicBool::new(false),
        })
    }

    #[test]
    fn stalled_leases_keep_handles_after_the_exchange_and_last_owner_go_away() {
        DESTROYED.with(|n| n.set(0));
        let b = lease(vk::Device::from_raw(0xf001));
        let device = b.device.clone();
        EXCHANGE.lock().unwrap().buffers.insert((device.handle(), 1, b.bytes), Arc::downgrade(&b));
        let other_owner = b.clone();
        retain_stalled(device.handle());
        forget(device.handle());
        drop(b);
        drop(other_owner);
        assert_eq!(DESTROYED.with(std::cell::Cell::get), 0, "unproved completion retains all three Vulkan handles");
        drop(lease(device.handle()));
        assert_eq!(DESTROYED.with(std::cell::Cell::get), 3, "normal completion still releases all handles");
    }

    #[test]
    fn submission_signal_decision_survives_a_present_queue_change() {
        let device = vk::Device::from_raw(0xf002);
        let queue = vk::Queue::from_raw(1);
        enable_shared(device, queue, false);
        set_present_queue(device, queue, false);
        let signal = !same_queue(device);
        set_present_queue(device, vk::Queue::from_raw(2), false);
        let buffer = lease(device);
        buffer.signalled(signal);
        assert_eq!(buffer.take_ready(), None);
        let signal = !same_queue(device);
        set_present_queue(device, queue, false);
        buffer.signalled(signal);
        assert_eq!(buffer.take_ready(), Some(buffer.semaphore()));
        assert_eq!(buffer.take_ready(), None);
        forget(device);
    }
}
