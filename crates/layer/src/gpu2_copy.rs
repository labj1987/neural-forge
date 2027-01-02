//! Private transfer queues and device-local bridge buffers. No graphics-context queue is added.
//! Images and their layout transitions stay on the presenting family; only buffers cross families.

use ash::vk;
use std::collections::HashMap;
use std::sync::Mutex;

static QUEUES: Mutex<Option<HashMap<vk::Device, (u32, u32)>>> = Mutex::new(None);

pub(crate) fn note(device: vk::Device, family: u32, index: u32) {
    QUEUES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get_or_insert_default().insert(device, (family, index));
}

pub(crate) fn forget(device: vk::Device) {
    if let Some(queues) = QUEUES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_mut() {
        queues.remove(&device);
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Queue {
    pub family: u32,
    pub queue: vk::Queue,
    pub lock: &'static crate::shared_queue::SharedQueue,
}

pub(crate) unsafe fn take(device: &ash::Device) -> Option<Queue> {
    let (family, index) = QUEUES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_mut()?.remove(&device.handle())?;
    // SAFETY: recorded only after successful creation with this queue request.
    let queue = unsafe { device.get_device_queue(family, index) };
    if queue == vk::Queue::null() || unsafe { crate::loader_data::initialize_queue(device.handle(), queue) }.is_err() {
        return None;
    }
    Some(Queue { family, queue, lock: crate::shared_queue::SharedQueue::new(family, index) })
}

/// Device-local bytes shared by the present and transfer families, with no queue ownership transfer.
/// Unlike Stage this memory is never mapped and never falls back to host memory.
pub(crate) struct Buffer {
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

impl Buffer {
    pub unsafe fn new(
        device: &ash::Device,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        bytes: u64,
        families: &[u32],
    ) -> ash::prelude::VkResult<Self> {
        let mut families = families.to_vec();
        families.sort_unstable();
        families.dedup();
        let mut info = vk::BufferCreateInfo::default().size(bytes).usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST);
        if families.len() > 1 {
            info = info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&families);
        }
        // SAFETY: live device/physical pair, valid buffer request; failures undo allocation.
        unsafe {
            let buffer = device.create_buffer(&info, None)?;
            let req = device.get_buffer_memory_requirements(buffer);
            let props = instance.get_physical_device_memory_properties(physical);
            let memory_type = (0..props.memory_type_count).find(|&i| {
                req.memory_type_bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            });
            let made = memory_type
                .ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)
                .and_then(|i| device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(i), None))
                .and_then(|memory| device.bind_buffer_memory(buffer, memory, 0).map(|()| memory).inspect_err(|_| device.free_memory(memory, None)));
            match made {
                Ok(memory) => Ok(Self { buffer, memory }),
                Err(e) => {
                    device.destroy_buffer(buffer, None);
                    Err(e)
                }
            }
        }
    }

    pub unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: caller drained and reset/freed every recording naming this buffer.
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// One independently fenced transfer recording per ring slot. The source fence covers a successful
/// game submit even when the following transfer submit fails; teardown must drain both submissions.
pub(crate) struct Out {
    pub queue: Queue,
    pub pool: vk::CommandPool,
    pub slots: Vec<OutSlot>,
}

pub(crate) struct OutSlot {
    pub local: Buffer,
    pub cmd: vk::CommandBuffer,
    pub ready: vk::Semaphore,
    pub source: vk::Fence,
    pub submitted: bool,
}

impl Out {
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new(
        device: &ash::Device,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        queue: Queue,
        family: u32,
        bytes: u64,
        count: usize,
    ) -> ash::prelude::VkResult<Self> {
        unsafe {
            let pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(queue.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let mut out = Self { queue, pool, slots: Vec::new() };
            let made = (|| {
                let cmds = crate::loader_data::allocate_commands(
                    device,
                    &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(count as u32),
                )?;
                for cmd in cmds {
                    let local = Buffer::new(device, instance, physical, bytes, &[family, queue.family])?;
                    let ready = match device.create_semaphore(&Default::default(), None) {
                        Ok(s) => s,
                        Err(e) => {
                            local.destroy(device);
                            return Err(e);
                        }
                    };
                    let source = match device.create_fence(&Default::default(), None) {
                        Ok(f) => f,
                        Err(e) => {
                            device.destroy_semaphore(ready, None);
                            local.destroy(device);
                            return Err(e);
                        }
                    };
                    out.slots.push(OutSlot { local, cmd, ready, source, submitted: false });
                }
                Ok(())
            })();
            if let Err(e) = made {
                out.destroy(device);
                return Err(e);
            }
            Ok(out)
        }
    }

    pub unsafe fn destroy(self, device: &ash::Device) {
        unsafe {
            device.destroy_command_pool(self.pool, None);
            for slot in self.slots {
                device.destroy_semaphore(slot.ready, None);
                device.destroy_fence(slot.source, None);
                slot.local.destroy(device);
            }
        }
    }
}
