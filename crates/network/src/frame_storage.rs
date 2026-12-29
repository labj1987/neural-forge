//! Accepted frame allocation plan, using the borrowed game device's owners.
use super::{
    device::{Buffer, Context},
    frame_plan::{self, BufferId, ImageId},
};
use ash::vk;
use std::sync::Arc;

pub struct Image {
    ctx: Arc<Context>,
    pub(crate) raw: vk::Image,
    pub(crate) view: vk::ImageView,
    memory: vk::DeviceMemory,
    bytes: u64,
}
impl Image {
    fn new(ctx: &Arc<Context>, info: &vk::ImageCreateInfo<'_>) -> Result<Self, String> {
        let mut owner = Self { ctx: ctx.clone(), raw: vk::Image::null(), view: vk::ImageView::null(), memory: vk::DeviceMemory::null(), bytes: 0 };
        // SAFETY: the accepted frame plan describes a fresh optimal image, owned
        // by this guard from creation through every constructor failure.
        owner.raw = unsafe { ctx.device.create_image(info, None) }.map_err(|e| e.to_string())?;
        // SAFETY: image belongs to this device and is still unbound.
        let req = unsafe { ctx.device.get_image_memory_requirements(owner.raw) };
        let ty = ctx.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let allocate = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
        // SAFETY: queried size and memory type satisfy this image's requirements.
        owner.memory = unsafe { ctx.device.allocate_memory(&allocate, None) }.map_err(|e| e.to_string())?;
        owner.bytes = req.size;
        ctx.allocated(req.size);
        // SAFETY: the dedicated allocation covers this image at offset zero.
        unsafe { ctx.device.bind_image_memory(owner.raw, owner.memory, 0) }.map_err(|e| e.to_string())?;
        let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        let view = vk::ImageViewCreateInfo::default().image(owner.raw).view_type(vk::ImageViewType::TYPE_2D).format(info.format).subresource_range(range);
        // SAFETY: image and its one colour subresource are live and owned here.
        owner.view = unsafe { ctx.device.create_image_view(&view, None) }.map_err(|e| e.to_string())?;
        Ok(owner)
    }
}
impl Drop for Image {
    fn drop(&mut self) {
        if self.ctx.stalled() {
            return;
        }
        // SAFETY: frame owner drains work before release; views precede images
        // and allocations, including partial-constructor cleanup.
        unsafe {
            self.ctx.device.destroy_image_view(self.view, None);
            self.ctx.device.destroy_image(self.raw, None);
            if self.memory != vk::DeviceMemory::null() {
                self.ctx.device.free_memory(self.memory, None);
                self.ctx.freed(self.bytes);
            }
        }
    }
}
pub struct Storage {
    images: Vec<(ImageId, Image)>,
    buffers: Vec<(BufferId, Buffer)>,
    pub plan: frame_plan::Plan,
    allocation_bytes: u64,
}
impl Storage {
    pub fn new(ctx: &Arc<Context>, width: u32, height: u32) -> Result<Self, String> {
        let plan = frame_plan::Plan::new(width, height)?;
        let mut storage = Self { images: Vec::new(), buffers: Vec::new(), plan, allocation_bytes: 0 };
        for description in &storage.plan.images {
            let image = Image::new(ctx, &description.info())?;
            storage.allocation_bytes += image.bytes;
            storage.images.push((description.id, image));
        }
        for description in &storage.plan.buffers {
            let info = description.info();
            let buffer = ctx.buffer(info.size, info.usage, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            storage.allocation_bytes += buffer.allocated_bytes;
            storage.buffers.push((description.id, buffer));
        }
        Ok(storage)
    }
    pub fn image(&self, id: ImageId) -> &Image {
        &self.images.iter().find(|(key, _)| *key == id).expect("frame image").1
    }
    pub fn buffer(&self, id: BufferId) -> &Buffer {
        &self.buffers.iter().find(|(key, _)| *key == id).expect("frame buffer").1
    }
    pub fn allocation_bytes(&self) -> u64 {
        self.allocation_bytes
    }
}
