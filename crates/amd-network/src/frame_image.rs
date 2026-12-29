//! Transfer adapters for the decoded-colour frame boundary, following Linux
//! nr_runtime.cpp's copy/blit routes (mochizuki0323, MIT; LICENSE-MIT).
use crate::{
    device::Context,
    memory::{colour_range, Image},
};
use ash::vk;
use std::sync::Arc;

/// One colour-aspect, single-sample 2D subresource, in GENERAL on this queue.
/// `extent` is the allocation's extent; `size`/`origin` select the actual frame.
/// The caller retains the image through completion AND command-buffer reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub image: vk::Image,
    pub format: vk::Format,
    pub extent: [u32; 2],
    pub origin: [u32; 2],
    pub size: [u32; 2],
}
impl Region {
    pub fn whole(image: vk::Image, format: vk::Format, size: [u32; 2]) -> Self {
        Self { image, format, extent: size, origin: [0; 2], size }
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.image == vk::Image::null()
            || self.size.contains(&0)
            || (0..2).any(|i| self.extent[i] > i32::MAX as u32 || self.origin[i].checked_add(self.size[i]).is_none_or(|end| end > self.extent[i]))
        {
            return Err("AMD frame image has a null handle or invalid region".into());
        }
        Ok(())
    }
    fn offsets(self) -> [vk::Offset3D; 2] {
        [
            vk::Offset3D { x: self.origin[0] as i32, y: self.origin[1] as i32, z: 0 },
            vk::Offset3D { x: (self.origin[0] + self.size[0]) as i32, y: (self.origin[1] + self.size[1]) as i32, z: 1 },
        ]
    }
}

/// Formats supported by the original's explicit colour transfer routes.
pub fn colour_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::R32G32B32A32_SFLOAT
            | vk::Format::R16G16B16A16_SFLOAT
            | vk::Format::R16G16B16A16_UNORM
            | vk::Format::B10G11R11_UFLOAT_PACK32
            | vk::Format::A2B10G10R10_UNORM_PACK32
            | vk::Format::A2R10G10B10_UNORM_PACK32
            | vk::Format::R8G8B8A8_UNORM
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::A8B8G8R8_UNORM_PACK32
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::A8B8G8R8_SRGB_PACK32
            | vk::Format::E5B9G9R9_UFLOAT_PACK32
            | vk::Format::R32G32B32_SFLOAT
            | vk::Format::R16G16B16_SFLOAT
            | vk::Format::R16G16B16A16_SNORM
            | vk::Format::R16G16B16_UNORM
            | vk::Format::R16G16B16_SNORM
            | vk::Format::R8G8B8A8_SNORM
            | vk::Format::B8G8R8A8_SNORM
            | vk::Format::A8B8G8R8_SNORM_PACK32
            | vk::Format::R8G8B8_UNORM
            | vk::Format::R8G8B8_SNORM
            | vk::Format::B8G8R8_UNORM
            | vk::Format::B8G8R8_SNORM
            | vk::Format::A2R10G10B10_SNORM_PACK32
            | vk::Format::A2B10G10R10_SNORM_PACK32
            | vk::Format::R5G6B5_UNORM_PACK16
            | vk::Format::B5G6R5_UNORM_PACK16
            | vk::Format::R5G5B5A1_UNORM_PACK16
            | vk::Format::B5G5R5A1_UNORM_PACK16
            | vk::Format::A1R5G5B5_UNORM_PACK16
            | vk::Format::R4G4B4A4_UNORM_PACK16
            | vk::Format::B4G4R4A4_UNORM_PACK16
            | vk::Format::A4R4G4B4_UNORM_PACK16
            | vk::Format::A4B4G4R4_UNORM_PACK16
    )
}

/// Original post-block rounding is round-half-up of the FP32 product, before
/// the final format conversion. Vulkan's UNORM conversion alone is insufficient.
pub fn round_u8(format: vk::Format) -> bool {
    matches!(format, vk::Format::R8G8B8A8_UNORM | vk::Format::B8G8R8A8_UNORM | vk::Format::A8B8G8R8_UNORM_PACK32) || unorm_twin(format).is_some()
}
fn unorm_twin(format: vk::Format) -> Option<vk::Format> {
    match format {
        vk::Format::R8G8B8A8_SRGB => Some(vk::Format::R8G8B8A8_UNORM),
        vk::Format::B8G8R8A8_SRGB => Some(vk::Format::B8G8R8A8_UNORM),
        vk::Format::A8B8G8R8_SRGB_PACK32 => Some(vk::Format::A8B8G8R8_UNORM_PACK32),
        _ => None,
    }
}
fn copy_compatible(from: Region, to: Region) -> bool {
    from.size == to.size && (from.format == to.format || unorm_twin(from.format) == Some(to.format) || unorm_twin(to.format) == Some(from.format))
}

/// The original's private raw-UNORM twin for an sRGB frame. Created before
/// recording; begin/end allocate nothing and never apply an sRGB transfer curve.
/// The owner retains this image through completion AND command-buffer reset.
pub(crate) struct ColourAdapter {
    format: vk::Format,
    pub(crate) twin: Arc<Image>,
}
impl ColourAdapter {
    pub(crate) fn new(ctx: &Arc<Context>, size: [u32; 2], format: vk::Format) -> Result<Self, String> {
        let unorm = unorm_twin(format).ok_or("AMD raw colour adapter requires an sRGB format")?;
        let twin = Arc::new(ctx.image(size, unorm, false, false)?);
        Ok(Self { format, twin })
    }
    fn region(&self) -> Region {
        Region::whole(self.twin.raw, self.twin.format, self.twin.extent)
    }
    pub(crate) fn validate(&self, ctx: &Context, external: Region, internal: Region, input: bool) -> Result<(), String> {
        if external.format != self.format || external.size != self.twin.extent {
            return Err("AMD sRGB frame does not match its preallocated raw colour adapter".into());
        }
        let (from, to) = if input { (external, self.region()) } else { (self.region(), external) };
        validate_transfer(ctx, from, to, vk::Filter::NEAREST)?;
        let (from, to) = if input { (self.region(), internal) } else { (internal, self.region()) };
        validate_transfer(ctx, from, to, vk::Filter::NEAREST)
    }
    /// # Safety
    /// validate passed; images are live, transfer-capable and GENERAL. Caller
    /// has initialized the twin to GENERAL and orders/retains all resources.
    pub(crate) unsafe fn record(&self, ctx: &Context, cmd: vk::CommandBuffer, external: Region, internal: Region, input: bool) {
        // SAFETY: caller's preflight/ordered-image contract covers both legs.
        unsafe {
            if input {
                transfer(ctx, cmd, external, self.region(), vk::Filter::NEAREST);
                transfer(ctx, cmd, self.region(), internal, vk::Filter::NEAREST);
            } else {
                transfer(ctx, cmd, internal, self.region(), vk::Filter::NEAREST);
                transfer(ctx, cmd, self.region(), external, vk::Filter::NEAREST);
            }
        }
    }
}

/// Preflight before recording any frame commands. Integer/depth formats are
/// excluded by the caller. sRGB is restricted to exact raw-twin copies.
pub(crate) fn validate_transfer(ctx: &Context, from: Region, to: Region, filter: vk::Filter) -> Result<(), String> {
    from.validate()?;
    to.validate()?;
    if from.image == to.image {
        return Err("AMD frame transfer aliases its source and destination".into());
    }
    if copy_compatible(from, to) {
        return Ok(());
    }
    if unorm_twin(from.format).is_some() || unorm_twin(to.format).is_some() {
        return Err("AMD sRGB transfer requires a same-size raw UNORM twin copy".into());
    }
    if !ctx.support.queues[ctx.family as usize].queue_flags.contains(vk::QueueFlags::GRAPHICS) {
        return Err("AMD format conversion requires a graphics-capable queue".into());
    }
    // SAFETY: scalar queries on this context's live physical device.
    let (src, dst) = unsafe {
        (
            ctx.instance.get_physical_device_format_properties(ctx.physical, from.format),
            ctx.instance.get_physical_device_format_properties(ctx.physical, to.format),
        )
    };
    let required = vk::FormatFeatureFlags::BLIT_SRC
        | if filter == vk::Filter::LINEAR { vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR } else { vk::FormatFeatureFlags::empty() };
    if !src.optimal_tiling_features.contains(required) || !dst.optimal_tiling_features.contains(vk::FormatFeatureFlags::BLIT_DST) {
        return Err("AMD frame image format cannot use the required copy/blit route".into());
    }
    Ok(())
}

/// # Safety
/// Preflight passed; both live images have transfer usage, GENERAL layout and
/// matching declared regions/formats. No overlapping or concurrent accesses.
pub(crate) unsafe fn transfer(ctx: &Context, cmd: vk::CommandBuffer, from: Region, to: Region, filter: vk::Filter) {
    let d = &ctx.device;
    // SAFETY: caller supplies preflighted, ordered images; all barriers restore GENERAL.
    unsafe {
        barrier(d, cmd, from.image, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        barrier(d, cmd, to.image, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        if copy_compatible(from, to) {
            let region = vk::ImageCopy::default()
                .src_subresource(layers())
                .dst_subresource(layers())
                .src_offset(from.offsets()[0])
                .dst_offset(to.offsets()[0])
                .extent(vk::Extent3D { width: from.size[0], height: from.size[1], depth: 1 });
            d.cmd_copy_image(cmd, from.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, to.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
        } else {
            let blit = vk::ImageBlit::default().src_subresource(layers()).dst_subresource(layers()).src_offsets(from.offsets()).dst_offsets(to.offsets());
            d.cmd_blit_image(cmd, from.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, to.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[blit], filter);
        }
        barrier(d, cmd, from.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
        barrier(d, cmd, to.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL);
    }
}
fn layers() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1)
}
/// # Safety
/// The live colour image is ordered on this command buffer in `before` layout.
pub unsafe fn barrier(d: &ash::Device, cmd: vk::CommandBuffer, image: vk::Image, before: vk::ImageLayout, after: vk::ImageLayout) {
    let barriers = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(if before == vk::ImageLayout::UNDEFINED {
            vk::AccessFlags2::empty()
        } else {
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE
        })
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(before)
        .new_layout(after)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(colour_range())];
    // SAFETY: caller's ordered live colour image in the declared layout.
    unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barriers)) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;
    #[test]
    fn rejects_region_overflow_and_empty_images_before_recording() {
        let base = Region::whole(vk::Image::from_raw(1), vk::Format::R32G32B32A32_SFLOAT, [1921, 1081]);
        assert!(base.validate().is_ok());
        assert!(Region { image: vk::Image::null(), ..base }.validate().is_err());
        assert!(Region { size: [0, 1081], ..base }.validate().is_err());
        assert!(Region { origin: [1, 0], ..base }.validate().is_err());
        assert!(Region { origin: [u32::MAX, 0], ..base }.validate().is_err());
        assert!(Region { extent: [u32::MAX, 1081], ..base }.validate().is_err());
        assert!(Region { extent: [2048, 2048], origin: [17, 13], ..base }.validate().is_ok());
        for format in [vk::Format::D32_SFLOAT, vk::Format::R32_UINT] {
            assert!(!colour_format(format));
        }
    }
}
