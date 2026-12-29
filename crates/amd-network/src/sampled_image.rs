//! Sampled game-image views and depth extraction, following DirectSrc and
//! depth_source in DLSSNR-AMD Linux nr_runtime.cpp (mochizuki0323, MIT;
//! LICENSE-MIT). Uses its unchanged runtime_depth.comp. No handle cache or
//! frame-count retirement: the caller drains AND resets recordings explicitly.
use crate::{
    device::Context,
    frame_image::{self, Region},
    kernel::{Binding, Kernel, Pipeline},
    memory::{Image, Sampling},
};
use ash::vk;
use std::sync::Arc;

/// A fresh immutable view per external image lifetime. Owns only the view and
/// sampler, never the game's image/memory. Kernel bindings retain this owner.
pub struct SampledView {
    pub(crate) ctx: Arc<Context>,
    pub(crate) view: vk::ImageView,
    pub(crate) sampler: vk::Sampler,
    source: Region,
    sampling: Sampling,
}

pub fn depth_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::D16_UNORM
            | vk::Format::X8_D24_UNORM_PACK32
            | vk::Format::D32_SFLOAT
            | vk::Format::D16_UNORM_S8_UINT
            | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT_S8_UINT
    )
}

fn validate(source: Region, usage: vk::ImageUsageFlags) -> Result<(), String> {
    source.validate()?;
    if !usage.contains(vk::ImageUsageFlags::SAMPLED) {
        return Err("AMD sampled game image requires SAMPLED usage".into());
    }
    if !depth_format(source.format)
        && !frame_image::colour_format(source.format)
        && !matches!(source.format, vk::Format::R16_SFLOAT | vk::Format::R32_SFLOAT | vk::Format::R16G16_SFLOAT | vk::Format::R32G32_SFLOAT)
    {
        return Err("AMD sampled game image has an unsupported colour, motion or depth format".into());
    }
    Ok(())
}

impl SampledView {
    /// Setup only: creates a view and sampler, no submit/wait or image allocation.
    /// Depth/stencil uses a DEPTH-only view and nearest clamped sampler; the
    /// extraction shader uses texelFetch. Colour sampling follows the original
    /// nearest/mirrored, linear/clamped or motion-point nearest/clamped sampler.
    /// sRGB views decode as Vulkan
    /// specifies; raw sRGB colour must use the existing ColourAdapter instead.
    /// # Safety
    /// source and usage describe a live, bound, optimal-tiling 2D image on ctx,
    /// with one sample, mip and layer. The image must outlive this owner AND all
    /// kernels retaining it. All recordings using either must complete AND be
    /// reset/freed before destruction. Recreated images always need new views,
    /// even if their raw handle is recycled. Do not mutate descriptors in flight.
    pub unsafe fn new(ctx: &Arc<Context>, source: Region, usage: vk::ImageUsageFlags, sampling: Sampling) -> Result<Arc<Self>, String> {
        validate(source, usage)?;
        if ctx.stalled() {
            return Err("AMD queue stalled; sampled view creation stopped".into());
        }
        let is_depth = depth_format(source.format);
        // SAFETY: scalar query on the caller's live physical device.
        let properties = unsafe { ctx.instance.get_physical_device_format_properties(ctx.physical, source.format) };
        let linear = !is_depth && sampling == Sampling::Temporal;
        let required =
            vk::FormatFeatureFlags::SAMPLED_IMAGE | if linear { vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR } else { vk::FormatFeatureFlags::empty() };
        if !properties.optimal_tiling_features.contains(required) {
            return Err("AMD game-image format does not support the required sampling".into());
        }
        let mut owner = Self { ctx: ctx.clone(), view: vk::ImageView::null(), sampler: vk::Sampler::null(), source, sampling };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(if is_depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR })
            .level_count(1)
            .layer_count(1);
        let info = vk::ImageViewCreateInfo::default().image(source.image).view_type(vk::ImageViewType::TYPE_2D).format(source.format).subresource_range(range);
        let filter = if linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
        let address = if is_depth || sampling != Sampling::Colour { vk::SamplerAddressMode::CLAMP_TO_EDGE } else { vk::SamplerAddressMode::MIRRORED_REPEAT };
        let sampler = vk::SamplerCreateInfo::default()
            .min_filter(filter)
            .mag_filter(filter)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(address)
            .address_mode_v(address)
            .address_mode_w(address);
        // SAFETY: matching original image format/subresource; no optional sampler
        // feature. Drop cleans up the first handle if the second creation fails.
        unsafe {
            owner.view = ctx.device.create_image_view(&info, None).map_err(|e| format!("AMD sampled game view: {e}"))?;
            owner.sampler = ctx.device.create_sampler(&sampler, None).map_err(|e| format!("AMD game-image sampler: {e}"))?;
        }
        Ok(Arc::new(owner))
    }
    pub fn source(&self) -> Region {
        self.source
    }
    pub fn sampling(&self) -> Sampling {
        self.sampling
    }
}
impl Drop for SampledView {
    fn drop(&mut self) {
        if self.ctx.stalled() {
            return;
        }
        // SAFETY: new's caller retains the source and drains/resets every use.
        unsafe {
            self.ctx.device.destroy_sampler(self.sampler, None);
            self.ctx.device.destroy_image_view(self.view, None);
        }
    }
}

/// Setup-time shared scalar pipeline, usable with every network/precision.
pub struct DepthCopy {
    ctx: Arc<Context>,
    pipeline: Arc<Pipeline>,
}
impl DepthCopy {
    pub fn new(ctx: &Arc<Context>) -> Result<Self, String> {
        Ok(Self { ctx: ctx.clone(), pipeline: Pipeline::depth_copy(ctx)? })
    }
    /// Prepares immutable descriptors and a budgeted R32F output before any
    /// frame recording. This owner can then be reused serially while the source
    /// image/rectangle remains the same. A new image lifetime needs a new owner.
    /// # Safety
    /// SampledView::new's external-image and recording lifetime contract applies.
    pub unsafe fn prepare(&self, source: Region, usage: vk::ImageUsageFlags, size: [u32; 2]) -> Result<DepthRecording, String> {
        validate(source, usage)?;
        if !depth_format(source.format) {
            return Err("AMD depth extraction requires a depth-aspect format".into());
        }
        let limits = self.ctx.support.properties.limits.max_compute_work_group_count;
        if size.contains(&0) || size.iter().zip(limits).any(|(&n, limit)| n > i32::MAX as u32 || n.div_ceil(8) > limit) {
            return Err("AMD depth extraction size exceeds its dispatch limits".into());
        }
        // SAFETY: external source contract forwarded unchanged to the view owner.
        let view = unsafe { SampledView::new(&self.ctx, source, usage, Sampling::Colour) }?;
        let output = Arc::new(self.ctx.image(size, vk::Format::R32_SFLOAT, false, true)?);
        let kernel = Kernel::new(&self.pipeline, vec![Binding::SampledView(view), Binding::StorageImage(output.clone(), vk::ImageLayout::GENERAL)])?;
        Ok(DepthRecording { kernel, output, source, initialized: false })
    }
}

/// Retain through extraction AND downstream network/command-buffer retirement.
/// The extracted output can be passed as frame_owner::Depth::source; it stays
/// GENERAL and has transfer usage for the current frame owner's NEAREST route.
pub struct DepthRecording {
    // Descriptor pool must die before its output and retained source view.
    kernel: Kernel,
    output: Arc<Image>,
    source: Region,
    initialized: bool,
}
impl DepthRecording {
    pub fn region(&self) -> Region {
        Region::whole(self.output.raw, self.output.format, self.output.extent)
    }
    /// Records the original nearest texel/crop selection, allocating nothing.
    /// # Safety
    /// cmd records outside a render pass on the same queue/device. Source is
    /// GENERAL (both depth/stencil aspects), with no concurrent accesses. Prior
    /// uses of source/output are ordered before this call. Execute recordings
    /// once, in order; do not discard a begun recording or replay it. Retain self
    /// and source through completion AND reset/free of every referring command
    /// buffer, including downstream frame-owner recordings. Restore game compute
    /// state after injection. No view is looked up by a recycled image handle.
    pub unsafe fn record(&mut self, cmd: vk::CommandBuffer) -> Result<(), String> {
        if cmd == vk::CommandBuffer::null() || self.output.ctx.stalled() {
            return Err("AMD depth extraction requires a live queue and command buffer".into());
        }
        let ctx = &self.output.ctx;
        let [w, h] = self.output.extent;
        // SAFETY: preflighted resources/grid; global dependency covers source's
        // depth/stencil aspects without needing separate-depth-layout features.
        unsafe {
            let before = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
            ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&before));
            if !self.initialized {
                frame_image::barrier(&ctx.device, cmd, self.output.raw, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
            }
            self.kernel.record(
                cmd,
                &[w, h, self.source.size[0], self.source.size[1], self.source.origin[0], self.source.origin[1]],
                [w.div_ceil(8), h.div_ceil(8), 1],
            )?;
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
        }
        self.initialized = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;
    #[test]
    fn sampled_view_preflight_rejects_missing_usage_invalid_regions_and_integer_formats() {
        let source = Region { origin: [3, 2], size: [17, 13], ..Region::whole(vk::Image::from_raw(1), vk::Format::D32_SFLOAT_S8_UINT, [23, 19]) };
        assert!(validate(source, vk::ImageUsageFlags::SAMPLED).is_ok());
        assert!(validate(source, vk::ImageUsageFlags::TRANSFER_SRC).is_err());
        assert!(validate(Region { origin: [22, 0], ..source }, vk::ImageUsageFlags::SAMPLED).is_err());
        for format in [vk::Format::S8_UINT, vk::Format::R32_UINT, vk::Format::UNDEFINED] {
            assert!(validate(Region { format, ..source }, vk::ImageUsageFlags::SAMPLED).is_err());
        }
        assert!(depth_format(vk::Format::D24_UNORM_S8_UINT));
        assert!(!depth_format(vk::Format::R32_SFLOAT));
    }
}
