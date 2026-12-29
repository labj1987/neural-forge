//! Immutable wave32 pipelines and descriptor sets. Port of nrvk::Kernel's
//! RDNA 4 path; no Windows binary rewriting or RDNA 3 pipelines.
use crate::{
    device::Context,
    memory::{Buffer, Image},
    Model,
};
use ash::vk;
use std::sync::Arc;
mod embedded {
    include!(concat!(env!("OUT_DIR"), "/spirv.rs"));
}

pub fn module(model: Model, name: &str) -> Result<&'static [u8], String> {
    let set = match model {
        Model::Full | Model::Small => "base",
        Model::FullOptimized => "full-optimized",
        Model::SmallOptimized => "small-optimized",
    };
    let key = format!("{set}/{name}");
    embedded::MODULES.binary_search_by_key(&key.as_str(), |(n, _)| *n).map(|i| embedded::MODULES[i].1).map_err(|_| format!("AMD shader is not embedded: {key}"))
}
fn words(bytes: &[u8]) -> Result<Vec<u32>, String> {
    if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
        return Err("invalid AMD SPIR-V size".into());
    }
    ash::util::read_spv(&mut std::io::Cursor::new(bytes)).map_err(|e| format!("invalid AMD SPIR-V: {e}"))
}
pub struct Pipeline {
    ctx: Arc<Context>,
    raw: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    types: Vec<vk::DescriptorType>,
    push_bytes: u32,
}
impl Pipeline {
    /// # Safety
    /// code is a validated compute module for this admitted device. The
    /// descriptors and push range cover its interface, with wave32-compatible
    /// local size. Use module() for this crate's committed checked shaders.
    pub unsafe fn new(ctx: &Arc<Context>, code: &[u8], types: &[vk::DescriptorType], push_bytes: u32) -> Result<Arc<Self>, String> {
        // SAFETY: forward the public module/interface contract, with wave32.
        unsafe { Self::create(ctx, code, types, push_bytes, true) }
    }
    /// The original scalar depth adapter has no subgroup operations. Keeping
    /// its pipeline independent of wave32 also permits validation on lavapipe.
    pub(crate) fn depth_copy(ctx: &Arc<Context>) -> Result<Arc<Self>, String> {
        let code = module(Model::Full, "runtime/runtime_depth.spv")?;
        // SAFETY: committed original shader, exact two-image/24-byte interface.
        unsafe { Self::create(ctx, code, &[vk::DescriptorType::COMBINED_IMAGE_SAMPLER, vk::DescriptorType::STORAGE_IMAGE], 24, false) }
    }
    unsafe fn create(ctx: &Arc<Context>, code: &[u8], types: &[vk::DescriptorType], push_bytes: u32, wave32: bool) -> Result<Arc<Self>, String> {
        if ctx.stalled() {
            return Err("AMD queue stalled; pipeline creation stopped".into());
        }
        if types
            .iter()
            .any(|ty| !matches!(*ty, vk::DescriptorType::STORAGE_BUFFER | vk::DescriptorType::COMBINED_IMAGE_SAMPLER | vk::DescriptorType::STORAGE_IMAGE))
        {
            return Err("unsupported AMD kernel descriptor type".into());
        }
        if !push_bytes.is_multiple_of(4) || push_bytes > ctx.support.properties.limits.max_push_constants_size {
            return Err("AMD push constant range exceeds the device limit or is unaligned".into());
        }
        let code = words(code)?;
        let mut owner = Self {
            ctx: ctx.clone(),
            raw: vk::Pipeline::null(),
            layout: vk::PipelineLayout::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            types: types.to_vec(),
            push_bytes,
        };
        let bindings: Vec<_> = types
            .iter()
            .enumerate()
            .map(|(i, &ty)| {
                vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(ty).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        // SAFETY: local create-info storage survives each call; cleanup guards own every successful handle.
        unsafe {
            owner.set_layout =
                ctx.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).map_err(|e| e.to_string())?;
            let layouts = [owner.set_layout];
            let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(push_bytes)];
            owner.layout = ctx
                .device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(if push_bytes == 0 { &[] } else { &push }),
                    None,
                )
                .map_err(|e| e.to_string())?;
            let cache = ctx.pipeline_cache.read().map_err(|_| "AMD pipeline cache lock poisoned")?;
            let module = ctx.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let mut subgroup = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let stage = if wave32 { stage.push_next(&mut subgroup) } else { stage };
            let mut robustness = vk::PipelineRobustnessCreateInfoEXT::default()
                .storage_buffers(vk::PipelineRobustnessBufferBehaviorEXT::DISABLED)
                .uniform_buffers(vk::PipelineRobustnessBufferBehaviorEXT::DISABLED)
                .vertex_inputs(vk::PipelineRobustnessBufferBehaviorEXT::DISABLED)
                .images(vk::PipelineRobustnessImageBehaviorEXT::DISABLED);
            let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(owner.layout);
            let info = if ctx.pipeline_robustness { info.push_next(&mut robustness) } else { info };
            // Multiple groups may compile at once. The cache was created with
            // flags=0 (Vulkan internally synchronizes access). A read lock
            // excludes replacement/save/destruction, while allowing compilation
            // on independent worker threads.
            let made = ctx.device.create_compute_pipelines(*cache, &[info], None);
            ctx.device.destroy_shader_module(module, None);
            owner.raw = match made {
                Ok(p) => p[0],
                Err((partial, error)) => {
                    for p in partial {
                        ctx.device.destroy_pipeline(p, None);
                    }
                    return Err(format!("AMD compute pipeline: {error}"));
                }
            };
        }
        Ok(Arc::new(owner))
    }
}
impl Drop for Pipeline {
    fn drop(&mut self) {
        if self.ctx.stalled() {
            return;
        }
        // SAFETY: all descriptor owners release their Arc after caller has drained recordings.
        unsafe {
            self.ctx.device.destroy_pipeline(self.raw, None);
            self.ctx.device.destroy_pipeline_layout(self.layout, None);
            self.ctx.device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}
#[derive(Clone)]
pub enum Binding {
    Buffer(Arc<Buffer>),
    Image(Arc<Image>, vk::ImageLayout),
    /// A sampled history image can also be written as storage. Both aliases
    /// retain the same image owner; the storage descriptor omits its sampler.
    StorageImage(Arc<Image>, vk::ImageLayout),
    /// Owns the view/sampler, borrows the game's image under new's contract.
    SampledView(Arc<crate::sampled_image::SampledView>),
}
impl Binding {
    pub(crate) fn ty(&self) -> vk::DescriptorType {
        match self {
            Self::Buffer(_) => vk::DescriptorType::STORAGE_BUFFER,
            Self::Image(i, _) if i.sampler != vk::Sampler::null() => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            Self::Image(_, _) => vk::DescriptorType::STORAGE_IMAGE,
            Self::StorageImage(_, _) => vk::DescriptorType::STORAGE_IMAGE,
            Self::SampledView(_) => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        }
    }
}
/// Sets are immutable once published. Retargeting creates another Kernel and
/// retains the earlier one through its recording's completion/reset.
pub struct Kernel {
    pipeline: Arc<Pipeline>,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    _bindings: Vec<Binding>,
}
impl Kernel {
    /// Rebind only the sampled image alias; old immutable sets remain live.
    pub(crate) fn with_sampled_view(&self, from: &Arc<Image>, to: &Arc<crate::sampled_image::SampledView>) -> Result<Self, String> {
        let mut replaced = false;
        let bindings = self
            ._bindings
            .iter()
            .map(|binding| match binding {
                Binding::Image(image, _) if Arc::ptr_eq(image, from) && image.sampler != vk::Sampler::null() => {
                    replaced = true;
                    Binding::SampledView(to.clone())
                }
                binding => binding.clone(),
            })
            .collect();
        if !replaced {
            return Err("AMD sampled-motion descriptor was not found".into());
        }
        Self::new(&self.pipeline, bindings)
    }
    pub fn new(pipeline: &Arc<Pipeline>, bindings: Vec<Binding>) -> Result<Self, String> {
        let types: Vec<_> = bindings.iter().map(Binding::ty).collect();
        if types != pipeline.types {
            return Err("AMD descriptor types differ from the pipeline layout".into());
        }
        for binding in &bindings {
            let context = match binding {
                Binding::Buffer(b) => &b.ctx,
                Binding::Image(i, _) | Binding::StorageImage(i, _) => &i.ctx,
                Binding::SampledView(i) => &i.ctx,
            };
            if !Arc::ptr_eq(context, &pipeline.ctx) {
                return Err("AMD descriptors belong to another context".into());
            }
            if let Binding::Buffer(b) = binding {
                if b.bytes > u64::from(pipeline.ctx.support.properties.limits.max_storage_buffer_range) {
                    return Err("AMD storage buffer exceeds maxStorageBufferRange".into());
                }
            }
            if let Binding::Image(image, layout) | Binding::StorageImage(image, layout) = binding {
                let sampled = binding.ty() == vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
                let usage = if sampled { vk::ImageUsageFlags::SAMPLED } else { vk::ImageUsageFlags::STORAGE };
                if !image.usage.contains(usage) || (*layout != vk::ImageLayout::GENERAL && (!sampled || *layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)) {
                    return Err("AMD image usage or descriptor layout is incompatible".into());
                }
            }
        }
        let mut owner = Self { pipeline: pipeline.clone(), pool: vk::DescriptorPool::null(), set: vk::DescriptorSet::null(), _bindings: bindings };
        let mut sizes: Vec<vk::DescriptorPoolSize> = Vec::new();
        for ty in &types {
            if let Some(s) = sizes.iter_mut().find(|s| s.ty == *ty) {
                s.descriptor_count += 1;
            } else {
                sizes.push(vk::DescriptorPoolSize { ty: *ty, descriptor_count: 1 });
            }
        }
        let device = &pipeline.ctx.device;
        // SAFETY: set and pool match the immutable layout; bindings retain buffers/images.
        unsafe {
            owner.pool =
                device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).map_err(|e| e.to_string())?;
            let layouts = [pipeline.set_layout];
            owner.set = device
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(owner.pool).set_layouts(&layouts))
                .map_err(|e| e.to_string())?[0];
            for (i, binding) in owner._bindings.iter().enumerate() {
                let w = vk::WriteDescriptorSet::default().dst_set(owner.set).dst_binding(i as u32).descriptor_type(types[i]);
                match binding {
                    Binding::Buffer(b) => {
                        let info = [vk::DescriptorBufferInfo::default().buffer(b.raw).range(b.bytes)];
                        device.update_descriptor_sets(&[w.buffer_info(&info)], &[]);
                    }
                    Binding::Image(im, layout) | Binding::StorageImage(im, layout) => {
                        let sampler = if types[i] == vk::DescriptorType::COMBINED_IMAGE_SAMPLER { im.sampler } else { vk::Sampler::null() };
                        let info = [vk::DescriptorImageInfo::default().sampler(sampler).image_view(im.view).image_layout(*layout)];
                        device.update_descriptor_sets(&[w.image_info(&info)], &[]);
                    }
                    Binding::SampledView(im) => {
                        let info = [vk::DescriptorImageInfo::default().sampler(im.sampler).image_view(im.view).image_layout(vk::ImageLayout::GENERAL)];
                        device.update_descriptor_sets(&[w.image_info(&info)], &[]);
                    }
                }
            }
        }
        Ok(owner)
    }
    /// # Safety
    /// cmd records outside a render pass on this device, images have their
    /// descriptor layouts and correct contents, push matches the shader ABI,
    /// all resources survive completion, and arena aliases are synchronized.
    pub unsafe fn record(&self, cmd: vk::CommandBuffer, push: &[u32], grid: [u32; 3]) -> Result<(), String> {
        if push.len() as u64 * 4 > u64::from(self.pipeline.push_bytes) {
            return Err("AMD dispatch push data exceeds its layout".into());
        }
        let limits = self.pipeline.ctx.support.properties.limits.max_compute_work_group_count;
        if grid.iter().zip(limits).any(|(&v, limit)| v == 0 || v > limit) {
            return Err("AMD dispatch grid exceeds the device limit or is zero".into());
        }
        let bytes = bytemuck::cast_slice(push);
        let device = &self.pipeline.ctx.device;
        // SAFETY: caller's recording contract; set/pipeline and push storage are retained.
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline.raw);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline.layout, 0, &[self.set], &[]);
            if !bytes.is_empty() {
                device.cmd_push_constants(cmd, self.pipeline.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
            }
            device.cmd_dispatch(cmd, grid[0], grid[1], grid[2]);
        }
        Ok(())
    }
}
impl Drop for Kernel {
    fn drop(&mut self) {
        if self.pipeline.ctx.stalled() {
            return;
        }
        // SAFETY: caller drained recordings, pipeline is kept through destruction of this set's pool.
        unsafe {
            self.pipeline.ctx.device.destroy_descriptor_pool(self.pool, None);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_manifest_shader_is_embedded() {
        let mut count = 0;
        for model in Model::ALL {
            for name in crate::pipelines::BuildPlan::new(model).unwrap().shaders.keys() {
                words(module(model, name).unwrap()).unwrap();
                count += 1;
            }
        }
        assert_eq!(count, 268); // base used by two models, plus 72/54 optimized.
    }
    #[test]
    fn invalid_modules_and_paths_are_rejected() {
        assert!(words(&[0; 20]).is_err());
        assert!(words(&[0; 19]).is_err());
        assert!(module(Model::Full, "../not-a-module.spv").is_err());
    }
}
