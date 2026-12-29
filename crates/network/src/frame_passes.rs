//! The accepted eight frame passes and descriptor schemas on the game device.
use super::{
    device::Context,
    frame_plan::{Descriptor, PassId},
    frame_storage::Storage,
    Frame,
};
use ash::vk;
use std::sync::Arc;

const SHADERS: &[(&str, &[u8])] = &[
    ("native_preprocess", include_bytes!("../shaders/native_preprocess.spv")),
    ("native_composite", include_bytes!("../shaders/native_composite.spv")),
    ("preupscale_encode", include_bytes!("../shaders/preupscale_encode.spv")),
    ("preupscale_exposure", include_bytes!("../shaders/preupscale_exposure.spv")),
    ("preupscale_scene_cut", include_bytes!("../shaders/preupscale_scene_cut.spv")),
    ("nr_before_seed", include_bytes!("../shaders/nr_before_seed.spv")),
    ("nr_before_rr_gain", include_bytes!("../shaders/nr_before_rr_gain.spv")),
];
struct Pass {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    descriptors: vk::DescriptorSetLayout,
    sets: [vk::DescriptorSet; 2],
}
pub struct Passes {
    ctx: Arc<Context>,
    passes: Vec<(PassId, Pass)>,
    sampler: vk::Sampler,
    pool: vk::DescriptorPool,
}
impl Passes {
    /// # Safety
    /// Storage and graph buffers belong to ctx and survive these passes and all
    /// recordings. All work completes before any of these resources are dropped.
    pub unsafe fn new(ctx: &Arc<Context>, storage: &Storage, graph: &Frame) -> Result<Self, String> {
        let mut owner = Self { ctx: ctx.clone(), passes: Vec::new(), sampler: vk::Sampler::null(), pool: vk::DescriptorPool::null() };
        let device = &ctx.device;
        let sampler = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        // SAFETY: the owner guards every created handle on subsequent failure.
        owner.sampler = unsafe { device.create_sampler(&sampler, None) }.map_err(|e| e.to_string())?;
        let sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 192 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 64 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: 8 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER, descriptor_count: 8 },
        ];
        // SAFETY: exact accepted pool schema, held until all recorded work ends.
        owner.pool = unsafe { device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(18).pool_sizes(&sizes), None) }
            .map_err(|e| e.to_string())?;
        for id in PassId::ALL {
            owner.passes.push((
                id,
                Pass {
                    pipeline: vk::Pipeline::null(),
                    layout: vk::PipelineLayout::null(),
                    descriptors: vk::DescriptorSetLayout::null(),
                    sets: [vk::DescriptorSet::null(); 2],
                },
            ));
            let pass = &mut owner.passes.last_mut().unwrap().1;
            let bindings = id
                .bindings(false)
                .iter()
                .enumerate()
                .map(|(binding, d)| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(binding as u32)
                        .descriptor_type(d.kind())
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect::<Vec<_>>();
            // SAFETY: binding descriptions remain readable throughout the call.
            pass.descriptors = unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }
                .map_err(|e| e.to_string())?;
            let layouts = [pass.descriptors];
            let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(128)];
            // SAFETY: live layout handle and the shader's accepted push range.
            pass.layout =
                unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&ranges), None) }
                    .map_err(|e| e.to_string())?;
            let source = SHADERS.iter().find(|(name, _)| *name == id.shader()).ok_or("missing frame shader")?.1;
            let words = ash::util::read_spv(&mut std::io::Cursor::new(source)).map_err(|e| e.to_string())?;
            // SAFETY: committed SPIR-V is validated by check-shaders, with an
            // exact descriptor schema and lifetime supplied by this owner.
            let shader = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }.map_err(|e| e.to_string())?;
            let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader).name(c"main");
            let one = 1u32;
            let entries = [vk::SpecializationMapEntry::default().constant_id(0).offset(0).size(4)];
            let specialization = vk::SpecializationInfo::default().map_entries(&entries).data(bytemuck::bytes_of(&one));
            if id.specialized() {
                stage = stage.specialization_info(&specialization);
            }
            // SAFETY: shader, layout, stage and specialization live for this call.
            let result = unsafe {
                device.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(pass.layout)], None)
            };
            // SAFETY: pipelines retain their compiled code; shader is no longer
            // needed, even when pipeline creation returns a partial result.
            unsafe { device.destroy_shader_module(shader, None) };
            let pipelines = match result {
                Ok(pipelines) => pipelines,
                Err((pipelines, error)) => {
                    for pipeline in pipelines {
                        unsafe { device.destroy_pipeline(pipeline, None) };
                    }
                    return Err(error.to_string());
                }
            };
            pass.pipeline = pipelines[0];
            let layouts = [pass.descriptors; 2];
            // SAFETY: pool has capacity for the two history-parity sets.
            let sets = unsafe { device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(owner.pool).set_layouts(&layouts)) }
                .map_err(|e| e.to_string())?;
            pass.sets = sets.try_into().map_err(|_| "frame descriptor count")?;
            for (parity, &set) in pass.sets.iter().enumerate() {
                for (binding, descriptor) in id.bindings(parity != 0).into_iter().enumerate() {
                    let mut write = vk::WriteDescriptorSet::default().dst_set(set).dst_binding(binding as u32).descriptor_type(descriptor.kind());
                    let mut image = [vk::DescriptorImageInfo::default()];
                    let mut buffer = [vk::DescriptorBufferInfo::default()];
                    match descriptor {
                        Descriptor::Image(id) | Descriptor::Sampled(id) => {
                            image[0] = vk::DescriptorImageInfo::default()
                                .image_view(storage.image(id).view)
                                .image_layout(vk::ImageLayout::GENERAL)
                                .sampler(if matches!(descriptor, Descriptor::Sampled(_)) { owner.sampler } else { vk::Sampler::null() });
                            write = write.image_info(&image);
                        }
                        _ => {
                            let (handle, bytes) = match descriptor {
                                Descriptor::Buffer(id) | Descriptor::Uniform(id) => {
                                    let b = storage.buffer(id);
                                    (b.raw, b.bytes)
                                }
                                Descriptor::Features => (graph.features, graph.features_bytes),
                                Descriptor::Head => (graph.head, graph.head_bytes),
                                _ => unreachable!(),
                            };
                            buffer[0] = vk::DescriptorBufferInfo::default().buffer(handle).range(bytes);
                            write = write.buffer_info(&buffer);
                        }
                    }
                    // SAFETY: schema selects the matching local payload; all
                    // referenced resources survive the descriptor sets.
                    unsafe { device.update_descriptor_sets(&[write], &[]) };
                }
            }
        }
        Ok(owner)
    }
    /// # Safety
    /// cmd is open; descriptor resources survive completion; push and grid
    /// match the selected shader, and every image has its declared layout.
    pub unsafe fn dispatch(&self, cmd: vk::CommandBuffer, id: PassId, parity: bool, push: &[u32], grid: [u32; 2]) {
        let pass = &self.passes.iter().find(|(key, _)| *key == id).expect("frame pass").1;
        // SAFETY: constructor binds the accepted complete descriptor schema;
        // the caller supplies ordering, push layout and command lifetime.
        unsafe {
            self.ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pass.pipeline);
            self.ctx.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pass.layout, 0, &[pass.sets[usize::from(parity)]], &[]);
            if !push.is_empty() {
                self.ctx.device.cmd_push_constants(cmd, pass.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(push));
            }
            self.ctx.device.cmd_dispatch(cmd, grid[0], grid[1], 1);
        }
    }
}
impl Drop for Passes {
    fn drop(&mut self) {
        if self.ctx.stalled() {
            return;
        }
        // SAFETY: constructor's contract requires all work completed. Sets
        // disappear before their resources/layouts; handles are guarded on errors.
        unsafe {
            self.ctx.device.destroy_descriptor_pool(self.pool, None);
            for (_, pass) in &self.passes {
                self.ctx.device.destroy_pipeline(pass.pipeline, None);
                self.ctx.device.destroy_pipeline_layout(pass.layout, None);
                self.ctx.device.destroy_descriptor_set_layout(pass.descriptors, None);
            }
            self.ctx.device.destroy_sampler(self.sampler, None);
        }
    }
}
