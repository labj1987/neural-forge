//! The native backend's GLSL MLP and image-free tensor operations, on the
//! borrowed device. Shader sources retain OpenDLSS-NR's MIT notice. Vulkan
//! ownership follows frame_passes: immutable descriptors survive every recording.
use super::{
    device::Context,
    launch_args::{Arguments, Launch},
};
use ash::vk;
use std::sync::Arc;

pub(crate) struct Programs {
    ctx: Arc<Context>,
    layout: vk::PipelineLayout,
    descriptors: vk::DescriptorSetLayout,
    pipelines: [vk::Pipeline; 3],
}

impl Programs {
    pub(crate) fn new(ctx: &Arc<Context>) -> Result<Self, String> {
        let d = &ctx.device;
        let mut owner =
            Self { ctx: ctx.clone(), layout: vk::PipelineLayout::null(), descriptors: vk::DescriptorSetLayout::null(), pipelines: [vk::Pipeline::null(); 3] };
        if ctx.launch.kind() == super::launch::Kind::Binary {
            return Ok(owner);
        }
        let bindings: Vec<_> = (0..8)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        // SAFETY: the guard owns every successfully created handle, including
        // partial construction; the schema is the original generic buffer set.
        owner.descriptors =
            unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }.map_err(|e| e.to_string())?;
        let sets = [owner.descriptors];
        let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(128)];
        // SAFETY: the descriptor layout is live and the push range matches C++.
        owner.layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&push), None) }
            .map_err(|e| e.to_string())?;
        let mlp = super::shader_assets::native_tensor("gemm_mlp").ok_or("missing native MLP shader")?;
        let ops = super::shader_assets::native_tensor("ops").ok_or("missing native tensor operations shader")?;
        let sources = [mlp, ops, ops];
        for (index, source) in sources.into_iter().enumerate() {
            let words = ash::util::read_spv(&mut std::io::Cursor::new(source)).map_err(|e| e.to_string())?;
            // SAFETY: pinned-glslang output is validated by check-shaders.
            let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }.map_err(|e| e.to_string())?;
            let (ids, data): (&[u32], &[u32]) = match index {
                0 => (&[0, 1, 2, 3, 5], &[64, 256, 64, 0, 2]),
                1 => (&[0], &[2]),
                _ => (&[0], &[4]),
            };
            let entries: Vec<_> =
                ids.iter().enumerate().map(|(at, &id)| vk::SpecializationMapEntry::default().constant_id(id).offset(at as u32 * 4).size(4)).collect();
            let specialization = vk::SpecializationInfo::default().map_entries(&entries).data(bytemuck::cast_slice(data));
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .specialization_info(&specialization);
            // SAFETY: all stage data and the guarded layout survive creation.
            let result = unsafe {
                d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().layout(owner.layout).stage(stage)], None)
            };
            // SAFETY: a pipeline retains its code, including partial results.
            unsafe { d.destroy_shader_module(module, None) };
            match result {
                Ok(pipelines) => owner.pipelines[index] = pipelines[0],
                Err((pipelines, error)) => {
                    for pipeline in pipelines {
                        // SAFETY: these partial results have not been recorded.
                        unsafe { d.destroy_pipeline(pipeline, None) };
                    }
                    return Err(error.to_string());
                }
            }
        }
        Ok(owner)
    }
}

impl Drop for Programs {
    fn drop(&mut self) {
        if self.ctx.stalled() {
            return;
        }
        // SAFETY: recordings and descriptor pools die before their programs;
        // the graph caller has drained all work, including constructor failures.
        unsafe {
            for pipeline in self.pipelines {
                self.ctx.device.destroy_pipeline(pipeline, None);
            }
            self.ctx.device.destroy_pipeline_layout(self.layout, None);
            self.ctx.device.destroy_descriptor_set_layout(self.descriptors, None);
        }
    }
}

struct Record {
    pipeline: vk::Pipeline,
    set: vk::DescriptorSet,
    push: Vec<u32>,
    grid: [u32; 3],
}
pub(crate) struct Bindings {
    ctx: Arc<Context>,
    pool: vk::DescriptorPool,
    layout: vk::PipelineLayout,
    records: Vec<Option<Record>>,
}

impl Bindings {
    /// # Safety
    /// Programs and every supplied buffer belong to ctx and survive this owner
    /// and every recording. Completion precedes destruction or rebinding.
    pub(crate) unsafe fn new(
        ctx: &Arc<Context>,
        programs: &Programs,
        launches: &[Launch],
        dummy: vk::DescriptorBufferInfo,
        bind: impl Fn(usize, &str) -> Result<vk::DescriptorBufferInfo, String>,
    ) -> Result<Self, String> {
        let count = u32::try_from(launches.len()).map_err(|_| "too many native dispatches")?;
        let mut owner = Self { ctx: ctx.clone(), pool: vk::DescriptorPool::null(), layout: programs.layout, records: Vec::new() };
        if programs.descriptors == vk::DescriptorSetLayout::null() {
            owner.records = (0..launches.len()).map(|_| None).collect();
            return Ok(owner);
        }
        let sizes =
            [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: count.checked_mul(8).ok_or("descriptor count overflow")? }];
        // SAFETY: capacity covers even a shader at every launch. The guard
        // releases the pool on any later failure; sets are immutable once built.
        owner.pool = unsafe { ctx.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(count).pool_sizes(&sizes), None) }
            .map_err(|e| e.to_string())?;
        for (index, launch) in launches.iter().enumerate() {
            let (pipeline, push, grid, mut fields): (_, _, _, Vec<(usize, &str)>) = match &launch.arguments {
                Arguments::Mlp(a) if launch.entry == "mlp_e4m3_K64_H256_N64" => (
                    0,
                    vec![a.rows, a.input_stride, a.input_column_base, a.output_stride, a.output_column_offset, launch.grid[0]],
                    launch.grid,
                    vec![(0, "pA"), (1, "pW1"), (2, "pW2"), (5, "pD")],
                ),
                Arguments::Ops(a) => {
                    let pipeline = match launch.entry.as_str() {
                        "ops_e4m3_m2" => 1,
                        "ops_e4m3_m4" => 2,
                        _ => return Err("unknown native ops mode".into()),
                    };
                    let groups = (a.count / 8).div_ceil(256);
                    let mut fields = vec![(1, "in16"), (5, "out8")];
                    if pipeline == 2 {
                        fields.extend([(3, "skip8"), (4, "aux")]);
                        if a.dual != 0 {
                            fields.push((6, "out16"));
                        }
                    }
                    (
                        pipeline,
                        vec![a.count, a.channels, a.iw, a.ih, a.ow, a.oh, a.aux_a, a.aux_b, a.dual],
                        [groups.min(65535), groups.div_ceil(65535), 1],
                        fields,
                    )
                }
                _ => {
                    owner.records.push(None);
                    continue;
                }
            };
            let layouts = [programs.descriptors];
            // SAFETY: the pool covers this set and its program layout is live.
            let set =
                unsafe { ctx.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(owner.pool).set_layouts(&layouts)) }
                    .map_err(|e| e.to_string())?[0];
            let mut buffers = [dummy; 8];
            for (at, field) in fields.drain(..) {
                buffers[at] = bind(index, field)?;
            }
            for (at, info) in buffers.iter().enumerate() {
                let payload = [*info];
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(at as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&payload);
                // SAFETY: each required resource was resolved from its tensor
                // or weight ID, never from an ambiguous aliased device address.
                unsafe { ctx.device.update_descriptor_sets(&[write], &[]) };
            }
            owner.records.push(Some(Record { pipeline: programs.pipelines[pipeline], set, push, grid }));
        }
        Ok(owner)
    }

    /// # Safety
    /// cmd is recording on this device outside a render pass and every retained
    /// descriptor operand and program survives completion. The caller orders work.
    pub(crate) unsafe fn record(&self, cmd: vk::CommandBuffer, index: usize) -> bool {
        let Some(Some(record)) = self.records.get(index) else {
            return false;
        };
        // SAFETY: construction fixed the schema, push range and dispatch shape;
        // the caller supplies external synchronization and command lifetime.
        unsafe {
            let d = &self.ctx.device;
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, record.pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[record.set], &[]);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&record.push));
            d.cmd_dispatch(cmd, record.grid[0], record.grid[1], record.grid[2]);
        }
        true
    }
}

impl Drop for Bindings {
    fn drop(&mut self) {
        if self.ctx.stalled() {
            return;
        }
        // SAFETY: graph recordings have been destroyed and execution drained.
        unsafe { self.ctx.device.destroy_descriptor_pool(self.pool, None) };
    }
}
