//! GPU ownership for the accepted Rust graph, adapted from peng-nrport 33463871.
//! The scheduler, transforms, launch records and arena planner remain shared;
//! Vulkan calls use the game's borrowed device and NVIDIA's NV launch interface.
use super::{
    activations, arena,
    device::{Buffer, BufferArena, Commands, Context},
    execution, execution_plan,
    geometry::Geometry,
    kernels, layout, Frame, ModelFile,
};
use ash::vk;
use std::{collections::HashMap, ffi::CString, path::Path, sync::Arc};

const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::TRANSFER_SRC.as_raw() | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);
const STAGING: u64 = 8 << 20;

pub struct Kernel {
    ctx: Arc<Context>,
    module: vk::CudaModuleNV,
    pub(crate) function: vk::CudaFunctionNV,
}
impl Kernel {
    pub(crate) fn load(ctx: &Arc<Context>, entry: &str) -> Result<Self, String> {
        let source = kernels::SOURCES.iter().find(|(name, _)| *name == entry).ok_or_else(|| format!("missing kernel {entry}"))?.1;
        let source = CString::new(source).map_err(|e| e.to_string())?;
        let name = CString::new(entry).map_err(|e| e.to_string())?;
        let mut owner = Self { ctx: ctx.clone(), module: vk::CudaModuleNV::null(), function: vk::CudaFunctionNV::null() };
        let info = vk::CudaModuleCreateInfoNV::default().data(source.as_bytes_with_nul());
        // SAFETY: NVIDIA consumes this NUL-terminated PTX module synchronously;
        // the guard destroys a created module on any following failure.
        unsafe { (ctx.cuda.create_cuda_module_nv)(ctx.device.handle(), &info, std::ptr::null(), &mut owner.module) }.result().map_err(|e| e.to_string())?;
        let info = vk::CudaFunctionCreateInfoNV::default().module(owner.module).name(&name);
        // SAFETY: module, entry name and writable output are live for the call.
        unsafe { (ctx.cuda.create_cuda_function_nv)(ctx.device.handle(), &info, std::ptr::null(), &mut owner.function) }.result().map_err(|e| e.to_string())?;
        Ok(owner)
    }
}
impl Drop for Kernel {
    fn drop(&mut self) {
        if self.ctx.stalled() {
            return;
        }
        // SAFETY: the graph owner drains work before release; each function is
        // destroyed before the module that owns its code, including failures.
        unsafe {
            if self.function != vk::CudaFunctionNV::null() {
                (self.ctx.cuda.destroy_cuda_function_nv)(self.ctx.device.handle(), self.function, std::ptr::null());
            }
            if self.module != vk::CudaModuleNV::null() {
                (self.ctx.cuda.destroy_cuda_module_nv)(self.ctx.device.handle(), self.module, std::ptr::null());
            }
        }
    }
}

/// Commands and every operand survive all submissions. Executions sharing this
/// graph serialize, and the caller drains them before resizing or dropping it.
pub struct Graph {
    commands: Vec<Commands>,
    ctx: Arc<Context>,
    kernels: Vec<Kernel>,
    functions: HashMap<String, vk::CudaFunctionNV>,
    arena: BufferArena,
    model: HashMap<String, Buffer>,
    scratch: Buffer,
    counters: Buffer,
    error: Buffer,
    dummy: Buffer,
    pub plan: execution_plan::Plan,
    pub arena_plan: arena::Arena,
    pub frame: Frame,
}
fn local(ctx: &Arc<Context>, bytes: u64) -> Result<Buffer, String> {
    ctx.buffer(bytes, USAGE, vk::MemoryPropertyFlags::DEVICE_LOCAL)
}
impl Graph {
    /// # Safety
    /// Context's device requirements are enabled. The caller retains the
    /// borrowed device and drains all work before this graph is released.
    pub unsafe fn new(ctx: &Arc<Context>, model_directory: &Path, cache_directory: &Path, extent: [u32; 2]) -> Result<Self, String> {
        let model = Arc::new(ModelFile::load(model_directory)?);
        let mut cache = super::weight_cache::Cache::new_at(model_directory, model.clone(), cache_directory)?;
        let geometry = Geometry::new(extent[0], extent[1]).ok_or("unverified neural field")?;
        let blocks = model.block_count();
        let activations = activations::plan(&geometry, blocks, ctx.sm_count)?;
        let requirements = activations
            .tensors
            .iter()
            .enumerate()
            .map(|(id, tensor)| {
                let req = ctx.requirements(tensor.bytes(), USAGE)?;
                Ok(arena::Activation {
                    id,
                    requested_bytes: tensor.bytes(),
                    required_bytes: req.size,
                    alignment: req.alignment,
                    memory_types: req.memory_type_bits,
                    lifetime: tensor.lifetime,
                    external_input: id == activations.input.0,
                    external_output: id == activations.head.0,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let arena_plan = arena::Arena::plan(&[requirements])?;
        let placements = arena_plan.placements.iter().map(|p| (p.id, p.offset, activations.tensors[p.id].bytes())).collect::<Vec<_>>();
        let arena = ctx.arena(arena_plan.bytes, arena_plan.memory_types, USAGE, &placements)?;
        let addresses = arena.buffers.iter().map(|(id, b)| (*id, b.address)).collect::<HashMap<_, _>>();
        let weights = layout::weight_plan(blocks)?;
        let aux = model.auxiliary_plan(&weights)?;
        let mut buffers = HashMap::new();
        let mut uploader = Uploader::new(ctx)?;
        for (key, size) in &weights {
            let Some(bytes) = cache.lookup(key, *size) else {
                cache.check_transforms()?;
                return Err(format!("missing transformed weight {key}"));
            };
            let buffer = local(ctx, bytes.len() as u64)?;
            uploader.upload(&buffer, bytes)?;
            buffers.insert(key.clone(), buffer);
        }
        cache.check_transforms()?;
        for (name, aux) in &aux {
            let buffer = local(ctx, aux.bytes.len() as u64)?;
            uploader.upload(&buffer, &aux.bytes)?;
            buffers.insert(name.clone(), buffer);
        }
        let model_addresses = buffers.iter().map(|(key, buffer)| (key.clone(), buffer.address)).collect();
        let dummy = local(ctx, 256)?;
        let counters = local(ctx, 96 * 6144)?;
        let error = ctx.buffer(16, USAGE, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
        uploader.upload(&dummy, &[0; 256])?;
        uploader.upload(&error, &[0; 16])?;
        let mut addresses = execution_plan::Addresses {
            activations: &addresses,
            model: &model_addresses,
            scratch: 0,
            counters: counters.address,
            error: error.address,
            dummy: dummy.address,
        };
        let scratch_bytes = execution_plan::plan(&geometry, blocks, ctx.sm_count, &aux, &addresses)?.scratch_bytes;
        let scratch = local(ctx, scratch_bytes)?;
        addresses.scratch = scratch.address;
        let plan = execution_plan::plan(&geometry, blocks, ctx.sm_count, &aux, &addresses)?;
        let mut loaded = Vec::new();
        let mut functions = HashMap::new();
        for launch in &plan.launches {
            if functions.contains_key(&launch.entry) {
                continue;
            }
            let kernel = Kernel::load(ctx, &launch.entry)?;
            functions.insert(launch.entry.clone(), kernel.function);
            loaded.push(kernel);
        }
        let buffer = |id| arena.buffers.iter().find(|(key, _)| *key == id).map(|(_, b)| b.raw).ok_or("missing external activation");
        let pixels = u64::from(geometry.full[0]) * u64::from(geometry.full[1]);
        let frame = Frame {
            field_width: geometry.full[0],
            field_height: geometry.full[1],
            features: buffer(activations.input.0)?,
            features_bytes: pixels * 64,
            head: buffer(activations.head.0)?,
            head_bytes: pixels * 16,
            blend_scale: model.blend_scale()?,
        };
        drop(uploader);
        let mut graph = Self {
            commands: Vec::new(),
            ctx: ctx.clone(),
            kernels: loaded,
            functions,
            arena,
            model: buffers,
            scratch,
            counters,
            error,
            dummy,
            plan,
            arena_plan,
            frame,
        };
        // SAFETY: every graph operand is retained here; the warmup completes
        // before secondaries are published. Timeout guards retain all resources.
        unsafe {
            ctx.submit(|cmd| {
                ctx.device.cmd_fill_buffer(cmd, frame.features, 0, vk::WHOLE_SIZE, 0);
                graph.record(cmd, true)
            })
        }?;
        for family in [ctx.queue_family(), ctx.frame_family()] {
            let commands = ctx.commands(family, vk::CommandBufferLevel::SECONDARY)?;
            let inheritance = vk::CommandBufferInheritanceInfo::default();
            // SAFETY: fresh secondary, retained pool and graph operands, no
            // render pass. The caller serializes execution across families.
            unsafe {
                ctx.device
                    .begin_command_buffer(
                        commands.raw,
                        &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE).inheritance_info(&inheritance),
                    )
                    .map_err(|e| e.to_string())?;
                graph.record(commands.raw, true)?;
                ctx.device.end_command_buffer(commands.raw).map_err(|e| e.to_string())?;
            }
            graph.commands.push(commands);
        }
        Ok(graph)
    }
    pub fn commands(&self, own_queue: bool) -> vk::CommandBuffer {
        self.commands[usize::from(!own_queue)].raw
    }
    /// # Safety
    /// cmd is recording on this device outside a render pass. No graph execution
    /// overlaps another, and every resource remains live through completion.
    pub unsafe fn record(&self, cmd: vk::CommandBuffer, secondary: bool) -> Result<(), String> {
        // SAFETY: operands and kernels are retained together; caller supplies
        // the command lifetime and external feature/head synchronization.
        unsafe { execution::record(&self.ctx.device, &self.ctx.cuda, cmd, &self.functions, self.counters.raw, &self.plan.launches, secondary) }
    }
    pub fn buffer_bytes(&self) -> u64 {
        self.arena.bytes
            + self.model.values().map(|b| b.allocated_bytes).sum::<u64>()
            + self.scratch.allocated_bytes
            + self.counters.allocated_bytes
            + self.error.allocated_bytes
            + self.dummy.allocated_bytes
    }
    pub fn kernel_count(&self) -> usize {
        self.kernels.len()
    }
}

struct Uploader {
    ctx: Arc<Context>,
    staging: Buffer,
}
impl Uploader {
    fn new(ctx: &Arc<Context>) -> Result<Self, String> {
        let staging =
            ctx.buffer(STAGING, vk::BufferUsageFlags::TRANSFER_SRC, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
        Ok(Self { ctx: ctx.clone(), staging })
    }
    fn upload(&mut self, buffer: &Buffer, bytes: &[u8]) -> Result<(), String> {
        if bytes.len() as u64 > buffer.bytes {
            return Err("weight upload exceeds buffer".into());
        }
        for (chunk, bytes) in bytes.chunks(STAGING as usize).enumerate() {
            // SAFETY: coherent staging covers STAGING bytes; the preceding
            // submit completed before reusing its mapped range.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.staging.mapped, bytes.len()) };
            // SAFETY: source/destination ranges fit and survive the bounded
            // submission, including the timeout-retention path.
            unsafe {
                self.ctx.submit(|cmd| {
                    self.ctx.device.cmd_copy_buffer(
                        cmd,
                        self.staging.raw,
                        buffer.raw,
                        &[vk::BufferCopy { src_offset: 0, dst_offset: chunk as u64 * STAGING, size: bytes.len() as u64 }],
                    );
                    self.ctx.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().memory_barriers(&[vk::MemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)]),
                    );
                    Ok(())
                })
            }?;
        }
        Ok(())
    }
}
