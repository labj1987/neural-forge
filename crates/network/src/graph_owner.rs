//! GPU ownership for the accepted Rust graph, adapted from peng-nrport 33463871.
//! The scheduler, transforms, launch records and arena planner remain shared;
//! Vulkan calls use the game's borrowed device and NVIDIA's NV launch interface.
use super::{
    arena,
    device::{Buffer, BufferArena, Commands, Context},
    execution, execution_plan, kernels, layout, Frame, ModelFile,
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

/// Weights and compiled functions survive size changes. There is no process-wide
/// Vulkan table: each owner is tied to one borrowed game device.
pub struct Weights {
    ctx: Arc<Context>,
    model: HashMap<String, Buffer>,
    auxiliary: std::collections::BTreeMap<String, super::auxiliary::Auxiliary>,
    kernels: Vec<Kernel>,
    functions: HashMap<String, vk::CudaFunctionNV>,
    blocks: u32,
    blend_scale: f32,
}
// SAFETY: these buffers are immutable after upload and are not mapped. Kernel
// handles and loader tables are immutable. Vulkan execution is serialized by the
// graph's caller; dropping the final owner requires all submissions drained.
unsafe impl Sync for Weights {}
impl Weights {
    /// # Safety
    /// ctx's borrowed device survives this owner; every graph using its weights
    /// has completed before the last owner is released.
    pub unsafe fn load(ctx: &Arc<Context>, model_directory: &Path, cache_directory: &Path) -> Result<Arc<Self>, String> {
        let model = Arc::new(ModelFile::load(model_directory)?);
        let mut cache = super::weight_cache::Cache::new_at(model_directory, model.clone(), cache_directory)?;
        let blocks = model.block_count();
        let weights = layout::weight_plan(blocks)?;
        let auxiliary = model.auxiliary_plan(&weights)?;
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
        for (name, aux) in &auxiliary {
            let buffer = local(ctx, aux.bytes.len() as u64)?;
            uploader.upload(&buffer, &aux.bytes)?;
            buffers.insert(name.clone(), buffer);
        }
        let mut kernels = Vec::new();
        let mut functions = HashMap::new();
        for &(entry, _) in kernels::SOURCES {
            let kernel = Kernel::load(ctx, entry)?;
            functions.insert(entry.to_string(), kernel.function);
            kernels.push(kernel);
        }
        Ok(Arc::new(Self { ctx: ctx.clone(), model: buffers, auxiliary, kernels, functions, blocks, blend_scale: model.blend_scale()? }))
    }
    pub fn buffer_bytes(&self) -> u64 {
        self.model.values().map(|b| b.allocated_bytes).sum()
    }
    pub fn kernel_count(&self) -> usize {
        self.kernels.len()
    }
}

struct Slot {
    commands: Vec<Commands>,
    plan: execution_plan::Plan,
    frame: Frame,
    // Input/head and unused dummy activations are independent of the shared
    // scratch arena. The external buffers must survive another slot's work.
    owned: HashMap<usize, Buffer>,
}

/// All sizes execute serially. The weights, arena, split-K scratch and counters
/// are shared once, while each size keeps its input and output. Fields release
/// recordings before their operands. Timeout guards retain pending GPU objects.
pub struct Graph {
    slots: Vec<Slot>,
    ctx: Arc<Context>,
    weights: Arc<Weights>,
    arena: BufferArena,
    scratch: Buffer,
    counters: Buffer,
    error: Buffer,
    dummy: Buffer,
    pub arena_plan: arena::Arena,
    /// The first size's frame, for callers building a single size.
    pub frame: Frame,
}
fn local(ctx: &Arc<Context>, bytes: u64) -> Result<Buffer, String> {
    ctx.buffer(bytes, USAGE, vk::MemoryPropertyFlags::DEVICE_LOCAL)
}
impl Graph {
    /// # Safety
    /// The caller retains the borrowed device and drains all work before this
    /// graph is released. Sizes sharing its operands must never overlap.
    pub unsafe fn new(ctx: &Arc<Context>, model_directory: &Path, cache_directory: &Path, extent: [u32; 2]) -> Result<Self, String> {
        // SAFETY: the borrowed-device and completion obligations are forwarded.
        let weights = unsafe { Weights::load(ctx, model_directory, cache_directory) }?;
        unsafe { Self::new_sizes(ctx, weights, &[extent]) }
    }

    /// # Safety
    /// As new; weights belong to ctx's exact logical device and must not be in
    /// use while the new graphs warm up. All sizes execute one after another.
    pub unsafe fn new_sizes(ctx: &Arc<Context>, weights: Arc<Weights>, extents: &[[u32; 2]]) -> Result<Self, String> {
        unsafe { Self::new_sizes_with_shared_activations(ctx, weights, extents, true) }
    }

    /// The original backend's shared/individual activation allocation modes.
    ///
    /// # Safety
    /// As new_sizes. Individual allocations do not permit overlapping runs:
    /// the split-K scratch and counters are still shared.
    pub unsafe fn new_sizes_with_shared_activations(ctx: &Arc<Context>, weights: Arc<Weights>, extents: &[[u32; 2]], shared: bool) -> Result<Self, String> {
        if !Arc::ptr_eq(ctx, &weights.ctx) {
            return Err("weights belong to another network device".into());
        }
        let build = super::build_plan::Plan::new(extents, weights.blocks, ctx.sm_count, |bytes| ctx.requirements(bytes, USAGE))?;
        let arena = if shared { ctx.arena(build.arena.bytes, build.arena.memory_types, USAGE, &build.placements()?)? } else { ctx.arena(0, 0, USAGE, &[])? };
        let model_addresses = weights.model.iter().map(|(key, buffer)| (key.clone(), buffer.address)).collect();
        let dummy = local(ctx, 256)?;
        let counters = local(ctx, 96 * 6144)?;
        let error = ctx.buffer(16, USAGE, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
        let mut uploader = Uploader::new(ctx)?;
        uploader.upload(&dummy, &[0; 256])?;
        uploader.upload(&error, &[0; 16])?;
        let mut bindings = Vec::new();
        let mut scratch_bytes = 0;
        for slot in &build.slots {
            let mut owned = HashMap::new();
            let mut addresses = HashMap::new();
            for (id, tensor) in slot.activations.tensors.iter().enumerate() {
                if !shared || id == slot.activations.input.0 || id == slot.activations.head.0 || tensor.lifetime.is_none() {
                    let bytes = if tensor.lifetime.is_none() { 16 } else { tensor.bytes() };
                    let buffer = local(ctx, bytes)?;
                    addresses.insert(id, buffer.address);
                    owned.insert(id, buffer);
                } else {
                    let buffer = arena.buffers.iter().find(|(key, _)| *key == slot.base + id).ok_or("missing shared activation")?;
                    addresses.insert(id, buffer.1.address);
                }
            }
            let operands = execution_plan::Addresses {
                activations: &addresses,
                model: &model_addresses,
                scratch: 0,
                counters: counters.address,
                error: error.address,
                dummy: dummy.address,
            };
            scratch_bytes = scratch_bytes.max(execution_plan::plan(&slot.geometry, weights.blocks, ctx.sm_count, &weights.auxiliary, &operands)?.scratch_bytes);
            bindings.push((owned, addresses));
        }
        let scratch = local(ctx, scratch_bytes)?;
        let mut slots = Vec::new();
        for (slot, (owned, addresses)) in build.slots.iter().zip(bindings) {
            let operands = execution_plan::Addresses {
                activations: &addresses,
                model: &model_addresses,
                scratch: scratch.address,
                counters: counters.address,
                error: error.address,
                dummy: dummy.address,
            };
            let plan = execution_plan::plan(&slot.geometry, weights.blocks, ctx.sm_count, &weights.auxiliary, &operands)?;
            let pixels = u64::from(slot.geometry.full[0]) * u64::from(slot.geometry.full[1]);
            let frame = Frame {
                field_width: slot.geometry.full[0],
                field_height: slot.geometry.full[1],
                features: owned.get(&slot.activations.input.0).ok_or("missing input features")?.raw,
                features_bytes: pixels * 64,
                head: owned.get(&slot.activations.head.0).ok_or("missing output head")?.raw,
                head_bytes: pixels * 16,
                blend_scale: weights.blend_scale,
            };
            slots.push(Slot { commands: Vec::new(), plan, frame, owned });
        }
        let frame = slots[0].frame;
        let mut graph = Self { slots, ctx: ctx.clone(), weights, arena, scratch, counters, error, dummy, arena_plan: build.arena, frame };
        if !shared {
            // SAFETY: these fresh individual allocations are not published.
            // Initialize padding exactly as the shared arena's clear does.
            unsafe {
                ctx.submit(|cmd| {
                    for buffer in graph.slots.iter().flat_map(|slot| slot.owned.values()) {
                        ctx.device.cmd_fill_buffer(cmd, buffer.raw, 0, vk::WHOLE_SIZE, 0);
                    }
                    Ok(())
                })
            }?;
        }
        // Warm-ups finish before recordings become visible. Every size starts
        // from zero features, and every recording resets its shared counters.
        for slot in 0..graph.slots.len() {
            unsafe {
                ctx.submit(|cmd| {
                    ctx.device.cmd_fill_buffer(cmd, graph.slots[slot].frame.features, 0, vk::WHOLE_SIZE, 0);
                    graph.record_at(slot, cmd, true)
                })
            }?;
            for family in [ctx.queue_family(), ctx.frame_family()] {
                let commands = ctx.commands(family, vk::CommandBufferLevel::SECONDARY)?;
                let inheritance = vk::CommandBufferInheritanceInfo::default();
                // SAFETY: fresh secondary, retained pool/operands, no render
                // pass. The caller serializes execution across queue families.
                unsafe {
                    ctx.device
                        .begin_command_buffer(
                            commands.raw,
                            &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE).inheritance_info(&inheritance),
                        )
                        .map_err(|e| e.to_string())?;
                    graph.record_at(slot, commands.raw, true)?;
                    ctx.device.end_command_buffer(commands.raw).map_err(|e| e.to_string())?;
                }
                graph.slots[slot].commands.push(commands);
            }
        }
        Ok(graph)
    }
    pub fn frame_at(&self, slot: usize) -> Option<Frame> {
        self.slots.get(slot).map(|s| s.frame)
    }
    pub fn commands_at(&self, slot: usize, own_queue: bool) -> vk::CommandBuffer {
        self.slots.get(slot).map_or(vk::CommandBuffer::null(), |s| s.commands[usize::from(!own_queue)].raw)
    }
    pub fn commands(&self, own_queue: bool) -> vk::CommandBuffer {
        self.commands_at(0, own_queue)
    }
    /// # Safety
    /// cmd is recording on this device outside a render pass. No graph execution
    /// overlaps another, and every operand remains live through completion.
    pub unsafe fn record_at(&self, slot: usize, cmd: vk::CommandBuffer, secondary: bool) -> Result<(), String> {
        let slot = self.slots.get(slot).ok_or("the network is not built for that size")?;
        // SAFETY: retained operands and kernels; caller supplies command lifetime
        // and external feature/head synchronization.
        unsafe { execution::record(&self.ctx.device, &self.ctx.cuda, cmd, &self.weights.functions, self.counters.raw, &slot.plan.launches, secondary) }
    }
    /// # Safety
    /// As record_at, for the first size.
    pub unsafe fn record(&self, cmd: vk::CommandBuffer, secondary: bool) -> Result<(), String> {
        unsafe { self.record_at(0, cmd, secondary) }
    }
    pub fn buffer_bytes(&self) -> u64 {
        self.arena.bytes
            + self.weights.buffer_bytes()
            + self.slots.iter().flat_map(|s| s.owned.values()).map(|b| b.allocated_bytes).sum::<u64>()
            + self.scratch.allocated_bytes
            + self.counters.allocated_bytes
            + self.error.allocated_bytes
            + self.dummy.allocated_bytes
    }
    pub fn kernel_count(&self) -> usize {
        self.weights.kernel_count()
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
