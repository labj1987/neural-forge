//! GPU ownership for the accepted Rust graph, adapted from the accepted Rust reference 33463871.
//! The scheduler, transforms, launch records and arena planner remain shared;
//! Vulkan calls use the game's borrowed device and NVIDIA's NV launch interface.
use super::{
    arena,
    device::{Buffer, BufferArena, Commands, Context},
    execution, execution_plan, kernels, layout, Frame, ModelFile,
};
use ash::vk;
use std::{collections::HashMap, path::Path, sync::Arc};

const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::TRANSFER_SRC.as_raw() | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);
const STAGING: u64 = 8 << 20;
pub(crate) const WARM_UP_CHAIN_TIMEOUT: &str = "network counter wait timed out during warm-up";

pub struct Kernel {
    ctx: Arc<Context>,
    owned: Option<(super::launch::Module, super::launch::Function)>,
    pub(crate) function: super::launch::Function,
}
impl Kernel {
    pub(crate) fn load(ctx: &Arc<Context>, entry: &str, compiled: Option<&Path>) -> Result<Self, String> {
        let source = kernels::SOURCES.iter().find(|(name, _)| *name == entry).ok_or_else(|| format!("missing kernel {entry}"))?.1;
        let compiled = compiled.or_else(|| ctx.kernel_directory.get().map(|p| p.as_path()));
        let bytes = compiled.map(|p| std::fs::read(p.join(format!("{entry}.cubin"))).map_err(|e| e.to_string())).transpose()?;
        // SAFETY: the admitted borrowed device and checked setup generation;
        // create consumes code synchronously and cleans partial construction.
        let (module, function) = unsafe { ctx.launch.create(ctx.device.handle(), entry, source, bytes.as_deref()) }?;
        Ok(Self { ctx: ctx.clone(), owned: Some((module, function)), function })
    }
}
impl Drop for Kernel {
    fn drop(&mut self) {
        if self.ctx.stalled() {
            return;
        }
        if let Some((module, function)) = self.owned.take() {
            // SAFETY: graph retirement drains work and frees recordings first.
            unsafe { self.ctx.launch.destroy(self.ctx.device.handle(), module, function) };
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
    functions: HashMap<String, super::launch::Function>,
    blocks: u32,
    blend_scale: f32,
    shaders: super::native_passes::Programs,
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
        let weights = layout::weight_plan_for(blocks, ctx.launch.kind() == super::launch::Kind::Binary)?;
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
        let compiled = if ctx.launch.kind() == super::launch::Kind::Binary {
            let root = model_directory.parent().ok_or("model directory has no root")?.join("kernels");
            let folder = kernels::for_device(&root, ctx.properties.device_id)?;
            if !kernels::verified(&folder) {
                return Err("NVX kernels are missing or stale; prepare the model in Setup on this driver".into());
            }
            let _ = ctx.kernel_directory.set(folder.clone());
            Some(folder)
        } else {
            None
        };
        let mut kernels = Vec::new();
        let mut functions = HashMap::new();
        for &(entry, _) in kernels::SOURCES {
            let kernel = Kernel::load(ctx, entry, compiled.as_deref())?;
            functions.insert(entry.to_string(), kernel.function);
            kernels.push(kernel);
        }
        let shaders = super::native_passes::Programs::new(ctx)?;
        Ok(Arc::new(Self { ctx: ctx.clone(), model: buffers, auxiliary, kernels, functions, blocks, blend_scale: model.blend_scale()?, shaders }))
    }
    pub fn buffer_bytes(&self) -> u64 {
        self.model.values().map(|b| b.allocated_bytes).sum()
    }
    /// Logical sizes of the uploaded auxiliary records and transformed matrices.
    /// Original matrix source tensors are never uploaded by this Rust owner.
    pub fn weight_bytes(&self) -> (u64, u64) {
        self.model.iter().fold(
            (0, 0),
            |(raw, matrices), (name, buffer)| {
                if self.auxiliary.contains_key(name) {
                    (raw + buffer.bytes, matrices)
                } else {
                    (raw, matrices + buffer.bytes)
                }
            },
        )
    }
    pub fn kernel_count(&self) -> usize {
        self.kernels.len()
    }
}

struct Slot {
    commands: Vec<Commands>,
    shaders: super::native_passes::Bindings,
    plan: execution_plan::Plan,
    frame: Frame,
    // Input/head and unused dummy activations are independent of the shared
    // scratch arena. The external buffers must survive another slot's work.
    owned: HashMap<usize, Buffer>,
    captures: Vec<Capture>,
    profile_labels: Vec<String>,
}

struct Capture {
    name: String,
    after: usize,
    source: vk::Buffer,
    bytes: u64,
    buffer: Buffer,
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
        unsafe { Self::new_sizes_with_options(ctx, weights, extents, shared, true) }
    }

    /// # Safety
    /// As new_sizes; chaining changes synchronization and arena epochs together.
    pub unsafe fn new_sizes_with_options(ctx: &Arc<Context>, weights: Arc<Weights>, extents: &[[u32; 2]], shared: bool, chained: bool) -> Result<Self, String> {
        // SAFETY: same borrowed-device and completed-work contract.
        unsafe { Self::new_sizes_with_captures(ctx, weights, extents, shared, chained, false) }
    }

    /// # Safety
    /// As new_sizes_with_options. Diagnostic copies order transfers before
    /// another launch reuses the arena; the counter schedule remains intact.
    pub unsafe fn new_sizes_with_captures(
        ctx: &Arc<Context>,
        weights: Arc<Weights>,
        extents: &[[u32; 2]],
        shared: bool,
        chained: bool,
        captures: bool,
    ) -> Result<Self, String> {
        if !Arc::ptr_eq(ctx, &weights.ctx) {
            return Err("weights belong to another network device".into());
        }
        // NV CUDA launches retain the C++ schedule; NVX imported modules obey
        // the device limits (PengVIn round 5: 16-bit NVK shared-size field).
        let (shared_bytes, invocations) = if ctx.launch.kind() == super::launch::Kind::Binary {
            (ctx.properties.limits.max_compute_shared_memory_size, ctx.properties.limits.max_compute_work_group_invocations)
        } else {
            (u32::MAX, u32::MAX)
        };
        let mut build =
            super::build_plan::Plan::with_device_limits(extents, weights.blocks, ctx.sm_count, chained, captures, shared_bytes, invocations, |bytes| {
                ctx.requirements(bytes, USAGE)
            })?;
        for slot in &mut build.slots {
            slot.geometry.ptx_mlp = ctx.launch.kind() == super::launch::Kind::Binary;
        }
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
            scratch_bytes = scratch_bytes
                .max(execution_plan::with_chaining(&slot.geometry, weights.blocks, ctx.sm_count, &weights.auxiliary, &operands, chained)?.scratch_bytes);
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
            let mut plan = execution_plan::with_chaining(&slot.geometry, weights.blocks, ctx.sm_count, &weights.auxiliary, &operands, chained)?;
            let mut copies = Vec::new();
            if captures {
                for capture in &slot.activations.captures {
                    if capture.materialize {
                        let super::launch_args::Arguments::ExpertFfn(args) = &mut plan.launches[capture.after].arguments else {
                            return Err("deferred capture does not follow an expert FFN".into());
                        };
                        args.store_state = 1;
                    }
                    let id = capture.source.0;
                    let source = owned
                        .get(&id)
                        .or_else(|| arena.buffers.iter().find(|(key, _)| *key == slot.base + id).map(|(_, buffer)| buffer))
                        .ok_or("missing capture source")?;
                    let tensor = &slot.activations.tensors[id];
                    let element = match tensor.format {
                        super::activations::Format::E4 => 1,
                        super::activations::Format::F16 => 2,
                        super::activations::Format::F32 => 4,
                    };
                    let bytes = u64::from(tensor.rows) * u64::from(tensor.channels) * element;
                    let buffer = local(ctx, tensor.bytes())?;
                    copies.push(Capture { name: capture.name.clone(), after: capture.after, source: source.raw, bytes, buffer });
                }
            }
            let resources = super::resources::plan(&slot.geometry, weights.blocks, &plan.launches, &weights.auxiliary)?;
            let mut stage = String::from("pre");
            let profile_labels = resources
                .iter()
                .zip(&plan.launches)
                .map(|(binding, launch)| {
                    if let Some(block) = binding.addresses.iter().find_map(|(_, resource)| {
                        let name = match resource {
                            super::resources::Resource::Weight { key, .. } => key,
                            super::resources::Resource::Auxiliary(name) => name,
                        };
                        name.strip_prefix("block")?.split_once('.').map(|(block, _)| block)
                    }) {
                        stage = format!("block {block}");
                    } else if matches!(launch.arguments, super::launch_args::Arguments::Ops(_)) {
                        stage = format!("transition after {}", stage.trim_start_matches("block "));
                    }
                    format!("{stage} | {}", launch.entry)
                })
                .collect();
            let info = |buffer: &Buffer, offset: u64| -> Result<vk::DescriptorBufferInfo, String> {
                let bytes = buffer.bytes.checked_sub(offset).filter(|&bytes| bytes != 0).ok_or("shader buffer offset outside allocation")?;
                Ok(vk::DescriptorBufferInfo::default().buffer(buffer.raw).offset(offset).range(bytes))
            };
            // SAFETY: all operands are exact tensor/weight IDs from this slot;
            // programs survive slots, whose descriptors precede buffer teardown.
            let shaders = unsafe {
                super::native_passes::Bindings::new(ctx, &weights.shaders, &plan.launches, info(&dummy, 0)?, |index, field| {
                    if let Some((_, id)) = slot.activations.launches[index].fields.iter().find(|(name, _)| *name == field) {
                        let buffer = owned
                            .get(&id.0)
                            .or_else(|| arena.buffers.iter().find(|(key, _)| *key == slot.base + id.0).map(|(_, buffer)| buffer))
                            .ok_or("missing shader activation")?;
                        return info(buffer, 0);
                    }
                    let resource = resources[index].addresses.iter().find(|(name, _)| *name == field).ok_or("missing shader resource binding")?;
                    let (key, offset) = match &resource.1 {
                        super::resources::Resource::Weight { key, offset } => (key, *offset),
                        super::resources::Resource::Auxiliary(key) => (key, 0),
                    };
                    info(weights.model.get(key).ok_or("missing shader model buffer")?, offset)
                })
            }?;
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
            slots.push(Slot { commands: Vec::new(), shaders, plan, frame, owned, captures: copies, profile_labels });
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
            // SAFETY: the warm-up fence completed and the status memory is coherent.
            if unsafe { graph.chain_timeout_count() } != 0 {
                return Err(WARM_UP_CHAIN_TIMEOUT.into());
            }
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
        unsafe { self.record_observed_at(slot, cmd, secondary, None) }
    }
    /// # Safety
    /// As record_at. The observer may record additional commands but may not
    /// invalidate this graph's resources or its compute pipeline state.
    pub(crate) unsafe fn record_observed_at(
        &self,
        slot: usize,
        cmd: vk::CommandBuffer,
        secondary: bool,
        mut after_dispatch: Option<&mut dyn FnMut(usize)>,
    ) -> Result<(), String> {
        let slot = self.slots.get(slot).ok_or("the network is not built for that size")?;
        // SAFETY: retained operands and kernels; caller supplies command lifetime
        // and external feature/head synchronization.
        let mut observe = |index| {
            for copy in slot.captures.iter().filter(|copy| copy.after == index) {
                let [ss, sa, ds, da] = super::barriers::Barrier::Transfer.masks();
                let barriers = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(ss))
                    .src_access_mask(vk::AccessFlags2::from_raw(sa))
                    .dst_stage_mask(vk::PipelineStageFlags2::from_raw(ds))
                    .dst_access_mask(vk::AccessFlags2::from_raw(da))];
                // SAFETY: every source/copy belongs to this slot and survives
                // the command's completion. Transfer uses extend arena epochs.
                unsafe {
                    self.ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barriers));
                    self.ctx.device.cmd_copy_buffer(cmd, copy.source, copy.buffer.raw, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: copy.bytes }]);
                    self.ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barriers));
                }
            }
            if let Some(observer) = &mut after_dispatch {
                observer(index);
            }
        };
        unsafe {
            execution::record(
                &self.ctx.device,
                &self.ctx.launch,
                cmd,
                &self.weights.functions,
                self.counters.raw,
                &slot.plan.launches,
                secondary,
                &slot.shaders,
                &slot.plan.barriers,
                Some(&mut observe),
            )
        }
    }
    /// Record GPU timestamps around the first max_dispatches launches. The
    /// returned owner must survive completion of cmd, including failed submits.
    ///
    /// # Safety
    /// As record_at; the caller retains the profile until recorded work is
    /// completed and reads its results only after completion.
    pub unsafe fn record_profiled_at(
        &self,
        slot: usize,
        cmd: vk::CommandBuffer,
        secondary: bool,
        max_dispatches: u32,
    ) -> Result<super::profiler::Profile, String> {
        let labels =
            self.slots.get(slot).ok_or("the network is not built for that size")?.profile_labels.iter().take(max_dispatches as usize).cloned().collect();
        let profile = super::profiler::Profile::new(&self.ctx, labels)?;
        // SAFETY: the profile is retained and cmd is open under this contract.
        unsafe {
            profile.begin(cmd);
            self.record_observed_at(slot, cmd, secondary, Some(&mut |index| profile.after_dispatch(cmd, index)))?;
        }
        Ok(profile)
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
            + self.slots.iter().flat_map(|s| &s.captures).map(|c| c.buffer.allocated_bytes).sum::<u64>()
            + self.scratch.allocated_bytes
            + self.counters.allocated_bytes
            + self.error.allocated_bytes
            + self.dummy.allocated_bytes
    }
    pub fn captures(&self, slot: usize) -> Vec<(String, u64, u64)> {
        self.slots.get(slot).map_or_else(Vec::new, |s| s.captures.iter().map(|c| (c.name.clone(), c.bytes, c.buffer.bytes)).collect())
    }
    /// # Safety
    /// Every execution using this graph has completed on every queue family.
    pub unsafe fn capture(&self, slot: usize, name: &str) -> Result<Vec<u8>, String> {
        if self.ctx.stalled() {
            return Err("the network's queue stalled earlier".into());
        }
        let copy = self.slots.get(slot).and_then(|s| s.captures.iter().find(|c| c.name == name)).ok_or_else(|| format!("no capture named {name}"))?;
        let staging =
            self.ctx.buffer(copy.bytes, vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
        // SAFETY: completed producer, private readback retained through submit.
        unsafe {
            self.ctx.submit(|cmd| {
                self.ctx.device.cmd_copy_buffer(cmd, copy.buffer.raw, staging.raw, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: copy.bytes }]);
                let barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                self.ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
                Ok(())
            })
        }?;
        // SAFETY: coherent mapped allocation covers exactly bytes; fence waited.
        Ok(unsafe { std::slice::from_raw_parts(staging.mapped, copy.bytes as usize) }.to_vec())
    }
    pub fn kernel_count(&self) -> usize {
        self.weights.kernel_count()
    }
    pub fn chained(&self) -> bool {
        self.slots.first().is_some_and(|slot| slot.plan.barriers.iter().any(|&barrier| !barrier))
    }
    /// # Safety
    /// All executions writing the mapped status have completed.
    pub unsafe fn chain_timeout_count(&self) -> u32 {
        // SAFETY: coherent mapped allocation, aligned for u32; caller waited.
        unsafe { std::ptr::read_volatile(self.error.mapped.cast::<u32>()) }
    }
    /// The native watchdog's count and first stuck counter. This decodes the
    /// kernel ABI's low 32 address bits, including address-space wraparound.
    ///
    /// # Safety
    /// All executions writing the coherent mapped status have completed.
    pub unsafe fn chain_timeouts(&self) -> (u32, String) {
        // SAFETY: the status allocation contains four aligned, coherent words.
        let status = self.error.mapped.cast::<u32>();
        let count = unsafe { std::ptr::read_volatile(status) };
        if count == 0 {
            return (0, String::new());
        }
        let first = unsafe { std::ptr::read_volatile(status.add(1)) };
        (count, counter_location(self.counters.address as u32, first))
    }
    /// # Safety
    /// No graph execution may be pending or overlap these host writes.
    pub unsafe fn reset_chain_timeouts(&mut self) {
        // SAFETY: a coherent mapped allocation of 16 bytes, exclusively owned
        // under the caller's completed-work contract.
        unsafe { std::ptr::write_bytes(self.error.mapped, 0, 16) };
    }
}
fn counter_location(base: u32, first: u32) -> String {
    let offset = first.wrapping_sub(base);
    if offset < 96 * 6144 {
        format!("slot {} region {} counter {}", offset / 6144, offset % 6144 / 2048, offset % 2048 / 4)
    } else {
        "an address outside the counters".into()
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

#[cfg(test)]
mod status_tests {
    #[test]
    fn first_counter_location_uses_the_native_low_address_abi() {
        let base = u32::MAX - 15;
        let first = base.wrapping_add(7 * 6144 + 2 * 2048 + 13 * 4);
        assert_eq!(super::counter_location(base, first), "slot 7 region 2 counter 13");
        assert_eq!(super::counter_location(base, base.wrapping_add(96 * 6144)), "an address outside the counters");
    }
}
