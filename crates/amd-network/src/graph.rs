//! Recording executor for the pinned RDNA 4 graph. Descriptor order, noise
//! preparation and dependencies follow Linux nr_graph.cpp/nr_runtime.cpp
//! (Copyright (c) 2026 mochizuki0323, MIT; see LICENSE-MIT).
use crate::{
    commands,
    device::Context,
    graph_plan::GraphPlan,
    kernel::{self, Binding, Kernel, Pipeline},
    lowering::Dispatch,
    memory::{Buffer, Image, MemoryKind},
    Model,
};
use ash::vk;
use rayon::prelude::*;
use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

/// Names the original host's repeated/aliased descriptor bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resource {
    Activations,
    Weights,
    Noise,
    Input,
    Output,
    Spare,
}
/// CPU-only description of NrSession::create_kernels. The final shader name
/// (including clamp-free/block routes) and push tail come from GraphPlan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recipe {
    pub bindings: Vec<Resource>,
    pub push_bytes: u32,
}
impl Recipe {
    pub fn new(model: Model, d: &Dispatch) -> Result<Self, String> {
        use Resource::{Activations as A, Input as I, Noise as N, Output as O, Spare as S, Weights as W};
        kernel::module(model, &format!("g_{}.spv", d.kernel))?;
        let k = d.kernel.as_str();
        let bindings = if k.starts_with("fswindsp") {
            vec![A, A, W, W, W, A]
        } else if k.starts_with("fswinimagepreds32") {
            vec![A, A, W, W, W, N, I]
        } else if k == "fswinimagepost32" {
            vec![A, A, W, W, W, O, S, I]
        } else if k.starts_with("fswinfusedup") || k == "fswinblendpost32" {
            vec![A, A, W, W, W]
        } else if k.starts_with("fswin") {
            vec![A, A, W, W, W, A]
        } else if k.starts_with("pool") || k == "repack" || k == "upsview" {
            vec![A]
        } else if k == "decups" || k == "qkvnorm" {
            vec![A, A, W]
        } else if k.starts_with("imgin") {
            vec![A, W, I]
        } else if k.starts_with("imgout") {
            vec![A, W, O, S, I]
        } else if k == "vitattn" {
            vec![A, W, A]
        } else if k.starts_with("upsblend") {
            vec![A, W]
        } else if k == "attn" {
            vec![A, A, W, W, A]
        } else if matches!(k, "ffwd3" | "ffwd3w" | "ffwd3q") {
            vec![A, A, A, W, W, A]
        } else if k.starts_with("gemm") {
            vec![A, A, A, W, W, A, W, A]
        } else {
            return Err(format!("AMD graph has no descriptor recipe for {k}"));
        };
        // The lowering appends only the tails enabled by the selected module.
        // Validate against its manifest rather than silently extending a range.
        let build = crate::pipelines::BuildPlan::new(model)?;
        let shader = &build.shaders[&format!("g_{k}.spv")];
        let counter = shader.defines.iter().any(|s| s == "NR_TCHAIN=1");
        let base = if k.starts_with("fswinimage") {
            128
        } else if k.starts_with("fswindsp") || k.starts_with("fswinfusedup") {
            124
        } else if crate::linking::persistent(k) {
            32
        } else if k.starts_with("fswin") {
            80
        } else if k.starts_with("gemm") {
            84
        } else {
            match k {
                "attn" => 44,
                "ffwd3" | "ffwd3w" | "ffwd3q" | "decups" => 28,
                "repack" => 24,
                "upsview" => 32,
                "vitattn" => 20,
                "qkvnorm" => 16,
                _ => return Err(format!("AMD graph push ABI is not supported for {k}")),
            }
        };
        let push_bytes = base + if counter { 4 } else { 0 };
        if d.push.len() * 4 != push_bytes as usize || push_bytes > 128 {
            return Err(format!("AMD graph {k} push ABI: {} bytes, expected {push_bytes}", d.push.len() * 4));
        }
        Ok(Self { bindings, push_bytes })
    }
}

/// Native compose controls, with the original resolved-mask convention.
#[derive(Clone, Copy, Debug)]
pub struct Controls {
    pub style: u32,
    pub intensity: f32,
    pub tone: f32,
    pub structure: f32,
    pub skin: f32,
    pub automatic_mask: bool,
    pub grade_acceleration: bool,
}
impl Default for Controls {
    fn default() -> Self {
        Self { style: 0, intensity: 1., tone: 1., structure: 1., skin: -1., automatic_mask: true, grade_acceleration: true }
    }
}
impl Controls {
    pub fn validate(&self) -> Result<(), String> {
        if self.style > 2
            || [self.intensity, self.tone, self.structure].iter().any(|&v| !v.is_finite() || !(0. ..=4.).contains(&v))
            || !self.skin.is_finite()
            || !(-1. ..=4.).contains(&self.skin)
        {
            return Err("invalid AMD network controls".into());
        }
        Ok(())
    }
    pub(crate) fn patch_pre(&self, push: &mut [u32], seed: u32) {
        push[23] = seed;
        push[24] = (self.style as f32 / 128.).to_bits();
        push[25] = self.tone.to_bits();
        push[26] = (if self.automatic_mask { 1. } else { self.structure }).to_bits();
        push[27] = (if self.automatic_mask {
            if self.skin < 0. {
                self.structure
            } else {
                self.skin
            }
        } else {
            -1.
        })
        .to_bits();
        push[28] = (if self.automatic_mask { self.structure } else { -1. }).to_bits();
        push[31] = if seed == 0 { 4 } else { 0 };
    }
    pub(crate) fn patch_post(&self, push: &mut [u32]) {
        self.patch_post_format(push, false);
    }
    pub(crate) fn patch_post_format(&self, push: &mut [u32], round_u8: bool) {
        push[30] = (push[30] & 0x0fff_ffff) | 0x8000_0000 | if round_u8 { 0x4000_0000 } else { 0 } | (self.style << 28);
        push[31] = self.intensity.to_bits();
    }
    pub(crate) fn grade_suffix(&self) -> &'static str {
        if self.style == 0 {
            ""
        } else if self.grade_acceleration {
            "_grade_accel"
        } else {
            "_grade"
        }
    }
}

/// A graph owns its immutable descriptor sets, pipelines, arenas and noise.
/// Keep it alive until BOTH GPU completion and reset/free of all command
/// buffers that name it. Executions sharing it must be serialized on its queue.
/// Setup submits are bounded and use Context's loader-data/queue callbacks.
pub struct Graph {
    pub(crate) ctx: Arc<Context>,
    kernels: BTreeMap<String, Kernel>,
    pub(crate) dispatches: Vec<Dispatch>,
    barriers: Vec<bool>,
    pub(crate) act: Arc<Buffer>,
    pub(crate) weights: Arc<Buffer>,
    pub(crate) noise: Arc<Buffer>,
    pub(crate) input: Arc<Image>,
    pub(crate) output: Arc<Image>,
    pub(crate) spare: Arc<Image>,
    pub(crate) model: Model,
    pub(crate) source: [u32; 2],
    checks: Checks,
}
struct Checks {
    base: u32,
    words: usize,
    errors: Vec<u32>,
    expected: Vec<crate::linking::Expected>,
    persistent: Vec<u32>,
}

impl Graph {
    /// Images are created/retained here, but left UNDEFINED. A frame owner must
    /// transition them before the first recording. No frame is submitted here.
    pub fn new(ctx: &Arc<Context>, model: Model, plan: GraphPlan) -> Result<Self, String> {
        Self::new_with_progress(ctx, model, plan, &|_, _| {})
    }
    /// Build independent shader groups on Rayon's worker pool, sharing the
    /// context's Vulkan pipeline cache when loaded. Call off the render/UI
    /// threads. Progress runs on workers: forward it to the window's event
    /// loop ("Preparing AMD shaders: N of M"); never update UI state here.
    /// Callback notifications may arrive out of order; display their maximum.
    pub fn new_with_progress(ctx: &Arc<Context>, model: Model, plan: GraphPlan, progress: &(dyn Fn(usize, usize) + Sync)) -> Result<Self, String> {
        let ds = &plan.linked.dispatches;
        if ds.is_empty() || ds.len() != plan.linked.no_barrier_after.len() {
            return Err("AMD graph has an invalid linked dispatch schedule".into());
        }
        let pre: Vec<_> = ds.iter().filter(|d| d.kernel.starts_with("fswinimagepreds32")).collect();
        if pre.len() != 1 || ds.iter().filter(|d| d.kernel == "fswinimagepost32").count() != 1 {
            return Err("AMD graph requires one fused input and output".into());
        }
        // Preflight all CPU/module contracts before allocating or submitting.
        let recipes = ds.iter().map(|d| Recipe::new(model, d)).collect::<Result<Vec<_>, _>>()?;
        let source = [pre[0].push[21], pre[0].push[22]];
        if source.contains(&0) || source.iter().any(|&n| n > 16384) {
            return Err("AMD graph input extent is invalid".into());
        }
        for (d, r) in ds.iter().zip(&recipes) {
            validate_dispatch(ctx, d, r.push_bytes)?;
        }
        let mut f3 = vk::FormatProperties3::default();
        let mut f2 = vk::FormatProperties2::default().push_next(&mut f3);
        // SAFETY: live admitted physical device and local query storage.
        unsafe {
            ctx.instance.get_physical_device_format_properties2(ctx.physical, vk::Format::R32G32B32A32_SFLOAT, &mut f2);
        }
        if !f3.optimal_tiling_features.contains(vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT) {
            return Err("AMD graph output requires formatless RGBA32F storage writes".into());
        }
        let act = Arc::new(ctx.buffer(plan.linked.activation_bytes.next_multiple_of(4), MemoryKind::Device)?);
        let weights = Arc::new(ctx.buffer(plan.weights.blob.len().next_multiple_of(4), MemoryKind::Device)?);
        let job = plan.initial.noise;
        if job.off != 4 || job.width == 0 || job.height == 0 || job.seed != 0 || job.noise != 1. {
            return Err("AMD graph has an invalid seed-zero noise job".into());
        }
        let noise = Arc::new(ctx.buffer(16 + u64::from(job.width) * u64::from(job.height) * 8, MemoryKind::Device)?);
        let input = Arc::new(ctx.image(source, vk::Format::R32G32B32A32_SFLOAT, true, true)?);
        let output = Arc::new(ctx.image(source, vk::Format::R32G32B32A32_SFLOAT, false, true)?);
        let spare = Arc::new(ctx.image([1, 1], vk::Format::R32G32B32A32_SFLOAT, false, true)?);
        let mut groups = BTreeMap::new();
        for (d, r) in ds.iter().zip(recipes) {
            if groups.contains_key(&d.kernel) {
                continue;
            }
            let bindings = r
                .bindings
                .iter()
                .map(|r| match r {
                    Resource::Activations => Binding::Buffer(act.clone()),
                    Resource::Weights => Binding::Buffer(weights.clone()),
                    Resource::Noise => Binding::Buffer(noise.clone()),
                    Resource::Input => Binding::Image(input.clone(), vk::ImageLayout::GENERAL),
                    Resource::Output => Binding::StorageImage(output.clone(), vk::ImageLayout::GENERAL),
                    Resource::Spare => Binding::StorageImage(spare.clone(), vk::ImageLayout::GENERAL),
                })
                .collect();
            groups.insert(d.kernel.clone(), (r.push_bytes, bindings));
        }
        for suffix in ["_grade", "_grade_accel"] {
            let bindings = vec![
                Binding::Buffer(act.clone()),
                Binding::Buffer(act.clone()),
                Binding::Buffer(weights.clone()),
                Binding::Buffer(weights.clone()),
                Binding::Buffer(weights.clone()),
                Binding::StorageImage(output.clone(), vk::ImageLayout::GENERAL),
                Binding::StorageImage(spare.clone(), vk::ImageLayout::GENERAL),
                Binding::Image(input.clone(), vk::ImageLayout::GENERAL),
            ];
            let name = format!("fswinimagepost32{suffix}");
            groups.insert(name, (128, bindings));
        }
        let total = groups.len();
        let completed = AtomicUsize::new(0);
        progress(0, total);
        let groups: Vec<_> = groups.into_iter().collect();
        // Each group owns its layouts, descriptor pool and shader module. No
        // queue submission occurs until all compilations have joined. Failure
        // joins every worker and drops any successfully built partial result.
        let kernels = groups
            .into_par_iter()
            .map(|(name, (push, bindings))| {
                let kernel = make_kernel(ctx, model, &format!("g_{name}.spv"), push, bindings)?;
                progress(completed.fetch_add(1, Ordering::Relaxed) + 1, total);
                Ok((name, kernel))
            })
            .collect::<Result<BTreeMap<_, _>, String>>()?;
        let fill = make_kernel(ctx, model, "g_noisefield.spv", 20, vec![Binding::Buffer(noise.clone())])?;
        // SAFETY: fresh private buffers, no external recordings. Stalled-submit
        // retention is shared by every resource owner through this Context.
        unsafe {
            let bytes = usize::try_from(weights.bytes).map_err(|_| "AMD weights exceed the host address space")?;
            ctx.upload_with(&weights, 0, bytes, |at, out| {
                out.fill(0);
                let n = out.len().min(plan.weights.blob.len().saturating_sub(at as u64) as usize);
                plan.weights.blob.read(at as u64, &mut out[..n])
            })?;
            ctx.submit(|cmd| {
                ctx.device.cmd_fill_buffer(cmd, act.raw, 0, act.bytes, 0);
                ctx.device.cmd_fill_buffer(cmd, noise.raw, 0, 16, 0);
                commands::transfer_to_consumers(&ctx.device, cmd);
                fill.record(cmd, job.words(), [job.width.div_ceil(8), job.height.div_ceil(8), 1])?;
                commands::compute_barrier(&ctx.device, cmd);
                Ok(())
            })?;
        }
        Ok(Self {
            ctx: ctx.clone(),
            kernels,
            dispatches: plan.linked.dispatches,
            barriers: plan.linked.no_barrier_after,
            act,
            weights,
            noise,
            input,
            output,
            spare,
            model,
            source,
            checks: Checks {
                base: plan.linked.counter_base,
                words: plan.linked.counter_words.len(),
                errors: plan.linked.errors,
                expected: plan.linked.expected,
                persistent: plan.merged.error_bytes,
            },
        })
    }
    pub fn input(&self) -> &Arc<Image> {
        &self.input
    }
    pub fn output(&self) -> &Arc<Image> {
        &self.output
    }
    pub fn weight_bytes(&self) -> u64 {
        self.weights.bytes()
    }
    pub fn source(&self) -> [u32; 2] {
        self.source
    }

    /// Test/setup readback of the original sticky wait errors, frame counter,
    /// every producer count and every persistent-run epoch. No timing guess is
    /// used as completion proof. This is not called on a render thread.
    /// # Safety
    /// Every user of this graph is completed; frames is the number of whole
    /// serialized executions since creation. No other host touches the queue.
    pub unsafe fn check_completed(&self, frames: u32) -> Result<(), String> {
        let mut bytes = vec![0; self.checks.words * 4];
        // SAFETY: caller supplied completed/exclusive graph and queue.
        unsafe { self.ctx.download(&self.act, u64::from(self.checks.base) * 4, &mut bytes) }?;
        let words: Vec<_> = bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        if !words.is_empty() && words[0] != frames {
            return Err(format!("AMD graph frame counter {} differs from {frames}", words[0]));
        }
        for &e in &self.checks.errors {
            if words[e as usize] != 0 {
                return Err(format!("AMD graph tile wait timed out at error word {e}"));
            }
        }
        for e in &self.checks.expected {
            if words[e.word as usize] != e.need.wrapping_mul(frames) {
                return Err(format!("AMD graph producer counter {} differs from {} x {frames}", e.word, e.need));
            }
        }
        for &offset in &self.checks.persistent {
            let mut bytes = [0; 8];
            // SAFETY: this run's epoch/error pair belongs to the same completed arena.
            unsafe { self.ctx.download(&self.act, u64::from(offset) - 4, &mut bytes) }?;
            let epoch = u32::from_le_bytes(bytes[..4].try_into().expect("four epoch bytes"));
            let error = u32::from_le_bytes(bytes[4..].try_into().expect("four error bytes"));
            if epoch != frames || error != 0 {
                return Err(format!("AMD persistent run at {offset}: epoch {epoch} (want {frames}), wait error {error}"));
            }
        }
        Ok(())
    }

    /// # Safety
    /// cmd is open outside a render pass on this Context. Input/output have
    /// GENERAL layout; input holds this frame. Caller serializes all executions
    /// and retains self and overrides until completion AND command-buffer reset.
    pub unsafe fn record(&self, cmd: vk::CommandBuffer, seed: u32, controls: &Controls) -> Result<(), String> {
        controls.validate()?;
        // SAFETY: same caller contract; no temporal overrides.
        unsafe { self.record_with(cmd, seed, controls, None, false) }
    }
    pub(crate) unsafe fn record_with(
        &self,
        cmd: vk::CommandBuffer,
        seed: u32,
        controls: &Controls,
        temporal: Option<(&Kernel, &Kernel)>,
        round_u8: bool,
    ) -> Result<(), String> {
        for (i, d) in self.dispatches.iter().enumerate() {
            let mut words = [0; 32];
            words[..d.push.len()].copy_from_slice(&d.push);
            let pre = d.kernel.starts_with("fswinimagepreds32");
            let post = d.kernel == "fswinimagepost32";
            let use_kernel = if pre {
                controls.patch_pre(&mut words, seed);
                temporal.map(|p| p.0).unwrap_or(&self.kernels[&d.kernel])
            } else if post {
                if round_u8 {
                    controls.patch_post_format(&mut words, true);
                } else {
                    controls.patch_post(&mut words);
                }
                let name = match controls.grade_suffix() {
                    "_grade" => "fswinimagepost32_grade",
                    "_grade_accel" => "fswinimagepost32_grade_accel",
                    _ => "fswinimagepost32",
                };
                temporal.map(|p| p.1).unwrap_or(&self.kernels[name])
            } else {
                &self.kernels[&d.kernel]
            };
            // SAFETY: plan validated at creation; patching preserves its ABI.
            unsafe {
                use_kernel.record(cmd, &words[..d.push.len()], d.grid)?;
                let last = i + 1 == self.dispatches.len();
                if last {
                    commands::compute_barrier(&self.ctx.device, cmd);
                } else if !self.barriers[i] {
                    commands::invalidate_barrier(&self.ctx.device, cmd);
                }
            }
        }
        Ok(())
    }
}
fn validate_dispatch(ctx: &Context, d: &Dispatch, push: u32) -> Result<(), String> {
    if push > ctx.support.properties.limits.max_push_constants_size
        || d.grid.iter().zip(ctx.support.properties.limits.max_compute_work_group_count).any(|(&v, limit)| v == 0 || v > limit)
    {
        return Err(format!("AMD graph dispatch exceeds device limits: {}", d.kernel));
    }
    Ok(())
}
pub(crate) fn make_kernel(ctx: &Arc<Context>, model: Model, name: &str, push: u32, bindings: Vec<Binding>) -> Result<Kernel, String> {
    let types: Vec<_> = bindings.iter().map(Binding::ty).collect();
    // SAFETY: callers provide the exact pinned module/descriptor/push ABI.
    let pipeline = unsafe { Pipeline::new(ctx, kernel::module(model, name)?, &types, push) }?;
    Kernel::new(&pipeline, bindings)
}

#[cfg(test)]
#[path = "graph_tests.rs"]
mod tests;
