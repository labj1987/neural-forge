//! Single-feature frame/history owner. Linux nr_runtime.cpp's temporal passes,
//! parameter ABI and reset/seed rules (mochizuki0323, MIT; LICENSE-MIT).
//! The layer supplies one owner per feature and drains before resize/destruction.
//! Decoded colour regions, explicit normalized motion/depth, or the original
//! optical-flow estimator. Colour transfer functions/NGX ingress stay outside.
use crate::{
    commands,
    device::Context,
    frame_image::{self, barrier as image_barrier, ColourAdapter, Region},
    frame_plan::{Resource as R, Temporal as TemporalPlan},
    graph::{make_kernel, Controls, Graph},
    kernel::{Binding, Kernel},
    memory::{colour_range, Buffer, Image, MemoryKind, Sampling},
    sampled_image::SampledView,
};
use ash::vk;
use rayon::prelude::*;
use std::sync::Arc;

const LEVELS: usize = 4;
const RADII: [i32; LEVELS] = [2, 3, 3, 4];
/// History store precision is fixed for an owner. A change creates a new owner
/// after draining the old one; carry_history refuses a precision change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum History {
    Float16,
    Float32,
}
impl History {
    fn format(self) -> vk::Format {
        match self {
            Self::Float16 => vk::Format::R16G16B16A16_SFLOAT,
            Self::Float32 => vk::Format::R32G32B32A32_SFLOAT,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub enum Motion {
    /// The original quarter-resolution four-level estimator, no game image.
    Estimate,
    /// No motion/history source: plain graph; optional moving noise seed.
    None,
    /// Image in GENERAL, sized to the source, sampled by blitting into the
    /// quarter-resolution flow field, like the original non-direct route.
    Engine { image: vk::Image, format: vk::Format, scale: [f32; 2] },
    /// A game motion subrectangle, possibly at a different resolution. Blitted
    /// into the quarter-resolution field by default; set_sampled_motion selects
    /// the original full-resolution route with a prepared matching view.
    EngineRegion { source: Region, scale: [f32; 2] },
}
impl Motion {
    fn source(self, size: [u32; 2]) -> Option<(Region, [f32; 2])> {
        match self {
            Self::Engine { image, format, scale } => Some((Region::whole(image, format, size), scale)),
            Self::EngineRegion { source, scale } => Some((source, scale)),
            Self::Estimate | Self::None => None,
        }
    }
}
/// Colour-format depth, copied with NEAREST to preserve silhouette decisions.
/// Depth/stencil aspects require a separate sampled-depth adapter, not a blit.
#[derive(Clone, Copy, Debug)]
pub struct Depth {
    pub source: Region,
    pub inverted: bool,
}
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub colour: Region,
    /// None writes the answer into `colour`; Some preserves the input and writes
    /// this target's region. The target must have the same logical frame size.
    pub target: Option<Region>,
}
#[derive(Clone, Copy, Debug)]
pub struct Temporal {
    pub motion: Motion,
    /// Opt-in nearest-of-five motion selection from the original pre block.
    /// Owner construction must enable depth; the default follows the original
    /// Motion Without Depth setting and allocates only its 1x1 placeholder.
    pub depth: Option<Depth>,
    pub reset: bool,
    pub history_strength: f32,
    pub pre_history: bool,
    /// Caller-side encoding domain, as in the original Runtime. A change closes
    /// history and restarts the seed. The network host applies no colour curve.
    pub reversible: u32,
    pub seed_fixed: bool,
    pub noise_every_frame: bool,
}
impl Default for Temporal {
    fn default() -> Self {
        Self {
            motion: Motion::Estimate,
            depth: None,
            reset: false,
            history_strength: 1.,
            pre_history: true,
            reversible: 0,
            seed_fixed: false,
            noise_every_frame: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct State {
    initialized: bool,
    latch: bool,
    parity: usize,
    seed: u32,
    plain_seed: u32,
    domain: Option<u32>,
    estimated_previous: bool,
}
#[derive(Clone, Copy, Debug)]
struct Decision {
    next: State,
    seed: u32,
    gate: bool,
    temporal: bool,
}
impl State {
    fn decide(self, input: &Temporal) -> Decision {
        let temporal = !matches!(input.motion, Motion::None);
        let domain = input.reversible.min(4);
        let restart = !self.latch || input.reset || self.domain != Some(domain);
        let mut next = self;
        let mut seed = 0;
        let mut gate = temporal && !restart;
        if temporal {
            let counter = if restart { 0 } else { self.seed };
            seed = if input.seed_fixed { 0 } else { counter };
            next.seed = counter.wrapping_add(1);
            next.latch = true;
            next.domain = Some(domain);
            next.parity ^= 1;
            if matches!(input.motion, Motion::Estimate) {
                gate &= self.estimated_previous;
            }
            next.estimated_previous = matches!(input.motion, Motion::Estimate);
        } else if input.noise_every_frame && !input.seed_fixed {
            seed = if input.reset { 0 } else { self.plain_seed };
            next.plain_seed = seed.wrapping_add(1);
        } else {
            next.plain_seed = 0;
        }
        next.initialized = true;
        Decision { next, seed, gate, temporal }
    }
}
struct Pair {
    pre: Kernel,
    post: [Kernel; 3],
}
struct Pending {
    output: Region,
    decision: Decision,
    controls: Controls,
    graph_recorded: bool,
    round_u8: bool,
    direct_motion: bool,
}

struct DirectMotion {
    view: Arc<SampledView>,
    pairs: [Pair; 2],
}

/// Like crates/network's frame owner: begin, graph, end in the caller's command
/// buffer. No frame submit, wait, file access, allocation or pipeline build in
/// these methods. The caller must retain this owner until completion AND reset
/// of every executable command buffer that names any resource it owns. Temporal
/// state follows recordings: execute frames exactly once in order. If a begun
/// recording is discarded, drain and replace its owner rather than reusing it.
pub struct Owner {
    colour_adapter: Option<ColourAdapter>,
    direct_motion: Option<DirectMotion>,
    pairs: [Pair; 2],
    luma_passes: [Vec<Kernel>; 2],
    flow_passes: [Vec<Kernel>; 2],
    params: Arc<Buffer>,
    pre_params: Arc<Buffer>,
    history: [Arc<Image>; 2],
    depth: Arc<Image>,
    luma: [Vec<Arc<Image>>; 2],
    flow: Vec<Arc<Image>>,
    graph: Graph,
    state: State,
    pending: Option<Pending>,
}
impl Owner {
    /// Preallocate the original's raw UNORM twin for sRGB input/output. Other
    /// formats need no adapter. Use with_depth for dynamically selected decoded
    /// formats. begin_frame never allocates and refuses an unprepared sRGB route.
    pub fn with_colour_format(ctx: &Arc<Context>, size: [u32; 2], graph: Graph, precision: History, depth: bool, format: vk::Format) -> Result<Self, String> {
        if !frame_image::colour_format(format) {
            return Err("unsupported AMD colour format".into());
        }
        let mut owner = Self::with_depth(ctx, size, graph, precision, depth)?;
        if matches!(format, vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB | vk::Format::A8B8G8R8_SRGB_PACK32) {
            owner.colour_adapter = Some(ColourAdapter::new(ctx, size, format)?);
        }
        Ok(owner)
    }
    pub fn new(ctx: &Arc<Context>, size: [u32; 2], graph: Graph, precision: History) -> Result<Self, String> {
        Self::with_depth(ctx, size, graph, precision, false)
    }
    /// Depth selection is fixed at construction so begin never allocates. A
    /// depth-enabled owner accepts frames with or without a depth source.
    pub fn with_depth(ctx: &Arc<Context>, size: [u32; 2], graph: Graph, precision: History, depth: bool) -> Result<Self, String> {
        if !Arc::ptr_eq(ctx, &graph.ctx) || size != graph.source {
            return Err("AMD frame owner and graph have different context or extent".into());
        }
        let params = Arc::new(ctx.buffer(48, MemoryKind::Device)?);
        let pre_params = Arc::new(ctx.buffer(48, MemoryKind::Device)?);
        let history = [0, 1].map(|_| ctx.image_with_sampling(size, precision.format(), Some(Sampling::Temporal), true).map(Arc::new));
        let [a, b] = history;
        let history = [a?, b?];
        let depth = Arc::new(ctx.image_with_sampling(if depth { size } else { [1, 1] }, vk::Format::R32_SFLOAT, Some(Sampling::Temporal), false)?);
        let mut extents = Vec::new();
        let mut level = size.map(|v| v.div_ceil(4));
        for _ in 0..LEVELS {
            extents.push(level);
            level = level.map(|v| v.div_ceil(2));
        }
        let mut luma: [Vec<_>; 2] = std::array::from_fn(|_| Vec::new());
        for pyramid in &mut luma {
            for &extent in &extents {
                pyramid.push(Arc::new(ctx.image(extent, vk::Format::R32_SFLOAT, false, true)?));
            }
        }
        let flow: Vec<_> = extents
            .iter()
            .enumerate()
            .map(|(i, &s)| ctx.image_with_sampling(s, vk::Format::R32G32_SFLOAT, (i == 0).then_some(Sampling::Temporal), true).map(Arc::new))
            .collect::<Result<_, _>>()?;
        let mut luma_passes: [Vec<_>; 2] = std::array::from_fn(|_| Vec::new());
        let mut flow_passes: [Vec<_>; 2] = std::array::from_fn(|_| Vec::new());
        for p in 0..2 {
            for k in 0..LEVELS {
                luma_passes[p].push(make_kernel(
                    ctx,
                    graph.model,
                    "temporal/motion_luma.spv",
                    20,
                    vec![sampled(&graph.input), storage(&luma[p][if k == 0 { LEVELS - 1 } else { k - 1 }]), storage(&luma[p][k])],
                )?);
                flow_passes[p].push(make_kernel(
                    ctx,
                    graph.model,
                    "temporal/motion_estimate.spv",
                    32,
                    vec![storage(&luma[p][k]), storage(&luma[1 - p][k]), storage(&flow[if k == LEVELS - 1 { k } else { k + 1 }]), storage(&flow[k])],
                )?);
            }
        }
        let nohi = graph.dispatches.iter().any(|d| d.kernel == "fswinimagepreds32nh");
        let bind = |resource| match resource {
            R::Activations => buf(&graph.act),
            R::Weights => buf(&graph.weights),
            R::Noise => buf(&graph.noise),
            R::Input => sampled(&graph.input),
            R::Output => storage(&graph.output),
            R::Params => buf(&params),
            R::PreParams => buf(&pre_params),
            R::Flow => sampled(&flow[0]),
            R::HistoryRead(p) => sampled(&history[p]),
            R::HistoryWrite(p) => storage(&history[p]),
            R::Depth => sampled(&depth),
        };
        let pairs = (0..2)
            .into_par_iter()
            .map(|p| {
                let plan = TemporalPlan::new(p, precision, nohi);
                let pre =
                    make_kernel(ctx, graph.model, &format!("temporal/{}.spv", plan.pre_module), plan.push_bytes, plan.pre.iter().copied().map(bind).collect())?;
                let mut posts = Vec::new();
                for suffix in ["", "_grade", "_grade_accel"] {
                    posts.push(make_kernel(
                        ctx,
                        graph.model,
                        &format!("temporal/{}{suffix}.spv", plan.post_module),
                        plan.push_bytes,
                        plan.post.iter().copied().map(bind).collect(),
                    )?);
                }
                Ok(Pair { pre, post: posts.try_into().map_err(|_| "AMD post variants missing")? })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self {
            colour_adapter: None,
            direct_motion: None,
            pairs: pairs.try_into().map_err(|_| "AMD temporal pair missing")?,
            luma_passes,
            flow_passes,
            params,
            pre_params,
            history,
            depth,
            luma,
            flow,
            graph,
            state: State::default(),
            pending: None,
        })
    }
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Setup-time selection of the original's full-resolution motion sampling.
    /// Sampling::Point selects its nearest/clamped sampler (the original NGX
    /// route); Sampling::Temporal selects its linear/clamped default route.
    /// Descriptors are immutable; this creates new sets but reuses pipelines.
    /// Motion::Engine/EngineRegion must name exactly this view's Region on each
    /// engine frame. None restores the quarter-resolution copy/blit route.
    /// Estimator/plain frames still use the ordinary descriptor pairs. No
    /// handle-keyed cache: a recreated game image requires a fresh SampledView.
    /// # Safety
    /// Every prior use of this owner completed AND its command buffer was
    /// reset/freed. view's source image must outlive this owner or the next
    /// drained reconfiguration. Follow SampledView::new's lifetime contract.
    pub unsafe fn set_sampled_motion(&mut self, view: Option<Arc<SampledView>>) -> Result<(), String> {
        if self.pending.is_some() || self.graph.ctx.stalled() {
            return Err("AMD sampled motion cannot change during a frame or after a queue stall".into());
        }
        let Some(view) = view else {
            self.direct_motion = None;
            return Ok(());
        };
        if !Arc::ptr_eq(&view.ctx, &self.graph.ctx)
            || !matches!(view.sampling(), Sampling::Temporal | Sampling::Point)
            || !matches!(view.source().format, vk::Format::R16G16_SFLOAT | vk::Format::R32G32_SFLOAT)
            || self.images().any(|image| image.raw == view.source().image)
        {
            return Err("AMD sampled motion requires an external half2/float2 view on this context".into());
        }
        let pairs = self
            .pairs
            .iter()
            .map(|pair| {
                let pre = pair.pre.with_sampled_view(&self.flow[0], &view)?;
                let post = pair.post.iter().map(|k| k.with_sampled_view(&self.flow[0], &view)).collect::<Result<Vec<_>, _>>()?;
                Ok(Pair { pre, post: post.try_into().map_err(|_| "AMD sampled-motion post variants missing")? })
            })
            .collect::<Result<Vec<_>, String>>()?;
        // Publish only after every new descriptor succeeds. Earlier settings
        // remain intact on error; no pipeline compile or image allocation here.
        self.direct_motion = Some(DirectMotion { view, pairs: pairs.try_into().map_err(|_| "AMD sampled-motion pairs missing")? });
        Ok(())
    }

    /// The original's explicit forget_history: the next temporal frame closes
    /// the gate and restarts the seed. No clear/allocation or GPU work here.
    pub fn forget_history(&mut self) -> Result<(), String> {
        if self.pending.is_some() {
            return Err("cannot forget AMD history during a frame".into());
        }
        self.state.latch = false;
        Ok(())
    }

    /// Opt-in resize carry, following Runtime::carry_history. A new owner reads
    /// the scaled previous model output, keeps its seed/parity/domain, and
    /// starts a new estimator pyramid. Ordinary resize creates fresh history.
    /// A network or precision change always starts fresh.
    /// # Safety
    /// Both owners use this context/queue. All earlier uses of both are ordered
    /// before cmd; no pending recordings are discarded or replayed. Both owners
    /// remain live through completion AND reset of cmd. No concurrent recording.
    pub unsafe fn carry_history(&mut self, cmd: vk::CommandBuffer, from: &Self) -> Result<bool, String> {
        if cmd == vk::CommandBuffer::null() || self.pending.is_some() || from.pending.is_some() || !Arc::ptr_eq(&self.graph.ctx, &from.graph.ctx) {
            return Err("AMD history carry requires matching contexts and complete ordered frames".into());
        }
        if !from.state.latch || self.graph.model != from.graph.model || self.history[0].format != from.history[0].format {
            return Ok(false);
        }
        let region = |image: &Image| Region::whole(image.raw, image.format, image.extent);
        let source = region(&from.history[from.state.parity]);
        let target = region(&self.history[from.state.parity]);
        frame_image::validate_transfer(&self.graph.ctx, source, target, vk::Filter::LINEAR)?;
        // SAFETY: preflight proves matching device, source and destination; the
        // caller orders the old frame and retains both owners/recordings.
        unsafe {
            self.initialize(cmd);
            frame_image::transfer(&self.graph.ctx, cmd, source, target, vk::Filter::LINEAR);
        }
        self.state.latch = true;
        self.state.parity = from.state.parity;
        self.state.seed = from.state.seed;
        self.state.domain = from.state.domain;
        // Original make_feature/carry_history carries no estimator luma. The
        // first estimated frame must not compare against this owner's zeros.
        self.state.estimated_previous = false;
        Ok(true)
    }

    unsafe fn initialize(&mut self, cmd: vk::CommandBuffer) {
        if self.state.initialized {
            return;
        }
        // SAFETY: caller orders the first recording of this owner's images and
        // retains it; every image is newly allocated in UNDEFINED.
        unsafe {
            for image in self.images() {
                image_barrier(&self.graph.ctx.device, cmd, image.raw, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
                self.graph.ctx.device.cmd_clear_color_image(
                    cmd,
                    image.raw,
                    vk::ImageLayout::GENERAL,
                    &vk::ClearColorValue { uint32: [0; 4] },
                    &[colour_range()],
                );
            }
        }
        self.state.initialized = true;
    }

    /// Input is RGBA32F at this owner's extent. Engine motion is R16G16F or
    /// R32G32F at that same extent, and scale converts its values to normalized
    /// backward UV. External images enter/leave GENERAL on this same queue.
    /// # Safety
    /// All handles belong to this device, have TRANSFER_SRC/DST usage as needed,
    /// and remain live; previous executions are ordered before this one. No
    /// other recording accesses this owner's shared arenas concurrently.
    pub unsafe fn begin(&mut self, cmd: vk::CommandBuffer, input: vk::Image, controls: &Controls, temporal: &Temporal) -> Result<(), String> {
        let frame = Frame { colour: Region::whole(input, vk::Format::R32G32B32A32_SFLOAT, self.graph.source), target: None };
        // SAFETY: the legacy entry point's whole-source RGBA32F contract is the
        // stricter subset of begin_frame's transfer-image contract.
        unsafe { self.begin_frame(cmd, frame, controls, temporal) }
    }
    /// Colour with explicit allocation/region metadata and optional separate
    /// target of the same format. Wide formats use copy/NEAREST blit; byte
    /// formats set the original fused-post rounding bit. sRGB requires an owner
    /// constructed with_colour_format and uses a raw UNORM twin. No transfer
    /// function is applied by this host.
    /// # Safety
    /// All external images belong to this device, match their Region metadata,
    /// have transfer usage (prepared sampled motion needs only SAMPLED), are
    /// single-sample, level/layer zero and GENERAL.
    /// They remain live through completion AND command-buffer reset. Executions
    /// sharing this owner serialize. The caller restores its compute state.
    pub unsafe fn begin_frame(&mut self, cmd: vk::CommandBuffer, frame: Frame, controls: &Controls, temporal: &Temporal) -> Result<(), String> {
        if self.pending.is_some() {
            return Err("AMD frame already begun".into());
        }
        controls.validate()?;
        if cmd == vk::CommandBuffer::null()
            || !temporal.history_strength.is_finite()
            || !(0. ..=1.).contains(&temporal.history_strength)
            || temporal.reversible > 4
        {
            return Err("invalid AMD frame input or temporal controls".into());
        }
        let output = frame.target.unwrap_or(frame.colour);
        if output.format != frame.colour.format {
            return Err("AMD colour and target formats must match the original frame contract".into());
        }
        let ctx = &self.graph.ctx;
        for external in [frame.colour, output] {
            external.validate()?;
            if external.size != self.graph.source || !frame_image::colour_format(external.format) || self.images().any(|i| i.raw == external.image) {
                return Err("AMD colour/target format, region size or ownership is invalid".into());
            }
        }
        let private = |image: &Image| Region::whole(image.raw, image.format, image.extent);
        if let Some(adapter) = &self.colour_adapter {
            adapter.validate(ctx, frame.colour, private(&self.graph.input), true)?;
            adapter.validate(ctx, output, private(&self.graph.output), false)?;
        } else {
            frame_image::validate_transfer(ctx, frame.colour, private(&self.graph.input), vk::Filter::NEAREST)?;
            frame_image::validate_transfer(ctx, private(&self.graph.output), output, vk::Filter::NEAREST)?;
        }
        let engine = temporal.motion.source(self.graph.source);
        let direct_motion = engine.is_some() && self.direct_motion.is_some();
        if let Some((source, scale)) = engine {
            if !matches!(source.format, vk::Format::R16G16_SFLOAT | vk::Format::R32G32_SFLOAT) || scale.iter().any(|v| !v.is_finite()) {
                return Err("AMD engine motion requires a finite half2/float2 source".into());
            }
            if source.image == frame.colour.image || source.image == output.image || self.images().any(|i| i.raw == source.image) {
                return Err("AMD motion aliases frame resources".into());
            }
            if let Some(direct) = &self.direct_motion {
                if source != direct.view.source() {
                    return Err("AMD engine motion differs from its prepared sampled view; reconfigure after draining".into());
                }
            } else {
                frame_image::validate_transfer(ctx, source, private(&self.flow[0]), vk::Filter::LINEAR)?;
            }
        }
        if let Some(depth) = temporal.depth {
            if engine.is_none() || self.depth.extent != self.graph.source || !matches!(depth.source.format, vk::Format::R16_SFLOAT | vk::Format::R32_SFLOAT) {
                return Err("AMD depth requires an enabled depth owner, engine motion and float colour-aspect depth".into());
            }
            if depth.source.image == frame.colour.image || depth.source.image == output.image || self.images().any(|i| i.raw == depth.source.image) {
                return Err("AMD depth aliases frame resources".into());
            }
            frame_image::validate_transfer(ctx, depth.source, private(&self.depth), vk::Filter::NEAREST)?;
        }
        // All validation precedes the first recorded command or state change.
        // SAFETY: the caller orders this first recording and retains this owner.
        unsafe { self.initialize(cmd) };
        let decision = self.state.decide(temporal);
        let ctx = &self.graph.ctx;
        let device = &ctx.device;
        let p = self.state.parity;
        // SAFETY: all internal handles retained by self; callers order the
        // external image accesses and retain command buffers/resources.
        unsafe {
            memory(
                device,
                cmd,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::TRANSFER_READ,
            );
            if let Some(adapter) = &self.colour_adapter {
                adapter.record(ctx, cmd, frame.colour, private(&self.graph.input), true);
            } else {
                frame_image::transfer(ctx, cmd, frame.colour, private(&self.graph.input), vk::Filter::NEAREST);
            }
            commands::transfer_to_consumers(device, cmd);
            if let Some((source, _)) = engine {
                if direct_motion {
                    memory(
                        device,
                        cmd,
                        vk::PipelineStageFlags2::ALL_COMMANDS,
                        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_READ,
                    );
                } else {
                    frame_image::transfer(ctx, cmd, source, private(&self.flow[0]), vk::Filter::LINEAR);
                }
                if let Some(depth) = temporal.depth {
                    frame_image::transfer(ctx, cmd, depth.source, private(&self.depth), vk::Filter::NEAREST);
                }
            } else if matches!(temporal.motion, Motion::Estimate) {
                for k in 0..LEVELS {
                    let [w, h] = self.luma[p][k].extent;
                    let [sw, sh] = if k == 0 { self.graph.source } else { self.luma[p][k - 1].extent };
                    self.luma_passes[p][k].record(cmd, &[w, h, sw, sh, u32::from(k != 0)], [w.div_ceil(8), h.div_ceil(8), 1])?;
                    commands::compute_barrier(device, cmd);
                }
                if decision.gate {
                    for k in (0..LEVELS).rev() {
                        let [w, h] = self.flow[k].extent;
                        let [cw, ch] = if k == LEVELS - 1 { [1, 1] } else { self.flow[k + 1].extent };
                        self.flow_passes[p][k].record(
                            cmd,
                            &[w, h, cw, ch, RADII[k] as u32, u32::from(k == LEVELS - 1), u32::from(k == 0), 0.5f32.to_bits()],
                            [w.div_ceil(8), h.div_ceil(8), 1],
                        )?;
                        commands::compute_barrier(device, cmd);
                    }
                }
            }
            if decision.temporal {
                let scale = engine.map_or([1., 1.], |(_, scale)| scale);
                let uv = if direct_motion { motion_uv(engine.expect("direct motion has engine source").0) } else { [1., 1., 0., 0.] };
                let blend = if self.graph.model.is_small() { 0.76708984f32 } else { 0.7397461f32 };
                let mut params = [
                    f32::from(decision.gate && temporal.history_strength > 0.),
                    scale[0],
                    scale[1],
                    temporal.history_strength * blend,
                    self.graph.source[0] as f32,
                    self.graph.source[1] as f32,
                    f32::from(temporal.depth.is_some()),
                    f32::from(temporal.depth.is_some_and(|d| d.inverted)),
                    uv[0],
                    uv[1],
                    uv[2],
                    uv[3],
                ];
                memory(
                    device,
                    cmd,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
                device.cmd_update_buffer(cmd, self.params.raw, 0, bytemuck::cast_slice(&params));
                params[0] = f32::from(decision.gate && temporal.pre_history);
                device.cmd_update_buffer(cmd, self.pre_params.raw, 0, bytemuck::cast_slice(&params));
                commands::transfer_to_consumers(device, cmd);
            }
        }
        self.pending =
            Some(Pending { output, decision, controls: *controls, graph_recorded: false, round_u8: frame_image::round_u8(output.format), direct_motion });
        Ok(())
    }
    /// # Safety
    /// A successful begin precedes this; the same recording/resource contract
    /// applies. Exactly one graph call must precede end.
    pub unsafe fn record_graph(&mut self, cmd: vk::CommandBuffer) -> Result<(), String> {
        let f = self.pending.as_mut().ok_or("AMD graph recorded without begin")?;
        if f.graph_recorded {
            return Err("AMD graph already recorded for this frame".into());
        }
        let pair = if f.direct_motion {
            &self.direct_motion.as_ref().expect("begin validated sampled motion").pairs[self.state.parity]
        } else {
            &self.pairs[self.state.parity]
        };
        let grade = if f.controls.style == 0 {
            0
        } else if f.controls.grade_acceleration {
            2
        } else {
            1
        };
        // SAFETY: caller retained all resources and ordered begin before graph.
        unsafe { self.graph.record_with(cmd, f.decision.seed, &f.controls, f.decision.temporal.then_some((&pair.pre, &pair.post[grade])), f.round_u8) }?;
        f.graph_recorded = true;
        Ok(())
    }
    /// # Safety
    /// begin and record_graph precede this in the same ordered command stream.
    /// The selected output region is still GENERAL and writable.
    pub unsafe fn end(&mut self, cmd: vk::CommandBuffer) -> Result<(), String> {
        if !self.pending.as_ref().ok_or("AMD frame ended without begin")?.graph_recorded {
            return Err("AMD frame ended without recording its graph".into());
        }
        let f = self.pending.take().expect("checked pending frame");
        // SAFETY: caller contract; both images cover the proven source extent.
        unsafe {
            let internal = Region::whole(self.graph.output.raw, self.graph.output.format, self.graph.source);
            if let Some(adapter) = &self.colour_adapter {
                adapter.record(&self.graph.ctx, cmd, f.output, internal, false);
            } else {
                frame_image::transfer(
                    &self.graph.ctx,
                    cmd,
                    Region::whole(self.graph.output.raw, self.graph.output.format, self.graph.source),
                    f.output,
                    vk::Filter::NEAREST,
                );
            }
        }
        self.state = f.decision.next;
        Ok(())
    }
    fn images(&self) -> impl Iterator<Item = &Image> {
        [self.graph.input.as_ref(), self.graph.output.as_ref(), self.graph.spare.as_ref(), self.depth.as_ref()]
            .into_iter()
            .chain(self.history.iter().map(Arc::as_ref))
            .chain(self.luma.iter().flatten().map(Arc::as_ref))
            .chain(self.flow.iter().map(Arc::as_ref))
            .chain(self.colour_adapter.iter().map(|a| a.twin.as_ref()))
    }
}
fn buf(b: &Arc<Buffer>) -> Binding {
    Binding::Buffer(b.clone())
}
fn sampled(i: &Arc<Image>) -> Binding {
    Binding::Image(i.clone(), vk::ImageLayout::GENERAL)
}
// Original Runtime params[8..11]: map frame UV to the exact motion region of
// its allocation. Values/scales keep their producer-defined sign and units.
fn motion_uv(region: Region) -> [f32; 4] {
    [
        region.size[0] as f32 / region.extent[0] as f32,
        region.size[1] as f32 / region.extent[1] as f32,
        region.origin[0] as f32 / region.extent[0] as f32,
        region.origin[1] as f32 / region.extent[1] as f32,
    ]
}
fn storage(i: &Arc<Image>) -> Binding {
    Binding::StorageImage(i.clone(), vk::ImageLayout::GENERAL)
}
unsafe fn memory(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    src: vk::PipelineStageFlags2,
    sa: vk::AccessFlags2,
    dst: vk::PipelineStageFlags2,
    da: vk::AccessFlags2,
) {
    let b = [vk::MemoryBarrier2::default().src_stage_mask(src).src_access_mask(sa).dst_stage_mask(dst).dst_access_mask(da)];
    // SAFETY: caller's live ordered command buffer; local barrier payload.
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn direct_motion_maps_frame_uv_into_the_recorded_subrectangle() {
        use ash::vk::Handle;
        let source = Region { origin: [3, 2], size: [17, 13], ..Region::whole(vk::Image::from_raw(1), vk::Format::R32G32_SFLOAT, [23, 19]) };
        let uv = motion_uv(source);
        for (frame, expected) in [([0., 0.], [3. / 23., 2. / 19.]), ([1., 1.], [20. / 23., 15. / 19.]), ([0.5, 0.5], [11.5 / 23., 8.5 / 19.])] {
            for axis in 0..2 {
                assert!((frame[axis] * uv[axis] + uv[axis + 2] - expected[axis]).abs() < 1e-7);
            }
        }
    }
    #[test]
    fn history_reset_closes_gate_and_restarts_seed_without_clearing_latch() {
        let input = Temporal::default();
        let first = State::default().decide(&input);
        assert!(!first.gate && first.seed == 0 && first.next.latch);
        let second = first.next.decide(&input);
        assert!(second.gate && second.seed == 1);
        let reset = second.next.decide(&Temporal { reset: true, ..input });
        assert!(!reset.gate && reset.seed == 0 && reset.next.latch);
        assert_ne!(reset.next.parity, second.next.parity);
        let after = reset.next.decide(&input);
        assert!(after.gate && after.seed == 1);
        let domain = after.next.decide(&Temporal { reversible: 2, ..input });
        assert!(!domain.gate && domain.seed == 0 && domain.next.domain == Some(2));
        let same_domain = domain.next.decide(&Temporal { reversible: 2, ..input });
        assert!(same_domain.gate && same_domain.seed == 1);
        let new_domain = same_domain.next.decide(&Temporal { reversible: 4, ..input });
        assert!(!new_domain.gate && new_domain.seed == 0 && new_domain.next.domain == Some(4));
    }
    #[test]
    fn fixed_seed_does_not_stop_counter_and_plain_noise_has_separate_state() {
        let input = Temporal { seed_fixed: true, ..Temporal::default() };
        let first = State::default().decide(&input);
        let second = first.next.decide(&input);
        assert!(second.gate && second.seed == 0 && second.next.seed == 2);
        assert_eq!(second.next.decide(&Temporal::default()).seed, 2);
        let plain = Temporal { motion: Motion::None, noise_every_frame: true, ..Temporal::default() };
        let first_plain = second.next.decide(&plain);
        let next_plain = first_plain.next.decide(&plain);
        assert!(!first_plain.temporal && !first_plain.gate && first_plain.seed == 0);
        assert_eq!(next_plain.seed, 1);
        let plain_reset = next_plain.next.decide(&Temporal { reset: true, ..plain });
        assert_eq!((plain_reset.seed, plain_reset.next.plain_seed), (0, 1));
        assert_eq!(next_plain.next.seed, 2);
        assert_eq!(next_plain.next.decide(&Temporal { noise_every_frame: false, ..plain }).next.plain_seed, 0);
        let wrap = State { seed: u32::MAX, ..second.next }.decide(&Temporal::default());
        assert_eq!((wrap.seed, wrap.next.seed), (u32::MAX, 0));
    }
    #[test]
    fn estimator_cannot_consume_an_engine_frame_as_its_previous_pyramid() {
        let engine =
            Temporal { motion: Motion::Engine { image: vk::Image::null(), format: vk::Format::R32G32_SFLOAT, scale: [1., 1.] }, ..Temporal::default() };
        let first = State::default().decide(&engine);
        let second = first.next.decide(&engine);
        assert!(second.gate);
        let estimate = second.next.decide(&Temporal::default());
        assert!(!estimate.gate && estimate.seed == 2);
        assert!(estimate.next.decide(&Temporal::default()).gate);
    }
}
