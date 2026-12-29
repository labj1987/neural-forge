//! The network-owner border. NVIDIA holds and finished frames use the accepted
//! native graph; RDNA 4 uses the accepted AMD owner on finished frames only.
use super::native::{Conditioning, Setup};
use ash::vk;
use neural_forge_amd_network as amd;
use neural_forge_native as nn;
use std::sync::Arc;

pub(crate) enum Network {
    Nvidia(Box<nn::Network>),
    Amd(Box<Amd>),
}
impl Network {
    pub(crate) fn stalled(&self) -> bool {
        match self {
            Self::Nvidia(n) => n.stalled(),
            Self::Amd(n) => n.runtime.stalled(),
        }
    }
    pub(crate) fn weight_bytes(&self) -> nn::WeightBytes {
        match self {
            Self::Nvidia(n) => n.weight_bytes(),
            Self::Amd(n) => {
                let bytes = n.runtime.owner().map_or(0, |o| o.graph().weight_bytes());
                nn::WeightBytes { raw_loaded: bytes, raw: 0, matrices: bytes }
            }
        }
    }
    pub(crate) fn chain_timeout_count(&self) -> u32 {
        match self {
            Self::Nvidia(n) => n.chain_timeout_count(),
            Self::Amd(_) => 0,
        }
    }
    pub(crate) fn chain_timeouts(&self) -> (u32, String) {
        match self {
            Self::Nvidia(n) => n.chain_timeouts(),
            Self::Amd(_) => (0, String::new()),
        }
    }
    pub(crate) fn graph_commands_at(&self, slot: u32) -> vk::CommandBuffer {
        match self {
            Self::Nvidia(n) => n.graph_commands_at(slot),
            Self::Amd(_) => vk::CommandBuffer::null(),
        }
    }
    pub(crate) fn graph_commands_own_at(&self, slot: u32) -> vk::CommandBuffer {
        match self {
            Self::Nvidia(n) => n.graph_commands_own_at(slot),
            Self::Amd(_) => vk::CommandBuffer::null(),
        }
    }
    /// # Safety
    /// All old work completed and recordings were reset before rebuilding.
    pub(crate) unsafe fn build(&mut self, w: u32, h: u32, progress: &(dyn Fn(usize, usize) + Sync)) -> Result<nn::Frame, String> {
        unsafe {
            match self {
                Self::Nvidia(n) => n.build(w, h),
                Self::Amd(n) => n.build_with_progress([w, h], progress),
            }
        }
    }
    /// # Safety
    /// Same retirement contract as build.
    pub(crate) unsafe fn build_sizes(&mut self, sizes: &[(u32, u32)]) -> Result<Vec<nn::Frame>, String> {
        match self {
            Self::Nvidia(n) => unsafe { n.build_sizes(sizes) },
            Self::Amd(_) => Err("AMD finished frames use one exact extent".into()),
        }
    }
    /// # Safety
    /// Every previous recording completed and was reset.
    pub(crate) unsafe fn fall_back_to_barriers(&mut self) {
        if let Self::Nvidia(n) = self {
            unsafe { n.fall_back_to_barriers() }
        }
    }
    /// # Safety
    /// The primary and hold meet the native graph's recording/lifetime contract.
    pub(crate) unsafe fn record_graph_at(&mut self, slot: u32, hold: u32, cmd: vk::CommandBuffer) -> Result<(), String> {
        match self {
            Self::Nvidia(n) => unsafe { n.record_graph_at(slot, hold, cmd) },
            Self::Amd(_) => Err("Inside the upscaler: NVIDIA only".into()),
        }
    }
    /// # Safety
    /// Own primary on setup.family, buffers live in GENERAL/transfer usage;
    /// serial execution, drained and reset before rebuild/drop.
    pub(crate) unsafe fn record_post(&mut self, cmd: vk::CommandBuffer, input: vk::Buffer, bgra: bool, c: &Conditioning) -> Result<(), String> {
        match self {
            Self::Amd(n) => unsafe { n.record(cmd, input, bgra, c) },
            Self::Nvidia(_) => Err("not an AMD owner".into()),
        }
    }
}

struct Images {
    convert: [amd::kernel::Kernel; 2],
    byte: [Arc<amd::memory::Image>; 2],
    float: Arc<amd::memory::Image>,
    head: amd::memory::Buffer,
    size: [u32; 2],
}
pub(crate) struct Amd {
    images: Option<Images>,
    runtime: amd::runtime::Runtime,
    ctx: Arc<amd::device::Context>,
}
impl Amd {
    /// # Safety
    /// Setup is recorded only after successful AMD device negotiation. The
    /// next-loader handles stay live through close and every recording reset.
    pub(crate) unsafe fn open(device: vk::Device, setup: Setup, choice: u32) -> Result<Network, nn::OpenError> {
        let make = || -> Result<Self, String> {
            unsafe {
                let entry = ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: setup.gipa });
                let instance = ash::Instance::load(entry.static_fn(), setup.instance);
                let device = ash::Device::load(instance.fp_v1_0(), device);
                let queue = device.get_device_queue(setup.family, setup.index);
                crate::loader_data::initialize_queue(device.handle(), queue).map_err(|e| e.to_string())?;
                let enabled = amd::device::Features::required();
                let ctx = amd::device::Context::borrow(amd::device::Open {
                    entry: &entry,
                    instance,
                    physical: setup.physical,
                    device,
                    queue,
                    family: setup.family,
                    enabled: &enabled,
                    extensions: amd::device::REQUIRED_EXTENSIONS,
                    queue_lock: setup.shared.map(|_| queue_lock as amd::device::QueueLock),
                    queue_user: setup.shared.map_or(std::ptr::null_mut(), |q| std::ptr::from_ref(q).cast_mut().cast()),
                    init_dispatchable: Some(super::native::init_dispatchable),
                    init_user: std::ptr::null_mut(),
                    timeout_ns: crate::FENCE_WAIT_TIMEOUT.as_nanos() as u64,
                    memory_limit: 32 << 30,
                })?;
                let model = if choice == neural_forge_protocol::enums::network::SMALL { amd::Model::Small } else { amd::Model::Full };
                let pack = super::native::model_dir().join("amd").join(format!("{}.bin", model.name()));
                let cache = crate::dump::captures_dir().with_file_name("cache").join("amd").join(format!("{}.bin", model.name()));
                let runtime = amd::runtime::Runtime::open(&ctx, model, &pack, &cache, 512 << 20)?;
                if let Some(why) = runtime.cache_notice() {
                    crate::log!("[native] AMD pipeline cache: {why}");
                }
                crate::log!("[native] AMD: finished frame only. Inside the upscaler: NVIDIA only; running {}", model.name());
                Ok(Self { images: None, runtime, ctx })
            }
        };
        make().map(|a| Network::Amd(Box::new(a))).map_err(|message| nn::OpenError { message, stalled: false })
    }
    #[cfg(test)]
    unsafe fn build(&mut self, size: [u32; 2]) -> Result<nn::Frame, String> {
        unsafe { self.build_with_progress(size, &|_, _| {}) }
    }
    unsafe fn build_with_progress(&mut self, size: [u32; 2], progress: &(dyn Fn(usize, usize) + Sync)) -> Result<nn::Frame, String> {
        self.images = None;
        unsafe {
            self.runtime.build_size(
                amd::runtime::Build {
                    size,
                    history: amd::frame_owner::History::Float16,
                    depth: false,
                    colour_format: vk::Format::R32G32B32A32_SFLOAT,
                    max_weight_bytes: 512 << 20,
                },
                progress,
            )
        }?;
        let ctx = &self.ctx;
        let byte = [
            Arc::new(ctx.image_with_sampling(size, vk::Format::R8G8B8A8_UNORM, Some(amd::memory::Sampling::Colour), false)?),
            Arc::new(ctx.image_with_sampling(size, vk::Format::B8G8R8A8_UNORM, Some(amd::memory::Sampling::Colour), false)?),
        ];
        let float = Arc::new(ctx.image(size, vk::Format::R32G32B32A32_SFLOAT, false, true)?);
        // Reuse the reference host's compute blit, so this path also works on
        // RADV's compute-only queues without a graphics packet or queue wait.
        let pipeline = amd::kernel::Pipeline::compute_blit(ctx)?;
        let convert = [0, 1].map(|i| {
            amd::kernel::Kernel::new(
                &pipeline,
                vec![
                    amd::kernel::Binding::Image(byte[i].clone(), vk::ImageLayout::GENERAL),
                    amd::kernel::Binding::StorageImage(float.clone(), vk::ImageLayout::GENERAL),
                ],
            )
        });
        let [a, b] = convert;
        let images =
            Images { convert: [a?, b?], byte, float, head: ctx.buffer(u64::from(size[0]) * u64::from(size[1]) * 16, amd::memory::MemoryKind::Device)?, size };
        unsafe {
            ctx.submit(|cmd| {
                for image in [&images.byte[0], &images.byte[1], &images.float] {
                    amd::frame_image::barrier(ctx.device(), cmd, image.raw(), vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
                }
                Ok(())
            })
        }?;
        let frame = nn::Frame {
            field_width: size[0],
            field_height: size[1],
            features: images.head.raw(),
            features_bytes: images.head.bytes(),
            head: images.head.raw(),
            head_bytes: images.head.bytes(),
            blend_scale: 0.,
            chained: 0,
        };
        self.images = Some(images);
        let ctx = self.ctx.clone();
        let input = ctx.buffer(u64::from(size[0]) * u64::from(size[1]) * 4, amd::memory::MemoryKind::Device)?;
        // As for the NVIDIA build, exercise the entire owner once before it
        // becomes ready. submit retires its primary before the build returns.
        unsafe {
            ctx.submit(|cmd| {
                ctx.device().cmd_fill_buffer(cmd, input.raw(), 0, vk::WHOLE_SIZE, 0);
                self.record(cmd, input.raw(), false, &Conditioning::default())
            })
        }?;
        Ok(frame)
    }
    unsafe fn record(&mut self, cmd: vk::CommandBuffer, input: vk::Buffer, bgra: bool, c: &Conditioning) -> Result<(), String> {
        let images = self.images.as_ref().ok_or("AMD frame is not built")?;
        let [w, h] = images.size;
        let byte = &images.byte[usize::from(bgra)];
        let copy = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
            .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
        unsafe {
            let device = self.ctx.device();
            let barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::MEMORY_READ)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)];
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
            amd::frame_image::barrier(device, cmd, byte.raw(), vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            device.cmd_copy_buffer_to_image(cmd, input, byte.raw(), vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[copy]);
            let float = amd::frame_image::Region::whole(images.float.raw(), vk::Format::R32G32B32A32_SFLOAT, images.size);
            amd::frame_image::barrier(device, cmd, byte.raw(), vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL);
            amd::frame_image::barrier(device, cmd, images.float.raw(), vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL);
            images.convert[usize::from(bgra)].record(cmd, &[0, 0, w, h, 0, 0, w, h, 0, 0], [w.div_ceil(8), h.div_ceil(8), 1])?;
            amd::frame_image::barrier(device, cmd, images.float.raw(), vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL);
            let owner = self.runtime.owner_mut().ok_or("AMD owner is not ready")?;
            let controls = amd::graph::Controls {
                style: c.style,
                intensity: c.intensity,
                tone: c.local_tone,
                structure: c.local_structure,
                skin: c.skin_structure,
                automatic_mask: c.auto_mask,
                grade_acceleration: true,
            };
            owner.begin_frame(cmd, amd::frame_owner::Frame { colour: float, target: None }, &controls, &finished_temporal())?;
            owner.record_graph(cmd)?;
            owner.end(cmd)?;
            amd::frame_image::barrier(device, cmd, images.float.raw(), vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            device.cmd_copy_image_to_buffer(cmd, images.float.raw(), vk::ImageLayout::TRANSFER_SRC_OPTIMAL, images.head.raw(), &[copy]);
            amd::frame_image::barrier(device, cmd, images.float.raw(), vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ)],
                &[],
                &[],
            );
        }
        Ok(())
    }
}
fn finished_temporal() -> amd::frame_owner::Temporal {
    amd::frame_owner::Temporal { motion: amd::frame_owner::Motion::None, depth: None, reset: true, seed_fixed: true, ..Default::default() }
}
unsafe extern "C" fn queue_lock(user: *mut std::ffi::c_void, lock: bool) {
    // SAFETY: user is the process-lived SharedQueue supplied at construction.
    unsafe { crate::shared_queue::c_lock(user, i32::from(lock)) }
}

#[cfg(test)]
mod card;

#[cfg(test)]
mod tests {
    #[test]
    fn amd_finished_frames_never_carry_history_or_motion() {
        for _ in 0..2 {
            let t = super::finished_temporal();
            assert!(t.reset && t.seed_fixed);
            assert!(matches!(t.motion, neural_forge_amd_network::frame_owner::Motion::None));
            assert!(t.depth.is_none());
        }
    }
}
