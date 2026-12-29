//! Neural Forge frame recording and temporal ownership (AGPL-3.0-or-later).
use super::{
    device::Context,
    frame_passes::Passes,
    frame_plan::{BufferId as B, ImageId as I, PassId as P},
    frame_storage::Storage,
    graph_owner::Kernel,
    Frame,
};
use ash::vk;
use std::sync::Arc;

#[derive(Default)]
struct FrameState {
    initialized: bool,
    reset: bool,
}
impl FrameState {
    fn begin(&mut self, reset: bool) -> bool {
        self.reset = reset || !self.initialized;
        self.reset
    }
    fn history_weight(&self, reset: bool, motion: bool) -> f32 {
        if reset || self.reset {
            0.0
        } else if motion {
            0.9
        } else {
            0.6
        }
    }
}

/// Resources survive all recorded work; callers drain before dropping or resizing.
/// Fields release descriptor sets before their images/buffers.
pub struct Owner {
    ctx: Arc<Context>,
    passes: Passes,
    pub storage: Storage,
    noise: Kernel,
    device: ash::Device,
    field: [u32; 2],
    features: u64,
    state: FrameState,
    parity: bool,
    source_format: vk::Format,
    temporal: [f32; 6],
    motion: bool,
}
impl Owner {
    /// # Safety
    /// The graph belongs to ctx and survives this owner and all its recordings.
    pub unsafe fn new(ctx: &Arc<Context>, size: [u32; 2], graph: &Frame) -> Result<Self, String> {
        let storage = Storage::new(ctx, size[0], size[1])?;
        // SAFETY: caller retains graph; storage is retained in this owner.
        let passes = unsafe { Passes::new(ctx, &storage, graph) }?;
        let noise = Kernel::load(ctx, "nr_before_noise", None)?;
        let features = ctx.address(graph.features);
        Ok(Self {
            ctx: ctx.clone(),
            passes,
            storage,
            noise,
            device: ctx.device.clone(),
            field: [graph.field_width, graph.field_height],
            features,
            state: FrameState::default(),
            parity: false,
            source_format: vk::Format::UNDEFINED,
            temporal: [0.; 6],
            motion: false,
        })
    }
    fn image(&self, id: I) -> vk::Image {
        self.storage.image(id).raw
    }
    fn buffer(&self, id: B) -> vk::Buffer {
        self.storage.buffer(id).raw
    }
    fn size(&self) -> [u32; 2] {
        self.storage.plan.images[0].extent
    }
    fn padded(&self) -> [u32; 2] {
        self.storage.plan.images[1].extent
    }

    /// # Safety
    /// cmd is open on this device. Input/motion are GENERAL, sized to this frame,
    /// and remain live until completion. Executions sharing this owner serialize.
    #[allow(clippy::too_many_arguments)] // The accepted frame ABI names each image and temporal input.
    pub unsafe fn begin(
        &mut self,
        cmd: vk::CommandBuffer,
        input: vk::Image,
        format: vk::Format,
        motion: vk::Image,
        motion_format: vk::Format,
        reset: bool,
        seed: u32,
        controls: &[u32; 5],
        temporal: &[f32; 6],
    ) -> Result<(), String> {
        if motion != vk::Image::null() && motion_format != vk::Format::R16G16_SFLOAT {
            return Err("NR before expects half2 motion vectors".into());
        }
        if format != vk::Format::R16G16B16A16_SFLOAT {
            // SAFETY: physical device belongs to ctx and properties is writable.
            let properties = unsafe { self.ctx.instance.get_physical_device_format_properties(self.ctx.physical, format) };
            let required = (vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST).as_raw();
            if properties.optimal_tiling_features.as_raw() & required != required {
                return Err("NR input format cannot round-trip through the HDR staging image".into());
            }
        }
        let reset = self.state.begin(reset);
        self.source_format = format;
        self.motion = motion != vk::Image::null();
        self.temporal = *temporal;
        let [w, h] = self.size();
        let [pw, ph] = self.padded();
        let [fw, fh] = self.field;
        // SAFETY: caller owns and orders external images; every internal handle,
        // range and NVX argument is retained by this owner through completion.
        unsafe {
            memory(&self.device, cmd, Barrier::BeforeTransfer);
            if !self.state.initialized {
                for id in [I::Colour, I::Encoded, I::Answer, I::HistoryA, I::HistoryB] {
                    image_barrier(&self.device, cmd, self.image(id), vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
                }
            }
            if reset {
                for id in [B::History, B::Adaptation, B::GainA, B::GainB, B::Thumbnail] {
                    self.zero(cmd, id);
                }
            }
            self.zero(cmd, B::Histogram);
            self.copy_colour(cmd, input, self.image(I::Colour));
            if self.motion {
                image_barrier(&self.device, cmd, motion, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                self.device.cmd_copy_image_to_buffer(cmd, motion, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, self.buffer(B::Motion), &[region(w, h)]);
                image_barrier(&self.device, cmd, motion, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
            } else {
                self.zero(cmd, B::Motion);
            }
            let mut p = [0u32; 60];
            p[..8].copy_from_slice(&[fw, fh, w, h, pw, if reset { 0 } else { seed }, u32::from(!reset && self.motion), u32::from(self.parity)]);
            for i in 0..4 {
                p[8 + i] = temporal[i].to_bits();
            }
            p[12..17].copy_from_slice(controls);
            p[17] = if self.motion { temporal[4] } else { 0. }.to_bits();
            p[18] = if self.motion { temporal[5] } else { 0. }.to_bits();
            p[19] = 2f32.to_bits();
            self.device.cmd_update_buffer(cmd, self.buffer(B::Parameters), 0, bytemuck::cast_slice(&p));
            memory(&self.device, cmd, Barrier::Transfer);
            self.dispatch(cmd, P::Exposure, &[w, h, 0.6f32.to_bits(), 0.05f32.to_bits(), 0, 0], [w.div_ceil(64), h.div_ceil(64)]);
            self.dispatch(cmd, P::Exposure, &[w, h, 0.6f32.to_bits(), 0.05f32.to_bits(), 1, 0], [1, 1]);
            self.dispatch(cmd, P::Encode, &[w, h, pw, ph, 3f32.to_bits(), 1], [pw.div_ceil(8), ph.div_ceil(8)]);
            let cut = [w, h, 40, u32::from(!reset)];
            self.dispatch(cmd, P::Scene, &cut, [(w.div_ceil(8) * h.div_ceil(8)).div_ceil(256), 1]);
            self.dispatch(cmd, P::Decide, &cut, [1, 1]);
            self.dispatch(cmd, P::Seed, &[], [1, 1]);
            let uniform = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::UNIFORM_READ)];
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &uniform,
                &[],
                &[],
            );
            self.dispatch(cmd, P::Preprocess, &[], [fw.div_ceil(8), fh.div_ceil(8)]);
            let noise_seed = if reset { 0 } else { seed };
            let exposure = self.storage.buffer(B::Exposure).address + 8;
            let args = [
                std::ptr::from_ref(&self.features).cast(),
                std::ptr::from_ref(&fw).cast(),
                std::ptr::from_ref(&fh).cast(),
                std::ptr::from_ref(&noise_seed).cast(),
                std::ptr::from_ref(&exposure).cast(),
            ];
            let launch = super::launch_args::Launch {
                entry: "nr_before_noise".into(),
                arguments: super::launch_args::Arguments::Noise(super::launch_args::Noise {
                    features: self.features,
                    width: fw,
                    height: fh,
                    seed: noise_seed,
                    seed_buffer: exposure,
                }),
                grid: [(fw * fh).div_ceil(256), 1, 1],
                block: [256, 1, 1],
                shared_bytes: 0,
            };
            self.ctx.launch.record(cmd, self.noise.function, &launch, &args)?;
            memory(&self.device, cmd, Barrier::Compute);
        }
        self.state.initialized = true;
        Ok(())
    }
    /// # Safety
    /// begin and graph execution precede this in cmd; its external image and all
    /// resources remain live. reset is the same flag supplied to begin.
    pub unsafe fn end(&mut self, cmd: vk::CommandBuffer, input: vk::Image, reset: bool) {
        let history_weight = self.state.history_weight(reset, self.motion);
        let [w, h] = self.size();
        let [pw, ph] = self.padded();
        // SAFETY: caller's recording contract; all internal ranges match the
        // proven allocation/descriptor plan and the reference push layouts.
        unsafe {
            memory(&self.device, cmd, Barrier::Compute);
            self.dispatch(cmd, P::Composite, &[], [w.div_ceil(8), h.div_ceil(8)]);
            memory(&self.device, cmd, Barrier::Transfer);
            image_barrier(&self.device, cmd, self.image(I::Answer), vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            self.device.cmd_copy_buffer_to_image(cmd, self.buffer(B::Answer), self.image(I::Answer), vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region(pw, ph)]);
            image_barrier(&self.device, cmd, self.image(I::Answer), vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL);
            let mut p = [
                w,
                h,
                pw,
                ph,
                3f32.to_bits(),
                1,
                0,
                u32::from(self.parity),
                history_weight.to_bits(),
                0,
                self.temporal[4].to_bits(),
                self.temporal[5].to_bits(),
                self.temporal[0].to_bits(),
                self.temporal[1].to_bits(),
                if self.motion { 2 } else { 0 },
                1,
            ];
            self.dispatch(cmd, P::Rr, &p, [w.div_ceil(8), h.div_ceil(8)]);
            p[6] = 1;
            self.dispatch(cmd, P::Rr, &p, [w.div_ceil(8), h.div_ceil(8)]);
            memory(&self.device, cmd, Barrier::Transfer);
            self.copy_colour(cmd, self.image(I::Colour), input);
        }
        self.parity = !self.parity;
    }
    unsafe fn dispatch(&self, cmd: vk::CommandBuffer, pass: P, push: &[u32], grid: [u32; 2]) {
        // SAFETY: only called from begin/end with the matching shader layout.
        unsafe {
            self.passes.dispatch(cmd, pass, self.parity, push, grid);
            memory(&self.device, cmd, Barrier::Compute);
        }
    }
    unsafe fn zero(&self, cmd: vk::CommandBuffer, id: B) {
        // SAFETY: whole owned buffer, four-byte aligned as in the reference.
        unsafe {
            self.device.cmd_fill_buffer(cmd, self.buffer(id), 0, self.storage.buffer(id).bytes, 0);
        }
    }
    unsafe fn copy_colour(&self, cmd: vk::CommandBuffer, from: vk::Image, to: vk::Image) {
        let [w, h] = self.size();
        // SAFETY: both images cover the frame, are GENERAL on entry and restored
        // to GENERAL; caller checks format blit support before recording.
        unsafe {
            image_barrier(&self.device, cmd, from, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            image_barrier(&self.device, cmd, to, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            let layers = layers();
            if self.source_format == vk::Format::R16G16B16A16_SFLOAT {
                let r = vk::ImageCopy::default().src_subresource(layers).dst_subresource(layers).extent(vk::Extent3D { width: w, height: h, depth: 1 });
                self.device.cmd_copy_image(cmd, from, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, to, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[r]);
            } else {
                let offsets = [vk::Offset3D::default(), vk::Offset3D { x: w as i32, y: h as i32, z: 1 }];
                let r = vk::ImageBlit::default().src_subresource(layers).dst_subresource(layers).src_offsets(offsets).dst_offsets(offsets);
                self.device.cmd_blit_image(
                    cmd,
                    from,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    to,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[r],
                    vk::Filter::NEAREST,
                );
            }
            image_barrier(&self.device, cmd, from, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
            image_barrier(&self.device, cmd, to, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL);
        }
    }
}
fn layers() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1)
}
fn region(w: u32, h: u32) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default().image_subresource(layers()).image_extent(vk::Extent3D { width: w, height: h, depth: 1 })
}
enum Barrier {
    Compute,
    Transfer,
    BeforeTransfer,
}
unsafe fn memory(device: &ash::Device, cmd: vk::CommandBuffer, kind: Barrier) {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let (ss, sa, ds, da) = match kind {
        Barrier::Compute => (S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE, S::COMPUTE_SHADER, A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE),
        Barrier::Transfer => (
            S::COMPUTE_SHADER | S::TRANSFER,
            A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE,
            S::COMPUTE_SHADER | S::TRANSFER,
            A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE | A::TRANSFER_READ | A::TRANSFER_WRITE,
        ),
        Barrier::BeforeTransfer => (S::COMPUTE_SHADER | S::TRANSFER, A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE, S::TRANSFER, A::TRANSFER_WRITE),
    };
    let b = [vk::MemoryBarrier2::default().src_stage_mask(ss).src_access_mask(sa).dst_stage_mask(ds).dst_access_mask(da)];
    // SAFETY: caller supplies a live open command buffer; barrier payload is local.
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
    }
}
unsafe fn image_barrier(device: &ash::Device, cmd: vk::CommandBuffer, image: vk::Image, before: vk::ImageLayout, after: vk::ImageLayout) {
    let access = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
    let b = [vk::ImageMemoryBarrier::default()
        .src_access_mask(if before == vk::ImageLayout::UNDEFINED { vk::AccessFlags::empty() } else { access })
        .dst_access_mask(access)
        .old_layout(before)
        .new_layout(after)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1))];
    // SAFETY: caller orders a live image in the stated layout; payload is local.
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &b,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn implicit_first_frame_reset_survives_begin_for_end() {
        let mut state = FrameState::default();
        assert!(state.begin(false));
        state.initialized = true;
        for motion in [false, true] {
            assert_eq!(state.history_weight(false, motion), 0.0);
        }
        assert!(!state.begin(false));
        assert_eq!(state.history_weight(false, false), 0.6);
        assert_eq!(state.history_weight(false, true), 0.9);
        assert!(state.begin(true));
        assert_eq!(state.history_weight(false, true), 0.0);
        assert!(!state.begin(false));
        assert_eq!(state.history_weight(true, true), 0.0);
    }
}
