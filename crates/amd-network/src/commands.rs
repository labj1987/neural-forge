//! Setup uploads on the borrowed queue. Frame recording does not submit.
use crate::{
    device::Context,
    memory::{Buffer, MemoryKind},
};
use ash::vk::{self, Handle};
use std::sync::{atomic::Ordering, Arc};
const STAGE_BYTES: usize = 16 << 20;
struct Commands {
    ctx: Arc<Context>,
    pool: vk::CommandPool,
    fence: vk::Fence,
}
impl Drop for Commands {
    fn drop(&mut self) {
        if self.ctx.stalled() {
            return;
        }
        // SAFETY: unsubmitted or successfully completed work; failures before submission are also safe.
        unsafe {
            self.ctx.device.destroy_fence(self.fence, None);
            self.ctx.device.destroy_command_pool(self.pool, None);
        }
    }
}
impl Context {
    /// # Safety
    /// Closure records valid commands for this queue and retains every resource
    /// through completion. If this returns after a timeout, all referenced
    /// resources must use this context's stalled retention rule until teardown.
    pub unsafe fn submit(self: &Arc<Self>, record: impl FnOnce(vk::CommandBuffer) -> Result<(), String>) -> Result<(), String> {
        if self.stalled() {
            return Err("AMD queue stalled; submissions stopped".into());
        }
        let mut owner = Commands { ctx: self.clone(), pool: vk::CommandPool::null(), fence: vk::Fence::null() };
        // SAFETY: fresh private pool for the admitted family; this method owns all host access to it.
        unsafe {
            owner.pool =
                self.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(self.family), None).map_err(|e| e.to_string())?;
            let cmd = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(owner.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
                )
                .map_err(|e| e.to_string())?[0];
            if let Some(init) = self.init_dispatchable {
                init(self.init_user, self.device.handle(), cmd.as_raw() as *mut std::ffi::c_void);
            }
            self.device
                .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(|e| e.to_string())?;
            record(cmd)?;
            self.device.end_command_buffer(cmd).map_err(|e| e.to_string())?;
            owner.fence = self.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| e.to_string())?;
            let buffers = [cmd];
            let submitted = {
                let _guard = self.queue_mutex.lock().unwrap();
                if self.stalled() {
                    return Err("AMD queue stalled during recording".into());
                }
                if let Some(lock) = self.queue_lock {
                    lock(self.queue_user, true);
                }
                let r = self.device.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&buffers)], owner.fence);
                if let Some(lock) = self.queue_lock {
                    lock(self.queue_user, false);
                }
                r
            };
            if let Err(e) = submitted {
                // Submission failure may be device loss; retain every related handle conservatively.
                self.stalled.store(true, Ordering::Release);
                return Err(format!("AMD queue submit: {e}"));
            }
            if let Err(e) = self.device.wait_for_fences(&[owner.fence], true, self.timeout_ns) {
                self.stalled.store(true, Ordering::Release);
                return Err(format!("AMD queue wait: {e}; resources retained until device teardown"));
            }
        }
        Ok(())
    }
    /// Setup only, preserves the reference's 16 MiB staging ceiling.
    /// # Safety
    /// gpu belongs to this context. No other recording uses its affected range.
    pub unsafe fn upload(self: &Arc<Self>, gpu: &Buffer, offset: u64, data: &[u8]) -> Result<(), String> {
        // SAFETY: forwarded caller contract; callback fills only the provided
        // staging slice from the checked source range.
        unsafe {
            self.upload_with(gpu, offset, data.len(), |at, stage| {
                stage.copy_from_slice(&data[at..at + stage.len()]);
                Ok(())
            })
        }
    }
    /// Produce a weight arena one staging piece at a time, as nrvk::upload_with
    /// does. A sparse Blob need never become one contiguous host allocation.
    /// # Safety
    /// gpu belongs to this context and its affected range has no other users.
    /// fill must fully initialize the supplied slice before returning success.
    pub unsafe fn upload_with(
        self: &Arc<Self>,
        gpu: &Buffer,
        offset: u64,
        bytes: usize,
        mut fill: impl FnMut(usize, &mut [u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        if !Arc::ptr_eq(self, &gpu.ctx) {
            return Err("AMD upload buffer belongs to another context".into());
        }
        if offset.checked_add(bytes as u64).is_none_or(|end| end > gpu.bytes) || !offset.is_multiple_of(4) || !bytes.is_multiple_of(4) {
            return Err("AMD upload range must be in bounds and four-byte aligned".into());
        }
        if bytes == 0 {
            return Ok(());
        }
        let mut stage = self.buffer(bytes.min(STAGE_BYTES) as u64, MemoryKind::Staging)?;
        for at in (0..bytes).step_by(STAGE_BYTES) {
            let n = STAGE_BYTES.min(bytes - at);
            // SAFETY: stage is private and its previous submit was completed.
            fill(at, &mut (unsafe { stage.mapped_mut()? })[..n])?;
            // SAFETY: private staging and caller's exclusive destination range survive submit, including stalled retention.
            unsafe {
                self.submit(|cmd| {
                    let r = vk::BufferCopy { src_offset: 0, dst_offset: offset + at as u64, size: n as u64 };
                    self.device.cmd_copy_buffer(cmd, stage.raw, gpu.raw, &[r]);
                    transfer_to_consumers(&self.device, cmd);
                    Ok(())
                })
            }?;
        }
        Ok(())
    }

    /// Setup/test readback in pieces of at most 16 MiB.
    /// # Safety
    /// gpu belongs to this context and every other user of this range is
    /// drained. On timeout the context retains both buffers until teardown.
    pub unsafe fn download(self: &Arc<Self>, gpu: &Buffer, offset: u64, data: &mut [u8]) -> Result<(), String> {
        if !Arc::ptr_eq(self, &gpu.ctx)
            || offset.checked_add(data.len() as u64).is_none_or(|end| end > gpu.bytes)
            || !offset.is_multiple_of(4)
            || !data.len().is_multiple_of(4)
        {
            return Err("AMD download buffer or range is invalid".into());
        }
        if data.is_empty() {
            return Ok(());
        }
        let mut stage = self.buffer(data.len().min(STAGE_BYTES) as u64, MemoryKind::Staging)?;
        for (i, chunk) in data.chunks_mut(STAGE_BYTES).enumerate() {
            // SAFETY: the caller drained other users; both buffers remain live.
            unsafe {
                self.submit(|cmd| {
                    let b = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER)
                        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)];
                    self.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
                    let r = vk::BufferCopy { src_offset: offset + (i * STAGE_BYTES) as u64, dst_offset: 0, size: chunk.len() as u64 };
                    self.device.cmd_copy_buffer(cmd, gpu.raw, stage.raw, &[r]);
                    let b = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                        .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                    self.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
                    Ok(())
                })
            }?;
            // SAFETY: this submission completed, coherent staging is exclusive.
            chunk.copy_from_slice(&(unsafe { stage.mapped_mut()? })[..chunk.len()]);
        }
        Ok(())
    }
}
/// # Safety
/// cmd is recording on this device outside a render pass. All dependencies
/// refer to compute storage writes/reads on the same serialized queue.
pub unsafe fn compute_barrier(device: &ash::Device, cmd: vk::CommandBuffer) {
    let b = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
    // SAFETY: caller's command buffer contract, local dependency storage.
    unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b)) };
}
pub(crate) unsafe fn transfer_to_consumers(device: &ash::Device, cmd: vk::CommandBuffer) {
    let b = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER)
        .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)];
    // SAFETY: called directly after a private setup copy on this command buffer.
    unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b)) };
}

/// Invalidate-only between RDNA 4 graph dispatches. This is valid only for
/// this admitted gfx12/RADV arena contract; surrounding passes use full barriers.
/// # Safety
/// Same as compute_barrier; both dispatches are this crate's pinned modules.
pub unsafe fn invalidate_barrier(device: &ash::Device, cmd: vk::CommandBuffer) {
    let b = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
    // SAFETY: caller's narrow gfx12 recording contract; local dependency data.
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
    }
}
