//! Owned Vulkan timestamp measurements for the native graph. No host clock or
//! driver-global state participates in a sample (OpenDLSS-NR API adaptation).
use super::device::Context;
use ash::vk;
use std::sync::Arc;

pub struct Profile {
    ctx: Arc<Context>,
    pool: vk::QueryPool,
    labels: Vec<String>,
    valid_bits: u32,
}
impl Profile {
    pub(crate) fn new(ctx: &Arc<Context>, labels: Vec<String>) -> Result<Self, String> {
        // SAFETY: the retained context borrows a live physical device.
        let families = unsafe { ctx.instance.get_physical_device_queue_family_properties(ctx.physical) };
        let valid_bits = families.get(ctx.frame_family() as usize).ok_or("missing frame queue family")?.timestamp_valid_bits;
        if valid_bits == 0 {
            return Err("the frame queue does not support GPU timestamps".into());
        }
        let count = u32::try_from(labels.len()).ok().and_then(|n| n.checked_add(1)).ok_or("too many profiling queries")?;
        // SAFETY: a timestamp-only pool, owned here until work completes.
        let pool = unsafe { ctx.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(count), None) }
            .map_err(|e| e.to_string())?;
        Ok(Self { ctx: ctx.clone(), pool, labels, valid_bits })
    }
    pub(crate) unsafe fn begin(&self, cmd: vk::CommandBuffer) {
        // SAFETY: the caller retains the pool through cmd's completion. It is
        // freshly allocated and has no pending reset or writes.
        unsafe {
            self.ctx.device.cmd_reset_query_pool(cmd, self.pool, 0, self.labels.len() as u32 + 1);
            self.ctx.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::TOP_OF_PIPE, self.pool, 0);
        }
    }
    pub(crate) unsafe fn after_dispatch(&self, cmd: vk::CommandBuffer, index: usize) {
        if index < self.labels.len() {
            // SAFETY: each dispatch has one unique query within the pool.
            unsafe { self.ctx.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::BOTTOM_OF_PIPE, self.pool, index as u32 + 1) };
        }
    }
    /// # Safety
    /// The recorded command buffer has completed on its frame queue.
    pub unsafe fn results(&self) -> Result<Vec<(String, f64)>, String> {
        let mut ticks = vec![0u64; self.labels.len() + 1];
        // SAFETY: writable output covers the pool, and recorded work completed.
        // No WAIT flag: incorrect caller completion cannot block the UI thread.
        unsafe { self.ctx.device.get_query_pool_results(self.pool, 0, &mut ticks, vk::QueryResultFlags::TYPE_64) }.map_err(|e| e.to_string())?;
        let period = f64::from(self.ctx.properties.limits.timestamp_period) / 1_000_000.0;
        Ok(self.labels.iter().zip(ticks.windows(2)).map(|(name, pair)| (name.clone(), elapsed(pair[0], pair[1], self.valid_bits) as f64 * period)).collect())
    }
}
fn elapsed(before: u64, after: u64, valid_bits: u32) -> u64 {
    let mask = if valid_bits >= 64 { u64::MAX } else { (1u64 << valid_bits) - 1 };
    after.wrapping_sub(before) & mask
}
impl Drop for Profile {
    fn drop(&mut self) {
        if self.ctx.stalled() {
            return;
        }
        // SAFETY: the recording contract requires completion before release.
        unsafe { self.ctx.device.destroy_query_pool(self.pool, None) };
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn timestamps_wrap_at_the_queue_width() {
        assert_eq!(super::elapsed(250, 4, 8), 10);
        assert_eq!(super::elapsed(u64::MAX - 3, 6, 64), 10);
        assert_eq!(super::elapsed(42, 52, 36), 10);
    }
}
