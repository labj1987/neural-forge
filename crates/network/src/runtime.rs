//! Native API lifecycle on one borrowed device. Weights survive rebuilds;
//! recordings and their arena are replaced only after completion. The watchdog
//! policy follows nf_native.cpp. This native adapter is AGPL-3.0-or-later;
//! the reused OpenDLSS-NR graph retains its MIT notice.
use super::{
    device::Context,
    geometry::Geometry,
    graph_owner::{Graph, Weights},
    Frame,
};
use std::{
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

static FELL_BACK: AtomicBool = AtomicBool::new(false);

pub struct Runtime {
    // Recordings and descriptors die before their immutable weights/context.
    graph: Option<Graph>,
    weights: Arc<Weights>,
    ctx: Arc<Context>,
    chain_requested: bool,
    fake_timeouts: u32,
    fake_warm_up: bool,
    captures: (bool, bool),
}
impl Runtime {
    /// # Safety
    /// The borrowed context's handles outlive this owner. No work using its
    /// queues or operands may remain pending when it is rebuilt or dropped.
    pub unsafe fn open(ctx: &Arc<Context>, model: &Path, cache: &Path, chain: bool) -> Result<Self, String> {
        // SAFETY: the caller retains the context and drains work on every exit.
        let weights = unsafe { Weights::load(ctx, model, cache) }?;
        Ok(Self {
            graph: None,
            weights,
            ctx: ctx.clone(),
            chain_requested: chain && !FELL_BACK.load(Ordering::Acquire),
            fake_timeouts: 0,
            fake_warm_up: false,
            captures: (false, false),
        })
    }
    /// The built graph, if any. Its returned recordings inherit open's lifetime
    /// and completion obligations; they may never overlap another execution.
    pub fn graph(&self) -> Option<&Graph> {
        self.graph.as_ref()
    }
    pub fn frame_at(&self, slot: usize) -> Option<Frame> {
        self.graph.as_ref()?.frame_at(slot)
    }
    pub fn stalled(&self) -> bool {
        self.ctx.stalled()
    }
    pub fn weight_bytes(&self) -> (u64, u64) {
        self.weights.weight_bytes()
    }
    pub fn set_captures(&mut self, boundaries: bool, intermediates: bool) {
        self.captures = (boundaries, intermediates);
    }
    /// # Safety
    /// Nothing recorded with the previous build may still be pending, including
    /// inline recordings in the application's command buffers.
    pub unsafe fn build_sizes(&mut self, sizes: &[[u32; 2]], shared: bool) -> Result<Vec<Frame>, String> {
        if self.stalled() {
            return Err("the network's queue stalled earlier; it takes no more work".into());
        }
        validate_sizes(sizes)?;
        if self.captures.1 {
            return Err("unfused intermediate diagnostic recording has not been transferred to Rust".into());
        }
        // SAFETY: the caller drained every prior graph execution before build.
        if unsafe { self.chain_timeouts() }.0 != 0 {
            if self.chain_requested {
                FELL_BACK.store(true, Ordering::Release);
            }
            self.chain_requested = false;
        }
        self.graph = None;
        self.fake_timeouts = 0;
        // Once this live owner observes the process policy, forget_fall_back
        // must not re-enable it; only a newly opened owner may chain again.
        self.chain_requested &= !FELL_BACK.load(Ordering::Acquire);
        let chained = self.chain_requested;
        // SAFETY: old recordings were drained and released, weights are on this
        // exact context, and new_sizes completes every warm-up before return.
        let mut graph = unsafe { Graph::new_sizes_with_captures(&self.ctx, self.weights.clone(), sizes, shared, chained, self.captures.0) };
        // Native watchdog tests inject a completed warm-up's status, never a
        // real GPU hang. Consume the injection only after a successful warm-up.
        if graph.is_ok() && self.fake_warm_up {
            self.fake_warm_up = false;
            self.fake_timeouts = 1;
            graph = Err(super::graph_owner::WARM_UP_CHAIN_TIMEOUT.into());
        }
        let graph = match graph {
            Err(why) if chained && why == super::graph_owner::WARM_UP_CHAIN_TIMEOUT => {
                // The timed-out counter wait finished on the GPU. This differs
                // from a fence timeout, which marks ctx stalled and never retries.
                FELL_BACK.store(true, Ordering::Release);
                self.chain_requested = false;
                self.fake_timeouts = 0;
                unsafe { Graph::new_sizes_with_captures(&self.ctx, self.weights.clone(), sizes, shared, false, self.captures.0) }?
            }
            other => other?,
        };
        let frames = (0..sizes.len()).map(|slot| graph.frame_at(slot).expect("successful graph has every requested slot")).collect();
        self.graph = Some(graph);
        Ok(frames)
    }
    /// # Safety
    /// All executions that could write the mapped status have completed.
    pub unsafe fn chain_timeouts(&self) -> (u32, String) {
        // SAFETY: the completion obligation is forwarded to the graph.
        let (count, mut first) = self.graph.as_ref().map_or_else(|| (0, String::new()), |graph| unsafe { graph.chain_timeouts() });
        if count == 0 && self.fake_timeouts != 0 {
            first = "a faked timeout".into();
        }
        (count.wrapping_add(self.fake_timeouts), first)
    }
    /// # Safety
    /// No execution may overlap the status reset or graph destruction.
    pub unsafe fn fall_back_to_barriers(&mut self) {
        FELL_BACK.store(true, Ordering::Release);
        self.chain_requested = false;
        self.fake_timeouts = 0;
        self.graph = None;
    }
    /// # Safety
    /// No graph execution may overlap these host writes.
    pub unsafe fn reset_chain_timeouts(&mut self) {
        self.fake_timeouts = 0;
        if let Some(graph) = &mut self.graph {
            // SAFETY: the caller drained all writes before resetting status.
            unsafe { graph.reset_chain_timeouts() };
        }
    }
    /// Inject the native watchdog's test status. No GPU command or wait is
    /// altered; a warm-up injection is consumed by the next valid build.
    #[doc(hidden)]
    pub fn fake_chain_timeout(&mut self, in_warm_up: bool) {
        if in_warm_up {
            self.fake_warm_up = true;
        } else {
            self.fake_timeouts = self.fake_timeouts.wrapping_add(1);
        }
    }
}

/// Forget the process policy for networks built from now on. Existing graph
/// recordings keep their own synchronization until their next explicit rebuild.
pub fn forget_fall_back() {
    FELL_BACK.store(false, Ordering::Release);
}

fn validate_sizes(sizes: &[[u32; 2]]) -> Result<(), String> {
    if sizes.is_empty() {
        return Err("no frame size to build the network for".into());
    }
    for &[width, height] in sizes {
        if Geometry::new(width, height).is_none() {
            return Err(format!("no network for a {width}x{height} frame"));
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    #[test]
    fn every_size_is_validated_before_touching_the_previous_build() {
        assert!(super::validate_sizes(&[]).unwrap_err().contains("no frame size"));
        assert!(super::validate_sizes(&[[640, 360], [0, 540]]).unwrap_err().contains("0x540"));
        assert!(super::validate_sizes(&[[640, 360], [u32::MAX, 540]]).is_err());
        assert!(super::validate_sizes(&[[960, 540], [480, 270]]).is_ok());
    }
}
