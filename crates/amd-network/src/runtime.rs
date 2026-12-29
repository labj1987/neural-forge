//! Per-feature lifecycle, shaped like crates/network's runtime owner. The
//! caller owns device admission and GPU/command-buffer retirement; no timer
//! constitutes completion. A graph is built off the render/UI threads.
use crate::{
    device::Context,
    frame_owner::{History, Owner},
    graph::Graph,
    graph_plan::GraphPlan,
    pack::Pack,
    Model,
};
use ash::vk;
use std::{
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

pub struct Runtime {
    // Descriptors/resources drop before the context. The caller has drained
    // and reset every command buffer before replacement or destruction.
    owner: Option<Owner>,
    pack: Vec<u8>,
    model: Model,
    ctx: Arc<Context>,
    cache: PathBuf,
    cache_notice: Option<String>,
}

#[derive(Clone, Copy, Debug)]
pub struct Build {
    pub size: [u32; 2],
    pub history: History,
    pub depth: bool,
    pub colour_format: vk::Format,
    /// Bound for the CPU materialized weight blob; Vulkan allocations also
    /// obey the independent Context memory limit.
    pub max_weight_bytes: u64,
}

impl Runtime {
    /// Explicit prepared-pack and cache paths, both Neural Forge-owned. This
    /// does not discover XDG paths or extract a DLL. All four model forms use
    /// the same lifecycle. max_pack_bytes bounds the read before allocation.
    /// # Safety
    /// ctx's borrowed device outlives this runtime; every recorded use must
    /// finish and its command buffer be reset/freed before rebuild or drop.
    pub unsafe fn open(ctx: &Arc<Context>, model: Model, pack: &Path, cache: &Path, max_pack_bytes: usize) -> Result<Self, String> {
        let file = std::fs::File::open(pack).map_err(|e| format!("Prepared AMD model is missing: {e}. Prepare your own nvngx_dlssnr.dll 310.9.16 first."))?;
        let limit = u64::try_from(max_pack_bytes).map_err(|_| "AMD host pack limit exceeds u64")?;
        if limit == 0 || file.metadata().map_err(|e| e.to_string())?.len() > limit {
            return Err("prepared AMD model exceeds its host-memory limit".into());
        }
        let mut bytes = Vec::new();
        file.take(limit.saturating_add(1)).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
        if bytes.len() > max_pack_bytes {
            return Err("prepared AMD model grew beyond its host-memory limit".into());
        }
        Pack::parse(&bytes)?;
        // Cache failure is informational: rendering remains possible uncached.
        let cache_notice = ctx.load_pipeline_cache(cache).err();
        Ok(Self { owner: None, pack: bytes, model, ctx: ctx.clone(), cache: cache.into(), cache_notice })
    }
    pub fn owner(&self) -> Option<&Owner> {
        self.owner.as_ref()
    }
    pub fn owner_mut(&mut self) -> Option<&mut Owner> {
        self.owner.as_mut()
    }
    pub fn stalled(&self) -> bool {
        self.ctx.stalled()
    }
    pub fn cache_notice(&self) -> Option<&str> {
        self.cache_notice.as_deref()
    }
    /// Build an exact frame extent. Ordinary resize/model/history changes
    /// start fresh. Explicit carry_history remains an Owner operation, needing
    /// two retained owners and a caller-ordered command buffer.
    /// # Safety
    /// All earlier owner uses have completed AND every command buffer naming
    /// it was reset/freed. No recording or queue use overlaps this replacement.
    pub unsafe fn build_size(&mut self, build: Build, progress: &(dyn Fn(usize, usize) + Sync)) -> Result<(), String> {
        if self.stalled() {
            return Err("AMD queue stalled earlier; it takes no more work".into());
        }
        if !crate::frame_image::colour_format(build.colour_format) {
            return Err("unsupported AMD colour format".into());
        }
        let pack = Pack::parse(&self.pack)?;
        // CPU validation precedes dropping the old GPU owner. A GPU allocation
        // failure may leave no build, just as the NVIDIA runtime does; never
        // keep two activation/history arenas live implicitly during rebuild.
        let plan = GraphPlan::new(build.size, self.model, &pack, build.max_weight_bytes)?;
        self.owner = None;
        let graph = Graph::new_with_progress(&self.ctx, self.model, plan, progress)?;
        self.owner = Some(Owner::with_colour_format(&self.ctx, build.size, graph, build.history, build.depth, build.colour_format)?);
        self.cache_notice = self.ctx.save_pipeline_cache(&self.cache).err();
        Ok(())
    }
}
