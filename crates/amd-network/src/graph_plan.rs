//! The native graph's two-pass arena probe and final CPU plan. Ported from
//! nr_graph.cpp (mochizuki0323, MIT). No Vulkan work is performed by this module.
use crate::{
    arena,
    geometry::Geometry,
    linking::{self, Linked},
    lowering::{Initial, Merged},
    materialize::Weights,
    pack::Pack,
    plan::Plan,
    Model,
};
use std::collections::BTreeMap;

pub struct GraphPlan {
    pub plan: Plan,
    pub layout: arena::Layout,
    pub weights: Weights,
    pub weights_end: u64,
    pub weights_hash: u64,
    pub initial: Initial,
    pub merged: Merged,
    pub linked: Linked,
}
/// Actual lowering accesses and conservative tile-link eligibility determine
/// lifetime spans. The final build checks every omitted barrier against these.
pub fn probe(initial: &Initial, merged: &Merged, geometry: &Geometry, plain_offsets: &BTreeMap<i32, u64>) -> Result<arena::Layout, String> {
    let accesses = arena::Accesses(initial.used.iter().map(|(&k, &s)| (k, arena::Span { first: s[0] as u32, last: s[1] as u32 })).collect());
    let dead = initial.dead.iter().map(|(&k, &s)| (k, s as u32)).collect();
    let ds = &merged.dispatches;
    let tick = ds.iter().position(|d| d.kernel == "fswin32").unwrap_or(ds.len());
    let big = linking::big_frame(ds);
    let mut dispatches = Vec::with_capacity(ds.len());
    for (i, d) in ds.iter().enumerate() {
        let joined = merged.epoch_word.is_some()
            && i >= tick
            && ds.get(i + 1).is_some_and(|q| linking::pair(&d.kernel, &q.kernel) && !linking::big_barrier(&d.kernel, &q.kernel, big));
        dispatches.push(arena::Dispatch {
            steps: arena::Span { first: d.span[0] as u32, last: d.span[1] as u32 },
            persistent: linking::persistent(&d.kernel),
            joined,
        });
    }
    arena::Layout::new(arena::Probe {
        sizes: &geometry.sizes,
        overread: &initial.overread,
        plain_offsets,
        accesses: &accesses,
        dead: &dead,
        dispatches: &dispatches,
    })
}
impl GraphPlan {
    pub fn new(source: [u32; 2], model: Model, pack: &Pack<'_>, weight_limit: u64) -> Result<Self, String> {
        let plan = Plan::new(source, model)?;
        let geometry = Geometry::new(&plan, model)?;
        let mut weights = Weights::new(&plan, model, pack, weight_limit)?;
        let weights_end = weights.blob.len();
        let weights_hash = weights.blob.prefix_key(weights_end)?;
        let (plain, total) = geometry.plain_offsets(&plan);
        let initial_probe = Initial::new(&plan, &geometry, &weights, &plain, source)?;
        let merged_probe = Merged::new(&initial_probe, &mut weights, total)?;
        let layout = probe(&initial_probe, &merged_probe, &geometry, &plain)?;
        // Probe records refer to plain offsets; retain the already transformed
        // weights and rebuild only their extent-dependent records.
        weights.blob.truncate(weights_end)?;
        let initial = Initial::new(&plan, &geometry, &weights, &layout.offsets, source)?;
        let merged = Merged::new(&initial, &mut weights, layout.bytes)?;
        if merged.dispatches.len() != merged_probe.dispatches.len()
            || merged.dispatches.iter().zip(&merged_probe.dispatches).any(|(a, b)| a.span != b.span || a.kernel != b.kernel || a.grid != b.grid)
        {
            return Err("AMD final lowering differs from its arena probe".into());
        }
        let linked = Linked::new(&merged, &mut weights, source[1], &plan, model)?;
        let tick = merged_probe.dispatches.iter().position(|d| d.kernel == "fswin32").unwrap_or(merged_probe.dispatches.len());
        let big = linking::big_frame(&merged_probe.dispatches);
        for (i, &joined) in linked.no_barrier_after.iter().enumerate() {
            if joined
                && (i < tick
                    || merged_probe.dispatches.get(i + 1).is_none_or(|q| {
                        !linking::pair(&merged_probe.dispatches[i].kernel, &q.kernel)
                            || linking::big_barrier(&merged_probe.dispatches[i].kernel, &q.kernel, big)
                    }))
            {
                return Err("AMD final tile link escaped its reserved arena lifetime".into());
            }
        }
        Ok(Self { plan, layout, weights, weights_end, weights_hash, initial, merged, linked })
    }
}
