//! Shared activation placement for sizes that execute serially on one network.
//! Reuses the accepted arena planner; external features and heads stay independent
//! because the layer can populate/read them outside a graph execution.
use super::{activations, arena, geometry::Geometry};
use ash::vk;

pub struct Slot {
    pub geometry: Geometry,
    pub activations: activations::Plan,
    /// IDs in the shared arena are unique across slots. Local launch bindings
    /// continue to use the original activation IDs.
    pub base: usize,
}

pub struct Plan {
    pub slots: Vec<Slot>,
    pub arena: arena::Arena,
}

impl Plan {
    pub fn new(
        extents: &[[u32; 2]],
        blocks: u32,
        sm: u32,
        mut requirements: impl FnMut(u64) -> Result<vk::MemoryRequirements, String>,
    ) -> Result<Self, String> {
        Self::with_chaining(extents, blocks, sm, false, &mut requirements)
    }

    pub fn with_chaining(
        extents: &[[u32; 2]],
        blocks: u32,
        sm: u32,
        chained: bool,
        requirements: impl FnMut(u64) -> Result<vk::MemoryRequirements, String>,
    ) -> Result<Self, String> {
        Self::with_captures(extents, blocks, sm, chained, false, requirements)
    }

    pub fn with_captures(
        extents: &[[u32; 2]],
        blocks: u32,
        sm: u32,
        chained: bool,
        captures: bool,
        mut requirements: impl FnMut(u64) -> Result<vk::MemoryRequirements, String>,
    ) -> Result<Self, String> {
        if extents.is_empty() {
            return Err("no frame size to build the network for".into());
        }
        // Validate every size before querying or allocating anything.
        let geometry =
            extents.iter().map(|&[w, h]| Geometry::new(w, h).ok_or_else(|| format!("no network for a {w}x{h} frame"))).collect::<Result<Vec<_>, _>>()?;
        let mut slots = Vec::new();
        let mut arena_slots = Vec::new();
        let mut base = 0usize;
        for geometry in geometry {
            let mut activations = activations::plan(&geometry, blocks, sm)?;
            if captures {
                for capture in &activations.captures {
                    let epoch = capture.after as u32 + 2;
                    activations.tensors[capture.source.0].lifetime.get_or_insert(arena::Lifetime { first: epoch, last: epoch }).touch(epoch);
                }
            }
            if chained {
                let mut launches = super::schedule::launches(&geometry, blocks, sm)?;
                let barriers = super::chaining::apply(&geometry, blocks, sm, 0, &mut launches)?;
                let epochs = super::chaining::epochs(&barriers);
                for tensor in &mut activations.tensors {
                    if let Some(lifetime) = &mut tensor.lifetime {
                        lifetime.first = *epochs.get((lifetime.first - 2) as usize).ok_or("first activation epoch outside graph")?;
                        lifetime.last = *epochs.get((lifetime.last - 2) as usize).ok_or("last activation epoch outside graph")?;
                    }
                }
            }
            let mut tensors = Vec::new();
            for (id, tensor) in activations.tensors.iter().enumerate() {
                if id == activations.input.0 || id == activations.head.0 {
                    continue;
                }
                let req = requirements(tensor.bytes())?;
                tensors.push(arena::Activation {
                    id: base.checked_add(id).ok_or("activation ID overflow")?,
                    requested_bytes: tensor.bytes(),
                    required_bytes: req.size,
                    alignment: req.alignment,
                    memory_types: req.memory_type_bits,
                    lifetime: tensor.lifetime,
                    external_input: false,
                    external_output: false,
                });
            }
            let next = base.checked_add(activations.tensors.len()).ok_or("activation ID overflow")?;
            slots.push(Slot { geometry, activations, base });
            arena_slots.push(tensors);
            base = next;
        }
        Ok(Self { slots, arena: arena::Arena::plan(&arena_slots)? })
    }

    pub fn placements(&self) -> Result<Vec<(usize, u64, u64)>, String> {
        self.arena
            .placements
            .iter()
            .map(|placement| {
                let slot = self.slots.iter().rev().find(|slot| placement.id >= slot.base).ok_or("arena placement has no slot")?;
                let tensor = slot.activations.tensors.get(placement.id - slot.base).ok_or("arena placement has no tensor")?;
                Ok((placement.id, placement.offset, tensor.bytes()))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn requirements(bytes: u64) -> Result<vk::MemoryRequirements, String> {
        Ok(vk::MemoryRequirements { size: bytes.next_multiple_of(256), alignment: 256, memory_type_bits: 3 })
    }
    #[test]
    fn serial_sizes_share_scratch_but_never_the_external_frame_buffers() {
        for blocks in [31, 71] {
            let a = Plan::new(&[[128, 64]], blocks, 48, requirements).unwrap();
            let b = Plan::new(&[[256, 128]], blocks, 48, requirements).unwrap();
            let both = Plan::new(&[[128, 64], [256, 128]], blocks, 48, requirements).unwrap();
            assert_eq!(both.arena.bytes, a.arena.bytes.max(b.arena.bytes));
            let ids = both.arena.placements.iter().map(|p| p.id).collect::<std::collections::HashSet<_>>();
            assert_eq!(ids.len(), both.arena.placements.len());
            for slot in &both.slots {
                assert!(!ids.contains(&(slot.base + slot.activations.input.0)));
                assert!(!ids.contains(&(slot.base + slot.activations.head.0)));
            }
            assert_eq!(both.placements().unwrap().len(), ids.len());
        }
    }
    #[test]
    fn an_invalid_size_is_refused_before_any_device_query() {
        for sizes in [vec![], vec![[64, 64], [0, 64]], vec![[64, 64], [u32::MAX, 64]]] {
            let plan = Plan::new(&sizes, 31, 48, |_| panic!("invalid size queried the device"));
            assert!(plan.is_err());
        }
    }
    #[test]
    fn diagnostic_copies_follow_publication_and_keep_their_sources_live() {
        use super::super::launch_args::Arguments;
        for blocks in [31, 71] {
            let plan = Plan::with_captures(&[[640, 360], [960, 540]], blocks, 48, false, true, requirements).unwrap();
            for slot in &plan.slots {
                let launches = super::super::schedule::launches(&slot.geometry, blocks, 48).unwrap();
                let names: std::collections::HashSet<_> = slot.activations.captures.iter().map(|c| c.name.as_str()).collect();
                assert_eq!(names.len(), slot.activations.captures.len(), "duplicate capture");
                for block in 0..blocks - 1 {
                    assert!(names.contains(format!("block-{block}").as_str()), "block {block} is missing");
                }
                for capture in &slot.activations.captures {
                    let tensor = &slot.activations.tensors[capture.source.0];
                    let epoch = capture.after as u32 + 2;
                    let life = tensor.lifetime.unwrap();
                    assert!(life.first <= epoch && epoch <= life.last, "{} is read after its lifetime", capture.name);
                    if capture.materialize {
                        assert!(matches!(launches[capture.after].arguments, Arguments::ExpertFfn(_)));
                        assert!(slot.activations.launches[capture.after].fields.contains(&("pStateOut", capture.source)));
                    }
                }
            }
        }
    }
}
