//! nf_native.cpp::shareActivations (OpenDLSS-NR/Neural Forge port, MIT).
//! Inclusive barrier epochs and stable largest-first placement are arithmetic
//! inputs. Vulkan requirements come from the existing buffer/memory border.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lifetime {
    pub first: u32,
    pub last: u32,
}
impl Lifetime {
    pub fn touch(&mut self, epoch: u32) {
        self.first = self.first.min(epoch);
        self.last = self.last.max(epoch);
    }
    fn overlaps(self, other: Self) -> bool {
        self.first <= other.last && other.first <= self.last
    }
}
#[derive(Clone, Debug)]
pub struct Activation {
    pub id: usize,
    pub requested_bytes: u64,
    pub required_bytes: u64,
    pub alignment: u64,
    pub memory_types: u32,
    pub lifetime: Option<Lifetime>,
    pub external_input: bool,
    pub external_output: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    pub id: usize,
    pub offset: u64,
    pub bytes: u64,
    pub lifetime: Lifetime,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arena {
    pub placements: Vec<Placement>,
    pub unused: Vec<usize>,
    pub bytes: u64,
    pub before: u64,
    pub alignment: u64,
    pub memory_types: u32,
}
impl Arena {
    /// Slots execute one at a time, sharing the same arena. Each slot's source
    /// order is the activation allocation order; stable ties are observable.
    pub fn plan(slots: &[Vec<Activation>]) -> Result<Self, String> {
        let mut plan = Self { placements: Vec::new(), unused: Vec::new(), bytes: 0, before: 0, alignment: 256, memory_types: u32::MAX };
        for slot in slots {
            let mut mine = Vec::new();
            for a in slot {
                plan.before = plan.before.checked_add(a.requested_bytes).ok_or("activation byte sum overflow")?;
                let Some(mut lifetime) = a.lifetime else {
                    plan.unused.push(a.id);
                    continue;
                };
                if a.alignment == 0 || a.required_bytes < a.requested_bytes || lifetime.first > lifetime.last {
                    return Err("invalid activation requirements or lifetime".into());
                }
                plan.alignment = plan.alignment.max(a.alignment);
                plan.memory_types &= a.memory_types;
                if a.external_input {
                    lifetime.first = 0;
                }
                if a.external_output {
                    lifetime.last = u32::MAX;
                }
                mine.push(Placement { id: a.id, offset: 0, bytes: a.required_bytes, lifetime });
            }
            mine.sort_by_key(|a| std::cmp::Reverse(a.bytes));
            let mut placed: Vec<Placement> = Vec::new();
            for mut p in mine {
                let mut taken: Vec<_> = placed.iter().filter(|q| p.lifetime.overlaps(q.lifetime)).map(|q| (q.offset, q.offset + q.bytes)).collect();
                taken.sort_unstable();
                let mut offset = 0u64;
                for (start, end) in taken {
                    if offset.checked_add(p.bytes).is_some_and(|end| end <= start) {
                        break;
                    }
                    offset = offset.max(end.checked_next_multiple_of(plan.alignment).ok_or("arena alignment overflow")?);
                }
                p.offset = offset;
                plan.bytes = plan.bytes.max(offset.checked_add(p.bytes).ok_or("arena size overflow")?);
                placed.push(p);
            }
            plan.placements.extend(placed);
        }
        if !plan.placements.is_empty() && plan.memory_types == 0 {
            return Err("activations have no common memory type".into());
        }
        Ok(plan)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inclusive_epochs_external_uses_and_stable_ties_preserve_first_fit() {
        let activation = |id, first, last| Activation {
            id,
            requested_bytes: 256,
            required_bytes: 256,
            alignment: 256,
            memory_types: 3,
            lifetime: Some(Lifetime { first, last }),
            external_input: id == 0,
            external_output: id == 3,
        };
        let slot =
            vec![activation(0, 2, 2), activation(1, 2, 3), activation(2, 4, 5), activation(3, 6, 6), Activation { lifetime: None, ..activation(4, 0, 0) }];
        let plan = Arena::plan(&[slot.clone(), slot]).unwrap();
        assert_eq!(
            plan.placements.iter().map(|p| (p.id, p.offset)).collect::<Vec<_>>(),
            vec![(0, 0), (1, 256), (2, 0), (3, 0), (0, 0), (1, 256), (2, 0), (3, 0)]
        );
        assert_eq!(plan.bytes, 512);
        assert_eq!(plan.before, 2560);
        assert_eq!(plan.unused, [4, 4]);
        let mut interval = Lifetime { first: 7, last: 7 };
        interval.touch(3);
        interval.touch(9);
        assert_eq!(interval, Lifetime { first: 3, last: 9 });
        assert!(interval.overlaps(Lifetime { first: 9, last: 10 }));
    }
}
