//! Resolve the shipped graph's safe records at the Vulkan buffer border.
//! kernels.cpp scratch sizing and tile-counter cursor (OpenDLSS-NR, MIT).
use super::{
    activations,
    auxiliary::Auxiliary,
    geometry::Geometry,
    launch_args::{Arguments, Launch, Scalar},
    resources::{self, Resource},
};
use std::collections::{BTreeMap, HashMap};

pub struct Addresses<'a> {
    pub activations: &'a HashMap<usize, u64>,
    /// Transformed cache keys and raw tensor names, each bound by the owner.
    pub model: &'a HashMap<String, u64>,
    pub scratch: u64,
    pub counters: u64,
    pub error: u64,
    pub dummy: u64,
}
pub struct Plan {
    pub launches: Vec<Launch>,
    pub barriers: Vec<bool>,
    pub scratch_bytes: u64,
    pub counter_bytes: u32,
}
pub fn plan(g: &Geometry, blocks: u32, sm: u32, aux: &BTreeMap<String, Auxiliary>, addresses: &Addresses<'_>) -> Result<Plan, String> {
    with_chaining(g, blocks, sm, aux, addresses, false)
}

pub fn with_chaining(g: &Geometry, blocks: u32, sm: u32, aux: &BTreeMap<String, Auxiliary>, addresses: &Addresses<'_>, chained: bool) -> Result<Plan, String> {
    let mut schedule = super::schedule::launches(g, blocks, sm)?;
    let activations = activations::plan(g, blocks, sm)?;
    let resources = resources::plan(g, blocks, &schedule, aux)?;
    let scratch_bytes = scratch_requirement(&schedule);
    let mut cursor = 0u32;
    for (index, launch) in schedule.iter_mut().enumerate() {
        let mut values = launch.arguments.values();
        let signature = launch.arguments.signature();
        let mut set = |name: &str, value: Scalar| -> Result<(), String> {
            let at = signature.iter().position(|(field, _)| *field == name).ok_or_else(|| format!("missing {name} in {}", launch.entry))?;
            values[at] = value;
            Ok(())
        };
        for &(name, id) in &activations.launches[index].fields {
            set(name, Scalar::U64(*addresses.activations.get(&id.0).ok_or("unbound activation")?))?;
        }
        for (name, resource) in &resources[index].addresses {
            let address = match resource {
                Resource::Weight { key, offset } => addresses.model.get(key).ok_or("unbound weight")?.checked_add(*offset).ok_or("weight address overflow")?,
                Resource::Auxiliary(name) => *addresses.model.get(name).ok_or("unbound auxiliary")?,
            };
            set(name, Scalar::U64(address))?;
        }
        for &(name, value) in &resources[index].scalars {
            set(name, value)?;
        }
        if signature.iter().any(|(name, _)| *name == "pError") {
            set("pError", Scalar::U64(addresses.error))?;
        }
        match &launch.arguments {
            Arguments::GemmVit(_) => {
                let splits = launch.grid[2];
                if splits > 1 {
                    let partial = u64::from(splits) * u64::from(launch.grid[1]) * u64::from(launch.grid[0]) * u64::from(launch.block[0] / 32) * 48 * 128;
                    if partial > scratch_bytes {
                        return Err("split-K partials exceed graph scratch".into());
                    }
                    let count =
                        launch.grid[0].checked_mul(launch.grid[1]).and_then(|v| v.checked_mul(4)).ok_or("tile counter size overflow")?.next_multiple_of(16);
                    if cursor.checked_add(count).is_none_or(|end| end > (96 - 72) * 6144) {
                        return Err("graph tile counters exhausted".into());
                    }
                    set("pPartial", Scalar::U64(addresses.scratch))?;
                    set("pCount", Scalar::U64(addresses.counters + 72 * 6144 + u64::from(cursor)))?;
                    cursor += count;
                }
                // The zero-partition route's pPartial/pCount fallbacks are
                // already activation bindings, as are pAux and pRes defaults.
            }
            Arguments::GemmTall(a) if launch.grid[2] > 1 => {
                let bytes = u64::from(launch.grid[2]) * u64::from(a.rows.next_multiple_of(64)) * u64::from(a.nmatrix) * 2;
                if bytes > scratch_bytes {
                    return Err("tall split-K partials exceed graph scratch".into());
                }
                set("pOut16", Scalar::U64(addresses.scratch))?;
            }
            Arguments::Reduce(_) => set("pPartial", Scalar::U64(addresses.scratch))?,
            Arguments::Ops(_) => {
                for name in ["in32", "in16", "in8", "skip8", "aux", "out8", "out16"] {
                    if !activations.launches[index].fields.iter().any(|(field, _)| *field == name)
                        && !resources[index].addresses.iter().any(|(field, _)| *field == name)
                    {
                        set(name, Scalar::U64(addresses.dummy))?;
                    }
                }
            }
            _ => {}
        }
        launch.arguments = Arguments::for_entry(&launch.entry, &values)?;
    }
    let barriers = if chained { super::chaining::apply(g, blocks, sm, addresses.counters, &mut schedule)? } else { vec![true; schedule.len()] };
    Ok(Plan { launches: schedule, barriers, scratch_bytes, counter_bytes: cursor })
}

// Size before binding any launch: split-K launches share this arena but each
// must fit, irrespective of the order in which the graph uses the kernels.
fn scratch_requirement(schedule: &[Launch]) -> u64 {
    schedule
        .iter()
        .map(|launch| match &launch.arguments {
            Arguments::GemmVit(_) if launch.grid[2] > 1 => {
                let [x, y, z] = launch.grid.map(u64::from);
                (16 << 20).max(4 * z * y * x * u64::from(launch.block[0] / 32) * 48 * 128)
            }
            Arguments::GemmTall(a) if launch.grid[2] > 1 => {
                (16 << 20).max(u64::from(launch.grid[2]) * u64::from(a.rows.next_multiple_of(64)) * u64::from(a.nmatrix) * 2)
            }
            _ => 0,
        })
        .max()
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_split_launch_fits_scratch_even_when_the_largest_is_last() {
        let g = Geometry::new(2560, 1440).unwrap();
        let launches = super::super::schedule::launches(&g, 71, 48).unwrap();
        let mut split: Vec<_> =
            launches.into_iter().filter(|l| matches!(l.arguments, Arguments::GemmVit(_) | Arguments::GemmTall(_)) && l.grid[2] > 1).collect();
        assert!(!split.is_empty());
        split.sort_by_key(|l| scratch_requirement(std::slice::from_ref(l)));
        let mut larger = split.iter().find(|l| matches!(l.arguments, Arguments::GemmVit(_))).unwrap().clone();
        larger.grid[1] = 1_000_000;
        let required = scratch_requirement(std::slice::from_ref(&larger));
        split.push(larger);
        let bytes = scratch_requirement(&split);
        assert_eq!(bytes, required);
        split.reverse();
        assert_eq!(scratch_requirement(&split), bytes);
        for launch in split {
            assert!(bytes >= scratch_requirement(&[launch]));
        }
    }
}
