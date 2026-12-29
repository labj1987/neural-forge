//! Recorded-access arena planner from nr_graph.cpp (mochizuki0323, MIT).
//! Persistent-run values may ping-pong; overlapping tile-counter dispatches
//! retain every other value until the next real barrier. No GPU allocation.
use crate::geometry::{pad, Key};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub first: u32,
    pub last: u32,
}
impl Span {
    fn include(&mut self, other: Self) {
        self.first = self.first.min(other.first);
        self.last = self.last.max(other.last);
    }
    fn meets(self, other: Self) -> bool {
        self.first <= other.last && self.last >= other.first
    }
}
/// Every offset lookup while lowering must call note(), including folded
/// stores patched into an earlier step. Guessed read/write sets lose side edges.
#[derive(Default, Debug)]
pub struct Accesses(pub BTreeMap<Key, Span>);
impl Accesses {
    pub fn note(&mut self, key: Key, step: u32) {
        let s = Span { first: step, last: step };
        self.0.entry(key).and_modify(|v| v.include(s)).or_insert(s);
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Dispatch {
    /// Inclusive indices in the lowered step list, before persistent merging.
    pub steps: Span,
    pub persistent: bool,
    /// This dispatch and its successor overlap through tile counters.
    pub joined: bool,
}
pub struct Probe<'a> {
    pub sizes: &'a BTreeMap<Key, u64>,
    pub overread: &'a BTreeMap<Key, u64>,
    pub plain_offsets: &'a BTreeMap<Key, u64>,
    pub accesses: &'a Accesses,
    /// A fused-away intermediate and the one lowering step that named it.
    pub dead: &'a BTreeMap<Key, u32>,
    pub dispatches: &'a [Dispatch],
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub offsets: BTreeMap<Key, u64>,
    pub bytes: u64,
    pub largest_first: bool,
    pub pingpong: BTreeMap<Key, Key>,
    pub dead: BTreeSet<Key>,
}

const DEAD_BASE: u64 = 0xf0000000;
const COLD_MAX: u64 = 8388608;
const COLD: u32 = 1;
fn plus(a: u64, b: u64) -> Result<u64, String> {
    a.checked_add(b).ok_or_else(|| "AMD arena size overflow".into())
}
fn reserved(p: &Probe<'_>, key: Key) -> Result<u64, String> {
    let n = p.sizes.get(&key).copied().unwrap_or(0).max(p.overread.get(&key).copied().unwrap_or(0));
    Ok(plus(n, 255)? / 256 * 256)
}

impl Layout {
    pub fn new(p: Probe<'_>) -> Result<Self, String> {
        let nd = u32::try_from(p.dispatches.len()).map_err(|_| "too many AMD dispatches")?;
        if nd == 0 || p.dispatches.iter().any(|d| d.steps.first > d.steps.last) || p.dispatches.last().is_some_and(|d| d.joined) {
            return Err("invalid AMD arena dispatch spans".into());
        }
        let mut span = BTreeMap::new();
        for (&key, &s) in &p.accesses.0 {
            if s.first > s.last {
                return Err("invalid AMD recorded-access span".into());
            }
            let mut extent = Span { first: nd, last: 0 };
            let mut found = false;
            for (f, d) in p.dispatches.iter().enumerate() {
                if d.steps.meets(s) {
                    extent.first = extent.first.min(f as u32);
                    extent.last = extent.last.max(f as u32);
                    found = true;
                }
            }
            span.insert(key, if found { extent } else { Span { first: 0, last: nd } });
        }
        let mut dead = BTreeSet::new();
        for (&key, &step) in p.dead {
            if p.accesses.0.get(&key) == Some(&Span { first: step, last: step }) && !p.overread.contains_key(&key) {
                span.remove(&key);
                dead.insert(key);
            }
        }
        let mut aliases = BTreeMap::new();
        // An unsized lookup follows the real value its original offset names.
        // Iterate a snapshot so extending an owner's range never loses a lookup.
        for (&key, &s) in &span.clone() {
            if p.sizes.get(&key).copied().unwrap_or(0) != 0 {
                continue;
            }
            let at = p.plain_offsets.get(&key).copied().unwrap_or(0);
            let mut owner = None;
            for (&candidate, &size) in p.sizes {
                if size == 0 || dead.contains(&candidate) {
                    continue;
                }
                if let Some(&off) = p.plain_offsets.get(&candidate) {
                    if off <= at && at < plus(off, size)? {
                        owner = Some((candidate, at - off));
                    }
                }
            }
            let (owner, delta) = owner.ok_or("AMD arena unsized slot aliases no value")?;
            if owner < 0 {
                return Err("AMD arena unsized slot has a negative owner".into());
            }
            aliases.insert(key, (owner, delta));
            // std::map's default pair in the reference starts at (0,0) when
            // the covering value has no direct access of its own.
            span.entry(owner).or_insert(Span { first: 0, last: 0 }).include(s);
        }
        for key in p.overread.keys() {
            if let Some(s) = span.get_mut(key) {
                *s = Span { first: 0, last: nd };
            }
        }
        let mut pingpong = BTreeMap::new();
        let mut ping_size: BTreeMap<Key, u64> = BTreeMap::new();
        for d in p.dispatches.iter().filter(|d| d.persistent) {
            let mut own = Vec::new();
            for (&key, &s) in &p.accesses.0 {
                if !span.contains_key(&key) || p.sizes.get(&key).copied().unwrap_or(0) == 0 || p.overread.contains_key(&key) {
                    continue;
                }
                if s.first >= d.steps.first && s.last <= d.steps.last && s.last == s.first.saturating_add(1) {
                    own.push((s.first, key));
                }
            }
            own.sort_unstable();
            for trio in own.windows(3) {
                if trio[2].0 != trio[1].0 + 1 || trio[1].0 != trio[0].0 + 1 {
                    continue;
                }
                let mut leader = trio[0].1;
                while let Some(&next) = pingpong.get(&leader) {
                    leader = next;
                }
                pingpong.insert(trio[2].1, leader);
            }
        }
        for (&member, &leader) in &pingpong {
            let bytes = reserved(&p, member)?.max(reserved(&p, leader)?);
            ping_size.entry(leader).and_modify(|n| *n = (*n).max(bytes)).or_insert(bytes);
            let member_span = span[&member];
            span.get_mut(&leader).ok_or("AMD ping-pong leader missing")?.include(member_span);
        }
        for key in pingpong.keys() {
            span.remove(key);
        }
        let reserve = |key| ping_size.get(&key).copied().map(Ok).unwrap_or_else(|| reserved(&p, key));
        let mut order: Vec<_> = span.keys().filter(|k| p.sizes.get(k).copied().unwrap_or(0) != 0).copied().collect();
        order.sort_unstable_by_key(|k| (span[k].first, std::cmp::Reverse(p.sizes[k]), *k));
        let mut stretch_end = vec![nd; nd as usize + 1];
        for f in (0..nd as usize).rev() {
            stretch_end[f] = if p.dispatches[f].joined { stretch_end[f + 1] } else { f as u32 };
        }
        for s in span.values_mut() {
            if s.last < nd {
                s.last = stretch_end[s.last as usize];
            }
        }
        let mut free: Vec<Free> = Vec::new();
        let mut live: Vec<(u32, u64, u64)> = Vec::new();
        let mut offsets = BTreeMap::new();
        let (mut top, mut high) = (0, 0);
        for &key in &order {
            let first = span[&key].first;
            let mut i = 0;
            while i < live.len() {
                if live[i].0 < first {
                    let (when, off, bytes) = live.remove(i);
                    release(&mut free, &mut top, Free { off, bytes, when })?;
                } else {
                    i += 1;
                }
            }
            let need = reserve(key)?;
            let best = free
                .iter()
                .enumerate()
                .filter(|(_, b)| b.bytes >= need && !(need < COLD_MAX && b.when.saturating_add(COLD) >= first))
                .min_by_key(|(_, b)| b.bytes)
                .map(|(i, _)| i);
            let off = if let Some(b) = best {
                let block = free[b];
                if block.bytes > need {
                    free[b] = Free { off: plus(block.off, need)?, bytes: block.bytes - need, when: block.when };
                } else {
                    free.remove(b);
                }
                block.off
            } else {
                let off = top;
                top = plus(top, need)?;
                off
            };
            offsets.insert(key, off);
            live.push((span[&key].last, off, need));
            high = high.max(top);
        }
        // Same constraints, second placement order, as the reference. Keep
        // the first fit on ties, which is part of the reproducible layout.
        let mut by_size = BTreeMap::new();
        let mut size_order = Vec::new();
        for &key in &order {
            size_order.push((key, reserve(key)?));
        }
        size_order.sort_unstable_by_key(|(key, n)| (std::cmp::Reverse(*n), span[key].first, *key));
        let mut placed: Vec<(Span, u64, u64)> = Vec::new();
        let mut high2 = 0;
        for (key, need) in size_order {
            let s = span[&key];
            let mut busy = Vec::new();
            for &(q, off, bytes) in &placed {
                let apart = q.last.saturating_add(if need < COLD_MAX { COLD } else { 0 }) < s.first
                    || s.last.saturating_add(if bytes < COLD_MAX { COLD } else { 0 }) < q.first;
                if !apart {
                    busy.push((off, plus(off, bytes)?));
                }
            }
            busy.sort_unstable();
            let mut off = 0;
            for (start, end) in busy {
                if plus(off, need)? <= start {
                    break;
                }
                off = off.max(end);
            }
            placed.push((s, off, need));
            by_size.insert(key, off);
            high2 = high2.max(plus(off, need)?);
        }
        let largest_first = high2 < high;
        if largest_first {
            offsets = by_size;
            high = high2;
        }
        for (&member, &leader) in &pingpong {
            offsets.insert(member, offsets[&leader]);
        }
        for (&key, &(owner, delta)) in &aliases {
            offsets.insert(key, plus(offsets[&owner], delta)?);
        }
        if high >= DEAD_BASE {
            return Err("AMD arena reaches dead-slot offsets".into());
        }
        for (i, &key) in dead.iter().enumerate() {
            let off = plus(DEAD_BASE, i as u64 * 256)?;
            if off > u64::from(u32::MAX) {
                return Err("AMD dead-slot offset overflow".into());
            }
            offsets.insert(key, off);
        }
        for &key in p.plain_offsets.keys().chain(p.sizes.keys()) {
            offsets.entry(key).or_insert(0);
        }
        Ok(Self { offsets, bytes: pad(high, 256), largest_first, pingpong, dead })
    }
}
#[derive(Clone, Copy)]
struct Free {
    off: u64,
    bytes: u64,
    when: u32,
}
fn release(free: &mut Vec<Free>, top: &mut u64, block: Free) -> Result<(), String> {
    free.push(block);
    free.sort_unstable_by_key(|b| b.off);
    let mut merged: Vec<Free> = Vec::new();
    for &b in free.iter() {
        if let Some(last) = merged.last_mut() {
            if plus(last.off, last.bytes)? == b.off {
                last.bytes = plus(last.bytes, b.bytes)?;
                last.when = last.when.max(b.when);
                continue;
            }
        }
        merged.push(b);
    }
    if let Some(last) = merged.last() {
        if plus(last.off, last.bytes)? == *top {
            *top = last.off;
            merged.pop();
        }
    }
    *free = merged;
    Ok(())
}
