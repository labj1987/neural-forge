//! Persistent-run queue construction from nr_graph.cpp (mochizuki0323, MIT).
//! The shader's producer map is inverted verbatim; signed shifts use floor
//! division. Tables contain only topology, never model weights.
use std::collections::BTreeSet;

/// PushFSwin's twenty scalar words, then grid/host metadata (96 bytes).
#[derive(Clone, Debug)]
pub struct Record {
    pub push: [u32; 20],
    pub grid: [u32; 2],
    pub windows: u32,
    pub flag_base: u32,
}
impl Record {
    pub fn new(push: [u32; 20], grid: [u32; 2]) -> Result<Self, String> {
        if grid.contains(&0) || grid.into_iter().any(|n| n > 16384) || push[13..15].iter().any(|&n| n == 0 || n > 8192) {
            return Err("invalid AMD persistent grid".into());
        }
        if push[15..17].iter().any(|&n| !(-1..=1).contains(&(n as i32))) {
            return Err("invalid AMD persistent shift".into());
        }
        Ok(Self { push, grid, windows: grid[0].checked_mul(grid[1]).ok_or("AMD window count overflow")?, flag_base: 0 })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fold {
    None,
    Down,
    Up,
}
#[derive(Debug)]
pub struct Queue {
    pub records: Vec<Record>,
    /// Twenty-four words per layer. Word 22 carries the clamp-free head mask,
    /// while records[].windows remains the host window count.
    pub record_words: Vec<u32>,
    /// need[total], consumers[total][4], initial items, padding to 6*total,
    /// layer[total], then 16 queued/threshold pairs and both queue totals.
    pub table: Vec<u32>,
    pub initial_count: u32,
    pub total_windows: u32,
    pub workgroups: u32,
    pub sync_bytes: u64,
    pub one_per_item: bool,
}
impl Queue {
    pub fn new(mut records: Vec<Record>, channels: u32, fold: Fold, head_masks: &[u32]) -> Result<Self, String> {
        let n = records.len();
        if n == 0 || n > 16 || head_masks.len() != n {
            return Err("AMD persistent runs need 1..16 layers and one head mask per layer".into());
        }
        let cap = match channels {
            32 | 64 => 512,
            128 => 256,
            256 => 128,
            _ => return Err("invalid AMD persistent width".into()),
        };
        let (mut total, mut most) = (0u32, 0u32);
        for r in &mut records {
            r.flag_base = total;
            total = total.checked_add(r.windows).ok_or("AMD persistent item count overflow")?;
            most = most.max(r.windows);
        }
        // Bound host tables before allocating. A native plan is <=16384 per
        // axis and the finest persistent level has <=1024*1024 windows.
        if total > 16 * 1024 * 1024 {
            return Err("AMD persistent run exceeds native table bounds".into());
        }
        let one = matches!(channels, 128 | 256) && fold != Fold::None && most > 64 && most <= 400;
        let workgroups = if one { total } else { most.min(cap) };
        let mut words = Vec::with_capacity(n * 24);
        for (r, &mask) in records.iter().zip(head_masks) {
            words.extend_from_slice(&r.push);
            words.extend_from_slice(&[r.grid[0], r.grid[1], mask, r.flag_base]);
        }
        let mut need = vec![0u32; total as usize];
        let mut consumers = vec![u32::MAX; total as usize * 4];
        for k in 1..n {
            let r = &records[k];
            let q = &records[k - 1];
            for w in 0..r.windows {
                let item = r.flag_base + w;
                let wx = i64::from(w % r.grid[0]);
                let wy = i64::from(w / r.grid[0]);
                let mut producers = BTreeSet::new();
                for t in 0..4 {
                    let tx = 2 * wx + i64::from(r.push[15] as i32) + (t & 1);
                    let ty = 2 * wy + i64::from(r.push[16] as i32) + (t >> 1);
                    if tx < 0 || ty < 0 || tx >= i64::from(r.push[13]) || ty >= i64::from(r.push[14]) {
                        continue;
                    }
                    let px = (tx - i64::from(q.push[15] as i32)).div_euclid(2);
                    let py = (ty - i64::from(q.push[16] as i32)).div_euclid(2);
                    if px < 0 || py < 0 || px >= i64::from(q.grid[0]) || py >= i64::from(q.grid[1]) {
                        continue;
                    }
                    producers.insert(q.flag_base + py as u32 * q.grid[0] + px as u32);
                }
                need[item as usize] = producers.len() as u32;
                for pr in producers {
                    let slots = &mut consumers[pr as usize * 4..pr as usize * 4 + 4];
                    let slot = slots.iter_mut().find(|slot| **slot == u32::MAX).ok_or("AMD persistent item has more than four consumers")?;
                    *slot = item;
                }
            }
        }
        let initial: Vec<_> = need.iter().enumerate().filter(|(_, n)| **n == 0).map(|(i, _)| i as u32).collect();
        let initial_count = initial.len() as u32;
        let mut table = need.clone();
        table.extend(consumers);
        table.extend(initial);
        table.resize(total as usize * 6, 0);
        let mut layer = vec![0; total as usize];
        let mut queued = [0u32; 16];
        for (k, r) in records.iter().enumerate() {
            for w in 0..r.windows {
                let item = (r.flag_base + w) as usize;
                layer[item] = k as u32;
                if need[item] != 0 {
                    queued[k] += 1;
                }
            }
        }
        table.extend(layer);
        let (mut normal, mut critical) = (initial_count, 0);
        for q in queued {
            // run_strag is 100% for a one-per-item run, else the pinned 25%.
            let threshold = if one { q } else { q.div_ceil(4) };
            table.extend_from_slice(&[q, threshold]);
            normal += threshold.min(q);
            critical += q - threshold.min(q);
        }
        table.extend_from_slice(&[normal, critical]);
        let sync_words = u64::from(4 + total + workgroups + total + 1 + 18 + total + 8);
        let sync_bytes = (sync_words * 4).div_ceil(256) * 256;
        Ok(Self { records, record_words: words, table, initial_count, total_windows: total, workgroups, sync_bytes, one_per_item: one })
    }
}
