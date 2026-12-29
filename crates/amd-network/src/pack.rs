//! NRMODEL1 and NRXDIFF1, from pack_model.py/delta_weights.py (MIT).
//!
//! This is the AMD container, not a DLL/tensor parser. Callers first use Neural
//! Forge's model extraction and shape checks on the user's own DLL. No model
//! bytes are embedded here. Input slices let a caller enforce its host-memory
//! limit before loading a pack or difference file.
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub range: Range<usize>,
}

/// Validated, zero-copy index. Entry order is the original pack order.
pub struct Pack<'a> {
    bytes: &'a [u8],
    entries: Vec<Entry>,
    index_end: usize,
}

fn take<'a>(bytes: &'a [u8], at: &mut usize, count: usize) -> Result<&'a [u8], String> {
    let end = at.checked_add(count).ok_or("AMD model offset overflow")?;
    let part = bytes.get(*at..end).ok_or("AMD model data is truncated")?;
    *at = end;
    Ok(part)
}

fn u32_at(bytes: &[u8], at: &mut usize) -> Result<u32, String> {
    Ok(u32::from_le_bytes(take(bytes, at, 4)?.try_into().map_err(|_| "invalid AMD u32")?))
}

fn size_at(bytes: &[u8], at: &mut usize) -> Result<usize, String> {
    let value = u64::from_le_bytes(take(bytes, at, 8)?.try_into().map_err(|_| "invalid AMD u64")?);
    value.try_into().map_err(|_| "AMD model size exceeds address space".into())
}

fn name_at(bytes: &[u8], at: &mut usize) -> Result<String, String> {
    let count = u32_at(bytes, at)? as usize;
    if count == 0 || count > 4096 {
        return Err("AMD model entry name has an invalid length".into());
    }
    let name = std::str::from_utf8(take(bytes, at, count)?).map_err(|_| "AMD model name is not UTF-8")?;
    // These are lookup keys, never paths to open, but reject traversal/absolute
    // names now so later extraction cannot accidentally make them into paths.
    if name.contains(['\\', '\0']) || name.split('/').any(|p| p.is_empty() || p == "." || p == "..") {
        return Err("AMD model entry name must be a relative slash-separated name".into());
    }
    Ok(name.to_owned())
}

impl<'a> Pack<'a> {
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        let mut at = 0;
        if take(bytes, &mut at, 8)? != b"NRMODEL1" {
            return Err("not an AMD model pack (NRMODEL1)".into());
        }
        let count = u32_at(bytes, &mut at)? as usize;
        if u32_at(bytes, &mut at)? != 0 {
            return Err("AMD model reserved header is not zero".into());
        }
        // Minimum size of each entry is 21 bytes, including a one-byte name.
        if count > bytes.len().saturating_sub(16) / 21 {
            return Err("AMD model entry count exceeds its index".into());
        }
        let mut entries = Vec::with_capacity(count);
        let mut names = BTreeSet::new();
        for _ in 0..count {
            let name = name_at(bytes, &mut at)?;
            if !names.insert(name.clone()) {
                return Err(format!("duplicate AMD model entry {name}"));
            }
            let offset = size_at(bytes, &mut at)?;
            let size = size_at(bytes, &mut at)?;
            let end = offset.checked_add(size).filter(|&n| n <= bytes.len()).ok_or("AMD model entry exceeds its file")?;
            entries.push(Entry { name, range: offset..end });
        }
        let mut ranges: Vec<_> = entries.iter().map(|e| e.range.clone()).collect();
        ranges.sort_by_key(|r| r.start);
        let mut end = at;
        for range in ranges {
            if range.start < end {
                return Err("AMD model entries overlap the index or each other".into());
            }
            end = range.end;
        }
        // Optimized packs with added entries intentionally need not be aligned:
        // delta_weights.py shifts the old payload by the added index length.
        Ok(Self { bytes, entries, index_end: at })
    }

    pub fn get(&self, name: &str) -> Option<&'a [u8]> {
        self.entries.iter().find(|e| e.name == name).map(|e| &self.bytes[e.range.clone()])
    }

    pub fn variant(&self, name: &str, variant: Option<&str>) -> Option<&'a [u8]> {
        variant.and_then(|v| self.get(&format!("{v}/{name}"))).or_else(|| self.get(name))
    }
}

/// Emit exactly pack_model.py's header, entry order and 256-byte padding.
/// The last entry has no trailing padding. All arithmetic is bounded before
/// allocating the output. Names and ranges are validated by the same reader.
pub fn encode(entries: &[(&str, &[u8])], max_bytes: usize) -> Result<Vec<u8>, String> {
    let count = u32::try_from(entries.len()).map_err(|_| "too many AMD entries")?;
    let mut head = b"NRMODEL1".to_vec();
    head.extend(count.to_le_bytes());
    head.extend(0u32.to_le_bytes());
    let mut index_size = 16usize;
    for (name, _) in entries {
        index_size = index_size.checked_add(20).and_then(|s| s.checked_add(name.len())).ok_or("AMD index size overflow")?;
    }
    let align = |s: usize| s.checked_add(255).map(|n| n / 256 * 256).ok_or("AMD pack size overflow");
    let mut offset = align(index_size)?;
    let mut ranges = Vec::new();
    for (name, data) in entries {
        let end = offset.checked_add(data.len()).ok_or("AMD pack size overflow")?;
        if end > max_bytes {
            return Err("AMD model pack exceeds the supplied memory limit".into());
        }
        head.extend(u32::try_from(name.len()).map_err(|_| "AMD entry name too long")?.to_le_bytes());
        head.extend(name.as_bytes());
        head.extend((offset as u64).to_le_bytes());
        head.extend((data.len() as u64).to_le_bytes());
        ranges.push(offset..end);
        offset = align(end)?;
    }
    let total = ranges.last().map_or(16, |r| r.end);
    if total > max_bytes {
        return Err("AMD model pack exceeds the supplied memory limit".into());
    }
    head.resize(total, 0);
    for ((_, data), range) in entries.iter().zip(ranges) {
        head[range].copy_from_slice(data);
    }
    Pack::parse(&head)?;
    Ok(head)
}

/// Apply the upstream optimized-model difference format byte for byte.
/// Added variant entries always XOR the ORIGINAL base entry, even when that
/// base was changed earlier in the same difference. max_bytes bounds the
/// resulting allocation; it is separate from the GPU allocation budget.
pub fn apply_delta(base: &[u8], delta: &[u8], max_bytes: usize) -> Result<Vec<u8>, String> {
    let pack = Pack::parse(base)?;
    let index: BTreeMap<_, _> = pack.entries.iter().map(|e| (e.name.as_str(), e.range.clone())).collect();
    let mut at = 0;
    if take(delta, &mut at, 8)? != b"NRXDIFF1" {
        return Err("not an AMD model difference (NRXDIFF1)".into());
    }
    let count = u32_at(delta, &mut at)? as usize;
    if count > delta.len().saturating_sub(12) / 13 {
        return Err("AMD difference entry count exceeds its file".into());
    }
    let mut names = BTreeSet::new();
    let mut changes = Vec::new();
    let mut additions = Vec::new();
    let mut grow = 0usize;
    let mut added_bytes = 0usize;
    for _ in 0..count {
        let name = name_at(delta, &mut at)?;
        if !names.insert(name.clone()) {
            return Err(format!("duplicate AMD difference entry {name}"));
        }
        let size = size_at(delta, &mut at)?;
        let bytes = take(delta, &mut at, size)?;
        if let Some(range) = index.get(name.as_str()) {
            if range.len() != size {
                return Err(format!("AMD difference size does not match {name}"));
            }
            changes.push((range.clone(), bytes));
        } else {
            let original_name = name.split_once('/').map(|(_, n)| n).ok_or("AMD added entry has no base name")?;
            let original = index.get(original_name).filter(|r| r.len() == size).ok_or_else(|| format!("AMD added entry {name} has no matching original"))?;
            grow = grow.checked_add(20).and_then(|s| s.checked_add(name.len())).ok_or("AMD added index overflow")?;
            added_bytes = added_bytes.checked_add(size).ok_or("AMD added data overflow")?;
            additions.push((name, original.clone(), bytes));
        }
    }
    if at != delta.len() {
        return Err("AMD model difference has trailing data".into());
    }
    let total = base
        .len()
        .checked_add(grow)
        .and_then(|n| n.checked_add(added_bytes))
        .filter(|&n| n <= max_bytes)
        .ok_or("AMD optimized model exceeds the supplied memory limit")?;
    let mut result = Vec::with_capacity(total);
    result.extend_from_slice(&base[..16]);
    let count = u32::try_from(pack.entries.len() + additions.len()).map_err(|_| "too many AMD optimized entries")?;
    result[8..12].copy_from_slice(&count.to_le_bytes());
    let put_entry = |out: &mut Vec<u8>, name: &str, offset: usize, size: usize| {
        out.extend((name.len() as u32).to_le_bytes());
        out.extend(name.as_bytes());
        out.extend((offset as u64).to_le_bytes());
        out.extend((size as u64).to_le_bytes());
    };
    for entry in &pack.entries {
        put_entry(&mut result, &entry.name, entry.range.start + grow, entry.range.len());
    }
    let mut end = base.len() + grow;
    for (name, original, _) in &additions {
        put_entry(&mut result, name, end, original.len());
        end += original.len();
    }
    result.extend_from_slice(&base[pack.index_end..]);
    for (range, difference) in changes {
        for (value, change) in result[range.start + grow..range.end + grow].iter_mut().zip(difference) {
            *value ^= change;
        }
    }
    for (_, original, difference) in additions {
        result.extend(base[original].iter().zip(difference).map(|(value, change)| value ^ change));
    }
    Pack::parse(&result)?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimized_addition_reads_original_not_modified_base() {
        let base = encode(&[("unpacked/x.bin", &[1, 2, 3])], 4096).unwrap();
        assert_eq!(base.len(), 259);
        assert_eq!(Pack::parse(&base).unwrap().entries[0].range, 256..259);
        let mut delta = b"NRXDIFF1".to_vec();
        delta.extend(2u32.to_le_bytes());
        for (name, data) in [("unpacked/x.bin", [4, 5, 6]), ("performance/unpacked/x.bin", [7, 8, 9])] {
            delta.extend((name.len() as u32).to_le_bytes());
            delta.extend(name.as_bytes());
            delta.extend(3u64.to_le_bytes());
            delta.extend(data);
        }
        let optimized = apply_delta(&base, &delta, 4096).unwrap();
        let pack = Pack::parse(&optimized).unwrap();
        assert_eq!(pack.get("unpacked/x.bin"), Some([5, 7, 5].as_slice()));
        assert_eq!(pack.variant("unpacked/x.bin", Some("performance")), Some([6, 10, 10].as_slice()));
        assert!(apply_delta(&base, &delta, optimized.len() - 1).is_err());
        for len in 0..delta.len() {
            assert!(apply_delta(&base, &delta[..len], 4096).is_err());
        }
        for len in 0..base.len() {
            assert!(Pack::parse(&base[..len]).is_err());
        }
        let mut trailing = delta;
        trailing.push(0);
        assert!(apply_delta(&base, &trailing, 4096).is_err());
    }

    #[test]
    fn unsafe_names_and_overlapping_entries_are_rejected() {
        for name in ["../x", "/x", "a//x", "a/./x", "a\\x"] {
            assert!(encode(&[(name, &[1])], 4096).is_err());
        }
        assert!(encode(&[("x", &[1]), ("x", &[2])], 4096).is_err());
        let mut pack = encode(&[("a", &[1]), ("b", &[2])], 4096).unwrap();
        // The second entry points into the first entry's bytes.
        pack[42..50].copy_from_slice(&256u64.to_le_bytes());
        assert!(Pack::parse(&pack).is_err());
    }
}
