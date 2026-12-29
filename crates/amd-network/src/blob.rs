//! Sparse, bounded weight-arena builder from nr_graph.cpp's WeightBlob (MIT,
//! mochizuki0323). Counting probes never hold weights; untouched chunks are zero.
use std::collections::BTreeMap;
const CHUNK: usize = 4 * 1024 * 1024;

pub struct Blob {
    chunks: BTreeMap<u64, Box<[u8]>>,
    bytes: u64,
    limit: u64,
    counting: bool,
}
impl Blob {
    pub fn new(limit: u64, counting: bool) -> Self {
        Self { chunks: BTreeMap::new(), bytes: 0, limit, counting }
    }
    pub fn len(&self) -> u64 {
        self.bytes
    }
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }
    pub fn materialized_bytes(&self) -> u64 {
        self.chunks.len() as u64 * CHUNK as u64
    }
    fn end(&self, at: u64, bytes: u64) -> Result<u64, String> {
        let end = at.checked_add(bytes).ok_or("AMD weight arena overflow")?;
        if end > self.limit {
            return Err("AMD weight arena exceeds its logical byte limit".into());
        }
        Ok(end)
    }
    pub fn grow(&mut self, bytes: u64) -> Result<(), String> {
        self.end(0, bytes)?;
        self.bytes = self.bytes.max(bytes);
        Ok(())
    }
    fn aligned(&self, alignment: u64) -> Result<u64, String> {
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err("AMD weight arena alignment must be a power of two".into());
        }
        self.bytes.checked_add(alignment - 1).map(|n| n / alignment * alignment).ok_or_else(|| "AMD weight arena alignment overflow".into())
    }
    pub fn append(&mut self, bytes: &[u8], alignment: u64) -> Result<u64, String> {
        let off = self.aligned(alignment)?;
        self.write(off, bytes)?;
        Ok(off)
    }
    pub fn zeros(&mut self, bytes: u64, alignment: u64) -> Result<u64, String> {
        let off = self.aligned(alignment)?;
        self.bytes = self.end(off, bytes)?;
        Ok(off)
    }
    pub fn write(&mut self, mut at: u64, mut bytes: &[u8]) -> Result<(), String> {
        let end = self.end(at, bytes.len() as u64)?;
        if !self.counting {
            // Allocate every missing chunk before writing, so failure leaves
            // already-present contents unchanged. try_reserve reports OOM.
            if !bytes.is_empty() {
                let first = at / CHUNK as u64;
                let last = (end - 1) / CHUNK as u64;
                let mut made = Vec::new();
                for index in first..=last {
                    if self.chunks.contains_key(&index) {
                        continue;
                    }
                    let mut chunk = Vec::new();
                    chunk.try_reserve_exact(CHUNK).map_err(|_| "not enough host memory for AMD weights")?;
                    chunk.resize(CHUNK, 0);
                    made.push((index, chunk.into_boxed_slice()));
                }
                self.chunks.extend(made);
            }
            while !bytes.is_empty() {
                let index = at / CHUNK as u64;
                let offset = (at % CHUNK as u64) as usize;
                let n = bytes.len().min(CHUNK - offset);
                self.chunks.get_mut(&index).expect("allocated chunk")[offset..offset + n].copy_from_slice(&bytes[..n]);
                at += n as u64;
                bytes = &bytes[n..];
            }
        }
        self.bytes = self.bytes.max(end);
        Ok(())
    }
    pub fn read(&self, mut at: u64, mut output: &mut [u8]) -> Result<(), String> {
        if at.checked_add(output.len() as u64).is_none_or(|end| end > self.bytes) {
            return Err("AMD weight read exceeds the arena".into());
        }
        while !output.is_empty() {
            let index = at / CHUNK as u64;
            let off = (at % CHUNK as u64) as usize;
            let n = output.len().min(CHUNK - off);
            if let Some(chunk) = self.chunks.get(&index) {
                output[..n].copy_from_slice(&chunk[off..off + n]);
            } else {
                output[..n].fill(0);
            }
            at += n as u64;
            output = &mut output[n..];
        }
        Ok(())
    }
    /// The reference's resize compatibility key: FNV-1a over little-endian
    /// eight-byte words, then leftover bytes, XOR the weight-prefix length.
    /// This is a cache identity, not an integrity/authenticity check.
    pub fn prefix_key(&self, end: u64) -> Result<u64, String> {
        if end > self.bytes {
            return Err("AMD weight prefix exceeds arena".into());
        }
        let mut hash = 1469598103934665603u64;
        let mut chunk = vec![0; CHUNK];
        let mut at = 0;
        while at < end {
            let n = (end - at).min(CHUNK as u64) as usize;
            self.read(at, &mut chunk[..n])?;
            let (words, tail) = chunk[..n].as_chunks::<8>();
            for &w in words {
                hash = (hash ^ u64::from_le_bytes(w)).wrapping_mul(1099511628211);
            }
            for &b in tail {
                hash = (hash ^ u64::from(b)).wrapping_mul(1099511628211);
            }
            at += n as u64;
        }
        Ok(hash ^ end)
    }
    pub fn clear(&mut self) {
        self.chunks.clear();
        self.bytes = 0;
    }
    /// Discard a probe's extent-dependent tail while retaining its immutable
    /// weight prefix. Later sparse growth must see zeros, never old records.
    pub fn truncate(&mut self, bytes: u64) -> Result<(), String> {
        if bytes > self.bytes {
            return Err("AMD weight truncation exceeds arena".into());
        }
        self.chunks.retain(|&index, _| index < bytes.div_ceil(CHUNK as u64));
        let tail = (bytes % CHUNK as u64) as usize;
        if tail != 0 {
            if let Some(chunk) = self.chunks.get_mut(&(bytes / CHUNK as u64)) {
                chunk[tail..].fill(0);
            }
        }
        self.bytes = bytes;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sparse_chunks_crossing_and_count_only_probe() {
        let mut b = Blob::new(20 * CHUNK as u64, false);
        b.zeros(10 * CHUNK as u64 - 3, 1).unwrap();
        assert_eq!(b.materialized_bytes(), 0);
        b.append(&[7, 8, 9, 10, 11], 1).unwrap();
        assert_eq!(b.materialized_bytes(), 2 * CHUNK as u64);
        b.grow(10 * CHUNK as u64 + 4).unwrap();
        let mut out = [1; 9];
        b.read(10 * CHUNK as u64 - 5, &mut out).unwrap();
        assert_eq!(out, [0, 0, 7, 8, 9, 10, 11, 0, 0]);
    }
    #[test]
    fn bounds_fail_before_mutation() {
        let mut b = Blob::new(1024, false);
        b.append(&[1, 2, 3], 1).unwrap();
        assert!(b.write(1023, &[4, 5]).is_err());
        assert!(b.zeros(u64::MAX, 256).is_err());
        assert!(b.append(&[7], 3).is_err());
        assert_eq!(b.len(), 3);
        let mut out = [0; 3];
        b.read(0, &mut out).unwrap();
        assert_eq!(out, [1, 2, 3]);
        assert!(b.read(2, &mut out).is_err());
        b.clear();
        assert_eq!(b.len(), 0);
        assert_eq!(b.materialized_bytes(), 0);
        let mut counting = Blob::new(1024, true);
        counting.append(&[7; 512], 16).unwrap();
        let mut out = [1; 512];
        counting.read(0, &mut out).unwrap();
        assert_eq!(out, [0; 512]);
        assert_eq!(counting.materialized_bytes(), 0);
    }
    #[test]
    fn discarded_tail_cannot_return_after_sparse_growth() {
        let mut b = Blob::new(4 * CHUNK as u64, false);
        b.write(CHUNK as u64 - 3, &[1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(b.materialized_bytes(), 2 * CHUNK as u64);
        b.truncate(CHUNK as u64 - 1).unwrap();
        assert_eq!(b.materialized_bytes(), CHUNK as u64);
        b.grow(CHUNK as u64 + 3).unwrap();
        let mut bytes = [9; 6];
        b.read(CHUNK as u64 - 3, &mut bytes).unwrap();
        assert_eq!(bytes, [1, 2, 0, 0, 0, 0]);
        assert!(b.truncate(b.len() + 1).is_err());
        b.truncate(0).unwrap();
        assert!(b.is_empty());
        assert_eq!(b.materialized_bytes(), 0);
    }
}
