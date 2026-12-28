//! OpenDLSS-NR nr_model.cpp::compactAux (MIT; LICENSE-MIT).
//! Matrix source bytes are removed; each retained run keeps its offset modulo 16.
use std::ops::Range;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuxRun {
    pub source: Range<usize>,
    pub at: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Auxiliary {
    pub runs: Vec<AuxRun>,
    pub bytes: Vec<u8>,
    source_len: usize,
}
impl Auxiliary {
    pub(super) fn compact(source: &[u8], used: &[bool]) -> Result<Self, String> {
        if source.len() != used.len() {
            return Err("auxiliary source mask length differs".into());
        }
        let mut runs = Vec::new();
        let mut at = 0usize;
        let mut i = 0;
        while i < source.len() {
            if used[i] {
                i += 1;
                continue;
            }
            let start = i;
            while i < source.len() && !used[i] {
                i += 1;
            }
            at += start.wrapping_sub(at) & 15;
            runs.push(AuxRun { source: start..i, at });
            at += i - start;
        }
        let mut bytes = vec![0; at.next_multiple_of(4).max(4)];
        for run in &runs {
            bytes[run.at..run.at + run.source.len()].copy_from_slice(&source[run.source.clone()]);
        }
        Ok(Self { runs, bytes, source_len: source.len() })
    }
    pub fn offset(&self, offset: usize, bytes: usize) -> Result<u32, String> {
        let end = offset.checked_add(bytes).ok_or("auxiliary range overflow")?;
        if bytes == 0 || end > self.source_len {
            return Err("auxiliary read outside tensor".into());
        }
        let run = self.runs.iter().find(|run| offset >= run.source.start && end <= run.source.end).ok_or("auxiliary read overlaps removed matrix bytes")?;
        u32::try_from(run.at + offset - run.source.start).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compaction_preserves_alignment_payload_and_rejects_removed_or_crossing_ranges() {
        let source: Vec<_> = (0..128).collect();
        let mut used = vec![true; source.len()];
        used[17..21].fill(false);
        used[63..77].fill(false);
        let aux = Auxiliary::compact(&source, &used).unwrap();
        assert_eq!(aux.runs, vec![AuxRun { source: 17..21, at: 1 }, AuxRun { source: 63..77, at: 15 }]);
        assert_eq!(&aux.bytes[1..5], &source[17..21]);
        assert_eq!(&aux.bytes[15..29], &source[63..77]);
        assert_eq!(aux.bytes.len(), 32);
        assert_eq!(aux.offset(65, 8).unwrap(), 17);
        for (offset, bytes) in [(17, 0), (20, 2), (62, 2), (128, 1), (usize::MAX, 2)] {
            assert!(aux.offset(offset, bytes).is_err());
        }
        assert_eq!(Auxiliary::compact(&source, &vec![true; source.len()]).unwrap().bytes, vec![0; 4]);
    }
}
