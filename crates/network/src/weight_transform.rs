//! Port of OpenDLSS-NR's `nr_model.cpp` weight layouts (MIT; see LICENSE-MIT).
//! Integers and byte copies preserve FP16 payloads and E4M3 codes exactly. No float
//! conversion is involved. The cache key is the existing C++ comparison protocol.
use super::model_file::ModelFile;

fn inverse_packed_input(k: usize) -> usize {
    let within = k & 31;
    (k & !31) + (within & 17) + ((within & 2) << 1) + ((within & 4) << 1) + ((within & 8) >> 2)
}

fn packed_weight(k: usize, n: usize, columns: usize) -> usize {
    let ki = k & 31;
    let ni = n & 127;
    let lane = ((ni & 7) << 2) | ((ki & 15) >> 2);
    let byte = (((ni & 15) >> 3) << 3) | ((ki >> 4) << 2) | (ki & 3);
    (k >> 5) * columns * 32 + (n >> 7) * 4096 + (ni >> 6) * 2048 + ((ni & 63) >> 4) * 512 + lane * 16 + byte
}

fn packed_f16(row: usize, column: usize, columns: usize) -> usize {
    let tile = (row >> 4) * columns.div_ceil(16) + (column >> 4);
    let ki = row & 15;
    let ni = column & 15;
    let lane = ((ni & 7) << 2) | ((ki & 7) >> 1);
    let fragment = if ki >= 8 { 2 } else { 0 } + (ki & 1);
    tile * 256 + lane * 8 + ((ni >> 3) & 1) * 4 + fragment
}

/// Mark the source bytes of the shipped transforms, including the sparse FP16
/// head. FP8's generated column permutations cover every source column once.
pub(super) fn mark_source(key: &str, mask: &mut [bool]) -> Result<(), String> {
    let fields: Vec<_> = key.split('/').skip(1).collect();
    let mut mark = |at: usize, len: usize| -> Result<(), String> {
        let end = at.checked_add(len).ok_or("matrix source range overflow")?;
        mask.get_mut(at..end).ok_or("matrix source outside tensor")?.fill(true);
        Ok(())
    };
    match fields.as_slice() {
        ["f16", offset, dimensions] => {
            let offset = number(offset)? & !1;
            let (k, n) = shape(dimensions)?;
            for row in 0..k {
                for column in 0..n {
                    mark(offset + packed_f16(row, column, n) * 2, 2)?;
                }
            }
        }
        ["prior", offset, heads] => mark(number(offset)?, number(heads)? * 8192)?,
        [offset, dimensions, _, _, _, columns @ ..] => {
            let (k, n) = shape(dimensions)?;
            if !columns.is_empty() {
                let mut seen = vec![false; n];
                for column in columns {
                    let value = seen.get_mut(number(column)?).ok_or("source column outside matrix")?;
                    if *value {
                        return Err("source columns are not a permutation".into());
                    }
                    *value = true;
                }
                if seen.contains(&false) {
                    return Err("incomplete source permutation".into());
                }
            }
            mark(number(offset)?, k.checked_mul(n).ok_or("source size overflow")?)?;
        }
        _ => return Err("unknown matrix source layout".into()),
    }
    Ok(())
}

fn number(text: &str) -> Result<usize, String> {
    text.parse::<u32>().map(|n| n as usize).map_err(|_| format!("invalid layout number {text}"))
}

fn shape(text: &str) -> Result<(usize, usize), String> {
    let (k, n) = text.split_once('x').ok_or_else(|| format!("invalid shape {text}"))?;
    Ok((number(k)?, number(n)?))
}

fn half(source: &[u8], at: usize, output: &mut [u8], to: usize) -> Result<(), String> {
    let bytes = source.get(at..at + 2).ok_or("half exceeds tensor")?;
    output[to..to + 2].copy_from_slice(bytes);
    Ok(())
}

/// Reproduce one transform requested by the reference graph, independently of its
/// cached bytes. The validated model owns the source; all indexing stays checked.
pub(super) fn from_key(model: &ModelFile, key: &str) -> Result<Vec<u8>, String> {
    let fields: Vec<_> = key.split('/').collect();
    let name = *fields.first().ok_or("empty layout key")?;
    let source = model.tensor_bytes(name)?;
    transform(source, &fields[1..]).map_err(|why| format!("{key}: {why}"))
}

fn transform(source: &[u8], fields: &[&str]) -> Result<Vec<u8>, String> {
    match fields {
        ["f16", offset, dimensions] => {
            let offset = number(offset)? & !1;
            let (k, n) = shape(dimensions)?;
            if k == 0 || k % 16 != 0 || n == 0 {
                return Err("invalid f16 shape".into());
            }
            let padded = (n + 15) & !15;
            let size = k.checked_mul(padded).and_then(|v| v.checked_mul(2)).ok_or("f16 size overflow")?;
            if size > source.len().saturating_mul(16) {
                return Err("f16 shape exceeds tensor".into());
            }
            let mut output = vec![0; size];
            for row in 0..k {
                for column in 0..n {
                    let index = packed_f16(row, column, n);
                    half(source, offset + index * 2, &mut output, (row * padded + column) * 2)?;
                }
            }
            Ok(output)
        }
        ["prior", offset, heads] => {
            let offset = number(offset)?;
            let heads = number(heads)?;
            let size = heads.checked_mul(8192).ok_or("prior size overflow")?;
            if offset.checked_add(size).is_none_or(|end| end > source.len()) {
                return Err("relative bias exceeds tensor".into());
            }
            let mut output = vec![0; size];
            for head in 0..heads {
                for query in 0..64 {
                    let x = query & 7;
                    let y = query >> 3;
                    let q = (y >> 2) * 32 + (x >> 2) * 16 + (y & 3) * 4 + (x & 3);
                    for physical in 0..64 {
                        let m = q & 15;
                        let n = physical & 15;
                        let lane = ((m & 7) << 2) | ((n & 7) >> 1);
                        let fragment = if m >= 8 { 2 } else { 0 } + (n & 1);
                        let index = (q >> 4) * 1024 + (physical >> 4) * 256 + lane * 8 + (n >> 3) * 4 + fragment;
                        half(source, offset + head * 8192 + index * 2, &mut output, ((head * 64 + query) * 64 + physical) * 2)?;
                    }
                }
            }
            Ok(output)
        }
        [offset, dimensions, batch, swizzle, order, columns @ ..] => {
            let offset = number(offset)?;
            let (k, n) = shape(dimensions)?;
            let batch = number(batch)?;
            if k == 0 || k % 32 != 0 || n == 0 || n % 16 != 0 || batch == 0 || batch % 32 != 0 || k % batch != 0 {
                return Err("invalid FP8 shape or batch".into());
            }
            let swizzle = match *swizzle {
                "s" => true,
                "n" => false,
                _ => return Err("invalid swizzle".into()),
            };
            let tile = match *order {
                "tile" => true,
                "rows" => false,
                _ => return Err("invalid matrix order".into()),
            };
            let size = k.checked_mul(n).ok_or("FP8 size overflow")?;
            let source = source.get(offset..offset.checked_add(size).ok_or("FP8 offset overflow")?).ok_or("FP8 matrix exceeds tensor")?;
            let columns: Vec<_> = columns.iter().map(|c| number(c)).collect::<Result<_, _>>()?;
            if !columns.is_empty() && (columns.len() != n || columns.iter().any(|&c| c >= n)) {
                return Err("invalid column permutation".into());
            }
            let mut output = vec![0; size];
            for row in 0..k {
                let input = if swizzle { inverse_packed_input(row) } else { row };
                let kk = row % batch;
                for column in 0..n {
                    let src = if columns.is_empty() { column } else { columns[column] };
                    let code = *source.get(packed_weight(input, src, n)).ok_or("packed FP8 index exceeds tensor")?;
                    let index =
                        if tile { (((row / batch) * (batch / 32) + kk / 32) * n + column) * 32 + kk % 32 } else { ((row / batch) * n + column) * batch + kk };
                    output[index] = if code & 0x7f == 0x7f { 0 } else { code };
                }
            }
            Ok(output)
        }
        _ => Err("unknown weight layout".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_nan_codes_and_column_permutation() {
        let mut source = vec![0; 32 * 32];
        for k in 0..32 {
            for n in 0..32 {
                source[packed_weight(k, n, 32)] = n as u8;
            }
        }
        source[packed_weight(0, 0, 32)] = 0x7f;
        source[packed_weight(1, 0, 32)] = 0xff;
        let mut fields = vec!["0".to_owned(), "32x32".into(), "32".into(), "s".into(), "tile".into()];
        fields.extend((0..32).rev().map(|n| n.to_string()));
        let refs: Vec<_> = fields.iter().map(String::as_str).collect();
        let output = transform(&source, &refs).unwrap();
        for c in 0..32 {
            assert!(output[c * 32..(c + 1) * 32].iter().all(|&v| v == 31 - c as u8));
        }
    }

    #[test]
    fn verified_model_ranges_are_used_for_cache_requests() {
        use sha2::{Digest, Sha256};
        let dir = std::env::temp_dir().join(format!("nrrust-model-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("model")).unwrap();
        let bytes = vec![3u8; 1040];
        std::fs::write(dir.join("model/weights.bin"), &bytes).unwrap();
        let manifest = serde_json::json!({
            "totals": {"blockCount": 31},
            "stages": [{"id": "test", "file": "weights.bin", "packedByteLength": bytes.len(),
                "sha256": crate::kernels::hex(&Sha256::digest(&bytes))}],
            "tensors": [{"name": "block0.layer0.layer", "block": 0, "layer": 0,
                "parameter": "layer", "stage": "test", "stageOffset": 16, "byteLength": 1024}]
        });
        std::fs::write(dir.join("manifest.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
        let model = ModelFile::load(&dir).unwrap();
        // Moving the model preserves its indexed ranges without self-pointers.
        let model = Box::new(model);
        assert_eq!(from_key(&model, "block0.layer0.layer/0/32x32/32/s/tile").unwrap(), vec![3; 1024]);
        assert!(from_key(&model, "absent/0/32x32/32/s/tile").is_err());
        {
            let mut cache = super::super::weight_cache::Cache::new(&dir, std::sync::Arc::from(model)).unwrap();
            let key = "block0.layer0.layer/0/32x32/32/s/tile";
            assert_eq!(cache.lookup(key, 1024).unwrap(), &[3; 1024]);
            assert_eq!(cache.counts(), (0, 1));
            assert_eq!(cache.lookup(key, 1024).unwrap(), &[3; 1024]);
            assert_eq!(cache.counts(), (1, 1));
            cache.check_transforms().unwrap();
            assert!(cache.lookup("missing/0/32x32/32/s/tile", 1024).is_none());
            assert!(cache.check_transforms().is_err());
        }
        let mut bad = manifest.clone();
        bad["tensors"][0]["byteLength"] = 1025.into();
        std::fs::write(dir.join("manifest.json"), serde_json::to_vec(&bad).unwrap()).unwrap();
        assert!(ModelFile::load(&dir).is_err());
        let mut bad = manifest.clone();
        bad["tensors"].as_array_mut().unwrap().push(manifest["tensors"][0].clone());
        std::fs::write(dir.join("manifest.json"), serde_json::to_vec(&bad).unwrap()).unwrap();
        assert!(ModelFile::load(&dir).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn invalid_shapes_ranges_and_permutations_are_errors() {
        for fields in [
            vec!["0", "32x32", "0", "s", "tile"],
            vec!["0", "32x32", "32", "s", "tile", "0"],
            vec!["1", "32x32", "32", "s", "tile"],
            vec!["prior", "0", "1"],
            vec!["f16", "0", "1x32"],
        ] {
            assert!(transform(&[0; 1024], &fields).is_err(), "{fields:?}");
        }
    }

    #[test]
    fn half_payloads_are_copied_without_float_conversion_and_head_is_padded() {
        let source: Vec<_> = (0..512).flat_map(|i| (i as u16 ^ 0x7c00).to_le_bytes()).collect();
        let output = transform(&source, &["f16", "0", "32x4"]).unwrap();
        assert_eq!(output.len(), 32 * 16 * 2);
        for row in output.as_chunks::<32>().0 {
            assert_eq!(&row[8..], &[0; 24]);
        }
        assert_eq!(&output[..2], &source[..2]);
        assert_eq!(&output[32..34], &source[2..4]);
    }
}
