//! Checked manifest, stages and tensor ranges for the Rust graph.
//! Stage length and SHA-256, unique names and bounded ranges are validated before use.
use std::collections::{HashMap, HashSet};
use std::path::Path;

use sha2::{Digest, Sha256};

/// The longest tensor record taken: 16 times the longest tensor either network has (4,196,352 bytes, the
/// widest layers' FP8 weights, `crates/model/src/model_shape.rs`). The graph checks each tensor's exact
/// length against its topology; this bound keeps padded lengths and offsets away from
/// 32-bit overflow, whatever the manifest says.
pub const MAX_TENSOR_BYTES: u32 = 64 << 20;

/// A model directory, loaded and checked.
pub struct ModelFile {
    block_count: u32,
    stages: Vec<Vec<u8>>,
    records: Vec<TensorRecord>,
}

impl std::fmt::Debug for ModelFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelFile").field("block_count", &self.block_count).field("tensors", &self.records.len()).finish_non_exhaustive()
    }
}

/// A checked record uses an index and range into owned stages, so moving the model
/// never needs a raw pointer or an unsafe Send implementation.
struct TensorRecord {
    name: String,
    stage: usize,
    offset: u32,
    length: u32,
}

/// `value[key]` of a JSON object, or which key is missing.
fn field<'a>(value: &'a serde_json::Value, key: &str, what: &str) -> Result<&'a serde_json::Value, String> {
    value.get(key).ok_or_else(|| format!("{what} has no {key:?}"))
}

fn text<'a>(value: &'a serde_json::Value, key: &str, what: &str) -> Result<&'a str, String> {
    field(value, key, what)?.as_str().ok_or_else(|| format!("{what}'s {key:?} is not a string"))
}

fn unsigned(value: &serde_json::Value, key: &str, what: &str) -> Result<u32, String> {
    let v = field(value, key, what)?;
    v.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| format!("{what}'s {key:?} is not a 32-bit unsigned integer: {v}"))
}

fn signed(value: &serde_json::Value, key: &str, what: &str) -> Result<i32, String> {
    let v = field(value, key, what)?;
    v.as_i64().and_then(|n| i32::try_from(n).ok()).ok_or_else(|| format!("{what}'s {key:?} is not a 32-bit integer: {v}"))
}

fn array<'a>(value: &'a serde_json::Value, key: &str, what: &str) -> Result<&'a [serde_json::Value], String> {
    field(value, key, what)?.as_array().map(Vec::as_slice).ok_or_else(|| format!("{what}'s {key:?} is not an array"))
}

/// The whole of a regular file: a directory, a FIFO or a device is refused before it is opened.
fn read_file(path: &Path) -> Result<Vec<u8>, String> {
    let metadata = std::fs::metadata(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if !metadata.is_file() {
        return Err(format!("cannot read {} (not a file)", path.display()));
    }
    std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02X}")).collect()
}

impl ModelFile {
    /// Reads and checks the model in `dir`: the manifest, then each stage file (its length and SHA-256), then
    /// every tensor record against the stages. The first problem found is the error.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let path = dir.join("manifest.json");
        let manifest: serde_json::Value = serde_json::from_slice(&read_file(&path)?).map_err(|e| format!("{}: {e}", path.display()))?;
        let block_count = unsigned(field(&manifest, "totals", "the manifest")?, "blockCount", "the manifest's \"totals\"")?;

        let mut stages = Vec::new();
        let mut stage_index = HashMap::new();
        for stage in array(&manifest, "stages", "the manifest")? {
            let id = text(stage, "id", "a stage")?;
            let what = format!("stage {id}");
            let file = text(stage, "file", &what)?;
            // A plain file name: the manifest cannot point outside the model directory.
            if file.is_empty() || file.contains('/') || file.starts_with('.') {
                return Err(format!("{what} names an unexpected file {file:?}"));
            }
            let length = field(stage, "packedByteLength", &what)?;
            let length = length.as_u64().ok_or_else(|| format!("{what}'s \"packedByteLength\" is not an unsigned integer: {length}"))?;
            let digest = text(stage, "sha256", &what)?;
            let path = dir.join("model").join(file);
            let bytes = read_file(&path)?;
            if bytes.len() as u64 != length {
                return Err(format!("{what}: {} is {} bytes, the manifest says {length}", path.display(), bytes.len()));
            }
            if !sha256_hex(&bytes).eq_ignore_ascii_case(digest) {
                return Err(format!("{what}: the SHA-256 of {} differs from the manifest's", path.display()));
            }
            if stage_index.insert(id.to_string(), stages.len()).is_some() {
                return Err(format!("the manifest lists {what} twice"));
            }
            if id.contains('\0') {
                return Err(format!("a NUL in the name of {what}"));
            }
            stages.push(bytes);
        }

        let entries = array(&manifest, "tensors", "the manifest")?;
        let mut names = HashSet::new();
        let mut records = Vec::with_capacity(entries.len());
        for entry in entries {
            let name = text(entry, "name", "a tensor")?;
            let what = format!("tensor {name}");
            signed(entry, "block", &what)?;
            signed(entry, "layer", &what)?;
            let parameter = text(entry, "parameter", &what)?;
            let stage = text(entry, "stage", &what)?;
            let stage_offset = unsigned(entry, "stageOffset", &what)?;
            let byte_length = unsigned(entry, "byteLength", &what)?;
            let &index = stage_index.get(stage).ok_or_else(|| format!("{what} is in stage {stage}, which the manifest does not list"))?;
            let bytes = &stages[index];
            if byte_length > MAX_TENSOR_BYTES {
                return Err(format!("{what} ({byte_length} bytes) is longer than any tensor the network has ({MAX_TENSOR_BYTES} bytes at most)"));
            }
            if u64::from(stage_offset) + u64::from(byte_length) > bytes.len() as u64 {
                return Err(format!("{what} ({byte_length} bytes at {stage_offset}) runs past the end of stage {stage} ({} bytes)", bytes.len()));
            }
            // A second record of the same name would hide the first from every lookup.
            if !names.insert(name) {
                return Err(format!("the manifest lists {what} twice"));
            }
            if name.contains('\0') || parameter.contains('\0') {
                return Err(format!("a NUL in the name or parameter of {what}"));
            }
            records.push(TensorRecord { name: name.to_owned(), stage: index, offset: stage_offset, length: byte_length });
        }
        Ok(Self { block_count, stages, records })
    }

    pub(super) fn tensor_bytes(&self, name: &str) -> Result<&[u8], String> {
        let record = self.records.iter().find(|record| record.name.as_bytes() == name.as_bytes()).ok_or_else(|| format!("missing tensor {name}"))?;
        let bytes = &self.stages[record.stage];
        Ok(&bytes[record.offset as usize..record.offset as usize + record.length as usize])
    }

    pub fn block_count(&self) -> u32 {
        self.block_count
    }

    pub fn blend_scale(&self) -> Result<f32, String> {
        let last = self.block_count.checked_sub(1).ok_or("the model has no blocks")?;
        let bytes = self.tensor_bytes(&format!("block{last}.layer0.blend_scale"))?;
        Ok(if bytes.len() >= 2 { half::f16::from_le_bytes(bytes[..2].try_into().unwrap()).to_f32().clamp(0.0, 1.0) } else { 1.0 })
    }

    /// Transform one verified weight request for layout regression tests.
    #[cfg(test)]
    pub fn transformed_weight(&self, key: &str) -> Result<Vec<u8>, String> {
        super::weight_transform::from_key(self, key)
    }

    /// Compact every tensor in the same name order as the reference Model map.
    pub fn auxiliary_plan(&self, transforms: &[(String, usize)]) -> Result<std::collections::BTreeMap<String, super::auxiliary::Auxiliary>, String> {
        let mut masks = std::collections::BTreeMap::new();
        for record in &self.records {
            let name = &record.name;
            masks.insert(name.to_owned(), vec![false; record.length as usize]);
        }
        for (key, _) in transforms {
            let name = key.split('/').next().ok_or("empty transform key")?;
            let mask = masks.get_mut(name).ok_or("transform names an absent tensor")?;
            super::weight_transform::mark_source(key, mask)?;
        }
        masks
            .into_iter()
            .map(|(name, mask)| {
                let aux = super::auxiliary::Auxiliary::compact(self.tensor_bytes(&name)?, &mask)?;
                Ok((name, aux))
            })
            .collect()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// A scratch model directory under the system's temporary directory, removed at drop.
    struct Dir(PathBuf);

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn scratch(test: &str) -> Dir {
        let dir = std::env::temp_dir().join(format!("model-file-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("model")).unwrap();
        Dir(dir)
    }

    #[test]
    fn zero_blocks_has_no_blend_scale() {
        let model = ModelFile { block_count: 0, stages: vec![], records: vec![] };
        assert_eq!(model.blend_scale().unwrap_err(), "the model has no blocks");
    }

    /// Two stages and three records, as `extract-model` lays them out.
    fn manifest(stage0: &[u8], stage1: &[u8]) -> serde_json::Value {
        serde_json::json!({
            "network": "full",
            "totals": { "blockCount": 2 },
            "stages": [
                { "id": "s0", "file": "s0.bin", "packedByteLength": stage0.len(), "sha256": sha256_hex(stage0) },
                { "id": "s1", "file": "s1.bin", "packedByteLength": stage1.len(), "sha256": sha256_hex(stage1).to_lowercase() },
            ],
            "tensors": [
                { "name": "block0.layer0.layer", "block": 0, "layer": 0, "parameter": "layer", "stage": "s0", "stageOffset": 0, "byteLength": 6 },
                { "name": "block0.layer1.bias", "block": 0, "layer": 1, "parameter": "bias", "stage": "s0", "stageOffset": 6, "byteLength": 2 },
                { "name": "block1.layer0.blend_scale", "block": 1, "layer": 0, "parameter": "blend_scale", "stage": "s1", "stageOffset": 1, "byteLength": 3 },
            ],
        })
    }

    fn write(dir: &Dir, manifest: &serde_json::Value, stage0: &[u8], stage1: &[u8]) {
        std::fs::write(dir.0.join("manifest.json"), serde_json::to_string_pretty(manifest).unwrap()).unwrap();
        std::fs::write(dir.0.join("model/s0.bin"), stage0).unwrap();
        std::fs::write(dir.0.join("model/s1.bin"), stage1).unwrap();
    }

    const STAGE0: &[u8] = &[1, 2, 3, 4, 5, 6, 7, 8];
    const STAGE1: &[u8] = &[9, 10, 11, 12];

    fn load_with(test: &str, edit: impl FnOnce(&mut serde_json::Value)) -> Result<ModelFile, String> {
        let dir = scratch(test);
        let mut m = manifest(STAGE0, STAGE1);
        edit(&mut m);
        write(&dir, &m, STAGE0, STAGE1);
        ModelFile::load(&dir.0)
    }

    #[test]
    fn a_good_directory_keeps_ranges_valid_across_a_move() {
        let model = load_with("good", |_| {}).unwrap();
        assert_eq!(model.block_count(), 2);
        assert_eq!(model.tensor_bytes("block0.layer0.layer").unwrap(), &[1, 2, 3, 4, 5, 6]);
        assert_eq!(model.tensor_bytes("block0.layer1.bias").unwrap(), &[7, 8]);
        assert_eq!(model.tensor_bytes("block1.layer0.blend_scale").unwrap(), &[10, 11, 12]);
        let moved = std::thread::spawn(move || model).join().unwrap();
        assert_eq!(moved.tensor_bytes("block0.layer0.layer").unwrap()[5], 6);
        assert!(moved.tensor_bytes("missing").is_err());
    }

    #[test]
    fn the_sha256_is_the_standard_one() {
        assert_eq!(sha256_hex(b""), "E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855");
        assert_eq!(sha256_hex(&[b'a'; 64]), "FFE054FE7AE0CB6DC65C3AF9B61D5209F439851DB43D0BA5997337DF154668EB");
    }

    #[test]
    fn a_missing_or_unreadable_manifest_is_refused() {
        let dir = scratch("nomanifest");
        assert!(ModelFile::load(&dir.0).unwrap_err().starts_with("cannot read "));
        std::fs::create_dir(dir.0.join("manifest.json")).unwrap();
        assert!(ModelFile::load(&dir.0).unwrap_err().ends_with("manifest.json (not a file)"));
        std::fs::remove_dir(dir.0.join("manifest.json")).unwrap();
        std::fs::write(dir.0.join("manifest.json"), "{\"totals\": tru}").unwrap();
        assert!(ModelFile::load(&dir.0).unwrap_err().contains("manifest.json: "));
    }

    #[test]
    fn a_stage_of_the_wrong_length_or_digest_is_refused() {
        let dir = scratch("stagecheck");
        let m = manifest(STAGE0, STAGE1);
        write(&dir, &m, STAGE0, &STAGE1[..3]);
        assert!(ModelFile::load(&dir.0).unwrap_err().contains("is 3 bytes, the manifest says 4"));
        write(&dir, &m, STAGE0, &[9, 10, 11, 13]);
        assert!(ModelFile::load(&dir.0).unwrap_err().starts_with("stage s1: the SHA-256 of "));
        write(&dir, &m, STAGE0, STAGE1);
        std::fs::remove_file(dir.0.join("model/s1.bin")).unwrap();
        std::fs::create_dir(dir.0.join("model/s1.bin")).unwrap();
        assert!(ModelFile::load(&dir.0).unwrap_err().ends_with("s1.bin (not a file)"));
    }

    #[test]
    fn a_stage_file_outside_the_model_directory_is_refused() {
        for file in ["../s0.bin", ".s0.bin", "", "a/b"] {
            let why = load_with("outside", |m| m["stages"][0]["file"] = file.into()).unwrap_err();
            assert!(why.contains("names an unexpected file"), "{file}: {why}");
        }
    }

    /// A change to the good manifest.
    type Edit = fn(&mut serde_json::Value);

    #[test]
    fn bad_records_are_refused() {
        let cases: [(&str, Edit, &str); 11] = [
            ("toolong", |m| m["tensors"][1]["byteLength"] = (MAX_TENSOR_BYTES + 1).into(), "is longer than any tensor the network has"),
            // The length that wrapped the C side's padded copy to nothing.
            ("u32max", |m| m["tensors"][1]["byteLength"] = u32::MAX.into(), "is longer than any tensor the network has"),
            ("unknownstage", |m| m["tensors"][1]["stage"] = "s9".into(), "is in stage s9, which the manifest does not list"),
            ("pastend", |m| m["tensors"][1]["byteLength"] = 3.into(), "runs past the end of stage s0 (8 bytes)"),
            ("offsetwrap", |m| m["tensors"][2]["stageOffset"] = u32::MAX.into(), "runs past the end of stage s1"),
            ("duptensor", |m| m["tensors"][1]["name"] = "block0.layer0.layer".into(), "lists tensor block0.layer0.layer twice"),
            ("dupstage", |m| m["stages"][1]["id"] = "s0".into(), "lists stage s0 twice"),
            ("negative", |m| m["tensors"][0]["stageOffset"] = (-1).into(), "\"stageOffset\" is not a 32-bit unsigned integer"),
            ("fraction", |m| m["tensors"][0]["byteLength"] = 1.5.into(), "\"byteLength\" is not a 32-bit unsigned integer"),
            ("missing", |m| drop(m["tensors"][0].as_object_mut().unwrap().remove("layer")), "tensor block0.layer0.layer has no \"layer\""),
            ("totals", |m| m["totals"]["blockCount"] = "2".into(), "\"blockCount\" is not a 32-bit unsigned integer"),
        ];
        for (test, edit, expected) in cases {
            let why = load_with(test, edit).err().unwrap_or_else(|| panic!("{test}: loaded"));
            assert!(why.contains(expected), "{test}: {why}");
        }
    }
    #[test]
    fn an_empty_record_at_the_end_of_a_stage_loads() {
        let model = load_with("emptyend", |m| {
            m["tensors"][1]["stageOffset"] = 8.into();
            m["tensors"][1]["byteLength"] = 0.into();
        })
        .unwrap();
        assert!(model.tensor_bytes("block0.layer1.bias").unwrap().is_empty());
    }
}
