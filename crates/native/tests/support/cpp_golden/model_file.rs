//! The model's files, read and checked before the C++ side sees them: `manifest.json` and the stage files it
//! lists under `model/` (`extract-model`'s output). The C++ `nr::Model` gets the result as a table of tensor
//! records over the stages' bytes (`NfNativeModel` in `cpp/nf_native.h`), which [`ModelFile`] owns and keeps
//! where they are for as long as it lives.
//!
//! Everything a record says is checked here: each stage file is a regular file of the manifest's length and
//! SHA-256, every record names one stage and lies inside it and is at most [`MAX_TENSOR_BYTES`] long, and no two
//! stages or records share a name.

use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, CString};
use std::path::Path;

use sha2::{Digest, Sha256};

/// The longest tensor record taken: 16 times the longest tensor either network has (4,196,352 bytes, the
/// widest layers' FP8 weights, `crates/model/src/model_shape.rs`). The graph checks each tensor's exact
/// length against its topology anyway; this bound is what keeps every length computed from a record on the C side
/// (a copy padded to 4 bytes, an offset plus a length) far from 32-bit overflow, whatever the manifest says.
pub const MAX_TENSOR_BYTES: u32 = 64 << 20;

/// One tensor record as the C side reads it (`NfNativeTensor`).
#[repr(C)]
pub(crate) struct Record {
    name: *const c_char,
    parameter: *const c_char,
    stage: *const c_char,
    block: i32,
    layer: i32,
    stage_offset: u32,
    byte_length: u32,
    bytes: *const u8,
}

/// The model as the C side reads it (`NfNativeModel`).
#[repr(C)]
pub(crate) struct View {
    block_count: u32,
    tensors: *const Record,
    tensor_count: usize,
}

/// A model directory, loaded and checked.
pub struct ModelFile {
    block_count: u32,
    // The records point into these: neither is touched again after `load`.
    _stages: Vec<Vec<u8>>,
    _strings: Vec<CString>,
    records: Vec<Record>,
}

impl std::fmt::Debug for ModelFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelFile").field("block_count", &self.block_count).field("tensors", &self.records.len()).finish_non_exhaustive()
    }
}

// SAFETY: the raw pointers in `records` point only into `_stages` and `_strings`, which the value owns and never
// changes after `load`: moving it to another thread moves what they point to with it (the heap buffers stay put).
unsafe impl Send for ModelFile {}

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
            stages.push((CString::new(id).map_err(|_| format!("a NUL in the name of {what}"))?, bytes));
        }

        let entries = array(&manifest, "tensors", "the manifest")?;
        let mut names = HashSet::new();
        let mut strings = Vec::with_capacity(entries.len() * 2);
        let mut records = Vec::with_capacity(entries.len());
        for entry in entries {
            let name = text(entry, "name", "a tensor")?;
            let what = format!("tensor {name}");
            let block = signed(entry, "block", &what)?;
            let layer = signed(entry, "layer", &what)?;
            let parameter = text(entry, "parameter", &what)?;
            let stage = text(entry, "stage", &what)?;
            let stage_offset = unsigned(entry, "stageOffset", &what)?;
            let byte_length = unsigned(entry, "byteLength", &what)?;
            let &index = stage_index.get(stage).ok_or_else(|| format!("{what} is in stage {stage}, which the manifest does not list"))?;
            let (stage_name, bytes) = &stages[index];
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
            let name = CString::new(name).map_err(|_| format!("a NUL in the name of {what}"))?;
            let parameter = CString::new(parameter).map_err(|_| format!("a NUL in the parameter of {what}"))?;
            records.push(Record {
                name: name.as_ptr(),
                parameter: parameter.as_ptr(),
                stage: stage_name.as_ptr(),
                block,
                layer,
                stage_offset,
                byte_length,
                // SAFETY: inside the stage's bytes (checked above); `add` of the stage's own length at most.
                bytes: unsafe { bytes.as_ptr().add(stage_offset as usize) },
            });
            strings.extend([name, parameter]);
        }
        let (stage_names, stages): (Vec<_>, Vec<_>) = stages.into_iter().unzip();
        strings.extend(stage_names);
        Ok(Self { block_count, _stages: stages, _strings: strings, records })
    }

    /// The table the C side reads: valid while `self` lives, and only as long as nothing else borrows it mutably.
    pub(crate) fn view(&self) -> View {
        View { block_count: self.block_count, tensors: self.records.as_ptr(), tensor_count: self.records.len() }
    }
}
