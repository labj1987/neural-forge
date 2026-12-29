//! AMD install-time unpacking, from DLSSNR-AMD's Linux model-tools (MIT).
//! PE/resource parsing and shape validation are reused from neural-forge-model.
//! Only the user's explicitly supplied 310.9.16 DLL is read, never executed.
use crate::{
    pack,
    plan::{Plan, Step},
    Model,
};
use neural_forge_model::model::{self, Network};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

const DLL_SHA: &str = "2bc19bc09a7b89dd44f73e2ac0108fcc586e2154bdd0830f242f4f040e28789f";
fn hash(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}
fn metadata(small: bool) -> (&'static str, &'static str) {
    if small {
        (include_str!("../model-data/model-files-CC_SMALL_FP8.txt"), include_str!("../model-data/model-files-CC_SMALL_FP8.sha256"))
    } else {
        (include_str!("../model-data/model-files-CC_SILVER_AARDWOLD.txt"), include_str!("../model-data/model-files-CC_SILVER_AARDWOLD.sha256"))
    }
}
fn fitted(small: bool) -> (&'static [u8], &'static str) {
    if small {
        (include_bytes!("../model-data/CC_SMALL_FP8_OPTIMIZED.delta"), include_str!("../model-data/CC_SMALL_FP8_OPTIMIZED.bin.sha256"))
    } else {
        (include_bytes!("../model-data/CC_SILVER_AARDWOLD_OPTIMIZED.delta"), include_str!("../model-data/CC_SILVER_AARDWOLD_OPTIMIZED.bin.sha256"))
    }
}
#[derive(Debug)]
pub struct Prepared {
    pub model: Model,
    pub path: PathBuf,
    pub bytes: usize,
    pub sha256: String,
}

/// Prepare all four AMD packs in an explicit Neural Forge-owned output folder.
/// Temporary extraction is removed on success and failure. No XDG discovery,
/// environment mutation, DLL execution or GPU operation occurs here.
/// max_pack_bytes bounds each encoded/optimized pack, not total process RSS.
pub fn prepare_dll(source: &Path, output: &Path, max_pack_bytes: usize) -> Result<Vec<Prepared>, String> {
    let dll = if source.is_dir() { source.join(model::DLL_NAME) } else { source.to_path_buf() };
    let wrong = || "AMD neural rendering needs your own nvngx_dlssnr.dll version 310.9.16.".to_owned();
    let bytes = std::fs::read(&dll).map_err(|e| format!("Cannot read {}: {e}. {}", dll.display(), wrong()))?;
    if hash(&bytes) != DLL_SHA {
        return Err(wrong());
    }
    drop(bytes);
    if model::dll_file_version(&dll).map_err(|_| wrong())?[..3] != [310, 9, 16] {
        return Err(wrong());
    }
    std::fs::create_dir_all(output).map_err(|e| e.to_string())?;
    let work = tempfile::Builder::new().prefix(".neural-forge-amd-prepare-").tempdir_in(output).map_err(|e| e.to_string())?;
    // The shared extractor's sibling lock also stays inside the temporary tree.
    let extraction = work.path().join("source");
    let extracted = model::extract_all(&dll, &extraction).map_err(|e| format!("{} {e}", wrong()))?;
    if extracted.networks.len() != 2 || !extracted.refused.is_empty() {
        return Err(wrong());
    }
    let mut result = Vec::new();
    for (network, base, optimized) in [(Network::Full, Model::Full, Model::FullOptimized), (Network::Small, Model::Small, Model::SmallOptimized)] {
        let directory = model::network_dir(&extraction, network);
        model::check_installed(&directory, network)?;
        let records = read_records(&directory)?;
        let packed = prepare_records(base, &records, max_pack_bytes)?;
        drop(records);
        let (delta, sum) = fitted(base.is_small());
        let optimized_bytes = pack::apply_delta(&packed, delta, max_pack_bytes)?;
        let want = sum.split_whitespace().next().ok_or("missing optimized AMD checksum")?;
        if hash(&optimized_bytes) != want {
            return Err(format!("{} does not match the tested optimized AMD model", optimized.name()));
        }
        for (model, data) in [(base, packed), (optimized, optimized_bytes)] {
            let path = output.join(format!("{}.bin", model.name()));
            // Shared publisher: private staged file, fsync, atomic rename, directory fsync.
            neural_forge_model::write_atomic(&path, &data, 0o600).map_err(|e| e.to_string())?;
            result.push(Prepared { model, path, bytes: data.len(), sha256: hash(&data) });
        }
    }
    Ok(result)
}
fn read_records(directory: &Path) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(directory.join("manifest.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let mut records = BTreeMap::new();
    let tensors = manifest["tensors"].as_array().ok_or("no extracted tensor list")?;
    for stage in manifest["stages"].as_array().ok_or("no extracted stage list")? {
        let file = stage["file"].as_str().ok_or("no extracted stage filename")?;
        let id = stage["id"].as_str().ok_or("no extracted stage id")?;
        if Path::new(file).components().count() != 1 || file.contains(['/', '\\']) {
            return Err("invalid extracted stage filename".into());
        }
        let bytes = std::fs::read(directory.join("model").join(file)).map_err(|e| e.to_string())?;
        for tensor in tensors.iter().filter(|t| t["stage"].as_str() == Some(id)) {
            let name = tensor["name"].as_str().ok_or("no extracted tensor name")?;
            let start = tensor["stageOffset"].as_u64().and_then(|v| usize::try_from(v).ok()).ok_or("invalid tensor offset")?;
            let length = tensor["byteLength"].as_u64().and_then(|v| usize::try_from(v).ok()).ok_or("invalid tensor length")?;
            let end = start.checked_add(length).ok_or("extracted tensor range overflow")?;
            let data = bytes.get(start..end).ok_or("extracted tensor is truncated")?;
            if records.insert(name.into(), data.to_vec()).is_some() {
                return Err("duplicate extracted tensor".into());
            }
        }
    }
    Ok(records)
}

/// Canonical pack in the exact upstream list order; each unpacked entry must
/// match the upstream SHA-256 before any pack can be returned.
pub fn prepare_records(model: Model, records: &BTreeMap<String, Vec<u8>>, max_bytes: usize) -> Result<Vec<u8>, String> {
    if model.is_optimized() {
        return Err("prepare the base AMD model before applying its optimized difference".into());
    }
    let (names, sums) = metadata(model.is_small());
    encode_records(model, records, max_bytes, names, sums)
}
fn encode_records(model: Model, records: &BTreeMap<String, Vec<u8>>, max_bytes: usize, names: &str, sums: &str) -> Result<Vec<u8>, String> {
    let plan = Plan::new([1920, 1080], model)?;
    let sums: BTreeMap<_, _> = sums
        .lines()
        .map(|line| {
            let (sum, name) = line.split_once("  ").ok_or("invalid committed AMD checksum row")?;
            Ok((name, sum))
        })
        .collect::<Result<_, String>>()?;
    // Indexed parallel collection preserves the upstream manifest order. Each
    // independent tensor conversion and checksum runs on Rayon's bounded pool;
    // records are shared read-only, never cloned into one copy per worker.
    let names: Vec<_> = names.lines().filter(|s| !s.is_empty() && !s.starts_with('#')).collect();
    let entries = names
        .par_iter()
        .map(|&name| {
            let file = name.rsplit('/').next().ok_or("missing AMD entry filename")?;
            let fields: Vec<_> = file.split('.').collect();
            if fields.len() < 4 || fields[2] != "layer" {
                return Err(format!("unsupported AMD model entry {name}"));
            }
            let block = fields[0].strip_prefix("block").and_then(|s| s.parse::<i32>().ok()).ok_or("invalid AMD entry block")?;
            let layer = fields[1].strip_prefix("layer").and_then(|s| s.parse::<i32>().ok()).ok_or("invalid AMD entry layer")?;
            let step = plan.steps.iter().find(|s| s.block == block && s.layer == layer).ok_or_else(|| format!("no AMD plan step for {name}"))?;
            let record = format!("{}.{}.layer", fields[0], fields[1]);
            let bytes = records.get(&record).ok_or_else(|| format!("missing extracted tensor {record}"))?;
            let data = if name.starts_with("inventory/weights/") { bytes.clone() } else { unpack(step, fields.get(3).ok_or("no AMD component")?, bytes)? };
            if sums.get(name).copied() != Some(hash(&data).as_str()) {
                return Err(format!("AMD weight entry {name} differs from the tested 310.9.16 model"));
            }
            Ok((name, data))
        })
        .collect::<Result<Vec<_>, String>>()?;
    if entries.len() != sums.len() {
        return Err("AMD model file list and checksums disagree".into());
    }
    let borrowed: Vec<_> = entries.iter().map(|(name, data)| (*name, data.as_slice())).collect();
    pack::encode(&borrowed, max_bytes)
}
#[derive(Clone, Copy)]
struct Region {
    start: usize,
    bytes: usize,
    matrix: Option<(usize, usize, usize)>,
}
fn slice(p: &[u8], start: usize, bytes: usize) -> Result<Vec<u8>, String> {
    p.get(start..start.checked_add(bytes).ok_or("AMD unpack range overflow")?).map(<[u8]>::to_vec).ok_or("AMD weight record is truncated".into())
}
/// Fragment B operands to canonical [N][K], shared by every upstream unpacker.
fn deswizzle(p: &[u8], base: usize, n: usize, k: usize, inner: usize) -> Result<Vec<u8>, String> {
    if n == 0 || k == 0 || inner == 0 || !n.is_multiple_of(16) || !k.is_multiple_of(32) || !(n / 16).is_multiple_of(inner) {
        return Err("invalid AMD unpack matrix dimensions".into());
    }
    let source = slice(p, base, n.checked_mul(k).ok_or("AMD unpack matrix overflow")?)?;
    let mut out = vec![0; source.len()];
    for t in 0..n / 16 {
        for g in 0..k / 32 {
            for half in 0..2 {
                for row in 0..8 {
                    for col in 0..32 {
                        let off = (t % inner) * 512 + g * 512 * inner + (t / inner) * 512 * inner * (k / 32);
                        let lane = 4 * row + (col % 8) / 2;
                        let byte = 2 * (col / 8) + col % 2;
                        out[(t * 16 + half * 8 + row) * k + g * 32 + col] = source[off + lane * 16 + half * 8 + byte];
                    }
                }
            }
        }
    }
    Ok(out)
}
fn region(p: &[u8], r: Region) -> Result<Vec<u8>, String> {
    match r.matrix {
        Some((n, k, inner)) => deswizzle(p, r.start, n, k, inner),
        None => slice(p, r.start, r.bytes),
    }
}
fn unpack(step: &Step, name: &str, p: &[u8]) -> Result<Vec<u8>, String> {
    let mut regions = BTreeMap::new();
    let mut offset = 0;
    let mut add = |name: &'static str, bytes, matrix| {
        regions.insert(name, Region { start: offset, bytes, matrix });
        offset += bytes;
    };
    match step.kind.as_str() {
        "CCTinlayoutFusedPreBlockSwin1H" | "CCTinlayoutFusedPostBlockSwin1H" => {
            let pre = step.kind == "CCTinlayoutFusedPreBlockSwin1H";
            add("mlp_expand", 4096, Some((128, 32, 8)));
            add("mlp_contract", 4096, Some((32, 128, 2)));
            add("padding", 16, None);
            if pre {
                add("input_lift", 1024, None);
                add("residual_scale", 80, None);
            } else {
                add("residual_scale", 64, None);
                add("main_gain", 64, None);
                add("skip_gain", 64, None);
            }
            add("qkv", 3072, Some((96, 32, 6)));
            add("attn_pos_bias", 8192, None);
            add("scalars_b", 16, None);
            add("attn_out_proj", 1024, Some((32, 32, 2)));
            add("attn_residual_scale", 80, None);
            if !pre {
                add("out_project", 1024, None);
                if name == "out_project" {
                    let raw = slice(p, 20784, 1024)?;
                    let mut out = vec![0; 1024];
                    for n in 0..16 {
                        for k in 0..32 {
                            let i = (k / 16) * 256 + 32 * (n % 8) + 8 * ((k % 8) / 2) + 4 * (n / 8) + k % 2 + 2 * ((k % 16) / 8);
                            out[2 * (n * 32 + k)..2 * (n * 32 + k) + 2].copy_from_slice(&raw[2 * i..2 * i + 2]);
                        }
                    }
                    return Ok(out);
                }
            }
        }
        kind if kind.starts_with("CCTinlayoutFusedSwin") => {
            let (ci, co) = (step.input_channels as usize, step.output_channels as usize);
            let c = ci.min(co);
            let heads = c / 32;
            let h = 4 * c;
            if heads == 1 {
                add("mlp_expand", c * h, Some((h, c, h / 16)));
                add("mlp_contract", c * h, Some((c, h, c / 16)));
            } else {
                add("mlp_expand", c * h, Some((h, c, h / heads / 16)));
                add("mlp_mid", c * h / heads, Some((c, h / heads, c / heads / 16)));
                add("mlp_contract", c * c, Some((c, c, c / 16)));
            }
            let resample = ci != co;
            let up = resample && co < ci;
            if up {
                add("resample", ci * co, Some((co, ci, co / 16)));
            }
            add("residual_scale", 2 * c + 32, None);
            if up {
                add("upsample_gain", if c == 32 { 2 * c } else { 2 * c - 32 }, None);
            }
            add("qkv", 3 * c * c, Some((3 * c, c, 3 * c / 16)));
            add("attn_pos_bias", heads * 8192, None);
            add("scalars_b", 16.max(4 * heads), None);
            add("attn_out_proj", c * c, Some((c, c, c / 16)));
            if resample && !up {
                add("attn_residual_scale", 2 * c, None);
                add("resample", ci * co, Some((co, ci, co / 16)));
                if c == 32 {
                    add("tail", 16, None);
                }
            } else {
                add("attn_residual_scale", 2 * c + 16, None);
            }
        }
        "CCVit1DQKV" => {
            if name == "header" {
                return slice(p, 0, 128);
            }
            let which = match name {
                "q" => 0,
                "k" => 1,
                "v" => 2,
                _ => return Err("invalid ViT QKV component".into()),
            };
            let out = crate::weights::vit_qkv(p)?;
            return slice(&out, which * 1024 * 1024, 1024 * 1024);
        }
        "CCVit1DFfnExpand" => add("weight", 4096 * 1024, Some((4096, 1024, 4096 / 16))),
        "CCVit1DFfnContract" => {
            add("weight", 1024 * 4096, Some((1024, 4096, 1024 / 16)));
            add("skip_weight", 2048, None);
        }
        "CCVit1DProjection" => {
            add("weight", 1024 * 1024, Some((1024, 1024, 1024 / 16)));
            add("skip_weight", 2048, None);
        }
        "CCSplitSwin16HFfwd" => {
            add("ffwd_a", 512 * 512, Some((512, 512, 32)));
            add("ffwd_b", 512 * 512, Some((512, 512, 32)));
        }
        "CCSplitSwin16HFfwdProj" | "CCSplitSwin16HProj" | "CCSplitSwin16HProjPool" => {
            add("weight", 512 * 512, Some((512, 512, 32)));
            add("skip_weight", 1024, None);
        }
        "CCSplitSwin16HQKVAttn" => {
            add("qkv", 1536 * 512, Some((1536, 512, 96)));
            add("attn_pos_bias", 131072, None);
            add("tail", 64, None);
        }
        "CCSplitSwin16HFinalHead" => {
            add("weight", 1024 * 512, Some((1024, 512, 64)));
            add("tail", 16, None);
        }
        "CCDecInputUpsample" => {
            add("weight", 512 * 1024, Some((512, 1024, 32)));
            add("skip_weight", 1024, None);
        }
        _ => return Err(format!("unsupported AMD unpack type {}", step.kind)),
    }
    let r = regions.get(name).ok_or_else(|| format!("no AMD component {name} for {}", step.kind))?;
    region(p, *r)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_and_wrong_dll_messages_are_plain_and_no_output_is_created() {
        let work = tempfile::tempdir().unwrap();
        let out = work.path().join("output");
        let missing = prepare_dll(&work.path().join("absent.dll"), &out, 1 << 20).unwrap_err();
        assert!(missing.contains("Cannot read") && missing.contains("310.9.16"));
        std::fs::write(work.path().join("wrong.dll"), b"not the model DLL").unwrap();
        assert!(prepare_dll(&work.path().join("wrong.dll"), &out, 1 << 20).unwrap_err().contains("your own nvngx_dlssnr.dll"));
        assert!(!out.exists());
    }
    #[test]
    fn every_committed_entry_has_a_layout_and_checksum() {
        for model in [Model::Full, Model::Small] {
            let plan = Plan::new([1920, 1080], model).unwrap();
            let (names, sums) = metadata(model.is_small());
            assert_eq!(names.lines().count(), sums.lines().count());
            for name in names.lines() {
                let file = name.rsplit('/').next().unwrap();
                let f: Vec<_> = file.split('.').collect();
                let block = f[0].strip_prefix("block").unwrap().parse::<i32>().unwrap();
                let layer = f[1].strip_prefix("layer").unwrap().parse::<i32>().unwrap();
                let s = plan.steps.iter().find(|s| s.block == block && s.layer == layer).unwrap();
                if !name.starts_with("inventory/") {
                    unpack(s, f[3], &vec![0; 5 << 20]).unwrap();
                }
            }
        }
    }
}

#[cfg(test)]
mod oracle {
    use super::*;
    use std::{io::Write, process::Command};

    #[test]
    #[ignore = "test-only original Python unpackers: set NEURAL_FORGE_TEST_AMD_SOURCE; no DLL or GPU used"]
    fn unpacking_matches_original_linux_tools() {
        let source = PathBuf::from(std::env::var_os("NEURAL_FORGE_TEST_AMD_SOURCE").expect("read-only DLSSNR-AMD v0.1.2 source directory"));
        let tools = source.join("linux/package/model-tools");
        let scratch = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.tracker");
        let mut total_bytes = 0u64;
        let mut total_entries = 0;
        for model in [Model::Full, Model::Small] {
            let work = tempfile::Builder::new().prefix("amd-unpack-oracle-").tempdir_in(&scratch).unwrap();
            let root = work.path();
            std::fs::create_dir_all(root.join("inventory/weights")).unwrap();
            std::fs::create_dir_all(root.join("graph")).unwrap();
            std::fs::copy(tools.join(format!("descriptor-{}.json", model.name())), root.join("graph/descriptor.json")).unwrap();
            let shape = if model.is_small() { neural_forge_model::model_shape::EXPECTED_SMALL } else { neural_forge_model::model_shape::EXPECTED };
            let mut raw = std::fs::File::create(root.join("inventory/weights_ht.bin")).unwrap();
            let mut inventory = Vec::new();
            let mut records = BTreeMap::new();
            let mut offset = 0u64;
            let mut state = 0x51f8e72du32;
            for &(name, length) in shape {
                let data: Vec<_> = (0..length)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 17;
                        state ^= state << 5;
                        let b = state as u8;
                        if b & 127 == 127 {
                            0
                        } else {
                            b
                        }
                    })
                    .collect();
                raw.write_all(&data).unwrap();
                std::fs::write(root.join("inventory/weights").join(format!("{name}.bin")), &data).unwrap();
                inventory.push(serde_json::json!({"name":name,"payload_offset":offset,"payload_size":length}));
                offset += length;
                records.insert(name.to_owned(), data);
            }
            drop(raw);
            std::fs::write(root.join("inventory/manifest.json"), serde_json::to_vec(&serde_json::json!({"weights":inventory})).unwrap()).unwrap();
            let run = |script: &str, args: Vec<std::ffi::OsString>| {
                let result = Command::new("python3").arg(tools.join(script)).args(args).env("PYTHONDONTWRITEBYTECODE", "1").output().unwrap();
                assert!(result.status.success(), "{script}: {}\n{}", String::from_utf8_lossy(&result.stderr), String::from_utf8_lossy(&result.stdout));
            };
            for (script, output) in [("unpack_swin_family.py", "unpacked"), ("unpack_splitswin.py", "unpacked-splitswin"), ("unpack_vit.py", "unpacked-vit")] {
                let mut args = vec!["--artifacts".into(), root.as_os_str().to_owned(), "--output".into(), root.join(output).into_os_string()];
                if script == "unpack_swin_family.py" {
                    args.extend(["--max-c".into(), "256".into()]);
                }
                run(script, args);
            }
            run(
                "unpack_preblock.py",
                vec![root.join("inventory/weights/block0.layer0.layer.bin").into_os_string(), root.join("unpacked-preblock").into_os_string()],
            );
            let post = if model.is_small() { 30 } else { 70 };
            run(
                "unpack_postblock.py",
                vec![root.join(format!("inventory/weights/block{post}.layer0.layer.bin")).into_os_string(), root.join("unpacked-postblock").into_os_string()],
            );
            let plan = Plan::new([1920, 1080], model).unwrap();
            let mut entries = Vec::new();
            let mut synthetic_checksums = String::new();
            for name in metadata(model.is_small()).0.lines() {
                let expected = std::fs::read(root.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
                synthetic_checksums.push_str(&format!("{}  {name}\n", hash(&expected)));
                let fields: Vec<_> = name.rsplit('/').next().unwrap().split('.').collect();
                let key = format!("{}.{}.layer", fields[0], fields[1]);
                let data = &records[&key];
                let actual = if name.starts_with("inventory/") {
                    data.clone()
                } else {
                    let block = fields[0][5..].parse::<i32>().unwrap();
                    let layer = fields[1][5..].parse::<i32>().unwrap();
                    let step = plan.steps.iter().find(|s| s.block == block && s.layer == layer).unwrap();
                    unpack(step, fields[3], data).unwrap()
                };
                assert_eq!(actual.len(), expected.len(), "{name}");
                if let Some(i) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
                    panic!("{} {name}: byte {i} differs ({} vs {})", model.name(), actual[i], expected[i]);
                }
                total_bytes += actual.len() as u64;
                total_entries += 1;
                entries.push((name, actual));
            }
            let list = tools.join(format!("model-files-{}.txt", model.name()));
            run(
                "pack_model.py",
                vec![
                    "--root".into(),
                    root.as_os_str().to_owned(),
                    "--list".into(),
                    list.into_os_string(),
                    "--out".into(),
                    root.join("original.bin").into_os_string(),
                ],
            );
            let borrowed: Vec<_> = entries.iter().map(|(n, b)| (*n, b.as_slice())).collect();
            let encoded = pack::encode(&borrowed, 512 << 20).unwrap();
            assert!(encoded == std::fs::read(root.join("original.bin")).unwrap(), "{} complete pack differs", model.name());
            // Exercise the real parallel production path, with the original
            // Python output supplying checksums for synthetic (non-NVIDIA)
            // tensors. Check both one worker and scheduling across workers.
            for threads in [1, 4] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                let started = std::time::Instant::now();
                let parallel = pool.install(|| encode_records(model, &records, 512 << 20, metadata(model.is_small()).0, &synthetic_checksums)).unwrap();
                eprintln!("synthetic AMD pack {} workers={threads} wall_s={:.6}", model.name(), started.elapsed().as_secs_f64());
                assert!(parallel == encoded, "{} parallel pack differs with {threads} workers", model.name());
            }
            let delta = source.join(format!("linux/data/{}_OPTIMIZED/{}_OPTIMIZED.delta", model.name(), model.name()));
            run(
                "../../build/delta_weights.py",
                vec!["apply".into(), root.join("original.bin").into_os_string(), delta.into_os_string(), root.join("original-optimized.bin").into_os_string()],
            );
            let optimized = pack::apply_delta(&encoded, fitted(model.is_small()).0, 512 << 20).unwrap();
            assert!(optimized == std::fs::read(root.join("original-optimized.bin")).unwrap(), "{} optimized pack differs", model.name());
        }
        eprintln!("AMD original Linux unpacker parity: {total_entries} entries, {total_bytes} synthetic bytes matched");
    }
}
