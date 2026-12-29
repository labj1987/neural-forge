//! Whole weight-prefix comparison with ORIGINAL nr_graph.cpp's lowering loop.
//! Synthetic records only; this is not whole-frame/pixel/GPU validation.
use neural_forge_amd_network::{
    geometry::Geometry,
    graph_plan::GraphPlan,
    linking::Linked,
    lowering::{Initial, Merged},
};
use neural_forge_amd_network::{
    geometry::{Family, Shape},
    materialize::{Weights, ACTIVATION_LUT},
    pack::{self, Pack},
    plan::Plan,
    Model,
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};
mod common;

fn section<'a>(s: &'a str, start: &str, end: &str) -> &'a str {
    let at = s.find(start).expect("pinned original start");
    &s[at..at + s[at..].find(end).expect("pinned original end")]
}
fn oracle_source() -> String {
    let graph = common::graph();
    let root = std::env::var_os("NEURAL_FORGE_TEST_AMD_SOURCE").unwrap();
    let arch = std::fs::read_to_string(Path::new(&root).join("linux/build/arch/rdna4.sh")).unwrap();
    let mut defines = String::new();
    for word in arch.split_whitespace().filter_map(|w| w.strip_prefix("-D")) {
        let (name, value) = word.split_once('=').unwrap();
        defines.push_str(&format!("#define {name} {value}\n"));
    }
    // Retain every original fallback define too, with its #ifndef guard.
    let prefix = &graph[..graph.find("namespace {\n\nconst char* arg").unwrap()];
    for (i, _) in prefix.match_indices("#ifndef NR_") {
        let end = i + prefix[i..].find("#endif").unwrap() + 6;
        defines.push_str(&prefix[i..end]);
        defines.push('\n');
    }
    let mut cpp = common::oracle_template("materialize.cpp.in");
    for (name, body) in [
        ("DEFINES", defines.as_str()),
        ("STEP", section(&graph, "struct Step {", "std::vector<Step> load_plan")),
        ("KEYS", section(&graph, "int key_of(int block, int layer)", "// ---- the ViT QKV output's")),
        ("QKV", section(&graph, "size_t vit_qkv_weight_byte(", "// ---- families")),
        ("SHAPE", section(&graph, "enum Fam {", "// ---- push constants")),
        ("PUSH", section(&graph, "struct PushFSwin {", "// ---- CCSplitSwin16HFfwd")),
        ("FFWD", section(&graph, "constexpr size_t FF_GROUPS", "std::vector<float> load_e4m3")),
        ("LOADERS", section(&graph, "std::vector<float> load_e4m3", "struct Disp {")),
        ("DISP", section(&graph, "struct Disp {", "// The activation arena's slot table")),
        ("RULES", section(&graph, "static bool tchain_pair(", "#ifndef NR_PERSIST_DF")),
        ("BIG", section(&graph, "static bool tc_big_frame(", "}  // namespace")),
        ("OFFSETS", section(&graph, "struct ValueOffsets {", "// **Which tile-counter pairs")),
        ("BLOB", section(&graph, "class WeightBlob {", "struct NrSession {")),
        ("GEOMETRY", section(&graph, "    for (const Step& s : plan)\n        for (int in : {s.in0, s.in1})", "    // **How many of the 176")),
        (
            "WEIGHTS",
            section(
                &graph,
                "    // ---- weights -----------------------------------------------------------",
                "    //\n    // **Between two fused-Swin layers",
            ),
        ),
        ("MERGE", section(&graph, "    //\n    // **Between two fused-Swin layers", "    // NR_WSHARE (research)")),
        ("LINK", section(&graph, "    // NR_CHAIN: NR_CHAIN_KERNELS", "    arena_total = act_total;")),
        ("ROUTE", section(&graph, "    // NR_EXP_NOHI: the plain C=32 kernels", "#if NR_INT4\n    // NR_HS_ROUTE")),
        ("ARENA", section(&graph, "        // Each value's dispatch range:", "        return 3;")),
    ] {
        cpp = cpp.replace(&format!("@{name}@"), body);
    }
    cpp
}

// Each file gets distinct deterministic bytes; floats avoid NaNs and include
// signed values, zero padding and scale vectors on both sides of clamp proofs.
fn fixtures(plan: &Plan) -> BTreeMap<String, Vec<u8>> {
    let mut files = BTreeMap::new();
    let mut put = |name: String, bytes: usize, scalar: usize| {
        let salt = name.bytes().fold(17u32, |h, b| h.wrapping_mul(33).wrapping_add(u32::from(b)));
        let mut data: Vec<_> = (0..bytes).map(|i| ((i * 73) ^ (i >> 3) ^ (salt as usize)) as u8).collect();
        if scalar == 2 {
            for (i, b) in data.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let bits = 0x3000u16 + ((i as u16).wrapping_mul(31).wrapping_add(salt as u16) & 0x07ff);
                let bits = if name.ends_with(".attn_pos_bias.bin") && (i / 4096) % 4 < 2 {
                    if ((i / 4096) + salt as usize).is_multiple_of(2) {
                        0xc800
                    } else {
                        0x4800
                    }
                } else {
                    bits | if i % 3 == 0 { 0x8000 } else { 0 }
                };
                b.copy_from_slice(&bits.to_le_bytes());
            }
            if name.ends_with("residual_scale.bin") && bytes == 96 {
                data[..16].fill(0);
            }
        } else if scalar == 4 {
            for (i, b) in data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                b.copy_from_slice(
                    &(if i % 3 == 0 {
                        0f32
                    } else if i % 3 == 1 {
                        64f32
                    } else {
                        (i as f32 - 12.) / 32.
                    })
                    .to_le_bytes(),
                );
            }
        }
        files.insert(name, data);
    };
    for s in &plan.steps {
        let sh = Shape::of(s).unwrap();
        let pre = s.kind == "CCTinlayoutFusedPreBlockSwin1H";
        let post = s.kind == "CCTinlayoutFusedPostBlockSwin1H";
        let folder = if pre {
            "unpacked-preblock"
        } else if post {
            "unpacked-postblock"
        } else {
            "unpacked"
        };
        let mut base = format!("{folder}/block{}.layer{}.layer", s.block, s.layer);
        let record = format!("inventory/weights/block{}.layer{}.layer.bin", s.block, s.layer);
        match sh.family {
            Family::Swin | Family::Down | Family::Up => {
                let c = if pre || post { 32 } else { s.channels as usize };
                let h = if pre || post { 1 } else { s.heads as usize };
                for (name, n) in [("mlp_expand", 4 * c * c), ("mlp_contract", c * if h > 1 { c } else { 4 * c }), ("qkv", 3 * c * c), ("attn_out_proj", c * c)]
                {
                    put(format!("{base}.{name}.bin"), n, 0);
                }
                if h > 1 {
                    put(format!("{base}.mlp_mid.bin"), c * 4 * c / h, 0);
                }
                put(format!("{base}.attn_pos_bias.bin"), h * 8192, 2);
                put(format!("{base}.residual_scale.bin"), (c + 16) * 2, 2);
                put(format!("{base}.attn_residual_scale.bin"), c * 2, 2);
                put(format!("{base}.scalars_b.bin"), h * 4, 4);
                if pre {
                    put(format!("{base}.input_lift.bin"), 1024, 2);
                }
                if post {
                    for name in ["skip_gain", "main_gain"] {
                        put(format!("{base}.{name}.bin"), 64, 2);
                    }
                    put(format!("{base}.out_project.bin"), 1024, 2);
                }
                if sh.family == Family::Down || sh.family == Family::Up {
                    put(format!("{base}.resample.bin"), 2 * c * c, 0);
                }
                if sh.family == Family::Up {
                    put(format!("{base}.upsample_gain.bin"), 2 * if c > 32 { c - 16 } else { c }, 2);
                }
            }
            Family::Ffwd => put(record, 524288, 0),
            Family::VitAttention => (), // previous QKV's full record already exists
            Family::Attention => {
                base = format!("unpacked-splitswin/block{}.layer{}.layer", s.block, s.layer);
                put(format!("{base}.qkv.bin"), 1536 * 512, 0);
                put(format!("{base}.attn_pos_bias.bin"), 16 * 8192, 2);
                put(format!("{base}.tail.bin"), 64, 4);
            }
            Family::Gemm | Family::Decoder => {
                let folder = if s.kind.starts_with("CCVit1D") { "unpacked-vit" } else { "unpacked-splitswin" };
                base = format!("{folder}/block{}.layer{}.layer", s.block, s.layer);
                if s.kind == "CCVit1DQKV" {
                    // Original attempts these files before reading the record.
                    put(format!("{base}.weight.bin"), 0, 0);
                    for p in ["q", "k", "v"] {
                        put(format!("{base}.{p}.bin"), 1024 * 1024, 0);
                    }
                    put(record.clone(), 128 + 3072 * 1024, 0);
                } else {
                    put(format!("{base}.weight.bin"), sh.n as usize * sh.k as usize, 0);
                }
                if sh.residual {
                    put(format!("{base}.skip_weight.bin"), sh.n as usize * 2, 2);
                }
            }
        }
    }
    // Valid, distinct head-scale values in the canonical QKV records.
    for (name, data) in &mut files {
        if name.starts_with("inventory/") && data.len() == 128 + 3072 * 1024 {
            for (h, b) in data[..128].as_chunks_mut::<4>().0.iter_mut().enumerate() {
                b.copy_from_slice(&((h as f32 + 1.) / 16.).to_le_bytes());
            }
        }
    }
    files
}

#[test]
fn table_and_missing_model_are_checked() {
    assert_eq!(common::hex(&Sha256::digest(ACTIVATION_LUT)), "71eed43d50e6447a80db431d73f7d8000f0829b63c9f795f5019a037755558d5");
    let bytes = pack::encode(&[], 4096).unwrap();
    let pack = Pack::parse(&bytes).unwrap();
    let plan = Plan::new([1920, 1080], Model::Small).unwrap();
    let error = Weights::new(&plan, Model::Small, &pack, 512 * 1024 * 1024).err().unwrap();
    assert!(error.contains("model entry missing") && error.contains("310.9.16"), "{error}");
    assert!(Weights::new(&plan, Model::Small, &pack, 4095).err().unwrap().contains("limit"));
}

#[test]
fn graph_recipes_cover_real_linked_schedules() {
    use neural_forge_amd_network::graph::Recipe;
    for model in Model::ALL {
        let files = fixtures(&Plan::new([1920, 1080], model).unwrap());
        let entries: Vec<_> = files.iter().map(|(n, b)| (n.as_str(), b.as_slice())).collect();
        let bytes = pack::encode(&entries, 512 << 20).unwrap();
        let pack = Pack::parse(&bytes).unwrap();
        for source in [[1920, 1080], [2560, 1440], [1921, 1081], [2561, 1441]] {
            let graph = GraphPlan::new(source, model, &pack, 512 << 20).unwrap();
            for d in &graph.linked.dispatches {
                Recipe::new(model, d).unwrap_or_else(|e| panic!("{} {source:?}: {e}", model.name()));
            }
        }
    }
}

#[test]
#[ignore = "explicit original C++ whole weight-prefix oracle; run through the build wrapper"]
fn all_weight_prefixes_match_original_lowering() {
    let tracker = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.tracker");
    let temp = tempfile::Builder::new().prefix("materialize-oracle-").tempdir_in(tracker).unwrap();
    let cpp = temp.path().join("main.cpp");
    let bin = temp.path().join("oracle");
    std::fs::write(&cpp, oracle_source()).unwrap();
    let source = std::env::var_os("NEURAL_FORGE_TEST_AMD_SOURCE").unwrap();
    assert!(Command::new("c++")
        .args(["-std=c++17", "-O2", "-I"])
        .arg(Path::new(&source).join("linux/src/core"))
        .arg(cpp)
        .arg("-o")
        .arg(&bin)
        .status()
        .unwrap()
        .success());
    for model in Model::ALL {
        let plan = Plan::new([1920, 1080], model).unwrap();
        let fixtures = fixtures(&plan);
        let folder = temp.path().join("inputs");
        std::fs::create_dir_all(&folder).unwrap();
        for (name, data) in &fixtures {
            let path = folder.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, data).unwrap();
        }
        let entries: Vec<_> = fixtures.iter().map(|(n, b)| (n.as_str(), b.as_slice())).collect();
        let bytes = pack::encode(&entries, 512 * 1024 * 1024).unwrap();
        drop(entries);
        drop(fixtures);
        let packed = Pack::parse(&bytes).unwrap();
        let mut prefix = None;
        for source_size in [[1920, 1080], [2560, 1440], [1921, 1081], [2561, 1441]] {
            let plan = Plan::new(source_size, model).unwrap();
            let mut weights = Weights::new(&plan, model, &packed, 512 * 1024 * 1024).unwrap();
            let geometry = Geometry::new(&plan, model).unwrap();
            let (offsets, act_total) = geometry.plain_offsets(&plan);
            let initial = Initial::new(&plan, &geometry, &weights, &offsets, source_size).unwrap();
            let set = match model {
                Model::Full | Model::Small => "base",
                Model::FullOptimized => "full-optimized",
                Model::SmallOptimized => "small-optimized",
            };
            let spv = Path::new(env!("CARGO_MANIFEST_DIR")).join("spirv").join(set);
            let output = temp.path().join("arena.bin");
            let mut child = Command::new(&bin)
                .env_clear()
                .arg(&folder)
                .arg(&spv)
                .arg(&output)
                .arg(geometry.vit_tail.to_string())
                .arg(source_size[0].to_string())
                .arg(source_size[1].to_string())
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .spawn()
                .unwrap();
            child.stdin.take().unwrap().write_all(plan.text().as_bytes()).unwrap();
            assert!(child.wait().unwrap().success());
            let original = std::fs::read(&output).unwrap();
            assert_eq!(weights.blob.len(), original.len() as u64, "{} prefix length", model.name());
            let mut rust = vec![0; original.len()];
            weights.blob.read(0, &mut rust).unwrap();
            if let Some(i) = rust.iter().zip(&original).position(|(a, b)| a != b) {
                panic!("{} byte {i}: Rust {} original {}", model.name(), rust[i], original[i]);
            }
            let sum = common::hex(&Sha256::digest(&rust));
            if let Some(previous) = &prefix {
                assert_eq!(previous, &sum, "weight prefix must not depend on working extent");
            } else {
                prefix = Some(sum.clone());
            }
            println!("{} {source_size:?} whole weight prefix: {} bytes, SHA-256 {}", model.name(), rust.len(), sum);
            let original_meta = std::fs::read_to_string(output.with_extension("bin.txt")).unwrap();
            let rust_meta = metadata(&initial);
            if rust_meta != original_meta {
                let mismatch = rust_meta.lines().zip(original_meta.lines()).enumerate().find(|(_, (a, b))| a != b);
                panic!("{} initial lowering mismatch: {mismatch:?}", model.name());
            }
            let merged = Merged::new(&initial, &mut weights, act_total).unwrap();
            let merged_original = std::fs::read(output.with_extension("bin.merged")).unwrap();
            assert_eq!(weights.blob.len(), merged_original.len() as u64);
            let mut rust = vec![0; merged_original.len()];
            weights.blob.read(0, &mut rust).unwrap();
            if let Some(i) = rust.iter().zip(&merged_original).position(|(a, b)| a != b) {
                panic!("{} merged arena byte {i}: Rust {} original {}", model.name(), rust[i], merged_original[i]);
            }
            let mut expected = metadata_dispatches(&initial, &merged.dispatches);
            expected.push_str(&format!("sync {} {}\n", merged.activation_bytes, merged.epoch_word.unwrap_or(u32::MAX)));
            for error in &merged.error_bytes {
                expected.push_str(&format!("error {error}\n"));
            }
            let original_meta = std::fs::read_to_string(output.with_extension("bin.merged.txt")).unwrap();
            if expected != original_meta {
                let mismatch = expected.lines().zip(original_meta.lines()).enumerate().find(|(_, (a, b))| a != b);
                panic!("{} persistent lowering mismatch: {mismatch:?}", model.name());
            }
            println!(
                "{} {source_size:?} merged records: {} bytes, {} dispatches, {} runs",
                model.name(),
                weights.blob.len(),
                merged.dispatches.len(),
                merged.error_bytes.len()
            );
            let linked = Linked::new(&merged, &mut weights, source_size[1], &plan, model).unwrap();
            let linked_original = std::fs::read(output.with_extension("bin.linked")).unwrap();
            assert_eq!(weights.blob.len(), linked_original.len() as u64);
            let mut rust = vec![0; linked_original.len()];
            weights.blob.read(0, &mut rust).unwrap();
            if let Some(i) = rust.iter().zip(&linked_original).position(|(a, b)| a != b) {
                panic!("{} linked arena byte {i}: Rust {} original {}", model.name(), rust[i], linked_original[i]);
            }
            let mut expected = metadata_dispatches(&initial, &linked.dispatches);
            expected.push_str(&format!("sync {} {}\n", linked.activation_bytes, merged.epoch_word.unwrap_or(u32::MAX)));
            for error in &merged.error_bytes {
                expected.push_str(&format!("error {error}\n"));
            }
            expected.push_str(&format!("counter {} {}\n", linked.counter_base, linked.counter_words.len()));
            for w in &linked.counter_words {
                expected.push_str(&format!("cword {w}\n"));
            }
            for w in &linked.errors {
                expected.push_str(&format!("cerr {w}\n"));
            }
            for p in &linked.pairs {
                expected.push_str(&format!("pair {p}\n"));
            }
            for e in &linked.expected {
                expected.push_str(&format!("expect {} {} {}\n", e.word, e.need, e.pair));
            }
            for &b in &linked.no_barrier_after {
                expected.push_str(&format!("nobar {}\n", u8::from(b)));
            }
            let original_meta = std::fs::read_to_string(output.with_extension("bin.linked.txt")).unwrap();
            if expected != original_meta {
                let mismatch = expected.lines().zip(original_meta.lines()).enumerate().find(|(_, (a, b))| a != b);
                panic!("{} linked lowering mismatch: {mismatch:?}", model.name());
            }
            println!(
                "{} {source_size:?} linked records: {} bytes, {} counter pairs, {} counter words",
                model.name(),
                weights.blob.len(),
                linked.pairs.len(),
                linked.counter_words.len()
            );
            let graph = GraphPlan::new(source_size, model, &packed, 512 * 1024 * 1024).unwrap();
            let mut layout = format!("bytes {}\n", graph.layout.bytes);
            for (k, n) in &graph.layout.offsets {
                layout.push_str(&format!("offset {k} {n}\n"));
            }
            assert_eq!(layout, std::fs::read_to_string(output.with_extension("bin.layout")).unwrap(), "original arena placement");
            let original = std::fs::read(output.with_extension("bin.reused.linked")).unwrap();
            assert_eq!(graph.weights.blob.len(), original.len() as u64);
            let mut rust = vec![0; original.len()];
            graph.weights.blob.read(0, &mut rust).unwrap();
            if let Some(i) = rust.iter().zip(&original).position(|(a, b)| a != b) {
                panic!("{} reused arena byte {i}: Rust {} original {}", model.name(), rust[i], original[i]);
            }
            let expected = linked_metadata(&graph.initial, &graph.merged, &graph.linked);
            let original = std::fs::read_to_string(output.with_extension("bin.reused.linked.txt")).unwrap();
            if expected != original {
                let mismatch = expected.lines().zip(original.lines()).enumerate().find(|(_, (a, b))| a != b);
                panic!("{} reused graph mismatch: {mismatch:?}", model.name());
            }
            println!(
                "{} {source_size:?} reused graph: {} activation bytes, {} total weight bytes",
                model.name(),
                graph.linked.activation_bytes,
                graph.weights.blob.len()
            );
            std::fs::remove_file(output).unwrap();
        }
        std::fs::remove_dir_all(folder).unwrap();
    }
}

fn linked_metadata(initial: &Initial, merged: &Merged, linked: &Linked) -> String {
    let mut expected = metadata_dispatches(initial, &linked.dispatches);
    expected.push_str(&format!("sync {} {}\n", linked.activation_bytes, merged.epoch_word.unwrap_or(u32::MAX)));
    for error in &merged.error_bytes {
        expected.push_str(&format!("error {error}\n"));
    }
    expected.push_str(&format!("counter {} {}\n", linked.counter_base, linked.counter_words.len()));
    for w in &linked.counter_words {
        expected.push_str(&format!("cword {w}\n"));
    }
    for w in &linked.errors {
        expected.push_str(&format!("cerr {w}\n"));
    }
    for p in &linked.pairs {
        expected.push_str(&format!("pair {p}\n"));
    }
    for e in &linked.expected {
        expected.push_str(&format!("expect {} {} {}\n", e.word, e.need, e.pair));
    }
    for &b in &linked.no_barrier_after {
        expected.push_str(&format!("nobar {}\n", u8::from(b)));
    }
    expected
}

fn metadata(initial: &Initial) -> String {
    metadata_dispatches(initial, &initial.dispatches)
}
fn metadata_dispatches(initial: &Initial, dispatches: &[neural_forge_amd_network::lowering::Dispatch]) -> String {
    use std::fmt::Write;
    let mut text = String::new();
    for d in dispatches {
        write!(text, "dispatch {} {} {} {} {} {} {}", d.step, d.kernel, d.grid[0], d.grid[1], d.grid[2], d.span[0], d.span[1]).unwrap();
        for w in &d.push {
            write!(text, " {w}").unwrap();
        }
        text.push('\n');
    }
    for (k, span) in &initial.used {
        writeln!(text, "used {k} {} {}", span[0], span[1]).unwrap();
    }
    for (k, i) in &initial.dead {
        writeln!(text, "dead {k} {i}").unwrap();
    }
    for (k, n) in &initial.overread {
        writeln!(text, "overread {k} {n}").unwrap();
    }
    text
}
