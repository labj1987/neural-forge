//! CPU comparisons with verbatim blocks of the pinned original C++ host.
//! These are not network/pixel tests; the executable never creates Vulkan.
use neural_forge_amd_network::{
    geometry::{Family, Geometry, Shape},
    persistent::{Fold, Queue, Record},
    plan::Plan,
    Model,
};
use std::{
    io::Write,
    path::Path,
    process::{Command, Stdio},
};
mod common;

fn section<'a>(text: &'a str, start: &str, end: &str) -> &'a str {
    let at = text.find(start).expect("pinned upstream start");
    &text[at..at + text[at..].find(end).expect("pinned upstream end")]
}
fn oracle_source() -> String {
    let graph = common::graph();
    let step = section(&graph, "struct Step {", "std::vector<Step> load_plan");
    let shape = section(&graph, "enum Fam {", "// ---- push constants");
    let geometry = section(&graph, "    for (const Step& s : plan)\n        for (int in : {s.in0, s.in1})", "    // **How many of the 176");
    // The queue block and its original push declarations are compiled unchanged.
    let push = section(&graph, "struct PushFSwin {", "static_assert(sizeof(PushFSwin) == 80);");
    let df = section(&graph, "                    std::vector<uint32_t> need(windows, 0)", "                    std::vector<uint8_t> tb(tab.size() * 4);");
    let workgroups = section(&graph, "                const uint32_t cap = C == 32", "                PushPersist pp{};");
    let sync = section(&graph, "                act_total = align(act_total, 256);\n                pp.sync_off", "                pp.n_layers = n;");
    let padding = section(&graph, "        g_vit_tail = 0; g_i4_off = false; g_vit_sink = false;", "        // ... and of those");
    common::oracle_template("geometry.cpp.in")
        .replace("@STEP@", step)
        .replace("@SHAPE@", shape)
        .replace("@PUSH@", push)
        .replace("@PADDING@", padding)
        .replace("@GEOMETRY@", geometry)
        .replace("@DF@", df)
        .replace("@WORKGROUPS@", workgroups)
        .replace("@SYNC@", sync)
}
fn invoke(binary: &Path, arg: &str, input: &str) -> String {
    let mut child = Command::new(binary).arg(arg).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    String::from_utf8(output.stdout).unwrap()
}

#[test]
#[ignore = "explicit original-source C++ CPU oracle; run through the build wrapper"]
fn geometry_and_persistent_tables_match_original_host() {
    let tracker = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.tracker");
    let temp = tempfile::Builder::new().prefix("lowering-oracle-").tempdir_in(tracker).unwrap();
    let cpp = temp.path().join("main.cpp");
    let binary = temp.path().join("oracle");
    std::fs::write(&cpp, oracle_source()).unwrap();
    let built = Command::new("c++").args(["-std=c++17", "-O2"]).arg(&cpp).arg("-o").arg(&binary).status().unwrap();
    assert!(built.success());
    let extents = [[1920, 1080], [2560, 1440], [1921, 1081], [2561, 1441], [1, 1], [319, 321], [2720, 1530], [5120, 1440], [16384, 16384]];
    let mut cases = 0;
    for model in Model::ALL {
        for extent in extents {
            let plan = Plan::new(extent, model).unwrap();
            let g = Geometry::new(&plan, model).unwrap();
            let set = match model {
                Model::Full | Model::Small => "base",
                Model::FullOptimized => "full-optimized",
                Model::SmallOptimized => "small-optimized",
            };
            let spv = Path::new(env!("CARGO_MANIFEST_DIR")).join("spirv").join(set);
            let original = invoke(&binary, spv.to_str().unwrap(), &plan.text());
            let mut rust = format!("padding {} {}\n", g.vit_tail, u8::from(g.vit_sink));
            for (k, n) in &g.sizes {
                rust.push_str(&format!("size {k} {n}\n"));
            }
            for (k, n) in &g.overread {
                rust.push_str(&format!("zero {k} {n}\n"));
            }
            for s in &plan.steps {
                let sh = Shape::of(s).unwrap();
                let fam = match sh.family {
                    Family::Swin => 1,
                    Family::Gemm => 2,
                    Family::Ffwd => 3,
                    Family::Attention => 4,
                    Family::Down => 5,
                    Family::Up => 6,
                    Family::VitAttention => 7,
                    Family::Decoder => 8,
                };
                rust.push_str(&format!(
                    "edge {} {} {} {} {} {} {} {} {} {}\n",
                    s.block,
                    s.layer,
                    g.source(s),
                    g.residual(&plan, s).unwrap(),
                    fam,
                    sh.n,
                    sh.k,
                    u8::from(sh.activation),
                    u8::from(sh.residual),
                    u8::from(sh.wide)
                ));
            }
            if rust != original {
                let (line, (a, b)) = rust.lines().zip(original.lines()).enumerate().find(|(_, (a, b))| a != b).unwrap();
                panic!("{} {extent:?} line {line}: Rust {a:?}, original {b:?}", model.name());
            }
            cases += 1;
        }
    }
    // Real persistent widths, signed shifts and grids padded per layer. This
    // includes one-per-item and regular queues on both sides of the threshold.
    let mut queues = 0;
    for c in [64, 128, 256] {
        for tiles in [[2, 2], [14, 10], [30, 18], [34, 20], [38, 38], [40, 38], [120, 68]] {
            for fold in [Fold::None, Fold::Down, Fold::Up] {
                let mut records = Vec::new();
                for k in 0..5 {
                    let shift = match k % 3 {
                        0 => -1i32,
                        1 => 0,
                        _ => 1,
                    };
                    let mut p = [0; 20];
                    p[13..17].copy_from_slice(&[tiles[0], tiles[1], shift as u32, shift as u32]);
                    let grid = tiles.map(|t| (t as i32 - shift).div_euclid(2).max(1) as u32 + 1);
                    records.push(Record::new(p, grid).unwrap());
                }
                let q = Queue::new(records, c, fold, &[0; 5]).unwrap();
                let mut input = format!(
                    "5 {c} {}\n",
                    match fold {
                        Fold::None => 0,
                        Fold::Down => 1,
                        Fold::Up => 2,
                    }
                );
                for r in &q.records {
                    for w in r.push {
                        input.push_str(&format!("{w} "));
                    }
                    input.push_str(&format!("{} {}\n", r.grid[0], r.grid[1]));
                }
                let original = invoke(&binary, "queue", &input);
                let mut rust = format!("meta {} {} {}\n", q.workgroups, u8::from(q.one_per_item), q.sync_bytes);
                rust.extend(q.table.iter().map(|n| format!("{n}\n")));
                assert_eq!(rust, original, "width {c} tiles {tiles:?} fold {fold:?}");
                queues += 1;
            }
        }
    }
    println!("{cases} geometry/edge/padding plans and {queues} persistent queue tables byte-identical to original C++ host blocks");
}
