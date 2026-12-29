use super::*;
use sha2::{Digest, Sha256};
use std::{
    fmt::Write as _,
    io::{Seek, SeekFrom, Write},
    path::Path,
    process::{Command, Stdio},
};

fn section<'a>(text: &'a str, start: &str, end: &str) -> &'a str {
    let at = text.find(start).expect("original start");
    &text[at..at + text[at..].find(end).expect("original end")]
}
fn invoke(binary: &Path, mode: &str, input: &str) -> String {
    let mut data = tempfile::tempfile().unwrap();
    data.write_all(input.as_bytes()).unwrap();
    data.seek(SeekFrom::Start(0)).unwrap();
    let out = Command::new(binary).arg(mode).stdin(Stdio::from(data)).output().unwrap();
    assert!(out.status.success());
    String::from_utf8(out.stdout).unwrap()
}
#[test]
fn controls_reject_nonfinite_before_recording() {
    for n in [f32::NAN, f32::INFINITY, -0.001, 4.001] {
        assert!(Controls { intensity: n, ..Controls::default() }.validate().is_err());
    }
    assert!(Controls { intensity: 4., tone: 4., structure: 4., skin: 4., ..Controls::default() }.validate().is_ok());
    assert!(Controls { skin: -1., ..Controls::default() }.validate().is_ok());
    assert!(Controls { style: 3, ..Controls::default() }.validate().is_err());
}

#[test]
#[ignore = "explicit ORIGINAL descriptor/control oracle; run through build wrapper"]
fn recording_contract_matches_original_host() {
    let root = std::env::var_os("NEURAL_FORGE_TEST_AMD_SOURCE").expect("read-only pinned source");
    let graph = std::fs::read_to_string(Path::new(&root).join("linux/src/core/nr_graph.cpp")).unwrap();
    let runtime = std::fs::read_to_string(Path::new(&root).join("linux/src/core/nr_runtime.cpp")).unwrap();
    let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
    assert_eq!(hex(&Sha256::digest(graph.as_bytes())), "ae242089770a7a6975d5abd9a5d000c7ec5d76a6cbab2aa5e850ed496828e22c");
    assert_eq!(hex(&Sha256::digest(runtime.as_bytes())), "82280cb9ed0db5363d3e18ac89b5fb4303382ca9c9579a07991c61394504c4a7");
    let transfer = section(&runtime, "Transfer transfer_mode(", "}  // namespace");
    let formats: Vec<_> = (0..=184).chain([1_000_340_000, 1_000_340_001, i32::MAX]).collect();
    let mut constants = String::new();
    for &raw in &formats {
        let name = format!("VK_FORMAT_{:?}", vk::Format::from_raw(raw));
        if transfer.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').any(|s| s == name) {
            writeln!(constants, "constexpr VkFormat {name} = {raw};").unwrap();
        }
    }
    let cpp =
        std::fs::read_to_string(Path::new(&std::env::var_os("NEURAL_FORGE_TEST_AMD_ORACLES").expect("explicit oracle templates")).join("recording.cpp.in"))
            .expect("test-only original adapter")
            .replace("@FORMATS@", &constants)
            .replace("@TRANSFER@", transfer)
            .replace("@PUSH@", section(&graph, "struct PushFSwin {", "// ---- CCSplitSwin16HFfwd's three matrices"))
            .replace("@TCHAIN@", section(&graph, "static bool tchain_kern(", "#ifndef NR_PERSIST_DF"))
            .replace("@FACTORY@", section(&graph, "void NrSession::create_kernels(", "// A runtime at another source extent"))
            .replace("@PATCH@", section(&runtime, "    void patch_push(", "    void controls(const Controls& c)"))
            .replace("@TEMPORAL@", section(&runtime, "        t.pre_buffers =", "        if (!t.post16_pp[0].device)"));
    let temp = tempfile::Builder::new().prefix("recording-oracle-").tempdir().unwrap();
    let file = temp.path().join("main.cpp");
    let binary = temp.path().join("oracle");
    std::fs::write(&file, cpp).unwrap();
    assert!(Command::new("c++").args(["-std=c++17", "-O2"]).arg(file).arg("-o").arg(&binary).status().unwrap().success());
    let mut format_input = String::new();
    let mut format_expected = String::new();
    for &raw in &formats {
        writeln!(format_input, "{raw}").unwrap();
        writeln!(format_expected, "{}", u8::from(crate::frame_image::colour_format(vk::Format::from_raw(raw)))).unwrap();
    }
    assert_eq!(invoke(&binary, "formats", &format_input), format_expected, "original explicit/fallback format admission");
    let mut recipes = 0;
    for model in Model::ALL {
        let build = crate::pipelines::BuildPlan::new(model).unwrap();
        let mut input = String::new();
        let mut expected = String::new();
        for file in build.shaders.keys() {
            let Some(k) = file.strip_prefix("g_").and_then(|s| s.strip_suffix(".spv")) else {
                continue;
            };
            if k.contains("_grade") || k == "noisefield" {
                continue;
            }
            let d = (1..=32)
                .find_map(|n| {
                    let d = Dispatch { step: 0, span: [0, 0], kernel: k.into(), grid: [1, 1, 1], push: vec![0; n] };
                    Recipe::new(model, &d).ok().map(|r| (d, r))
                })
                .unwrap_or_else(|| panic!("no recipe for {model:?} {k}"));
            writeln!(input, "{k} {}", d.0.push.len() * 4).unwrap();
            write!(expected, "{k} {}", d.1.push_bytes).unwrap();
            for r in d.1.bindings {
                let n = match r {
                    Resource::Activations => 0,
                    Resource::Weights => 1,
                    Resource::Noise => 2,
                    Resource::Input => 3,
                    Resource::Output => 4,
                    Resource::Spare => 5,
                };
                write!(expected, " {n}").unwrap();
            }
            expected.push('\n');
            recipes += 1;
        }
        assert_eq!(invoke(&binary, "factory", &input), expected, "{model:?} original descriptor order/push range");
    }
    let mut input = String::new();
    let mut expected = String::new();
    let mut patches = 0;
    for style in 0..3 {
        for intensity in [0., 0.5, 1., 1.3, 2.] {
            for structure in [0., 1., 2.] {
                for skin in [-1., 0., 1.5, 2.] {
                    for mask in [false, true] {
                        let c = Controls { style, intensity, structure, skin, tone: 0.75, automatic_mask: mask, grade_acceleration: true };
                        for round_u8 in [false, true] {
                            for k in ["fswinimagepreds32nh", "fswinimagepost32"] {
                                let mut words = std::array::from_fn::<_, 32, _>(|i| (i as u32).wrapping_mul(0x1923_8291));
                                words[23] = 0;
                                words[31] = 4;
                                write!(input, "{k} {style} {intensity} {} {structure} {skin} {} {}", c.tone, u8::from(mask), u8::from(round_u8)).unwrap();
                                for w in words {
                                    write!(input, " {w}").unwrap();
                                }
                                input.push('\n');
                                if k.starts_with("fswinimagepreds") {
                                    c.patch_pre(&mut words, 0);
                                } else {
                                    c.patch_post_format(&mut words, round_u8);
                                }
                                for (i, w) in words.iter().enumerate() {
                                    if i > 0 {
                                        expected.push(' ');
                                    }
                                    write!(expected, "{w}").unwrap();
                                }
                                expected.push('\n');
                                patches += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(invoke(&binary, "patch", &input), expected, "original pre/post control bytes");
    let mut temporal_recipes = 0;
    use crate::{
        frame_owner::History,
        frame_plan::{Resource as F, Temporal},
    };
    let shader_root = temp.path().join("shaders");
    std::fs::create_dir(&shader_root).unwrap();
    // The unmodified constructor gates each variant on filesystem::exists.
    // Empty placeholders stand for availability; no shader or GPU runs here.
    for model in Model::ALL {
        for name in crate::pipelines::BuildPlan::new(model).unwrap().shaders.keys().filter_map(|name| name.strip_prefix("temporal/")) {
            std::fs::write(shader_root.join(name), []).unwrap();
        }
    }
    let resource_id = |r: F| match r {
        F::Activations => 0,
        F::Weights => 1,
        F::Noise => 2,
        F::Input => 3,
        F::Output => 4,
        F::PreParams => 6,
        F::Params => 7,
        F::Flow => 8,
        F::HistoryRead(p) | F::HistoryWrite(p) => 9 + p,
        F::Depth => 11,
    };
    for nohi in [false, true] {
        let mut expected = String::new();
        for p in 0..2 {
            let plan = Temporal::new(p, History::Float32, nohi);
            write!(expected, "{} {}", plan.pre_module, plan.push_bytes).unwrap();
            for r in &plan.pre {
                write!(expected, " {}", resource_id(*r)).unwrap();
            }
            expected.push('\n');
            temporal_recipes += 1;
            // ORIGINAL creates both precision families in this exact order.
            for precision in [History::Float32, History::Float16] {
                let plan = Temporal::new(p, precision, nohi);
                for suffix in ["", "_grade", "_grade_accel"] {
                    write!(expected, "{}{suffix} {}", plan.post_module, plan.push_bytes).unwrap();
                    for r in &plan.post {
                        write!(expected, " {}", resource_id(*r)).unwrap();
                    }
                    expected.push('\n');
                    temporal_recipes += 1;
                }
            }
        }
        assert_eq!(
            invoke(&binary, "temporal", &format!("{} {}\n", shader_root.display(), u8::from(nohi))),
            expected,
            "original temporal descriptor order/push range"
        );
    }
    println!("{recipes} original graph + {temporal_recipes} temporal descriptor/push recipes, {patches} control patches and {} colour-format decisions matched; CPU only", formats.len());
}
