use neural_forge_amd_network::push::*;
use std::{
    mem::{offset_of, size_of},
    path::Path,
    process::Command,
};
mod common;

#[test]
fn mixed_push_words_keep_float_and_signed_bits() {
    let push = FusedPre { body: Swin { shift: -1, ..Swin::default() }, image: PreImage { seed: u32::MAX, tone: 1.25, skin: -1., ..PreImage::default() } };
    let words = push.words();
    assert_eq!(words.len(), 32);
    assert_eq!(words[15], u32::MAX);
    assert_eq!(words[23], u32::MAX);
    assert_eq!(words[25], 1.25f32.to_bits());
    assert_eq!(words[27], (-1f32).to_bits());
    assert_eq!(words_with_counter(&push, None).unwrap(), words);
    assert!(words_with_counter(&push, Some(0)).is_err());
    let down = FusedDown::default();
    let words = words_with_counter(&down, Some(u32::MAX)).unwrap();
    assert_eq!(words.len(), 32);
    assert_eq!(words[31], u32::MAX);
}

#[test]
#[ignore = "explicit original-source C++ push ABI oracle; run through the build wrapper"]
fn push_layouts_match_original_host() {
    let graph = common::graph();
    let start = graph.find("struct PushFSwin {").unwrap();
    let end = start + graph[start..].find("// ---- CCSplitSwin16HFfwd's three matrices").unwrap();
    let push = &graph[start..end];
    let start = graph.find("struct NoiseJob {").unwrap();
    let end = start + graph[start..].find(';').unwrap() + 1;
    // NoiseJob has a semicolon between its integer fields and float: take the
    // complete declaration, not the first field list.
    let end = end + graph[end..].find("};").unwrap() + 2;
    let noise = &graph[start..end];
    let tracker = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.tracker");
    let cpp = common::oracle_template("push.cpp.in").replace("@PUSH@", push).replace("@NOISE@", noise);
    let temp = tempfile::Builder::new().prefix("push-oracle-").tempdir_in(tracker).unwrap();
    let file = temp.path().join("main.cpp");
    let binary = temp.path().join("oracle");
    std::fs::write(&file, cpp).unwrap();
    assert!(Command::new("c++").args(["-std=c++17", "-O2"]).arg(file).arg("-o").arg(&binary).status().unwrap().success());
    let out = Command::new(binary).output().unwrap();
    assert!(out.status.success());
    let expected = [
        size_of::<Swin>(),
        offset_of!(Swin, tiles_x),
        offset_of!(Swin, shift),
        offset_of!(Swin, pool_off),
        size_of::<Gemm>(),
        offset_of!(Gemm, remap),
        size_of::<ImageIn>(),
        offset_of!(ImageIn, seed),
        offset_of!(ImageIn, source_w),
        size_of::<ImageOut>(),
        offset_of!(ImageOut, gate),
        offset_of!(ImageOut, nr_intensity),
        size_of::<PreImage>(),
        offset_of!(PreImage, seed),
        offset_of!(PreImage, noise_off),
        size_of::<ImageTail>(),
        size_of::<Persist>(),
        offset_of!(Persist, ds_off),
        size_of::<PersistRecord>(),
        offset_of!(PersistRecord, gx),
        offset_of!(PersistRecord, windows),
        size_of::<DownProjection>(),
        offset_of!(DownProjection, clear_x),
        size_of::<Attention>(),
        offset_of!(Attention, shift),
        size_of::<Noise>(),
        offset_of!(Noise, noise),
        size_of::<QkvNorm>(),
        size_of::<DecoderUp>(),
        size_of::<Repack>(),
        size_of::<Ffwd>(),
        size_of::<Pool>(),
        size_of::<UpView>(),
        size_of::<Up>(),
        size_of::<VitAttention>(),
    ]
    .into_iter()
    .map(|n| format!("{n}\n"))
    .collect::<String>();
    assert_eq!(String::from_utf8(out.stdout).unwrap(), expected);
    println!("19 original C++ push/record sizes and 16 critical member offsets matched");
}
