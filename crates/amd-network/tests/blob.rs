//! Sparse arena and resize-key comparison against original WeightBlob/keep_tail.
use neural_forge_amd_network::blob::Blob;
use sha2::{Digest, Sha256};
use std::{
    io::Write,
    path::Path,
    process::{Command, Stdio},
};
mod common;

#[test]
#[ignore = "explicit original-source C++ sparse weight oracle; run through the build wrapper"]
fn sparse_weight_arena_matches_original_host() {
    let graph = common::graph();
    let start = graph.find("class WeightBlob {").unwrap();
    let end = start + graph[start..].find("struct NrSession {").unwrap();
    let class = &graph[start..end];
    let start = graph.find("void NrSession::keep_tail(const WeightBlob& wblob) {").unwrap();
    let end = start + graph[start..].find("std::shared_ptr<const GraphCore> NrSession::make_core").unwrap();
    let hash = &graph[start..end];
    let cpp = common::oracle_template("blob.cpp.in").replace("@CLASS@", class).replace("@HASH@", hash);
    let tracker = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.tracker");
    let temp = tempfile::Builder::new().prefix("blob-oracle-").tempdir_in(tracker).unwrap();
    let file = temp.path().join("main.cpp");
    let binary = temp.path().join("oracle");
    std::fs::write(&file, cpp).unwrap();
    assert!(Command::new("c++").args(["-std=c++17", "-O2"]).arg(file).arg("-o").arg(&binary).status().unwrap().success());
    let mut b = Blob::new(32 * 1024 * 1024, false);
    let mut input = String::from("51\n");
    for i in 0..51u64 {
        let at = if i % 3 == 0 { 4 * 1024 * 1024 - 7 + i * 11000 } else { i * 370003 };
        let n = if i == 50 { 137 } else { i * 3121 % 21013 + 1 };
        let salt = i as u32 * 799;
        input.push_str(&format!("{at} {n} {salt}\n"));
        let data: Vec<_> = (0..n).map(|j| ((j * 73) ^ (j >> 3) ^ u64::from(salt)) as u8).collect();
        b.write(at, &data).unwrap();
    }
    let mut child = Command::new(binary).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let prefix = b.prefix_key(b.len() - 13).unwrap();
    assert_eq!(&out.stdout[..8], &prefix.to_le_bytes());
    let mut rust = vec![0; b.len() as usize];
    b.read(0, &mut rust).unwrap();
    assert_eq!(rust.as_slice(), &out.stdout[8..]);
    println!("sparse arena {} bytes and original resize key matched: SHA-256 {}", b.len(), common::hex(&Sha256::digest(&rust)));
}
