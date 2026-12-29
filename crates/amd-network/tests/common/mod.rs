use sha2::{Digest, Sha256};
use std::path::Path;

pub fn graph() -> String {
    let source = std::env::var_os("NEURAL_FORGE_TEST_AMD_SOURCE").expect("set the read-only upstream checkout");
    let graph = std::fs::read_to_string(Path::new(&source).join("linux/src/core/nr_graph.cpp")).unwrap();
    assert_eq!(
        hex(&Sha256::digest(graph.as_bytes())),
        "ae242089770a7a6975d5abd9a5d000c7ec5d76a6cbab2aa5e850ed496828e22c",
        "CPU oracle must use the pinned, unmodified v0.1.2-alpha-hotfix graph"
    );
    graph
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Reference scaffolds stay outside the program tree with the original source.
#[allow(dead_code)]
pub fn oracle_template(name: &str) -> String {
    let root = std::env::var_os("NEURAL_FORGE_TEST_AMD_ORACLES").expect("set the explicit read-only AMD oracle-template directory");
    std::fs::read_to_string(Path::new(&root).join(name)).expect("external original-source oracle template")
}
