// Embed the committed, checked SPIR-V. No shader compiler runs during a build.
use std::{
    fmt::Write,
    fs,
    path::{Path, PathBuf},
};
fn visit(root: &Path, paths: &mut Vec<PathBuf>) {
    println!("cargo:rerun-if-changed={}", root.display());
    for entry in fs::read_dir(root).expect("AMD shader directory") {
        let path = entry.expect("AMD shader entry").path();
        if path.is_dir() {
            visit(&path, paths);
        } else if path.extension().is_some_and(|e| e == "spv") {
            paths.push(path);
        }
    }
}
fn main() {
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("spirv");
    let mut paths = Vec::new();
    visit(&root, &mut paths);
    paths.sort();
    let mut source = String::from("pub static MODULES: &[(&str, &[u8])] = &[\n");
    for path in paths {
        let name = path.strip_prefix(&root).unwrap().to_str().unwrap();
        writeln!(source, "({name:?}, include_bytes!({:?})),", path.to_str().unwrap()).unwrap();
    }
    source.push_str("];\n");
    fs::write(PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("spirv.rs"), source).unwrap();
}
