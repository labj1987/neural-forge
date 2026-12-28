//! Embed the accepted Rust kernel catalogue without invoking a native compiler.
#[path = "ptx/mod.rs"]
// Preserve the accepted instruction emitter's explicitly indexed tile layouts.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
mod ptx;

fn main() {
    use std::fmt::Write;
    let mut source = String::from("pub const SOURCES: &[(&str, &str)] = &[\n");
    for (name, ptx) in ptx::kernels() {
        writeln!(source, "({name:?}, {ptx:?}),").unwrap();
    }
    source.push_str("];\n");
    let output = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    std::fs::write(output.join("nr_kernels.rs"), source).unwrap();
    println!("cargo:rerun-if-changed=ptx");
}
