//! Regenerate layer hooks from the committed Vulkan registry specification.
//! Loader ABI definitions are frozen Rust source with compile-time layout checks.
//! No vendor C headers, bindgen, libclang or network are needed.
use crate::sh;
use std::process::{Command, ExitCode};
pub fn main(args: &[String]) -> ExitCode {
    sh::finish((|| {
        let mut codegen = Command::new("cargo");
        codegen.args(["run", "--quiet", "--locked", "--release", "-p", "vulkan-layer-scripts", "--bin", "codegen", "--"]).args(args);
        codegen.current_dir(crate::root().join("third_party/vk-layer-for-rust")).env("RUST_LOG", "error");
        sh::check(&mut codegen)?;
        Ok(ExitCode::SUCCESS)
    })())
}
