//! Downloads the pinned shader development compiler into tools/native.
//!   glslang 16.7.0 (Linux x86_64 release binary).
//! Normal application builds embed committed SPIR-V and fetch nothing.
//! Archives are SHA-256 checked before installation.

use std::process::{Command, ExitCode, Stdio};

use crate::fetch;
use crate::sh::{self, Fail, Res};

/// name | url | sha256 | file that must exist after unpacking (relative to tools/native/<name>)
const PINS: &[&str] = &[
    "glslang|https://github.com/KhronosGroup/glslang/releases/download/16.7.0/glslang-16.7.0-linux-x86_64-release.tar.gz|d0b5b4e5c49555481787cbe609dc1852e5b3c2c077d2ff2c1c1286f2d8697b9c|bin/glslang",
];

fn run() -> Res<ExitCode> {
    sh::trap_signals();
    let tools = fetch::tools_dir();
    fetch::create_dir_all(&tools)?;
    for pin in PINS {
        let [name, url, sha, check] = pin.split('|').collect::<Vec<_>>()[..] else { return Err(Fail::new(1, format!("bad pin: {pin}"))) };
        let dest = tools.join(name);
        if dest.join(check).exists() && fetch::stamped(&dest, sha) {
            println!("{name}: up to date ({})", dest.display());
            continue;
        }
        let stage = fetch::stage(&tools, name)?;
        let archive = fetch::download(name, url, sha, stage.path())?;
        let mut top = stage.path().join("x");
        fetch::create_dir_all(&top)?;
        fetch::untar(&archive, &top)?;
        // GitHub tag tarballs have one top-level directory; the glslang release archive does not.
        if !top.join(check).exists() {
            if let [only] = &fetch::entries(&top)[..] {
                top = only.clone();
            }
        }
        if !top.join(check).exists() {
            return Err(Fail::new(1, format!("{name}: {check} not found in the archive")));
        }
        fetch::install(&top, sha, &dest)?;
        drop(stage);
        println!("{name}: verified and unpacked into {}", dest.display());
    }

    // The first line of glslang's version, as `glslang --version | head -n 1` gave it.
    let glslang = tools.join("glslang/bin/glslang");
    let mut version = Command::new(&glslang);
    let out = version.arg("--version").stdin(Stdio::null()).stderr(Stdio::inherit()).output().map_err(|e| sh::not_started(&version, e))?;
    if let Some(line) = String::from_utf8_lossy(&out.stdout).lines().next() {
        println!("{line}");
    }
    if !out.status.success() {
        return Err(Fail::silent(sh::code(out.status)));
    }
    println!("shader tools ready in {}", tools.display());
    Ok(ExitCode::SUCCESS)
}

pub fn main(_args: &[String]) -> ExitCode {
    sh::finish(run())
}
