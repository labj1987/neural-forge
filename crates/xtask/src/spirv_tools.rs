//! Development-only validator. Build just spirv-val from a checked source release;
//! SPIRV-Headers is the revision recorded by that release's DEPS, not a moving tag.
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::OnceLock;

use crate::{fetch, sh};
use sh::{Fail, Res};

pub const VERSION: &str = "v2026.5";
// Minimum tested Float8EXT validator; independent of weekly source-pin bumps.
const MINIMUM_VERSION: &str = "v2026.5";
const SOURCE_SHA: &str = "ae39751afefb074ada047871beae5dce488d5f0c1c8144e778e0518db5fc8fca";
const HEADERS_REV: &str = "fb1379425b16e58dcbdda7be0f8604a7f5cdce78";
const HEADERS_SHA: &str = "392a1bdee677e72186fa1bebca50231bc66a3c266ea3288a8aec5f2ff61e0074";

fn version_ok(text: &str) -> bool {
    let Some(version) = text.lines().next().and_then(|line| line.strip_prefix("SPIRV-Tools v")).and_then(|s| s.split_whitespace().next()) else {
        return false;
    };
    let numbers = |s: &str| s.trim_start_matches('v').split('.').map(str::parse::<u32>).collect::<Result<Vec<_>, _>>();
    matches!((numbers(version), numbers(MINIMUM_VERSION)), (Ok(found), Ok(required)) if found >= required)
}

fn check_version(path: &Path) -> Result<(), String> {
    let output = Command::new(path).arg("--version").output().map_err(|e| format!("{}: {e}", path.display()))?;
    if !output.status.success() || !version_ok(&String::from_utf8_lossy(&output.stdout)) {
        return Err(format!(
            "{}: SPIRV-Tools {MINIMUM_VERSION} or newer is required for Float8EXT (capability 4212); run cargo xtask fetch-spirv-tools",
            path.display()
        ));
    }
    Ok(())
}

/// Prefer the verified development tool; a recent system validator is also usable.
/// Both shader tasks use the same selection and minimum-version check.
pub fn validator() -> Result<&'static Path, String> {
    static TOOL: OnceLock<Result<PathBuf, String>> = OnceLock::new();
    TOOL.get_or_init(|| {
        let pinned = fetch::tools_dir().join("spirv-tools/bin/spirv-val");
        let path = if pinned.exists() {
            pinned
        } else {
            std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
                .map(|p| p.join("spirv-val"))
                .find(|p| p.is_file())
                .ok_or_else(|| format!("spirv-val is required (SPIRV-Tools {MINIMUM_VERSION} or newer); run cargo xtask fetch-spirv-tools"))?
        };
        check_version(&path)?;
        Ok(path)
    })
    .as_deref()
    .map_err(Clone::clone)
}

fn run() -> Res<ExitCode> {
    sh::trap_signals();
    let tools = fetch::tools_dir();
    fetch::create_dir_all(&tools)?;
    let dest = tools.join("spirv-tools");
    let receipt = format!("{VERSION}:{SOURCE_SHA}:{HEADERS_REV}:{HEADERS_SHA}");
    if fetch::stamped(&dest, &receipt) && check_version(&dest.join("bin/spirv-val")).is_ok() {
        println!("SPIRV-Tools {VERSION}: up to date ({})", dest.display());
        return Ok(ExitCode::SUCCESS);
    }
    let stage = fetch::stage(&tools, "spirv-tools")?;
    let source = stage.path().join("source");
    fetch::fetch_one_directory(
        "SPIRV-Tools",
        "source",
        &format!("https://codeload.github.com/KhronosGroup/SPIRV-Tools/tar.gz/refs/tags/{VERSION}"),
        SOURCE_SHA,
        "SPIRV-Tools-",
        &source,
    )?;
    fetch::fetch_one_directory(
        "SPIRV-Headers",
        "headers",
        &format!("https://codeload.github.com/KhronosGroup/SPIRV-Headers/tar.gz/{HEADERS_REV}"),
        HEADERS_SHA,
        "SPIRV-Headers-",
        &source.join("external/spirv-headers"),
    )?;
    let build = stage.path().join("build");
    sh::check(Command::new("cmake").arg("-S").arg(&source).arg("-B").arg(&build).args([
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSPIRV_SKIP_TESTS=ON",
        "-DSPIRV_WERROR=OFF",
    ]))?;
    sh::check(Command::new("cmake").arg("--build").arg(&build).args(["--target", "spirv-val", "--parallel", "2"]))?;
    let install = stage.path().join("install");
    fetch::create_dir_all(&install.join("bin"))?;
    std::fs::copy(build.join("tools/spirv-val"), install.join("bin/spirv-val")).map_err(|e| Fail::new(1, e.to_string()))?;
    std::fs::copy(source.join("LICENSE"), install.join("LICENSE")).map_err(|e| Fail::new(1, e.to_string()))?;
    std::fs::copy(source.join("external/spirv-headers/LICENSE"), install.join("SPIRV-Headers.LICENSE")).map_err(|e| Fail::new(1, e.to_string()))?;
    check_version(&install.join("bin/spirv-val")).map_err(|e| Fail::new(1, e))?;
    fetch::install(&install, &receipt, &dest)?;
    println!("SPIRV-Tools {VERSION}: validator ready in {}", dest.display());
    Ok(ExitCode::SUCCESS)
}

pub fn main(args: &[String]) -> ExitCode {
    if !args.is_empty() {
        eprintln!("usage: cargo xtask fetch-spirv-tools");
        return ExitCode::FAILURE;
    }
    sh::finish(run())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validator_version_is_numeric_and_rejects_ubuntus_old_tool() {
        assert!(!version_ok("SPIRV-Tools v2023.6 unknown hash"));
        assert!(!version_ok("SPIRV-Tools v2025.1 unknown hash"));
        assert!(!version_ok("SPIRV-Tools v2026.1 unknown hash"));
        assert!(version_ok("SPIRV-Tools v2026.5 unknown hash\nTargets:"));
        assert!(version_ok("SPIRV-Tools v2026.10 hash"));
        assert!(!version_ok("SPIRV-Tools v2026.bad"));
        assert!(!version_ok("unrecognized validator"));
    }
}
