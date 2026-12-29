//! Reproduce DLSSNR-AMD 0.1.2's shader builds without Python.
use neural_forge_amd_network::{pipelines::BuildPlan, Model};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

fn files(root: &Path) -> Result<Vec<PathBuf>, String> {
    let mut result = Vec::new();
    for entry in std::fs::read_dir(root).map_err(|e| format!("{}: {e}", root.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let ty = entry.file_type().map_err(|e| e.to_string())?;
        if ty.is_dir() {
            result.extend(files(&entry.path())?);
        } else if ty.is_file() {
            result.push(entry.path());
        } else {
            return Err(format!("unexpected non-file in AMD shaders: {}", entry.path().display()));
        }
    }
    result.sort();
    Ok(result)
}

fn hash(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect())
}

fn validate(path: &Path) -> Result<(), String> {
    let out = Command::new(crate::spirv_tools::validator()?).arg("--target-env").arg("vulkan1.3").arg(path).output().map_err(|e| format!("spirv-val: {e}"))?;
    if !out.status.success() {
        return Err(format!("{}: spirv-val failed\n{}{}", path.display(), String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)));
    }
    Ok(())
}

const SETS: &[(Model, &str)] = &[(Model::Full, "base"), (Model::FullOptimized, "full-optimized"), (Model::SmallOptimized, "small-optimized")];

fn run(args: &[String]) -> Result<(), String> {
    if args == ["--self-test"] {
        for (model, _) in SETS {
            let plan = BuildPlan::new(*model)?;
            if plan.shaders.is_empty() || !plan.markers.contains_key("temporal/shader-constants.txt") {
                return Err("incomplete AMD shader set".into());
            }
            let names: BTreeSet<_> = plan.shaders.keys().chain(plan.markers.keys()).collect();
            if names.len() != plan.shaders.len() + plan.markers.len() {
                return Err("duplicate AMD output".into());
            }
        }
        println!("AMD shader task self-test: OK");
        return Ok(());
    }
    let update = args.first().is_some_and(|a| a == "--update");
    let compiler = if update && args.len() == 3 && args[1] == "--compiler" {
        Some(PathBuf::from(&args[2]))
    } else if args.is_empty() {
        None
    } else {
        return Err("usage: cargo xtask check-amd-shaders [--update --compiler PATH | --self-test]".into());
    };
    if let Some(compiler) = &compiler {
        let output = Command::new(compiler).arg("--version").output().map_err(|e| format!("{}: {e}", compiler.display()))?;
        let version = String::from_utf8_lossy(&output.stdout);
        // Exact tested tool, independent of PATH and of the native backend's different pin.
        if !output.status.success() || !version.lines().any(|l| l.split_whitespace().last() == Some("11:16.5.0")) {
            return Err(format!("AMD shaders require pinned glslang 16.5.0: {}", compiler.display()));
        }
    }
    let root = crate::root().join("crates/amd-network");
    let source = root.join("shaders");
    let artifacts = root.join("spirv");
    // Compile into a private staging directory; a compiler/validator error leaves
    // the last complete set untouched. Everything temporary is removed on drop.
    let temporary = if update { Some(Temporary(crate::check_pins::http::private_dir("amd-shaders").map_err(|e| e.to_string())?)) } else { None };
    let output = temporary.as_ref().map_or(artifacts.as_path(), |t| t.0.as_path());
    let mut expected = BTreeSet::new();
    for (model, folder) in SETS {
        let plan = BuildPlan::new(*model)?;
        for (name, shader) in &plan.shaders {
            let path = output.join(folder).join(name);
            expected.insert(format!("{folder}/{name}"));
            if let Some(compiler) = &compiler {
                std::fs::create_dir_all(path.parent().ok_or("missing AMD output parent")?).map_err(|e| e.to_string())?;
                let mut command = Command::new(compiler);
                command
                    .args(["-V", "--target-env", "vulkan1.3"])
                    .arg(format!("-I{}", source.join("rdna4/include").display()))
                    .arg(format!("-I{}", source.join("passes/include").display()));
                for define in &shader.defines {
                    command.arg(format!("-D{define}"));
                }
                let out = command.arg(source.join(&shader.source)).arg("-o").arg(&path).output().map_err(|e| e.to_string())?;
                if !out.status.success() {
                    return Err(format!(
                        "AMD {folder}/{name}: glslang failed\n{}{}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    ));
                }
            }
            validate(&path)?;
        }
        for (name, content) in &plan.markers {
            let path = output.join(folder).join(name);
            expected.insert(format!("{folder}/{name}"));
            if update {
                std::fs::create_dir_all(path.parent().ok_or("missing AMD marker parent")?).map_err(|e| e.to_string())?;
                std::fs::write(&path, content).map_err(|e| e.to_string())?;
            } else if std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))? != *content {
                return Err(format!("{}: stale AMD shader marker", path.display()));
            }
        }
        println!("AMD {folder}: {} SPIR-V, {} markers", plan.shaders.len(), plan.markers.len());
    }
    let found = files(output)?
        .into_iter()
        .map(|p| p.strip_prefix(output).map(|s| s.to_string_lossy().into_owned()).map_err(|e| e.to_string()))
        .collect::<Result<BTreeSet<_>, _>>()?;
    if found != expected {
        return Err("AMD shader output set differs from its pipeline tables".into());
    }
    if update {
        std::fs::create_dir_all(&artifacts).map_err(|e| e.to_string())?;
        for old in files(&artifacts)? {
            std::fs::remove_file(old).map_err(|e| e.to_string())?;
        }
        for file in files(output)? {
            let path = artifacts.join(file.strip_prefix(output).map_err(|e| e.to_string())?);
            std::fs::create_dir_all(path.parent().ok_or("missing output parent")?).map_err(|e| e.to_string())?;
            std::fs::copy(file, path).map_err(|e| e.to_string())?;
        }
    }
    // Every source, include and JSON table is tied to every committed output.
    let mut hashes = BTreeMap::new();
    for file in files(&source)?.into_iter().chain(files(&artifacts)?) {
        let relative = file.strip_prefix(&root).map_err(|e| e.to_string())?.to_string_lossy().into_owned();
        hashes.insert(relative, hash(&file)?);
    }
    let text: String = hashes.iter().map(|(name, digest)| format!("{digest}  {name}\n")).collect();
    let manifest = root.join("shaders.sha256");
    if update {
        std::fs::write(manifest, text).map_err(|e| e.to_string())?;
    } else if std::fs::read_to_string(manifest).map_err(|e| format!("AMD shader manifest: {e}"))? != text {
        return Err("AMD shader source/binary hashes changed: run check-amd-shaders --update with pinned glslang".into());
    }
    println!("AMD shaders: OK");
    Ok(())
}

struct Temporary(PathBuf);
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn main(args: &[String]) -> ExitCode {
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
