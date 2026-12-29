//! Background NVX preparation, reusing the setup kernel compiler from the accepted Rust reference 33463871:
//! pinned ptxas archive, SHA-256, extraction and compiler flags (GPL-3.0-or-later;
//! crates/network/NOTICE-PENGVIN and LICENSE-GPL). No compiler or
//! downloaded NVIDIA file is embedded. Compilation stays on a background worker.
use std::{
    path::{Path, PathBuf},
    process::Command,
};
const URL: &str = "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.9.86-archive.tar.xz";
const SHA: &str = "7a1a5b652e5ef85c82b721d10672fc9a2dbaab44e9bd3c65a69517bf53998c35";
fn command(program: &str, args: &[&str], work: &Path) -> Result<(), String> {
    let out = Command::new(program).args(args).current_dir(work).output().map_err(|e| format!("NVX setup needs {program}: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!("NVX setup {program}: {}", String::from_utf8_lossy(&out.stderr).trim()))
    }
}
fn compiler(data: &Path) -> Result<PathBuf, String> {
    let installed = data.join(format!("tools/ptxas-{}", neural_forge_network::kernels::PTXAS_VERSION));
    let compiler = installed.join("bin/ptxas");
    if compiler.is_file() && std::fs::read_to_string(installed.join("archive.sha256")).is_ok_and(|s| s == SHA) {
        return Ok(compiler);
    }
    std::fs::create_dir_all(installed.parent().unwrap()).map_err(|e| e.to_string())?;
    let work = installed.with_file_name(format!(".ptxas-{}", std::process::id()));
    std::fs::create_dir(&work).map_err(|e| format!("{}: {e}", work.display()))?;
    struct Temp(PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let work = Temp(work);
    eprintln!("Preparing NVX kernels: downloading the pinned NVIDIA kernel compiler");
    command("curl", &["--fail", "--location", "--connect-timeout", "20", "--max-time", "300", "--output", "ptxas.tar.xz", URL], &work.0)?;
    let archive = std::fs::read(work.0.join("ptxas.tar.xz")).map_err(|e| e.to_string())?;
    if crate::install::digest(&archive) != SHA {
        return Err("NVX compiler archive SHA-256 mismatch".into());
    }
    command("tar", &["-xJf", "ptxas.tar.xz", "--strip-components=1", "--wildcards", "*/bin/ptxas", "*/LICENSE"], &work.0)?;
    std::fs::remove_file(work.0.join("ptxas.tar.xz")).map_err(|e| e.to_string())?;
    std::fs::write(work.0.join("archive.sha256"), SHA).map_err(|e| e.to_string())?;
    if installed.exists() {
        return Err(format!("{} contains an incomplete compiler; remove it and prepare again", installed.display()));
    }
    std::fs::rename(&work.0, &installed).map_err(|e| e.to_string())?;
    Ok(compiler)
}
/// Called from model setup or the first-start background loader. The
/// physical device's offered launch interface decides whether preparation runs.
pub fn prepare_if_needed(model: &Path) -> Result<Option<PathBuf>, String> {
    let adapters = crate::driver::probe()?;
    let needed = adapters.iter().any(|a| a.nvidia == Ok(neural_forge_network::launch::Kind::Binary));
    if !needed {
        return Ok(None);
    }
    prepare(model, |_, _| {}).map(Some)
}

/// Prepare the shared source-keyed cache without rediscovering the game device.
/// Called only after physical-device admission selected binary import.
pub fn prepare(model: &Path, progress: impl Fn(usize, usize)) -> Result<PathBuf, String> {
    prepare_inner(model, progress).map_err(|e| format!("Network preparation failed. Check your connection and use Extract from DLL in Setup. {e}"))
}

fn prepare_inner(model: &Path, progress: impl Fn(usize, usize)) -> Result<PathBuf, String> {
    // A warm start needs neither the compiler nor network access.
    let ready = neural_forge_network::kernels::directory(&model.join("kernels"));
    if neural_forge_network::kernels::verified(&ready) {
        return Ok(ready);
    }
    std::fs::create_dir_all(model).map_err(|e| e.to_string())?;
    let lock = std::fs::OpenOptions::new().write(true).create(true).truncate(false).open(model.join(".nvx-prepare.lock")).map_err(|e| e.to_string())?;
    lock.lock().map_err(|e| e.to_string())?;
    if neural_forge_network::kernels::verified(&ready) {
        return Ok(ready);
    }
    let data = model.parent().ok_or("model root has no data directory")?;
    let compiler = compiler(data)?;
    let scratch = data.join("cache/nvx-setup");
    eprintln!("Preparing NVX kernels for the available binary-import device");
    let result = neural_forge_network::kernels::prepare(&model.join("kernels"), &scratch, &compiler, |done, total| {
        progress(done, total);
        if done == total {
            eprintln!("Prepared {total} NVX kernels");
        }
    });
    let _ = std::fs::remove_dir(&scratch);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_warm_generation_needs_no_compiler_or_download() {
        let root = std::env::temp_dir().join(format!("neural-forge-nvx-setup-warm-{}", std::process::id()));
        let model = root.join("model");
        let ready = neural_forge_network::kernels::directory(&model.join("kernels"));
        std::fs::create_dir_all(&ready).unwrap();
        let mut manifest = std::collections::BTreeMap::new();
        for (name, _) in neural_forge_network::kernels::SOURCES {
            let bytes = b"test-only cubin receipt";
            std::fs::write(ready.join(format!("{name}.cubin")), bytes).unwrap();
            manifest.insert(name, crate::install::digest(bytes));
        }
        std::fs::write(ready.join("manifest.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert_eq!(prepare(&model, |_, _| panic!("warm cache compiles nothing")).unwrap(), ready);
        assert!(!root.join("tools").exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_compiler_failure_names_setup_and_preserves_the_frame_free_cache() {
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!("neural-forge-nvx-setup-failure-{}", std::process::id()));
        let tools = root.join(format!("tools/ptxas-{}", neural_forge_network::kernels::PTXAS_VERSION));
        std::fs::create_dir_all(tools.join("bin")).unwrap();
        std::fs::write(tools.join("archive.sha256"), SHA).unwrap();
        std::fs::write(tools.join("bin/ptxas"), "#!/bin/sh\necho 'compiler refused' >&2\nexit 1\n").unwrap();
        std::fs::set_permissions(tools.join("bin/ptxas"), std::fs::Permissions::from_mode(0o700)).unwrap();
        let error = prepare(&root.join("model"), |_, _| panic!("no compilation progress after refusal")).unwrap_err();
        assert!(error.contains("Network preparation failed") && error.contains("Setup"), "{error}");
        assert!(!neural_forge_network::kernels::verified(&neural_forge_network::kernels::directory(&root.join("model/kernels"))));
        std::fs::remove_dir_all(root).unwrap();
    }
}
