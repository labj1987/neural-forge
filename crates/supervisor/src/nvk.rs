//! Setup-only NVX preparation, reusing peng-nrport 33463871 setup/kernels.rs:
//! pinned ptxas archive, SHA-256, extraction and compiler flags (GPL-3.0-or-later;
//! crates/network/NOTICE-PENGVIN and LICENSE-GPL). No compiler or
//! downloaded NVIDIA file is embedded in the program or invoked while playing.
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
/// Called only from explicit model setup, on its background executor. The
/// physical device's offered launch interface decides whether preparation runs.
pub fn prepare_if_needed(model: &Path) -> Result<Option<PathBuf>, String> {
    let adapters = crate::driver::probe()?;
    let needed = adapters.iter().any(|a| a.nvidia == Ok(neural_forge_network::launch::Kind::Binary));
    if !needed {
        return Ok(None);
    }
    let data = model.parent().ok_or("model root has no data directory")?;
    let compiler = compiler(data)?;
    let scratch = data.join("cache/nvx-setup");
    eprintln!("Preparing NVX kernels for the available binary-import device");
    let result = neural_forge_network::kernels::prepare(&model.join("kernels"), &scratch, &compiler, |done, total| {
        if done == total {
            eprintln!("Prepared {total} NVX kernels");
        }
    });
    let _ = std::fs::remove_dir(&scratch);
    result.map(Some)
}
