//! The accepted Rust runtime PTX catalogue. NVIDIA's driver consumes these
//! sources directly through VK_NV_cuda_kernel_launch on the borrowed game device.
include!(concat!(env!("OUT_DIR"), "/nr_kernels.rs"));

// Setup cache and receipts reuse the accepted Rust reference 33463871 native/kernels.rs. Only
// Blackwell is admitted here; no older-card backend is enabled by this cache.
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::OnceLock,
};
pub const PTXAS_VERSION: &str = "12.9.86";
/// Lower-case hexadecimal, as cache names and receipts are written.
pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
pub fn identity() -> &'static str {
    static ID: OnceLock<String> = OnceLock::new();
    ID.get_or_init(|| {
        let mut h = Sha256::new();
        h.update(format!("ptxas-{PTXAS_VERSION}-m64-O3-blackwell-raw-v1"));
        for (name, source) in SOURCES {
            h.update(name.as_bytes());
            h.update([0]);
            h.update(source.as_bytes());
            h.update([0]);
        }
        hex(&h.finalize())
    })
}
pub fn directory(root: &Path) -> PathBuf {
    root.join(identity()).join("sm120")
}
pub fn for_device(root: &Path, device: u32) -> Result<PathBuf, String> {
    if !(0x2b80..=0x2fff).contains(&device) {
        return Err("NVX neural kernels require a supported NVIDIA Blackwell device".into());
    }
    Ok(directory(root))
}
pub fn verified(folder: &Path) -> bool {
    let Some(manifest) = std::fs::read(folder.join("manifest.json")).ok().and_then(|b| serde_json::from_slice::<BTreeMap<String, String>>(&b).ok()) else {
        return false;
    };
    manifest.len() == SOURCES.len()
        && SOURCES.iter().all(|(name, _)| {
            std::fs::read(folder.join(format!("{name}.cubin")))
                .is_ok_and(|b| !b.is_empty() && manifest.get(*name).is_some_and(|digest| *digest == hex(&Sha256::digest(&b))))
        })
}
fn seal(folder: &Path) -> Result<(), String> {
    let manifest: BTreeMap<String, String> = SOURCES
        .iter()
        .map(|(name, _)| {
            let b = std::fs::read(folder.join(format!("{name}.cubin"))).map_err(|e| e.to_string())?;
            if b.is_empty() {
                return Err(format!("empty compiled kernel {name}"));
            }
            Ok((name.to_string(), hex(&Sha256::digest(b))))
        })
        .collect::<Result<_, String>>()?;
    let bytes = serde_json::to_vec(&manifest).map_err(|e| e.to_string())?;
    neural_forge_model::write_atomic(&folder.join("manifest.json"), &bytes, 0o600).map_err(|e| e.to_string())
}
/// Setup only. Reuse the reference compiler version, flags, source catalogue,
/// content receipts and complete-generation publication. Setup and first-start
/// background preparation share this operation; no frame compiles a kernel.
/// The caller supplies Neural Forge-owned output/scratch and an explicit compiler.
/// Publication stages beside output; the scratch argument is retained for callers.
pub fn prepare(root: &Path, _scratch: &Path, compiler: &Path, progress: impl Fn(usize, usize)) -> Result<PathBuf, String> {
    let output = directory(root);
    if verified(&output) {
        return Ok(output);
    }
    let version = std::process::Command::new(compiler).arg("--version").output().map_err(|e| format!("kernel compiler {}: {e}", compiler.display()))?;
    if !version.status.success() || !String::from_utf8_lossy(&version.stdout).contains(&format!("V{PTXAS_VERSION}")) {
        return Err(format!("NVX setup requires the pinned ptxas {PTXAS_VERSION} compiler"));
    }
    // Atomic publication requires staging on the destination filesystem even
    // when the caller's compiler scratch lives on another mount.
    let parent = output.parent().unwrap();
    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let work = tempfile::Builder::new().prefix("nvx-kernels-").tempdir_in(parent).map_err(|e| e.to_string())?;
    for (i, (name, source)) in SOURCES.iter().enumerate() {
        let ptx = work.path().join(format!("{name}.ptx"));
        let cubin = work.path().join(format!("{name}.cubin"));
        std::fs::write(&ptx, source).map_err(|e| e.to_string())?;
        let out = std::process::Command::new(compiler)
            .args(["-m64", "-O3", "-arch=sm_120", "--set-texmode-raw=true"])
            .arg("-o")
            .arg(&cubin)
            .arg(&ptx)
            .output()
            .map_err(|e| e.to_string())?;
        std::fs::remove_file(ptx).map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err(format!("NVX kernel {name}: {}", String::from_utf8_lossy(&out.stderr)));
        }
        progress(i + 1, SOURCES.len());
    }
    seal(work.path())?;
    std::fs::create_dir_all(output.parent().unwrap()).map_err(|e| e.to_string())?;
    if output.exists() {
        if verified(&output) {
            return Ok(output);
        }
        // A stale/corrupt receipt is not silently overwritten while a network
        // may use it. Setup names the exact Neural Forge cache to remove.
        return Err(format!("{} contains an incomplete NVX generation; close the game, remove that directory and prepare again", output.display()));
    }
    std::fs::rename(work.path(), &output).map_err(|e| e.to_string())?;
    Ok(output)
}
#[cfg(test)]
mod cache_tests {
    use super::*;
    #[test]
    fn publication_stages_beside_output_even_with_unusable_scratch() {
        use std::os::unix::fs::PermissionsExt;
        let root = tempfile::tempdir().unwrap();
        let compiler = root.path().join("ptxas");
        std::fs::write(
            &compiler,
            format!(
                r#"#!/bin/sh
if [ "$1" = --version ]; then echo V{PTXAS_VERSION}; exit 0; fi
while [ "$1" != -o ]; do shift; done
shift
printf fixture > "$1"
"#
            ),
        )
        .unwrap();
        std::fs::set_permissions(&compiler, std::fs::Permissions::from_mode(0o700)).unwrap();
        // This file cannot contain a work directory; publication has to use the
        // destination filesystem rather than relying on compiler scratch.
        let scratch = root.path().join("scratch-file");
        std::fs::write(&scratch, b"not a directory").unwrap();
        let output = prepare(&root.path().join("cache"), &scratch, &compiler, |_, _| {}).unwrap();
        assert!(verified(&output));
        assert_eq!(std::fs::read_dir(output.parent().unwrap()).unwrap().count(), 1, "staging removed after publication");
    }
    #[test]
    fn cache_requires_complete_source_keyed_generation_and_exact_contents() {
        let root = std::env::temp_dir().join(format!("neural-forge-nvx-cache-{}", std::process::id()));
        let folder = directory(&root);
        std::fs::create_dir_all(&folder).unwrap();
        assert!(!verified(&folder));
        for (name, _) in SOURCES {
            std::fs::write(folder.join(format!("{name}.cubin")), b"compiled fixture").unwrap();
        }
        seal(&folder).unwrap();
        assert!(verified(&folder));
        std::fs::write(folder.join(format!("{}.cubin", SOURCES[0].0)), b"changed").unwrap();
        assert!(!verified(&folder));
        assert!(for_device(&root, 0x2786).is_err());
        assert!(for_device(&root, 0x2f04).is_ok());
        std::fs::remove_dir_all(root).unwrap();
    }
}
