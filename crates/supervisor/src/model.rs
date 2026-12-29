//! Neural Forge's model storage location and shared extraction API.
//! The extraction and validation implementation is shared with the Rust network.
pub use neural_forge_model::model::*;

/// The model root; each extracted network has its own directory below it.
pub fn model_dir() -> String {
    format!("{}/model", crate::paths::data_dir())
}

/// Result of the shared Setup/CLI operation. NVIDIA shape admission remains
/// independent of AMD's pinned model pack format; preparation failures are
/// reported explicitly alongside the successful standard extraction.
#[derive(Debug)]
pub struct SetupModels {
    pub extracted: ExtractedAll,
    pub nvk: Result<Option<std::path::PathBuf>, String>,
    pub amd: Result<Vec<neural_forge_amd_network::preparation::Prepared>, String>,
}

/// One explicit user DLL supplies both implementations. All writes are below
/// the caller's model root; this never discovers or modifies another app's files.
/// Runs on the front end's background executor, including AMD pipeline cache warming on an admitted local card.
pub fn extract_and_prepare(source: &std::path::Path, root: &std::path::Path, selected: Option<Network>) -> Result<SetupModels, ModelError> {
    let extracted = match selected {
        Some(network) => ExtractedAll { networks: vec![extract(source, root, network)?], refused: Vec::new() },
        None => extract_all(source, root)?,
    };
    let amd = neural_forge_amd_network::preparation::prepare_dll(source, &root.join("amd"), 512 << 20).and_then(|packs| {
        crate::amd_setup::prepare(root)?;
        Ok(packs)
    });
    let nvk = crate::nvk::prepare_if_needed(root);
    Ok(SetupModels { extracted, amd, nvk })
}

#[cfg(test)]
mod setup_tests {
    #[test]
    fn rejected_input_does_not_prepare_or_create_an_output() {
        let root = std::env::temp_dir().join(format!("neural-forge-setup-missing-{}", std::process::id()));
        assert!(!root.exists());
        assert!(super::extract_and_prepare(&root.join("missing.dll"), &root, None).is_err());
        assert!(!root.exists());
    }
}
