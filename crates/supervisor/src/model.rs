//! Neural Forge's model storage location and shared extraction API.
//! The extraction and validation implementation is shared with the Rust network.
pub use neural_forge_model::model::*;

/// The model root; each extracted network has its own directory below it.
pub fn model_dir() -> String {
    format!("{}/model", crate::paths::data_dir())
}
