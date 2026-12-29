//! Neural Forge's Rust network implementation, reused from the accepted Rust reference 33463871.
//! OpenDLSS-NR's graph, tensor transformations and PTX generators retain their
//! MIT licence and attribution (LICENSE-MIT, NOTICE). Model validation is AGPL.
use ash::vk;

pub mod activations;
pub mod arena;
pub mod auxiliary;
pub mod barriers;
pub mod build_plan;
pub mod chaining;
pub mod device;
pub mod device_contract;
pub mod execution;
pub mod execution_plan;
pub mod features;
pub mod frame_owner;
pub mod frame_passes;
pub mod frame_plan;
pub mod frame_storage;
pub mod geometry;
pub mod graph_owner;
pub mod kernels;
pub mod launch;
pub mod launch_args;
pub mod layout;
mod model_file;
mod native_passes;
pub mod profiler;
pub mod resources;
pub mod runtime;
pub mod schedule;
pub mod shader_assets;
pub mod weight_cache;
mod weight_transform;

pub use model_file::ModelFile;

/// Buffers shared by the graph and the layer's frame owner.
#[derive(Clone, Copy, Debug, Default)]
pub struct Frame {
    pub field_width: u32,
    pub field_height: u32,
    pub features: vk::Buffer,
    pub features_bytes: vk::DeviceSize,
    pub head: vk::Buffer,
    pub head_bytes: vk::DeviceSize,
    pub blend_scale: f32,
}
