//! DLSSNR-AMD's RDNA 4 network structures, ported to Rust for Neural Forge.
//!
//! Device admission, Vulkan resources, pipelines, CPU plans and shader data,
//! graph recording and a single-feature decoded-colour temporal frame owner.
//! The layer selects this backend on RDNA 4/RADV for finished frames only.
//! Motion and depth are absent; history resets and the seed is fixed each frame.
//! See UPSTREAM.md and LICENSE-MIT for provenance and the retained MIT notice.

pub mod arena;
pub mod blob;
pub mod commands;
pub mod device;
pub mod device_contract;
pub mod features;
pub mod frame_image;
pub mod frame_owner;
mod frame_plan;
pub mod geometry;
pub mod graph;
pub mod graph_plan;
pub mod kernel;
pub mod linking;
pub mod lowering;
pub mod materialize;
pub mod memory;
pub mod pack;
pub mod persistent;
mod pipeline_cache;
pub mod pipelines;
pub mod plan;
pub mod preparation;
pub mod push;
pub mod runtime;
pub mod weights;

/// Both original networks and their RDNA 4 optimized forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Full,
    Small,
    FullOptimized,
    SmallOptimized,
}

impl Model {
    pub const ALL: [Self; 4] = [Self::Full, Self::Small, Self::FullOptimized, Self::SmallOptimized];

    pub fn name(self) -> &'static str {
        match self {
            Self::Full => "CC_SILVER_AARDWOLD",
            Self::Small => "CC_SMALL_FP8",
            Self::FullOptimized => "CC_SILVER_AARDWOLD_OPTIMIZED",
            Self::SmallOptimized => "CC_SMALL_FP8_OPTIMIZED",
        }
    }

    pub fn is_small(self) -> bool {
        matches!(self, Self::Small | Self::SmallOptimized)
    }

    pub fn is_optimized(self) -> bool {
        matches!(self, Self::FullOptimized | Self::SmallOptimized)
    }
}
