//! The accepted Rust runtime PTX catalogue. NVIDIA's driver consumes these
//! sources directly through VK_NV_cuda_kernel_launch on the borrowed game device.
include!(concat!(env!("OUT_DIR"), "/nr_kernels.rs"));
