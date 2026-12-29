//! Vulkan recording border for the independent Rust graph (OpenDLSS-NR port, MIT).
use super::{
    barriers::{self, Event},
    launch_args::{Launch, Scalar},
};
use ash::vk;
use std::{collections::HashMap, ffi::c_void};

/// Record the proven barrier/fill/launch sequence into an open command buffer.
///
/// # Safety
/// The device, command buffer, functions, counter buffer and every device address
/// in `launches` belong together. Their owners must remain alive until execution
/// completes. The caller orders external feature writes and head reads and
/// serializes executions sharing the activation arena and counters.
#[allow(clippy::too_many_arguments)] // Keep the accepted Vulkan recording border's explicit operands.
pub(crate) unsafe fn record(
    device: &ash::Device,
    binary: &ash::nv::cuda_kernel_launch::DeviceFn,
    commands: vk::CommandBuffer,
    functions: &HashMap<String, vk::CudaFunctionNV>,
    counters: vk::Buffer,
    launches: &[Launch],
    secondary: bool,
    shaders: &super::native_passes::Bindings,
    barrier_after: &[bool],
    mut after_dispatch: Option<&mut dyn FnMut(usize)>,
) -> Result<(), String> {
    if barrier_after.len() != launches.len() {
        return Err("barrier plan differs from the graph".into());
    }
    // Validate every function before recording any part of the graph.
    for launch in launches {
        if !functions.contains_key(&launch.entry) {
            return Err(format!("unbound kernel {}", launch.entry));
        }
    }
    let mut skip_barrier = false;
    for event in barriers::recording(0..launches.len(), secondary) {
        match event {
            Event::Barrier([src_stage, src_access, dst_stage, dst_access]) => {
                if skip_barrier {
                    skip_barrier = false;
                    continue;
                }
                let barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(src_stage))
                    .src_access_mask(vk::AccessFlags2::from_raw(src_access))
                    .dst_stage_mask(vk::PipelineStageFlags2::from_raw(dst_stage))
                    .dst_access_mask(vk::AccessFlags2::from_raw(dst_access))];
                // SAFETY: the live command buffer is open; the barrier array
                // outlives this synchronous recording call.
                unsafe { device.cmd_pipeline_barrier2(commands, &vk::DependencyInfo::default().memory_barriers(&barrier)) };
            }
            Event::Fill { offset, size, value, .. } => {
                // SAFETY: the owner binds the 96-slot counter buffer; the plan
                // fills its whole range before any kernel reads it.
                unsafe { device.cmd_fill_buffer(commands, counters, offset, size, value) };
            }
            Event::Launch(index) => {
                skip_barrier = !barrier_after[index];
                // SAFETY: graph retains the immutable shader descriptors and
                // programs alongside the same command/operand lifetime.
                if unsafe { shaders.record(commands, index) } {
                    if let Some(observer) = &mut after_dispatch {
                        observer(index);
                    }
                    continue;
                }
                let launch = &launches[index];
                let values = launch.arguments.values();
                let pointers: Vec<*const c_void> = values
                    .iter()
                    .map(|v| match v {
                        Scalar::U32(value) => std::ptr::from_ref(value).cast(),
                        Scalar::U64(value) => std::ptr::from_ref(value).cast(),
                    })
                    .collect();
                let info = vk::CudaLaunchInfoNV::default()
                    .function(functions[&launch.entry])
                    .grid_dim_x(launch.grid[0])
                    .grid_dim_y(launch.grid[1])
                    .grid_dim_z(launch.grid[2])
                    .block_dim_x(launch.block[0])
                    .block_dim_y(launch.block[1])
                    .block_dim_z(launch.block[2])
                    .shared_mem_bytes(launch.shared_bytes)
                    .params(&pointers);
                // SAFETY: each typed scalar matches the proven PTX signature;
                // both scalar storage and pointer array live until NVX returns.
                // Kernel/resource ownership is the caller's contract above.
                unsafe { (binary.cmd_cuda_launch_kernel_nv)(commands, &info) };
                if let Some(observer) = &mut after_dispatch {
                    observer(index);
                }
            }
        }
    }
    Ok(())
}
