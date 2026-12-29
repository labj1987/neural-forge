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
    binary: &super::launch::Api,
    commands: vk::CommandBuffer,
    functions: &HashMap<String, super::launch::Function>,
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
                // SAFETY: typed scalar storage and all graph operands survive
                // recording; the selected interface retains the same launch ABI.
                unsafe { binary.record(commands, functions[&launch.entry], launch, &pointers) }?;
                if let Some(observer) = &mut after_dispatch {
                    observer(index);
                }
            }
        }
    }
    Ok(())
}
