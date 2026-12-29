//! Offscreen migration diagnostic: observe both backends at their common Vulkan
//! loader border. No numerical code or driver calls are replaced.
use ash::vk;
use neural_forge_network::launch_args::{ptx_signature, ScalarType};
use std::{
    collections::HashMap,
    ffi::{c_char, CStr},
    sync::{Mutex, OnceLock},
};

static GIPA: OnceLock<vk::PFN_vkGetInstanceProcAddr> = OnceLock::new();
static GDPA: OnceLock<vk::PFN_vkGetDeviceProcAddr> = OnceLock::new();
static CREATE: OnceLock<vk::PFN_vkCreateCudaFunctionNV> = OnceLock::new();
static LAUNCH: OnceLock<vk::PFN_vkCmdCudaLaunchKernelNV> = OnceLock::new();
static NAMES: OnceLock<Mutex<HashMap<vk::CudaFunctionNV, String>>> = OnceLock::new();
static TRACE: Mutex<Option<Vec<String>>> = Mutex::new(None);
static ADDRESS: OnceLock<vk::PFN_vkGetBufferDeviceAddress> = OnceLock::new();
static CREATE_BUFFER: OnceLock<vk::PFN_vkCreateBuffer> = OnceLock::new();
static BUFFERS: OnceLock<Mutex<HashMap<vk::Buffer, u64>>> = OnceLock::new();
static ADDRESSES: OnceLock<Mutex<HashMap<u64, (vk::Buffer, u64)>>> = OnceLock::new();
static SNAPSHOTS: Mutex<Vec<Snapshot>> = Mutex::new(Vec::new());
// Used only while this test owns ONE and the recording closure is on its thread.
static GPU: Mutex<Option<usize>> = Mutex::new(None);
static SOURCES: OnceLock<HashMap<String, String>> = OnceLock::new();

struct Snapshot {
    label: String,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: usize,
    bytes: usize,
}

pub fn capture_with(g: &super::Gpu) {
    *GPU.lock().unwrap() = Some(std::ptr::from_ref(g) as usize);
}

/// Called only after run_head has waited for its submission. This also releases
/// every readback before the next backend opens.
///
/// # Safety
/// The matching run_head submission has finished and g's device is still live.
pub unsafe fn snapshots(g: &super::Gpu, directory: &std::path::Path, backend: &str) -> Vec<String> {
    use sha2::{Digest, Sha256};
    // SAFETY: the completed submission no longer uses the mapped buffers; each
    // allocation was created on g and is freed exactly once by this drain.
    SNAPSHOTS
        .lock()
        .unwrap()
        .drain(..)
        .map(|copy| unsafe {
            let bytes = std::slice::from_raw_parts(copy.mapped as *const u8, copy.bytes);
            if copy.label.starts_with("55 ") && copy.label.ends_with(" pOut") || copy.label.starts_with("56 ") && copy.label.ends_with(" pA") {
                std::fs::write(directory.join(format!("{backend}-{}.bin", copy.label.replace(' ', "-"))), bytes).unwrap();
                if backend == "rust" && copy.label.starts_with("56 ") {
                    let expected = std::fs::read(directory.join(format!("cpp-chain-false-{}.bin", copy.label.replace(' ', "-")))).unwrap();
                    let mut branches = [0usize; 8];
                    let differing: Vec<_> = bytes.iter().zip(&expected).enumerate().filter(|(_, (a, b))| a != b).collect();
                    for (index, _) in &differing {
                        branches[(index % 512) / 64] += 1;
                    }
                    eprintln!(
                        "first split MLP: {} differing E4 bytes of {}; by branch {branches:?}; zeros C++ {}, Rust {}",
                        differing.len(),
                        bytes.len(),
                        expected.iter().filter(|&&b| b == 0).count(),
                        bytes.iter().filter(|&&b| b == 0).count()
                    );
                    for (index, (rust, cpp)) in differing.iter().take(16) {
                        eprintln!("MLP row {} column {}: C++ {cpp:02x}, Rust {rust:02x}", index / 512, index % 512);
                    }
                }
            }
            let digest: String = Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect();
            g.device.unmap_memory(copy.memory);
            g.device.destroy_buffer(copy.buffer, None);
            g.device.free_memory(copy.memory, None);
            format!("{} {} {digest}", copy.label, copy.bytes)
        })
        .collect()
}

pub fn loader(real: vk::PFN_vkGetInstanceProcAddr) -> vk::PFN_vkGetInstanceProcAddr {
    GIPA.get_or_init(|| real);
    SOURCES.get_or_init(|| {
        let mut sources: HashMap<_, _> = neural_forge_ptx::kernels().into_iter().map(|kernel| (kernel.stem.clone(), kernel.generate())).collect();
        sources.extend(neural_forge_network::kernels::SOURCES.iter().map(|(name, source)| (name.to_string(), source.to_string())));
        sources
    });
    gipa
}

pub fn begin() {
    *TRACE.lock().unwrap() = Some(Vec::new());
}

pub fn end() -> Vec<String> {
    TRACE.lock().unwrap().take().unwrap()
}

// SAFETY: all names and handles are forwarded unchanged to the real loader.
unsafe extern "system" fn gipa(instance: vk::Instance, name: *const c_char) -> vk::PFN_vkVoidFunction {
    unsafe {
        let real = GIPA.get().unwrap()(instance, name);
        if CStr::from_ptr(name) == c"vkGetDeviceProcAddr" {
            GDPA.get_or_init(|| std::mem::transmute::<vk::PFN_vkVoidFunction, vk::PFN_vkGetDeviceProcAddr>(real));
            Some(std::mem::transmute::<vk::PFN_vkGetDeviceProcAddr, unsafe extern "system" fn()>(gdpa))
        } else {
            real
        }
    }
}

unsafe extern "system" fn gdpa(device: vk::Device, name: *const c_char) -> vk::PFN_vkVoidFunction {
    // SAFETY: Vulkan supplies a live device and NUL-terminated function name.
    // All replacements have the exact signature of the requested entry point.
    unsafe {
        let real = GDPA.get().unwrap()(device, name);
        match CStr::from_ptr(name).to_bytes() {
            b"vkCreateBuffer" => {
                CREATE_BUFFER.get_or_init(|| std::mem::transmute::<vk::PFN_vkVoidFunction, vk::PFN_vkCreateBuffer>(real));
                Some(std::mem::transmute::<vk::PFN_vkCreateBuffer, unsafe extern "system" fn()>(create_buffer))
            }
            b"vkGetBufferDeviceAddress" | b"vkGetBufferDeviceAddressKHR" => {
                ADDRESS.get_or_init(|| std::mem::transmute::<vk::PFN_vkVoidFunction, vk::PFN_vkGetBufferDeviceAddress>(real));
                Some(std::mem::transmute::<vk::PFN_vkGetBufferDeviceAddress, unsafe extern "system" fn()>(address))
            }
            b"vkCreateCudaFunctionNV" => {
                CREATE.get_or_init(|| std::mem::transmute::<vk::PFN_vkVoidFunction, vk::PFN_vkCreateCudaFunctionNV>(real));
                Some(std::mem::transmute::<vk::PFN_vkCreateCudaFunctionNV, unsafe extern "system" fn()>(create))
            }
            b"vkCmdCudaLaunchKernelNV" => {
                LAUNCH.get_or_init(|| std::mem::transmute::<vk::PFN_vkVoidFunction, vk::PFN_vkCmdCudaLaunchKernelNV>(real));
                Some(std::mem::transmute::<vk::PFN_vkCmdCudaLaunchKernelNV, unsafe extern "system" fn()>(launch))
            }
            _ => real,
        }
    }
}

unsafe extern "system" fn create_buffer(
    device: vk::Device,
    info: *const vk::BufferCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Buffer,
) -> vk::Result {
    // SAFETY: Vulkan's original create-buffer contract is forwarded unchanged;
    // out is read only on success and the scalar size is copied synchronously.
    unsafe {
        let result = CREATE_BUFFER.get().unwrap()(device, info, allocator, out);
        if result == vk::Result::SUCCESS {
            BUFFERS.get_or_init(Mutex::default).lock().unwrap().insert(*out, (*info).size);
        }
        result
    }
}

unsafe extern "system" fn address(device: vk::Device, info: *const vk::BufferDeviceAddressInfo<'_>) -> u64 {
    // SAFETY: the supplied create/address calls refer to live tracked buffers.
    unsafe {
        let result = ADDRESS.get().unwrap()(device, info);
        let bytes = BUFFERS.get().unwrap().lock().unwrap()[&(*info).buffer];
        ADDRESSES.get_or_init(Mutex::default).lock().unwrap().insert(result, ((*info).buffer, bytes));
        result
    }
}

unsafe extern "system" fn create(
    device: vk::Device,
    info: *const vk::CudaFunctionCreateInfoNV<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::CudaFunctionNV,
) -> vk::Result {
    // SAFETY: arguments are forwarded unchanged; the successful output and the
    // NUL-terminated name remain live while their values are copied here.
    unsafe {
        let result = CREATE.get().unwrap()(device, info, allocator, out);
        if result == vk::Result::SUCCESS {
            NAMES.get_or_init(Mutex::default).lock().unwrap().insert(*out, CStr::from_ptr((*info).p_name).to_string_lossy().into_owned());
        }
        result
    }
}

unsafe extern "system" fn launch(cmd: vk::CommandBuffer, info: *const vk::CudaLaunchInfoNV<'_>) {
    // SAFETY: forwarded launches supply the generated entry's typed parameter
    // pointers for the duration of this call. ONE serializes trace ownership;
    // capture_with's Gpu and every operand survive run_head's completion wait.
    unsafe {
        LAUNCH.get().unwrap()(cmd, info);
        if let Some(trace) = TRACE.lock().unwrap().as_mut() {
            let info = &*info;
            let name = NAMES.get().unwrap().lock().unwrap()[&info.function].clone();
            // The reference records the split-512 MLP in one GLSL dispatch;
            // the accepted Rust port uses eight PTX launches. Observe their
            // common result as pA of the following contract GEMM instead.
            // Ops and the narrow decoder projection likewise replace GLSL;
            // their results appear as the next common launch's input/low input.
            if name == "mlp_e4m3_K64_H256_N64" || name.starts_with("ops_e4m3_") || name.ends_with("_n32") {
                return;
            }
            let signature = ptx_signature(&SOURCES.get().unwrap()[&name]).unwrap();
            assert_eq!(signature.len(), info.param_count);
            let mut line = format!(
                "{name} grid={},{},{} block={},{},{} shared={}",
                info.grid_dim_x, info.grid_dim_y, info.grid_dim_z, info.block_dim_x, info.block_dim_y, info.block_dim_z, info.shared_mem_bytes
            );
            for (i, (param, kind)) in signature.iter().enumerate() {
                // Addresses differ between owners; retain all scalar geometry,
                // flags and offsets to find the first divergent launch contract.
                if *kind == ScalarType::U32 {
                    let value = *(*info.p_params.add(i)).cast::<u32>();
                    line.push_str(&format!(" {param}={value}"));
                }
            }
            if let Some(pointer) = *GPU.lock().unwrap() {
                let g = &*(pointer as *const super::Gpu);
                for (i, (param, kind)) in signature.iter().enumerate() {
                    if *kind != ScalarType::U64 || !["pA", "pState", "pLow", "pOut", "pOut16", "pOutE4", "pOut2", "pD", "out8", "out16"].contains(param) {
                        continue;
                    }
                    let flags = name.split('_').find_map(|part| part.strip_prefix('f')?.parse::<u32>().ok());
                    if *param == "pOut16" && flags.is_some_and(|flags| flags & 8 == 0) && !name.starts_with("gemmt_") {
                        continue;
                    }
                    if *param == "pOut" && flags.is_some_and(|flags| flags & 4 == 0) {
                        continue;
                    }
                    let address = *(*info.p_params.add(i)).cast::<u64>();
                    if address == 0 {
                        continue;
                    }
                    let Some(&(source, bytes)) = ADDRESSES.get().unwrap().lock().unwrap().get(&address) else {
                        continue;
                    };
                    // Unused fallbacks sometimes refer to weights or the input;
                    // copies are bounded by the buffer creation size, never by
                    // an inferred tensor shape or untrusted device address.
                    let (buffer, memory, mapped) = g.host_buffer(bytes, vk::BufferUsageFlags::TRANSFER_DST);
                    let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                    g.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[barrier],
                        &[],
                        &[],
                    );
                    g.device.cmd_copy_buffer(cmd, source, buffer, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }]);
                    let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_READ).dst_access_mask(vk::AccessFlags::SHADER_WRITE);
                    g.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[barrier],
                        &[],
                        &[],
                    );
                    SNAPSHOTS.lock().unwrap().push(Snapshot {
                        label: format!("{} {name} {param}", trace.len()),
                        buffer,
                        memory,
                        mapped: mapped as usize,
                        bytes: bytes as usize,
                    });
                }
            }
            trace.push(line);
        }
    }
}
