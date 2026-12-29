//! The small native-kernel launch border. Both interfaces operate on the game's
//! VkDevice and the same typed scalar arguments. NVX ownership/ABI follows
//! the accepted Rust reference 33463871 Vulkan module owner (GPL-3.0-or-later) and execution records
//! (OpenDLSS-NR MIT). See NOTICE-PENGVIN and LICENSE-GPL for the former.
use crate::launch_args::Launch;
use ash::vk;
use std::ffi::{c_void, CStr, CString};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Cuda,
    Binary,
}
impl Kind {
    pub fn choose(cuda: bool, binary: bool) -> Result<Self, String> {
        if cuda {
            Ok(Self::Cuda)
        } else if binary {
            Ok(Self::Binary)
        } else {
            Err("the device lacks VK_NV_cuda_kernel_launch and VK_NVX_binary_import (stock NVK does not advertise binary import by default)".into())
        }
    }
}
pub(crate) enum Api {
    Cuda(ash::nv::cuda_kernel_launch::DeviceFn),
    Binary(ash::nvx::binary_import::DeviceFn),
}
#[derive(Clone, Copy)]
pub(crate) enum Function {
    Cuda(vk::CudaFunctionNV),
    Binary(vk::CuFunctionNVX),
}
pub(crate) enum Module {
    Cuda(vk::CudaModuleNV),
    Binary(vk::CuModuleNVX),
}
impl Api {
    pub(crate) fn load(kind: Kind, mut lookup: impl FnMut(&CStr) -> *const c_void) -> Result<Self, String> {
        let required: &[&CStr] = match kind {
            Kind::Cuda => {
                &[c"vkCreateCudaModuleNV", c"vkCreateCudaFunctionNV", c"vkDestroyCudaModuleNV", c"vkDestroyCudaFunctionNV", c"vkCmdCudaLaunchKernelNV"]
            }
            Kind::Binary => &[c"vkCreateCuModuleNVX", c"vkCreateCuFunctionNVX", c"vkDestroyCuModuleNVX", c"vkDestroyCuFunctionNVX", c"vkCmdCuLaunchKernelNVX"],
        };
        for name in required {
            if lookup(name).is_null() {
                return Err(format!("enabled kernel launch interface is missing {}", name.to_string_lossy()));
            }
        }
        Ok(match kind {
            Kind::Cuda => Self::Cuda(ash::nv::cuda_kernel_launch::DeviceFn::load(lookup)),
            Kind::Binary => Self::Binary(ash::nvx::binary_import::DeviceFn::load(lookup)),
        })
    }
    pub(crate) fn kind(&self) -> Kind {
        match self {
            Self::Cuda(_) => Kind::Cuda,
            Self::Binary(_) => Kind::Binary,
        }
    }
    /// # Safety
    /// device is the live admitted device; all create data remains live for
    /// the synchronous calls. The returned pair is destroyed only after drain.
    pub(crate) unsafe fn create(&self, device: vk::Device, entry: &str, ptx: &str, cubin: Option<&[u8]>) -> Result<(Module, Function), String> {
        let name = CString::new(entry).map_err(|e| e.to_string())?;
        unsafe {
            match self {
                Self::Cuda(api) => {
                    let source = CString::new(ptx).map_err(|e| e.to_string())?;
                    let mut module = vk::CudaModuleNV::null();
                    (api.create_cuda_module_nv)(device, &vk::CudaModuleCreateInfoNV::default().data(source.as_bytes_with_nul()), std::ptr::null(), &mut module)
                        .result()
                        .map_err(|e| e.to_string())?;
                    let mut function = vk::CudaFunctionNV::null();
                    if let Err(e) = (api.create_cuda_function_nv)(
                        device,
                        &vk::CudaFunctionCreateInfoNV::default().module(module).name(&name),
                        std::ptr::null(),
                        &mut function,
                    )
                    .result()
                    {
                        (api.destroy_cuda_module_nv)(device, module, std::ptr::null());
                        return Err(e.to_string());
                    }
                    Ok((Module::Cuda(module), Function::Cuda(function)))
                }
                Self::Binary(api) => {
                    let bytes = cubin.ok_or("NVX kernels are not prepared; extract the model in Setup on this driver")?;
                    let mut module = vk::CuModuleNVX::null();
                    let info = vk::CuModuleCreateInfoNVX { data_size: bytes.len(), p_data: bytes.as_ptr().cast(), ..Default::default() };
                    (api.create_cu_module_nvx)(device, &info, std::ptr::null(), &mut module).result().map_err(|e| e.to_string())?;
                    let mut function = vk::CuFunctionNVX::null();
                    if let Err(e) = (api.create_cu_function_nvx)(
                        device,
                        &vk::CuFunctionCreateInfoNVX::default().module(module).name(&name),
                        std::ptr::null(),
                        &mut function,
                    )
                    .result()
                    {
                        (api.destroy_cu_module_nvx)(device, module, std::ptr::null());
                        return Err(e.to_string());
                    }
                    Ok((Module::Binary(module), Function::Binary(function)))
                }
            }
        }
    }
    /// # Safety
    /// The function/module belong to this interface/device, with no executable
    /// recording or GPU operation still naming either one.
    pub(crate) unsafe fn destroy(&self, device: vk::Device, module: Module, function: Function) {
        unsafe {
            match (self, module, function) {
                (Self::Cuda(api), Module::Cuda(m), Function::Cuda(f)) => {
                    (api.destroy_cuda_function_nv)(device, f, std::ptr::null());
                    (api.destroy_cuda_module_nv)(device, m, std::ptr::null());
                }
                (Self::Binary(api), Module::Binary(m), Function::Binary(f)) => {
                    (api.destroy_cu_function_nvx)(device, f, std::ptr::null());
                    (api.destroy_cu_module_nvx)(device, m, std::ptr::null());
                }
                _ => unreachable!("kernel interface mismatch"),
            }
        }
    }
    /// # Safety
    /// The command buffer, arguments and function belong together; operands
    /// remain alive through GPU completion and command-buffer retirement.
    pub(crate) unsafe fn record(&self, cmd: vk::CommandBuffer, function: Function, launch: &Launch, params: &[*const c_void]) -> Result<(), String> {
        unsafe {
            match (self, function) {
                (Self::Cuda(api), Function::Cuda(f)) => {
                    let info = vk::CudaLaunchInfoNV::default()
                        .function(f)
                        .grid_dim_x(launch.grid[0])
                        .grid_dim_y(launch.grid[1])
                        .grid_dim_z(launch.grid[2])
                        .block_dim_x(launch.block[0])
                        .block_dim_y(launch.block[1])
                        .block_dim_z(launch.block[2])
                        .shared_mem_bytes(launch.shared_bytes)
                        .params(params);
                    (api.cmd_cuda_launch_kernel_nv)(cmd, &info);
                }
                (Self::Binary(api), Function::Binary(f)) => {
                    let info = vk::CuLaunchInfoNVX::default()
                        .function(f)
                        .grid_dim_x(launch.grid[0])
                        .grid_dim_y(launch.grid[1])
                        .grid_dim_z(launch.grid[2])
                        .block_dim_x(launch.block[0])
                        .block_dim_y(launch.block[1])
                        .block_dim_z(launch.block[2])
                        .shared_mem_bytes(launch.shared_bytes)
                        .params(params);
                    (api.cmd_cu_launch_kernel_nvx)(cmd, &info);
                }
                _ => return Err("kernel interface mismatch".into()),
            }
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selection_prefers_cuda_and_uses_capabilities_only() {
        assert_eq!(Kind::choose(true, true).unwrap(), Kind::Cuda);
        assert_eq!(Kind::choose(true, false).unwrap(), Kind::Cuda);
        assert_eq!(Kind::choose(false, true).unwrap(), Kind::Binary);
        assert!(Kind::choose(false, false).unwrap_err().contains("VK_NVX_binary_import"));
    }
    #[test]
    fn nv_and_nvx_keep_the_same_function_dimensions_shared_memory_and_parameter_pointers() {
        use ash::vk::Handle;
        use std::sync::Mutex;
        type Invocation = (u64, [u32; 3], [u32; 3], u32, u32, u64);
        static SEEN: Mutex<Vec<Invocation>> = Mutex::new(Vec::new());
        unsafe extern "system" fn nv(_: vk::CommandBuffer, p: *const vk::CudaLaunchInfoNV<'_>) {
            unsafe {
                let p = &*p;
                SEEN.lock().unwrap().push((
                    p.function.as_raw(),
                    [p.grid_dim_x, p.grid_dim_y, p.grid_dim_z],
                    [p.block_dim_x, p.block_dim_y, p.block_dim_z],
                    p.shared_mem_bytes,
                    *(*p.p_params).cast::<u32>(),
                    *(*p.p_params.add(1)).cast::<u64>(),
                ));
            }
        }
        unsafe extern "system" fn nvx(_: vk::CommandBuffer, p: *const vk::CuLaunchInfoNVX<'_>) {
            unsafe {
                let p = &*p;
                SEEN.lock().unwrap().push((
                    p.function.as_raw(),
                    [p.grid_dim_x, p.grid_dim_y, p.grid_dim_z],
                    [p.block_dim_x, p.block_dim_y, p.block_dim_z],
                    p.shared_mem_bytes,
                    *(*p.p_params).cast::<u32>(),
                    *(*p.p_params.add(1)).cast::<u64>(),
                ));
            }
        }
        let cuda = Api::Cuda(ash::nv::cuda_kernel_launch::DeviceFn::load(|name| {
            if name == c"vkCmdCudaLaunchKernelNV" {
                nv as *const () as *const c_void
            } else {
                std::ptr::null()
            }
        }));
        let binary = Api::Binary(ash::nvx::binary_import::DeviceFn::load(|name| {
            if name == c"vkCmdCuLaunchKernelNVX" {
                nvx as *const () as *const c_void
            } else {
                std::ptr::null()
            }
        }));
        let launch = Launch {
            entry: "ABI fixture".into(),
            arguments: crate::launch_args::Arguments::Noise(crate::launch_args::Noise { features: 0, width: 0, height: 0, seed: 0, seed_buffer: 0 }),
            grid: [17, 5, 3],
            block: [256, 1, 1],
            shared_bytes: 87040,
        };
        let a = 27u32;
        let b = 0xfedc_ba98_7654_3210u64;
        let params = [std::ptr::from_ref(&a).cast(), std::ptr::from_ref(&b).cast()];
        // SAFETY: test tables call only these synchronous recording observers.
        unsafe {
            cuda.record(vk::CommandBuffer::null(), Function::Cuda(vk::CudaFunctionNV::from_raw(99)), &launch, &params).unwrap();
            binary.record(vk::CommandBuffer::null(), Function::Binary(vk::CuFunctionNVX::from_raw(99)), &launch, &params).unwrap();
        }
        let seen = SEEN.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0], seen[1]);
        assert_eq!(seen[0], (99, [17, 5, 3], [256, 1, 1], 87040, a, b));
    }
}
