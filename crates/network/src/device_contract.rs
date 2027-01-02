//! Device negotiation ported from nf_native.cpp (Neural Forge, AGPL).
//! Application-owned structures are read only. Every edited node is a copy.
use super::features::{PhysicalDeviceCooperativeMatrix2FeaturesNV, PhysicalDeviceShaderFloat8FeaturesEXT};
use ash::vk::{self, TaggedStructure};
use std::{
    ffi::{c_void, CStr},
    mem::{offset_of, size_of},
    ptr,
};

include!("device_chain_sizes.rs");

/// A required VkBool32 field in a Vulkan feature node.
/// Used by the shared read-only device-chain copier for each backend.
#[derive(Clone, Copy)]
pub struct Need {
    pub name: &'static str,
    pub aggregate: Option<(vk::StructureType, usize)>,
    pub single: vk::StructureType,
    pub size: usize,
    pub offset: usize,
    pub extension: &'static CStr,
}
macro_rules! promoted {
    ($name:literal, $field:ident, $agg:ident, $single:ident, $ext:literal) => {
        Need {
            name: $name,
            aggregate: Some((vk::$agg::STRUCTURE_TYPE, offset_of!(vk::$agg, $field))),
            single: vk::$single::STRUCTURE_TYPE,
            size: size_of::<vk::$single>(),
            offset: offset_of!(vk::$single, $field),
            extension: $ext,
        }
    };
}
macro_rules! extension {
    ($name:literal, $field:ident, $single:ty, $ext:literal) => {
        Need {
            name: $name,
            aggregate: None,
            single: <$single>::STRUCTURE_TYPE,
            size: size_of::<$single>(),
            offset: offset_of!($single, $field),
            extension: $ext,
        }
    };
}
const NEEDS: &[Need] = &[
    promoted!(
        "storageBuffer16BitAccess",
        storage_buffer16_bit_access,
        PhysicalDeviceVulkan11Features,
        PhysicalDevice16BitStorageFeatures,
        c"VK_KHR_16bit_storage"
    ),
    promoted!(
        "uniformAndStorageBuffer16BitAccess",
        uniform_and_storage_buffer16_bit_access,
        PhysicalDeviceVulkan11Features,
        PhysicalDevice16BitStorageFeatures,
        c"VK_KHR_16bit_storage"
    ),
    promoted!("storageBuffer8BitAccess", storage_buffer8_bit_access, PhysicalDeviceVulkan12Features, PhysicalDevice8BitStorageFeatures, c"VK_KHR_8bit_storage"),
    promoted!(
        "uniformAndStorageBuffer8BitAccess",
        uniform_and_storage_buffer8_bit_access,
        PhysicalDeviceVulkan12Features,
        PhysicalDevice8BitStorageFeatures,
        c"VK_KHR_8bit_storage"
    ),
    promoted!("shaderFloat16", shader_float16, PhysicalDeviceVulkan12Features, PhysicalDeviceShaderFloat16Int8Features, c"VK_KHR_shader_float16_int8"),
    promoted!("shaderInt8", shader_int8, PhysicalDeviceVulkan12Features, PhysicalDeviceShaderFloat16Int8Features, c"VK_KHR_shader_float16_int8"),
    promoted!("vulkanMemoryModel", vulkan_memory_model, PhysicalDeviceVulkan12Features, PhysicalDeviceVulkanMemoryModelFeatures, c"VK_KHR_vulkan_memory_model"),
    promoted!(
        "vulkanMemoryModelDeviceScope",
        vulkan_memory_model_device_scope,
        PhysicalDeviceVulkan12Features,
        PhysicalDeviceVulkanMemoryModelFeatures,
        c"VK_KHR_vulkan_memory_model"
    ),
    promoted!("hostQueryReset", host_query_reset, PhysicalDeviceVulkan12Features, PhysicalDeviceHostQueryResetFeatures, c"VK_EXT_host_query_reset"),
    promoted!(
        "bufferDeviceAddress",
        buffer_device_address,
        PhysicalDeviceVulkan12Features,
        PhysicalDeviceBufferDeviceAddressFeatures,
        c"VK_KHR_buffer_device_address"
    ),
    promoted!(
        "subgroupSizeControl",
        subgroup_size_control,
        PhysicalDeviceVulkan13Features,
        PhysicalDeviceSubgroupSizeControlFeatures,
        c"VK_EXT_subgroup_size_control"
    ),
    promoted!(
        "computeFullSubgroups",
        compute_full_subgroups,
        PhysicalDeviceVulkan13Features,
        PhysicalDeviceSubgroupSizeControlFeatures,
        c"VK_EXT_subgroup_size_control"
    ),
    promoted!("synchronization2", synchronization2, PhysicalDeviceVulkan13Features, PhysicalDeviceSynchronization2Features, c"VK_KHR_synchronization2"),
    promoted!("maintenance4", maintenance4, PhysicalDeviceVulkan13Features, PhysicalDeviceMaintenance4Features, c"VK_KHR_maintenance4"),
    extension!("cooperativeMatrix", cooperative_matrix, vk::PhysicalDeviceCooperativeMatrixFeaturesKHR, c"VK_KHR_cooperative_matrix"),
    extension!("cooperativeMatrixWorkgroupScope", cooperative_matrix_workgroup_scope, PhysicalDeviceCooperativeMatrix2FeaturesNV, c"VK_NV_cooperative_matrix2"),
    extension!(
        "cooperativeMatrixFlexibleDimensions",
        cooperative_matrix_flexible_dimensions,
        PhysicalDeviceCooperativeMatrix2FeaturesNV,
        c"VK_NV_cooperative_matrix2"
    ),
    extension!("cooperativeMatrixReductions", cooperative_matrix_reductions, PhysicalDeviceCooperativeMatrix2FeaturesNV, c"VK_NV_cooperative_matrix2"),
    extension!("cooperativeMatrixConversions", cooperative_matrix_conversions, PhysicalDeviceCooperativeMatrix2FeaturesNV, c"VK_NV_cooperative_matrix2"),
    extension!(
        "cooperativeMatrixPerElementOperations",
        cooperative_matrix_per_element_operations,
        PhysicalDeviceCooperativeMatrix2FeaturesNV,
        c"VK_NV_cooperative_matrix2"
    ),
    extension!(
        "cooperativeMatrixTensorAddressing",
        cooperative_matrix_tensor_addressing,
        PhysicalDeviceCooperativeMatrix2FeaturesNV,
        c"VK_NV_cooperative_matrix2"
    ),
    extension!("cooperativeMatrixBlockLoads", cooperative_matrix_block_loads, PhysicalDeviceCooperativeMatrix2FeaturesNV, c"VK_NV_cooperative_matrix2"),
    extension!("shaderFloat8", shader_float8, PhysicalDeviceShaderFloat8FeaturesEXT, c"VK_EXT_shader_float8"),
    extension!("shaderFloat8CooperativeMatrix", shader_float8_cooperative_matrix, PhysicalDeviceShaderFloat8FeaturesEXT, c"VK_EXT_shader_float8"),
];
#[cfg(test)]
const EXTENSIONS: &[&CStr] = &[c"VK_NV_cuda_kernel_launch", c"VK_NV_shader_sm_builtins"];
const BDA_EXT: &CStr = c"VK_EXT_buffer_device_address";

/// Select by advertised launch capabilities, never driver name.
fn launch_requirements(extensions: &[std::ffi::CString]) -> Result<(super::launch::Kind, Vec<Need>, Vec<&'static CStr>), String> {
    let has = |name: &CStr| extensions.iter().any(|e| e.as_c_str() == name);
    let kind = super::launch::Kind::choose(has(c"VK_NV_cuda_kernel_launch"), has(c"VK_NVX_binary_import"))?;
    let needs = NEEDS.iter().filter(|n| kind == super::launch::Kind::Cuda || n.aggregate.is_some()).copied().collect();
    let required = if kind == super::launch::Kind::Cuda {
        vec![c"VK_NV_cuda_kernel_launch", c"VK_NV_shader_sm_builtins"]
    } else {
        vec![c"VK_NVX_binary_import", c"VK_NV_shader_sm_builtins"]
    };
    Ok((kind, needs, required))
}

fn chain_size(kind: vk::StructureType) -> Option<usize> {
    for need in NEEDS {
        if need.single == kind {
            return Some(need.size);
        }
    }
    ash_chain_size(kind).or_else(|| header_chain_size(kind)).or_else(|| vulkan_layer::loader_create_info_size(kind))
}

/// Aligned, stable storage for a single shallow-copied chain node. Vulkan
/// feature structures have only integer, pointer and scalar members.
struct Node(Box<[u128]>);
impl Node {
    fn zeroed(size: usize, kind: vk::StructureType) -> Self {
        assert!(size >= size_of::<vk::BaseOutStructure>());
        let mut node = Self(vec![0; size.div_ceil(size_of::<u128>())].into_boxed_slice());
        // SAFETY: aligned zeroed allocation covers a Vulkan chain header.
        unsafe { (*node.pointer()).s_type = kind };
        node
    }
    fn pointer(&mut self) -> *mut vk::BaseOutStructure<'static> {
        self.0.as_mut_ptr().cast()
    }
}

// SAFETY: callers supply valid Vulkan chains; nodes retain the header layout.
unsafe fn find(mut chain: *const c_void, kind: vk::StructureType) -> *mut vk::BaseOutStructure<'static> {
    while !chain.is_null() {
        let node = chain.cast::<vk::BaseInStructure>();
        if unsafe { (*node).s_type } == kind {
            return node.cast_mut().cast();
        }
        chain = unsafe { (*node).p_next }.cast();
    }
    ptr::null_mut()
}
unsafe fn flag(node: *mut vk::BaseOutStructure<'_>, offset: usize) -> *mut vk::Bool32 {
    // SAFETY: offsets come from offset_of of the exact structure type.
    unsafe { node.cast::<u8>().add(offset).cast() }
}

unsafe fn copied(head: *const c_void, tail: *const c_void, kind: vk::StructureType) -> Result<*mut vk::BaseOutStructure<'static>, String> {
    if !unsafe { find(tail, kind) }.is_null() {
        return Err(format!("the device create info chains a structure the network sets (sType {}) after one this build does not know", kind.as_raw()));
    }
    Ok(unsafe { find(head, kind) })
}

fn instance_requirement(api: u32) -> Result<(), String> {
    let api = if api == 0 { vk::API_VERSION_1_0 } else { api };
    let (major, minor) = (vk::api_version_major(api), vk::api_version_minor(api));
    if (major, minor) < (1, 3) {
        return Err(format!("the application's instance asks for Vulkan {major}.{minor}; the network needs an instance for Vulkan 1.3"));
    }
    Ok(())
}

unsafe fn load_instance(gipa: vk::PFN_vkGetInstanceProcAddr, instance: vk::Instance) -> Result<ash::Instance, String> {
    if unsafe { gipa(instance, c"vkGetPhysicalDeviceFeatures2".as_ptr()) }.is_none()
        && unsafe { gipa(instance, c"vkGetPhysicalDeviceFeatures2KHR".as_ptr()) }.is_none()
    {
        return Err("the device lacks vkGetPhysicalDeviceFeatures2 (or its KHR name)".into());
    }
    for name in [c"vkGetPhysicalDeviceProperties", c"vkGetPhysicalDeviceProperties2", c"vkEnumerateDeviceExtensionProperties"] {
        if unsafe { gipa(instance, name.as_ptr()) }.is_none() {
            return Err(format!("the device lacks {}", name.to_string_lossy()));
        }
    }
    // SAFETY: caller supplies the next loader's live instance; alias fallback
    // matches the C++ contract for applications using the KHR spelling.
    Ok(unsafe {
        ash::Instance::load_with(
            |name| {
                let found = gipa(instance, name.as_ptr())
                    .or_else(|| (name == c"vkGetPhysicalDeviceFeatures2").then(|| gipa(instance, c"vkGetPhysicalDeviceFeatures2KHR".as_ptr())).flatten());
                found.map_or(ptr::null(), |f| f as *const c_void)
            },
            instance,
        )
    })
}

unsafe fn supported_extensions(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Result<Vec<std::ffi::CString>, String> {
    // SAFETY: physical belongs to instance. ash handles count/fill races.
    let properties = unsafe { instance.enumerate_device_extension_properties(physical) }.map_err(|e| format!("vkEnumerateDeviceExtensionProperties: {e:?}"))?;
    properties.iter().map(|p| p.extension_name_as_c_str().map(CStr::to_owned).map_err(|e| e.to_string())).collect()
}

unsafe fn check(instance: &ash::Instance, physical: vk::PhysicalDevice, extensions: &[std::ffi::CString]) -> Result<(), String> {
    // SAFETY: physical belongs to the live borrowed instance.
    let properties = unsafe { instance.get_physical_device_properties(physical) };
    if (vk::api_version_major(properties.api_version), vk::api_version_minor(properties.api_version)) < (1, 3) {
        return Err(format!(
            "the device lacks Vulkan 1.3 (the device reports {}.{})",
            vk::api_version_major(properties.api_version),
            vk::api_version_minor(properties.api_version)
        ));
    }
    let (kind, needs, required) = launch_requirements(extensions)?;
    if kind == super::launch::Kind::Binary {
        super::kernels::for_device(std::path::Path::new(""), properties.device_id)?;
    }
    for name in required.iter().copied().chain(needs.iter().filter(|n| n.aggregate.is_none()).map(|n| n.extension)) {
        if !extensions.iter().any(|e| e.as_c_str() == name) {
            return Err(format!("the device lacks {}", name.to_string_lossy()));
        }
    }
    let mut sm = vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut sm);
    unsafe { instance.get_physical_device_properties2(physical, &mut props) };
    if sm.shader_sm_count == 0 {
        return Err("the device lacks a nonzero neural SM count".into());
    }
    let mut storage: Vec<Node> = Vec::new();
    let mut features = vk::PhysicalDeviceFeatures2::default();
    for need in &needs {
        if unsafe { find(features.p_next, need.single) }.is_null() {
            let mut node = Node::zeroed(need.size, need.single);
            let p = node.pointer();
            unsafe { (*p).p_next = features.p_next.cast() };
            features.p_next = p.cast();
            storage.push(node);
        }
    }
    // SAFETY: each unique queried feature node has the registered size/layout.
    unsafe { instance.get_physical_device_features2(physical, &mut features) };
    for (name, value) in [("shaderInt16", features.features.shader_int16), ("shaderInt64", features.features.shader_int64)] {
        if value == vk::FALSE {
            return Err(format!("the device lacks {name}"));
        }
    }
    for need in &needs {
        if unsafe { *flag(find(features.p_next, need.single), need.offset) } == vk::FALSE {
            return Err(format!("the device lacks {}", need.name));
        }
    }
    Ok(())
}

/// # Safety
/// The next loader, instance and physical device belong together and are live.
pub unsafe fn device_supported(gipa: vk::PFN_vkGetInstanceProcAddr, instance: vk::Instance, api: u32, physical: vk::PhysicalDevice) -> Result<(), String> {
    unsafe { device_launch(gipa, instance, api, physical) }.map(|_| ())
}
/// Offered launch interface after checking all of that route's requirements.
/// # Safety
/// The next loader, instance and physical device belong together and are live.
pub unsafe fn device_launch(
    gipa: vk::PFN_vkGetInstanceProcAddr,
    instance: vk::Instance,
    api: u32,
    physical: vk::PhysicalDevice,
) -> Result<super::launch::Kind, String> {
    instance_requirement(api)?;
    let instance = unsafe { load_instance(gipa, instance) }?;
    let extensions = unsafe { supported_extensions(&instance, physical) }?;
    unsafe { check(&instance, physical, &extensions) }?;
    Ok(launch_requirements(&extensions)?.0)
}

/// Owned copies of feature nodes and the extension list. The application must
/// retain the other shallow-copied pointers until vkCreateDevice returns.
pub struct DeviceExtension<'a> {
    pub info: vk::DeviceCreateInfo<'a>,
    nodes: Vec<Node>,
    names: Vec<*const std::ffi::c_char>,
    core: Box<vk::PhysicalDeviceFeatures>,
}
impl<'a> DeviceExtension<'a> {
    unsafe fn copy(input: &vk::DeviceCreateInfo<'a>, supported: &[std::ffi::CString]) -> Result<Self, String> {
        let (_, needs, required) = launch_requirements(supported)?;
        // SAFETY: the fixed native requirements use offsets of their exact Vulkan types.
        unsafe {
            Self::copy_for(
                input,
                supported,
                &needs,
                &required,
                &[offset_of!(vk::PhysicalDeviceFeatures, shader_int16), offset_of!(vk::PhysicalDeviceFeatures, shader_int64)],
            )
        }
    }

    /// Copy a valid application's create chain and enable an admitted backend's
    /// requirements. No caller-owned node is changed, including unknown tails.
    /// Physical support must be checked before this function is called.
    /// # Safety
    /// input and its shallow pointers remain valid through vkCreateDevice.
    /// Each Need's size/tag/offset must describe its exact repr(C) Vulkan type;
    /// core_bits are aligned VkBool32 offsets in PhysicalDeviceFeatures.
    pub unsafe fn copy_for(
        input: &vk::DeviceCreateInfo<'a>,
        supported: &[std::ffi::CString],
        needs: &[Need],
        extensions: &[&'static CStr],
        core_bits: &[usize],
    ) -> Result<Self, String> {
        let mut out = Self { info: *input, nodes: Vec::new(), names: Vec::new(), core: Box::default() };
        if input.enabled_extension_count != 0 {
            out.names.extend_from_slice(unsafe { std::slice::from_raw_parts(input.pp_enabled_extension_names, input.enabled_extension_count as usize) });
        }
        let bda_ext = out.names.iter().any(|&name| unsafe { CStr::from_ptr(name) } == BDA_EXT);
        let mut head: *mut vk::BaseOutStructure = ptr::null_mut();
        let mut link = &mut head as *mut *mut vk::BaseOutStructure;
        let mut source = input.p_next.cast::<vk::BaseInStructure>();
        let mut tail = ptr::null();
        while !source.is_null() {
            let kind = unsafe { (*source).s_type };
            let Some(size) = chain_size(kind) else {
                // Unknown structures and everything following stay read only.
                tail = source.cast::<c_void>();
                unsafe { *link = source.cast_mut().cast() };
                break;
            };
            let mut node = Node::zeroed(size, kind);
            let copy = node.pointer();
            // SAFETY: size describes this type; the input chain is valid and
            // the aligned allocation covers its shallow copy.
            unsafe {
                ptr::copy_nonoverlapping(source.cast::<u8>(), copy.cast::<u8>(), size);
                (*copy).p_next = ptr::null_mut();
                *link = copy;
                link = &mut (*copy).p_next;
                source = (*source).p_next;
            }
            out.nodes.push(node);
        }
        for &extension in extensions {
            out.add_extension(extension, supported);
        }
        for need in needs {
            let (kind, size, offset) = if bda_ext && need.name == "bufferDeviceAddress" {
                (
                    vk::PhysicalDeviceBufferDeviceAddressFeaturesEXT::STRUCTURE_TYPE,
                    size_of::<vk::PhysicalDeviceBufferDeviceAddressFeaturesEXT>(),
                    offset_of!(vk::PhysicalDeviceBufferDeviceAddressFeaturesEXT, buffer_device_address),
                )
            } else if let Some((aggregate, offset)) =
                need.aggregate.map(|(kind, offset)| unsafe { copied(head.cast(), tail, kind) }.map(|p| (p, offset))).transpose()?.filter(|(p, _)| !p.is_null())
            {
                // The aggregate exists in the copied prefix, so no extension
                // feature structure or extension name may be added for it.
                unsafe { *flag(aggregate, offset) = vk::TRUE };
                continue;
            } else {
                (need.single, need.size, need.offset)
            };
            let mut node = unsafe { copied(head.cast(), tail, kind) }?;
            if node.is_null() {
                let mut storage = Node::zeroed(size, kind);
                node = storage.pointer();
                unsafe { (*node).p_next = head };
                head = node;
                out.nodes.push(storage);
            }
            unsafe { *flag(node, offset) = vk::TRUE };
            if !(bda_ext && need.name == "bufferDeviceAddress") {
                out.add_extension(need.extension, supported);
            }
        }
        let f2 = unsafe { copied(head.cast(), tail, vk::PhysicalDeviceFeatures2::STRUCTURE_TYPE) }?;
        let core = if !f2.is_null() {
            unsafe { &mut (*f2.cast::<vk::PhysicalDeviceFeatures2>()).features }
        } else {
            if !input.p_enabled_features.is_null() {
                *out.core = unsafe { *input.p_enabled_features };
            }
            out.info.p_enabled_features = &*out.core;
            &mut out.core
        };
        for &offset in core_bits {
            if offset % std::mem::align_of::<vk::Bool32>() != 0
                || offset.checked_add(size_of::<vk::Bool32>()).is_none_or(|end| end > size_of::<vk::PhysicalDeviceFeatures>())
            {
                return Err("invalid core feature offset in backend contract".into());
            }
            // SAFETY: checked bounds/alignment; the caller supplies actual Bool32 fields.
            unsafe { *ptr::from_mut(core).cast::<u8>().add(offset).cast::<vk::Bool32>() = vk::TRUE };
        }
        out.info.p_next = head.cast();
        out.info.enabled_extension_count = out.names.len() as u32;
        out.info.pp_enabled_extension_names = out.names.as_ptr();
        Ok(out)
    }
    fn add_extension(&mut self, name: &'static CStr, supported: &[std::ffi::CString]) {
        if supported.iter().any(|n| n.as_c_str() == name) && !self.names.iter().any(|&p| unsafe { CStr::from_ptr(p) } == name) {
            self.names.push(name.as_ptr());
        }
    }
}

/// # Safety
/// As device_supported; all pointers in input remain valid through the result's
/// use by vkCreateDevice. The input and its chain must be a valid create info.
pub unsafe fn device_extend<'a>(
    gipa: vk::PFN_vkGetInstanceProcAddr,
    instance: vk::Instance,
    api: u32,
    physical: vk::PhysicalDevice,
    input: &vk::DeviceCreateInfo<'a>,
) -> Result<DeviceExtension<'a>, String> {
    instance_requirement(api)?;
    let instance = unsafe { load_instance(gipa, instance) }?;
    let extensions = unsafe { supported_extensions(&instance, physical) }?;
    unsafe {
        check(&instance, physical, &extensions)?;
        DeviceExtension::copy(input, &extensions)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn extensions() -> Vec<std::ffi::CString> {
        EXTENSIONS.iter().copied().chain(NEEDS.iter().map(|n| n.extension)).map(CStr::to_owned).collect()
    }

    #[test]
    fn binary_import_uses_common_features_without_the_native_glsl_requirements() {
        let extensions = vec![c"VK_NVX_binary_import".to_owned(), c"VK_NV_shader_sm_builtins".to_owned()];
        let (kind, needs, required) = launch_requirements(&extensions).unwrap();
        assert_eq!(kind, super::super::launch::Kind::Binary);
        assert!(needs.iter().all(|n| n.aggregate.is_some()));
        assert!(required.contains(&c"VK_NVX_binary_import"));
        assert!(!required.contains(&c"VK_NV_cuda_kernel_launch"));
        let mut both = extensions;
        both.push(c"VK_NV_cuda_kernel_launch".to_owned());
        let (kind, needs, _) = launch_requirements(&both).unwrap();
        assert_eq!(kind, super::super::launch::Kind::Cuda);
        assert!(needs.iter().any(|n| n.extension == c"VK_EXT_shader_float8"));
    }

    #[test]
    fn both_launch_routes_require_sm_builtins() {
        for launch in [c"VK_NV_cuda_kernel_launch", c"VK_NVX_binary_import"] {
            let (_, _, required) = launch_requirements(&[launch.to_owned()]).unwrap();
            assert!(required.contains(&c"VK_NV_shader_sm_builtins"));
        }
    }
    #[test]
    fn admission_refuses_zero_sms_before_opening_a_network() {
        use std::sync::atomic::{AtomicU32, Ordering};
        static SMS: AtomicU32 = AtomicU32::new(0);
        unsafe extern "system" fn properties(_: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceProperties) {
            unsafe {
                (*out).api_version = vk::API_VERSION_1_3;
                (*out).device_id = 0x2b80;
            }
        }
        unsafe extern "system" fn properties2(_: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceProperties2<'_>) {
            unsafe {
                (*(*out).p_next.cast::<vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV>()).shader_sm_count = SMS.load(Ordering::Relaxed);
            }
        }
        unsafe extern "system" fn features2(_: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceFeatures2<'_>) {
            unsafe {
                (*out).features.shader_int16 = vk::TRUE;
                (*out).features.shader_int64 = vk::TRUE;
                for need in NEEDS {
                    let p = find((*out).p_next, need.single);
                    if !p.is_null() {
                        *flag(p, need.offset) = vk::TRUE;
                    }
                }
            }
        }
        let instance = unsafe {
            ash::Instance::load_with(
                |n| match n.to_bytes() {
                    b"vkGetPhysicalDeviceProperties" => properties as *const () as *const _,
                    b"vkGetPhysicalDeviceProperties2" => properties2 as *const () as *const _,
                    b"vkGetPhysicalDeviceFeatures2" => features2 as *const () as *const _,
                    _ => std::ptr::null(),
                },
                vk::Instance::null(),
            )
        };
        let physical = vk::PhysicalDevice::null();
        let extensions = extensions();
        assert!(unsafe { check(&instance, physical, &extensions) }.unwrap_err().contains("nonzero neural SM count"));
        SMS.store(48, Ordering::Relaxed);
        unsafe { check(&instance, physical, &extensions) }.unwrap();
    }

    #[test]
    fn copied_node_sizes_cover_the_pinned_cpp_registry() {
        assert!(HEADER_CHAIN_SIZES.len() >= 100);
        let mut seen = std::collections::BTreeMap::new();
        for &(kind, size) in HEADER_CHAIN_SIZES {
            let kind = vk::StructureType::from_raw(kind);
            if let Some(ash_size) = ash_chain_size(kind) {
                assert_eq!(ash_size, size, "ash and pinned Khronos layout disagree for {kind:?}");
            }
            if let Some(previous) = seen.insert(kind.as_raw(), size) {
                assert_eq!(previous, size, "conflicting registry alias sizes");
            }
            assert_eq!(chain_size(kind), Some(size));
        }
        for need in NEEDS {
            assert_eq!(header_chain_size(need.single), Some(need.size), "required feature {} has the wrong pinned layout", need.name);
        }
    }

    // SAFETY: each test owns valid local chains and retains their shallow data.
    unsafe fn enabled(info: &vk::DeviceCreateInfo, kind: vk::StructureType, offset: usize) -> bool {
        let p = unsafe { find(info.p_next, kind) };
        !p.is_null() && unsafe { *flag(p, offset) } == vk::TRUE
    }

    #[test]
    fn an_empty_chain_gets_every_required_feature() {
        let input = vk::DeviceCreateInfo::default();
        let out = unsafe { DeviceExtension::copy(&input, &extensions()) }.unwrap();
        for need in NEEDS {
            assert!(unsafe { enabled(&out.info, need.single, need.offset) }, "{}", need.name);
        }
        assert_eq!(unsafe { (*out.info.p_enabled_features).shader_int16 }, vk::TRUE);
        assert_eq!(unsafe { (*out.info.p_enabled_features).shader_int64 }, vk::TRUE);
        assert!(input.p_next.is_null());
        assert!(input.p_enabled_features.is_null());
        let names: Vec<_> = out.names.iter().map(|&p| unsafe { CStr::from_ptr(p) }).collect();
        let unique: std::collections::HashSet<_> = names.iter().collect();
        assert_eq!(names.len(), unique.len(), "extension list has duplicates");
    }

    /// The sink's feature chain must survive the production Rust copier, even on a
    /// machine without NVIDIA's launch extensions (the native card rig is gated).
    #[test]
    fn the_sink_timeline_and_present_id_chain_is_copied_without_an_aggregate() {
        let mut present = vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
        let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);
        timeline.p_next = ptr::from_mut(&mut present).cast();
        let original_timeline = ptr::from_ref(&timeline).cast::<c_void>();
        let input = vk::DeviceCreateInfo::default().push_next(&mut timeline);
        let out = unsafe { DeviceExtension::copy(&input, &extensions()) }.unwrap();
        unsafe {
            let copy = find(out.info.p_next, vk::PhysicalDeviceTimelineSemaphoreFeatures::STRUCTURE_TYPE);
            let next = find(out.info.p_next, vk::PhysicalDevicePresentIdFeaturesKHR::STRUCTURE_TYPE);
            assert!(!copy.is_null() && !next.is_null());
            assert_ne!(copy.cast_const().cast::<c_void>(), original_timeline);
            assert_ne!(next.cast_const().cast::<c_void>(), ptr::from_ref(&present).cast());
            assert_eq!((*copy).p_next, next);
            assert_eq!((*copy.cast::<vk::PhysicalDeviceTimelineSemaphoreFeatures>()).timeline_semaphore, vk::TRUE);
            assert_eq!((*next.cast::<vk::PhysicalDevicePresentIdFeaturesKHR>()).present_id, vk::TRUE);
            assert!(find(out.info.p_next, vk::PhysicalDeviceVulkan12Features::STRUCTURE_TYPE).is_null());
            assert!(enabled(
                &out.info,
                vk::PhysicalDeviceBufferDeviceAddressFeatures::STRUCTURE_TYPE,
                offset_of!(vk::PhysicalDeviceBufferDeviceAddressFeatures, buffer_device_address)
            ));
        }
        assert_eq!(timeline.p_next, ptr::from_mut(&mut present).cast());
        assert_eq!(timeline.timeline_semaphore, vk::TRUE);
    }

    #[test]
    fn promoted_features_are_set_in_copies_of_the_aggregates() {
        let mut v11 = vk::PhysicalDeviceVulkan11Features::default().multiview(true);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
        let mut f2 = vk::PhysicalDeviceFeatures2::default().features(vk::PhysicalDeviceFeatures::default().geometry_shader(true));
        let input = vk::DeviceCreateInfo::default().push_next(&mut v11).push_next(&mut v12).push_next(&mut v13).push_next(&mut f2);
        let out = unsafe { DeviceExtension::copy(&input, &extensions()) }.unwrap();
        for need in NEEDS {
            if let Some((kind, offset)) = need.aggregate {
                assert!(unsafe { enabled(&out.info, kind, offset) }, "{}", need.name);
                assert!(unsafe { find(out.info.p_next, need.single) }.is_null(), "duplicate promoted feature {}", need.name);
            }
        }
        assert!(out.info.p_enabled_features.is_null());
        let core = unsafe { &(*find(out.info.p_next, vk::PhysicalDeviceFeatures2::STRUCTURE_TYPE).cast::<vk::PhysicalDeviceFeatures2>()).features };
        assert_eq!(core.geometry_shader, vk::TRUE);
        assert_eq!(core.shader_int16, vk::TRUE);
        assert_eq!(core.shader_int64, vk::TRUE);
        drop(out);
        assert_eq!(v11.storage_buffer16_bit_access, vk::FALSE);
        assert_eq!(v12.buffer_device_address, vk::FALSE);
        assert_eq!(v13.synchronization2, vk::FALSE);
        assert_eq!(f2.features.shader_int64, vk::FALSE);
    }

    #[test]
    fn ext_buffer_addresses_exclude_the_core_and_khr_feature() {
        let names = [BDA_EXT.as_ptr()];
        let input = vk::DeviceCreateInfo::default().enabled_extension_names(&names);
        let out = unsafe { DeviceExtension::copy(&input, &extensions()) }.unwrap();
        assert!(unsafe {
            enabled(
                &out.info,
                vk::PhysicalDeviceBufferDeviceAddressFeaturesEXT::STRUCTURE_TYPE,
                offset_of!(vk::PhysicalDeviceBufferDeviceAddressFeaturesEXT, buffer_device_address),
            )
        });
        assert!(unsafe { find(out.info.p_next, vk::PhysicalDeviceBufferDeviceAddressFeatures::STRUCTURE_TYPE) }.is_null());
        assert!(!out.names.iter().any(|&p| unsafe { CStr::from_ptr(p) } == c"VK_KHR_buffer_device_address"));
    }

    #[test]
    fn unknown_tail_is_retained_without_mutation() {
        let unknown = vk::BaseInStructure { s_type: vk::StructureType::from_raw(2_000_000_000), ..Default::default() };
        let input = vk::DeviceCreateInfo { p_next: ptr::from_ref(&unknown).cast(), ..Default::default() };
        let out = unsafe { DeviceExtension::copy(&input, &extensions()) }.unwrap();
        assert_eq!(unsafe { find(out.info.p_next, unknown.s_type) }.cast_const().cast::<c_void>(), input.p_next);
        assert!(unknown.p_next.is_null());
    }

    #[test]
    fn a_required_feature_after_an_unknown_node_is_refused() {
        let feature = vk::PhysicalDeviceVulkan12Features::default();
        let unknown = vk::BaseInStructure { s_type: vk::StructureType::from_raw(2_000_000_000), p_next: ptr::from_ref(&feature).cast(), ..Default::default() };
        let input = vk::DeviceCreateInfo { p_next: ptr::from_ref(&unknown).cast(), ..Default::default() };
        let err = unsafe { DeviceExtension::copy(&input, &extensions()) }.err().expect("must refuse a read-only required flag");
        assert!(err.contains("after one this build does not know"));
        assert_eq!(feature.buffer_device_address, vk::FALSE);
    }

    #[test]
    fn application_features_and_extension_names_survive_moving_the_owner() {
        let core = vk::PhysicalDeviceFeatures::default().tessellation_shader(true);
        let names = [c"VK_APP_example".as_ptr()];
        let input = vk::DeviceCreateInfo::default().enabled_features(&core).enabled_extension_names(&names);
        let out = unsafe { DeviceExtension::copy(&input, &extensions()) }.unwrap();
        let moved = Box::new(out);
        assert_eq!(unsafe { (*moved.info.p_enabled_features).tessellation_shader }, vk::TRUE);
        assert_eq!(unsafe { CStr::from_ptr(*moved.info.pp_enabled_extension_names) }, c"VK_APP_example");
        assert_eq!(core.shader_int16, vk::FALSE);
    }

    #[test]
    fn known_unrelated_nodes_are_copied_with_their_payloads() {
        let mut private = vk::DevicePrivateDataCreateInfo::default().private_data_slot_request_count(7);
        let original = ptr::from_ref(&private);
        let input = vk::DeviceCreateInfo::default().push_next(&mut private);
        let out = unsafe { DeviceExtension::copy(&input, &extensions()) }.unwrap();
        let copy = unsafe { find(out.info.p_next, vk::DevicePrivateDataCreateInfo::STRUCTURE_TYPE) }.cast::<vk::DevicePrivateDataCreateInfo>();
        assert_ne!(copy.cast_const(), original);
        assert_eq!(unsafe { (*copy).private_data_slot_request_count }, 7);
        drop(out);
        assert!(private.p_next.is_null());
        assert_eq!(private.private_data_slot_request_count, 7);
    }

    #[test]
    fn old_instance_versions_are_refused_before_querying_the_driver() {
        for api in [0, vk::API_VERSION_1_0, vk::API_VERSION_1_1, vk::API_VERSION_1_2] {
            assert!(instance_requirement(api).unwrap_err().contains("needs an instance for Vulkan 1.3"));
        }
        assert!(instance_requirement(vk::API_VERSION_1_3).is_ok());
        assert!(instance_requirement(vk::make_api_version(0, 2, 0, 0)).is_ok());
    }
}
