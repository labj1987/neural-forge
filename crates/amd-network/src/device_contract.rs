//! AMD requirements at the same borrowed-device border as the native network.
//! The established chain copier owns edits; game/loader nodes stay read-only.
use crate::{
    device::{Features, Support, REQUIRED_EXTENSIONS},
    features::PhysicalDeviceShaderFloat8FeaturesEXT,
};
use ash::vk::{self, TaggedStructure};
use neural_forge_network::device_contract::{DeviceExtension, Need};
use std::{
    ffi::{CStr, CString},
    mem::{offset_of, size_of},
};

macro_rules! promoted {
    ($name:literal, $field:ident, $aggregate:ident, $single:ident, $ext:literal) => {
        Need {
            name: $name,
            aggregate: Some((vk::$aggregate::STRUCTURE_TYPE, offset_of!(vk::$aggregate, $field))),
            single: vk::$single::STRUCTURE_TYPE,
            size: size_of::<vk::$single>(),
            offset: offset_of!(vk::$single, $field),
            extension: $ext,
        }
    };
}
macro_rules! feature {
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
    promoted!("variablePointers", variable_pointers, PhysicalDeviceVulkan11Features, PhysicalDeviceVariablePointersFeatures, c"VK_KHR_variable_pointers"),
    promoted!(
        "variablePointersStorageBuffer",
        variable_pointers_storage_buffer,
        PhysicalDeviceVulkan11Features,
        PhysicalDeviceVariablePointersFeatures,
        c"VK_KHR_variable_pointers"
    ),
    promoted!("storageBuffer8BitAccess", storage_buffer8_bit_access, PhysicalDeviceVulkan12Features, PhysicalDevice8BitStorageFeatures, c"VK_KHR_8bit_storage"),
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
    promoted!(
        "subgroupSizeControl",
        subgroup_size_control,
        PhysicalDeviceVulkan13Features,
        PhysicalDeviceSubgroupSizeControlFeatures,
        c"VK_EXT_subgroup_size_control"
    ),
    promoted!("synchronization2", synchronization2, PhysicalDeviceVulkan13Features, PhysicalDeviceSynchronization2Features, c"VK_KHR_synchronization2"),
    feature!("cooperativeMatrix", cooperative_matrix, vk::PhysicalDeviceCooperativeMatrixFeaturesKHR, c"VK_KHR_cooperative_matrix"),
    feature!("shaderFloat8", shader_float8, PhysicalDeviceShaderFloat8FeaturesEXT, c"VK_EXT_shader_float8"),
    feature!("shaderFloat8CooperativeMatrix", shader_float8_cooperative_matrix, PhysicalDeviceShaderFloat8FeaturesEXT, c"VK_EXT_shader_float8"),
    feature!(
        "workgroupMemoryExplicitLayout",
        workgroup_memory_explicit_layout,
        vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR,
        c"VK_KHR_workgroup_memory_explicit_layout"
    ),
    feature!(
        "workgroupMemoryExplicitLayout8BitAccess",
        workgroup_memory_explicit_layout8_bit_access,
        vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR,
        c"VK_KHR_workgroup_memory_explicit_layout"
    ),
    feature!(
        "workgroupMemoryExplicitLayout16BitAccess",
        workgroup_memory_explicit_layout16_bit_access,
        vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR,
        c"VK_KHR_workgroup_memory_explicit_layout"
    ),
];
const CORE: &[usize] = &[
    offset_of!(vk::PhysicalDeviceFeatures, shader_int16),
    offset_of!(vk::PhysicalDeviceFeatures, shader_storage_image_extended_formats),
    offset_of!(vk::PhysicalDeviceFeatures, shader_storage_image_write_without_format),
];

pub struct Request<'a> {
    pub extension: DeviceExtension<'a>,
    /// Required bits actually set by extension, plus optional pipeline robustness
    /// from the caller. Move into the runtime only after successful vkCreateDevice.
    pub enabled: Features,
}

/// # Safety
/// Entry/instance/physical are matching next-loader handles. Input is a valid
/// create info and all its shallow pointers outlive the returned request's use.
pub unsafe fn extend<'a>(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    input: &vk::DeviceCreateInfo<'a>,
) -> Result<Request<'a>, String> {
    // SAFETY: the caller's matching live next-loader tuple; query creates no device.
    unsafe { Support::query(entry, instance, physical) }?;
    // SAFETY: query on the same live physical device.
    let extensions = unsafe { instance.enumerate_device_extension_properties(physical) }.map_err(|e| e.to_string())?;
    let names: Vec<CString> =
        extensions.iter().map(|e| e.extension_name_as_c_str().map(CStr::to_owned).map_err(|e| e.to_string())).collect::<Result<_, _>>()?;
    // SAFETY: requirements use offset_of/size_of for their exact repr(C) types.
    let extension = unsafe { DeviceExtension::copy_for(input, &names, NEEDS, REQUIRED_EXTENSIONS, CORE) }?;
    let mut enabled = Features::required();
    let mut node = input.p_next.cast::<vk::BaseInStructure>();
    while !node.is_null() {
        // SAFETY: caller supplies the valid read-only application chain.
        if unsafe { (*node).s_type } == vk::PhysicalDevicePipelineRobustnessFeaturesEXT::STRUCTURE_TYPE {
            enabled.robustness.pipeline_robustness = unsafe { (*node.cast::<vk::PhysicalDevicePipelineRobustnessFeaturesEXT>()).pipeline_robustness };
        }
        node = unsafe { (*node).p_next };
    }
    Ok(Request { extension, enabled })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn amd_contract_reuses_app_aggregates_preserves_bits_and_adds_no_nvidia_requirement() {
        let mut app12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
        let mut app13 = vk::PhysicalDeviceVulkan13Features::default();
        let app = vk::DeviceCreateInfo::default().push_next(&mut app12).push_next(&mut app13);
        let names: Vec<CString> = REQUIRED_EXTENSIONS.iter().map(|name| (*name).to_owned()).collect();
        // SAFETY: test chains are live, requirements are the product's exact offsets.
        let request = unsafe { DeviceExtension::copy_for(&app, &names, NEEDS, REQUIRED_EXTENSIONS, CORE) }.unwrap();
        let mut node = request.info.p_next.cast::<vk::BaseInStructure>();
        let mut tags = Vec::new();
        while !node.is_null() {
            // SAFETY: request owns the entire copied chain.
            unsafe {
                tags.push((*node).s_type);
                if (*node).s_type == vk::PhysicalDeviceVulkan12Features::STRUCTURE_TYPE {
                    let v12 = &*node.cast::<vk::PhysicalDeviceVulkan12Features>();
                    assert_eq!((v12.timeline_semaphore, v12.shader_float16), (vk::TRUE, vk::TRUE));
                }
                node = (*node).p_next;
            }
        }
        assert!(!tags.contains(&vk::PhysicalDevice8BitStorageFeatures::STRUCTURE_TYPE));
        assert!(!tags.contains(&neural_forge_network::features::PhysicalDeviceCooperativeMatrix2FeaturesNV::STRUCTURE_TYPE));
        // SAFETY: request owns core feature storage and extension names.
        unsafe {
            assert_eq!((*request.info.p_enabled_features).shader_storage_image_write_without_format, vk::TRUE);
            let extensions = std::slice::from_raw_parts(request.info.pp_enabled_extension_names, request.info.enabled_extension_count as usize);
            assert!(extensions.iter().all(|&p| !CStr::from_ptr(p).to_bytes().starts_with(b"VK_NV")));
        }
        drop(request);
        assert_eq!(app12.shader_float16, vk::FALSE);
        assert_eq!(app13.synchronization2, vk::FALSE);
    }
}
