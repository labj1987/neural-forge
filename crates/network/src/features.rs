//! Feature structures newer than ash 0.38's registry snapshot.
//!
//! Transcribed from the pinned Khronos Vulkan-Headers (MIT), not a second
//! Vulkan binding. Keep the ABI test against those headers until their removal.
use ash::vk;
use std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PhysicalDeviceCooperativeMatrix2FeaturesNV {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub cooperative_matrix_workgroup_scope: vk::Bool32,
    pub cooperative_matrix_flexible_dimensions: vk::Bool32,
    pub cooperative_matrix_reductions: vk::Bool32,
    pub cooperative_matrix_conversions: vk::Bool32,
    pub cooperative_matrix_per_element_operations: vk::Bool32,
    pub cooperative_matrix_tensor_addressing: vk::Bool32,
    pub cooperative_matrix_block_loads: vk::Bool32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PhysicalDeviceShaderFloat8FeaturesEXT {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub shader_float8: vk::Bool32,
    pub shader_float8_cooperative_matrix: vk::Bool32,
}

macro_rules! feature_type {
    ($ty:ident, $stype:expr, $($field:ident),+) => {
        impl Default for $ty {
            fn default() -> Self {
                Self { s_type: <Self as vk::TaggedStructure>::STRUCTURE_TYPE, p_next: std::ptr::null_mut(), $($field: vk::FALSE),+ }
            }
        }
        // SAFETY: repr(C), sType/pNext header and discriminant match Khronos.
        unsafe impl vk::TaggedStructure for $ty {
            const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw($stype);
        }
        // SAFETY: the registry permits this feature structure in both chains.
        unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for $ty {}
        unsafe impl vk::ExtendsDeviceCreateInfo for $ty {}
    };
}
feature_type!(
    PhysicalDeviceCooperativeMatrix2FeaturesNV,
    1_000_593_000,
    cooperative_matrix_workgroup_scope,
    cooperative_matrix_flexible_dimensions,
    cooperative_matrix_reductions,
    cooperative_matrix_conversions,
    cooperative_matrix_per_element_operations,
    cooperative_matrix_tensor_addressing,
    cooperative_matrix_block_loads
);
feature_type!(PhysicalDeviceShaderFloat8FeaturesEXT, 1_000_567_000, shader_float8, shader_float8_cooperative_matrix);

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn layout_is_the_x86_64_vulkan_abi() {
        assert_eq!(size_of::<PhysicalDeviceCooperativeMatrix2FeaturesNV>(), 48);
        assert_eq!(align_of::<PhysicalDeviceCooperativeMatrix2FeaturesNV>(), 8);
        assert_eq!(offset_of!(PhysicalDeviceCooperativeMatrix2FeaturesNV, p_next), 8);
        assert_eq!(offset_of!(PhysicalDeviceCooperativeMatrix2FeaturesNV, cooperative_matrix_workgroup_scope), 16);
        assert_eq!(offset_of!(PhysicalDeviceCooperativeMatrix2FeaturesNV, cooperative_matrix_block_loads), 40);
        assert_eq!(size_of::<PhysicalDeviceShaderFloat8FeaturesEXT>(), 24);
        assert_eq!(align_of::<PhysicalDeviceShaderFloat8FeaturesEXT>(), 8);
        assert_eq!(offset_of!(PhysicalDeviceShaderFloat8FeaturesEXT, shader_float8), 16);
        assert_eq!(offset_of!(PhysicalDeviceShaderFloat8FeaturesEXT, shader_float8_cooperative_matrix), 20);
    }

    /// One-time migration evidence, explicitly run while the pinned C headers
    /// exist. Ordinary Rust builds/tests never need a C compiler or the headers.
    #[test]
    #[ignore = "migration ABI proof requires the pinned Khronos headers and a C compiler"]
    fn layout_matches_khronos_headers() {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let headers = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/native/Vulkan-Headers/include");
        let mut cc = Command::new("cc")
            .args(["-std=c11", "-x", "c", "-fsyntax-only", "-I"])
            .arg(headers)
            .arg("-")
            .stdin(Stdio::piped())
            .spawn()
            .expect("C compiler for the one-time Khronos ABI comparison");
        let mut input = cc.stdin.take().unwrap();
        writeln!(input, "#include <stddef.h>\n#include <vulkan/vulkan_core.h>\n#include <vulkan/vk_layer.h>").unwrap();
        for (name, kind) in [
            ("VkLayerDeviceCreateInfo", vk::StructureType::LOADER_DEVICE_CREATE_INFO),
            ("VkLayerInstanceCreateInfo", vk::StructureType::LOADER_INSTANCE_CREATE_INFO),
        ] {
            writeln!(input, "_Static_assert(sizeof({name}) == {}, \"loader node size\");", vulkan_layer::loader_create_info_size(kind).unwrap()).unwrap();
        }
        macro_rules! check {
            ($ty:ident, $c:literal, $($field:ident => $cf:literal),+) => {{
                writeln!(input, "_Static_assert(sizeof({}) == {}, \"size\");", $c, size_of::<$ty>()).unwrap();
                writeln!(input, "_Static_assert(_Alignof({}) == {}, \"align\");", $c, align_of::<$ty>()).unwrap();
                $(writeln!(input, "_Static_assert(offsetof({}, {}) == {}, \"offset\");", $c, $cf, offset_of!($ty, $field)).unwrap();)+
            }};
        }
        check!(PhysicalDeviceCooperativeMatrix2FeaturesNV, "VkPhysicalDeviceCooperativeMatrix2FeaturesNV",
            s_type => "sType", p_next => "pNext",
            cooperative_matrix_workgroup_scope => "cooperativeMatrixWorkgroupScope",
            cooperative_matrix_flexible_dimensions => "cooperativeMatrixFlexibleDimensions",
            cooperative_matrix_reductions => "cooperativeMatrixReductions",
            cooperative_matrix_conversions => "cooperativeMatrixConversions",
            cooperative_matrix_per_element_operations => "cooperativeMatrixPerElementOperations",
            cooperative_matrix_tensor_addressing => "cooperativeMatrixTensorAddressing",
            cooperative_matrix_block_loads => "cooperativeMatrixBlockLoads");
        check!(PhysicalDeviceShaderFloat8FeaturesEXT, "VkPhysicalDeviceShaderFloat8FeaturesEXT",
            s_type => "sType", p_next => "pNext", shader_float8 => "shaderFloat8",
            shader_float8_cooperative_matrix => "shaderFloat8CooperativeMatrix");
        writeln!(
            input,
            "_Static_assert(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV == {}, \"sType\");",
            PhysicalDeviceCooperativeMatrix2FeaturesNV::default().s_type.as_raw()
        )
        .unwrap();
        writeln!(
            input,
            "_Static_assert(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT == {}, \"sType\");",
            PhysicalDeviceShaderFloat8FeaturesEXT::default().s_type.as_raw()
        )
        .unwrap();
        drop(input);
        assert!(cc.wait().unwrap().success(), "Rust layout differs from Khronos headers");
    }
}
