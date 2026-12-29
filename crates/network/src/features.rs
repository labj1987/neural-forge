//! Feature structures newer than ash 0.38's registry snapshot.
//!
//! Transcribed from the pinned Khronos Vulkan-Headers (MIT), not a second
//! Vulkan binding. Header ABI comparison passed before native headers were retired;
//! the fixed x86_64 ABI assertions below remain compiler-independent.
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
}
