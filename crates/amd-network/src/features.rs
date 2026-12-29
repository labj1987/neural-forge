//! Reuse the canonical Khronos float8 ABI from the Rust native network.
//! Its header comparison passed before native C headers were retired.
pub use neural_forge_network::features::PhysicalDeviceShaderFloat8FeaturesEXT;

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};
    #[test]
    fn float8_abi() {
        assert_eq!(size_of::<PhysicalDeviceShaderFloat8FeaturesEXT>(), 24);
        assert_eq!(align_of::<PhysicalDeviceShaderFloat8FeaturesEXT>(), 8);
        assert_eq!(offset_of!(PhysicalDeviceShaderFloat8FeaturesEXT, p_next), 8);
        assert_eq!(offset_of!(PhysicalDeviceShaderFloat8FeaturesEXT, shader_float8), 16);
        assert_eq!(offset_of!(PhysicalDeviceShaderFloat8FeaturesEXT, shader_float8_cooperative_matrix), 20);
    }
}
