//! The original OpenDLSS-NR tensor shader catalogue (MIT; LICENSE-MIT).
//! Pinned-glslang outputs are committed and validated by check-shaders; normal
//! Rust builds embed them without a compiler, headers, or a C++ asset loader.
pub const NATIVE_TENSOR_SHADERS: &[(&str, &[u8])] = &[
    ("fused_block32", include_bytes!("../shaders/fused_block32.spv")),
    ("gemm_f16", include_bytes!("../shaders/gemm_f16.spv")),
    ("gemm_fp8", include_bytes!("../shaders/gemm_fp8.spv")),
    ("gemm_mlp", include_bytes!("../shaders/gemm_mlp.spv")),
    ("gemm_reduce", include_bytes!("../shaders/gemm_reduce.spv")),
    ("global_attention", include_bytes!("../shaders/global_attention.spv")),
    ("global_attend", include_bytes!("../shaders/global_attend.spv")),
    ("global_normalize", include_bytes!("../shaders/global_normalize.spv")),
    ("ops", include_bytes!("../shaders/ops.spv")),
    ("preprocess", include_bytes!("../shaders/preprocess.spv")),
    ("qkv_attention", include_bytes!("../shaders/qkv_attention.spv")),
    ("window_attend", include_bytes!("../shaders/window_attend.spv")),
    ("window_normalize", include_bytes!("../shaders/window_normalize.spv")),
];

pub fn native_tensor(name: &str) -> Option<&'static [u8]> {
    NATIVE_TENSOR_SHADERS.iter().find(|(key, _)| *key == name).map(|(_, bytes)| *bytes)
}
