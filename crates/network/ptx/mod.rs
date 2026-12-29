//! Native runtime catalogue: only the shipped graph variants.
mod frame;
mod gemm_n32;
mod ops;

pub fn kernels() -> Vec<(String, String)> {
    let mut kernels: Vec<_> =
        neural_forge_ptx::kernels().into_iter().filter(|k| needed(&k.stem)).map(|kernel| (kernel.stem.clone(), kernel.generate())).collect();
    for mode in [2, 4] {
        kernels.push(ops::generate(mode));
    }
    kernels.push(frame::generate_before());
    kernels.push(neural_forge_ptx::mlp_e4m3::generate(64, 3, 1, 1, None, 256, 64));
    kernels.push(gemm_n32::generate(64, 8, None, 3, 1, false));
    kernels
}

fn needed(stem: &str) -> bool {
    if let Some(rest) = stem.strip_prefix("gemm2_e4m3_K") {
        return matches!(
            rest,
            "32_f4"
                | "64_f4"
                | "64_f5"
                | "64_f13"
                | "128_f4"
                | "128_f5"
                | "128_f8"
                | "128_f13"
                | "256_f4"
                | "256_f5"
                | "256_f8"
                | "256_f13"
                | "512_f4"
                | "512_f5"
                | "512_f8"
                | "512_f13"
        );
    }
    if matches!(stem, "gemmv_e4m3_K4096_f5_s1_m96" | "gemmv_e4m3_K1024_f8_s1_m96" | "gemmv_e4m3_K1024_f5_s1_m96") {
        return false;
    }
    if stem.starts_with("ffn_") {
        return !stem.starts_with("ffn_e4m3_C256") || stem == "ffn_e4m3_C256_R4";
    }
    if stem.starts_with("mlp_") {
        return stem == "mlp_e4m3_K256";
    }
    if stem.starts_with("gemmt_") {
        return stem == "gemmt_e4m3_K1024_f0_p8_s4";
    }
    if stem.starts_with("reduce_") {
        return stem == "reduce_e4m3_s4_f8";
    }
    // ViT row tiles and resident/streamed attention cover the supported smaller fields too.
    stem.starts_with("gemmv_") || stem.starts_with("global_") || stem.starts_with("block32_") || stem.starts_with("qkv_")
}
