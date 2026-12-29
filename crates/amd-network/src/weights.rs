//! Load-time byte permutations from DLSSNR-AMD's tinlayout.hpp/nr_graph.cpp.
//! MIT, Copyright (c) 2026 mochizuki0323. No weights are embedded.

fn matrix(source: &[u8], rows: usize, columns: usize, row_alignment: usize, column_alignment: usize) -> Result<&[u8], String> {
    if rows == 0 || columns == 0 || !rows.is_multiple_of(row_alignment) || !columns.is_multiple_of(column_alignment) {
        return Err("AMD weight matrix has incompatible fragment dimensions".into());
    }
    let size = rows.checked_mul(columns).ok_or("AMD weight matrix size overflow")?;
    source.get(..size).ok_or("AMD weight matrix is truncated".into())
}

/// The reference composition f_to_e4m3(e4m3_to_f(byte)), including its signed
/// zero tie and canonical NaN. Applied only where the original host requantizes.
pub fn requantize(source: &mut [u8]) {
    for code in source {
        *code = match *code {
            0 => 0x80,
            0xff => 0x7f,
            other => other,
        };
    }
}

/// Canonical [rows][columns] -> 16x16 fragments, preserving every code.
pub fn tile_blocked(source: &[u8], rows: usize, columns: usize) -> Result<Vec<u8>, String> {
    let source = matrix(source, rows, columns, 16, 16)?;
    let mut output = vec![0; source.len()];
    let ktiles = columns / 16;
    for row in 0..rows {
        for k in 0..ktiles {
            let to = ((row / 16) * ktiles + k) * 256 + (row % 16) * 16;
            let from = row * columns + k * 16;
            output[to..to + 16].copy_from_slice(&source[from..from + 16]);
        }
    }
    Ok(output)
}

/// Pair adjacent output-channel fragments (shader manifest weight_layout 3).
/// Input is tile_blocked, not the source's canonical matrix.
pub fn n_pair(source: &[u8], rows: usize, columns: usize) -> Result<Vec<u8>, String> {
    let source = matrix(source, rows, columns, 32, 16)?;
    let mut output = vec![0; source.len()];
    for n in (0..rows / 16).step_by(2) {
        for k in 0..columns / 16 {
            for lane in 0..32 {
                for j in 0..2 {
                    let from = ((n + j) * (columns / 16) + k) * 256 + (lane % 16) * 16 + (lane / 16) * 8;
                    let to = ((n / 2) * (columns / 16) + k) * 512 + lane * 16 + j * 8;
                    output[to..to + 8].copy_from_slice(&source[from..from + 8]);
                }
            }
        }
    }
    Ok(output)
}

/// Swin positional bias C-fragment order -> [head][query][key]. FP16 payloads
/// stay unchanged; the graph widens/bakes them according to math_profile later.
pub fn bias_order(source: &[u8], heads: usize) -> Result<Vec<u8>, String> {
    let bytes = heads.checked_mul(8192).ok_or("AMD bias size overflow")?;
    let source = source.get(..bytes).ok_or("AMD position bias is truncated")?;
    let mut out = vec![0; bytes];
    for h in 0..heads {
        for i in 0..64 {
            for j in 0..64 {
                let lane = 4 * ((i % 16) % 8) + ((j % 16) % 8) / 2;
                let sl = (j % 2) | (((i % 16) / 8) << 1) | (((j % 16) / 8) << 2);
                let from = h * 8192 + ((4 * (i / 16) + j / 16) * 256 + lane * 8 + sl) * 2;
                let to = h * 8192 + (i * 64 + j) * 2;
                out[to..to + 2].copy_from_slice(&source[from..from + 2]);
            }
        }
    }
    Ok(out)
}

/// Fused pre-block lift's FP16 MMA operand -> canonical [32][16].
pub fn input_lift(source: &[u8]) -> Result<Vec<u8>, String> {
    if source.len() != 1024 {
        return Err("AMD native input lift must contain 1024 bytes".into());
    }
    let mut output = vec![0; 1024];
    for ch in 0..32 {
        for k in 0..16 {
            let from = ((ch / 16) * 256 + 32 * (ch % 8) + 8 * ((k % 8) / 2) + 4 * ((ch / 8) % 2) + k % 2 + 2 * (k / 8)) * 2;
            let to = (ch * 16 + k) * 2;
            output[to..to + 2].copy_from_slice(&source[from..from + 2]);
        }
    }
    Ok(output)
}

/// ViT QKV's alternating 1024-byte records -> canonical [3072][1024].
/// The 128-byte header is deliberately skipped, as in the original host.
pub fn vit_qkv(source: &[u8]) -> Result<Vec<u8>, String> {
    let source = source.get(..128 + 3072 * 1024).ok_or("AMD ViT QKV record is truncated")?;
    let mut output = vec![0; 3072 * 1024];
    for which in 0..3 {
        for row in 0..1024 {
            for k in 0..1024 {
                let b = (k & 1)
                    | ((k >> 1 & 1) << 4)
                    | ((k >> 2 & 1) << 5)
                    | ((k >> 3 & 1) << 1)
                    | ((k >> 4 & 1) << 2)
                    | ((row & 1) << 6)
                    | ((row >> 1 & 1) << 7)
                    | ((row >> 2 & 1) << 8)
                    | ((row >> 3 & 1) << 3)
                    | ((row >> 4 & 1) << 9);
                let tile = (row >> 5) | ((k >> 5) << 5);
                output[(which * 1024 + row) * 1024 + k] = source[128 + (3 * tile + which) * 1024 + b];
            }
        }
    }
    Ok(output)
}

/// Split-Swin FFWD's grouped A/Q0/Q2 records -> canonical matrices.
/// Their tile and N-pair transformations are separate, as in the graph.
pub fn ffwd(source: &[u8]) -> Result<[Vec<u8>; 3], String> {
    let source = source.get(..524288).ok_or("AMD split-Swin FFWD record is truncated")?;
    let mut a = vec![0; 8 * 64 * 512];
    let mut q0 = vec![0; 8 * 256 * 64];
    let mut q2 = vec![0; 8 * 64 * 256];
    for g in 0..8 {
        for row in 0..64 {
            for k in 0..512 {
                let from = (k & 1)
                    | ((k >> 1 & 1) << 4)
                    | ((k >> 2 & 1) << 5)
                    | ((k >> 3 & 1) << 1)
                    | ((k >> 4 & 1) << 2)
                    | ((k >> 5 & 1) << 14)
                    | ((k >> 6 & 1) << 15)
                    | ((k >> 7 & 1) << 16)
                    | ((k >> 8 & 1) << 17)
                    | ((row & 1) << 3)
                    | ((row >> 1 & 1) << 6)
                    | ((row >> 2 & 1) << 7)
                    | ((row >> 3 & 1) << 8)
                    | ((row >> 4 & 1) << 9)
                    | ((row >> 5 & 1) << 10)
                    | ((g & 1) << 11)
                    | ((g >> 1 & 1) << 12)
                    | ((g >> 2 & 1) << 13);
                a[(g * 64 + row) * 512 + k] = source[from];
            }
        }
        for j in 0..256 {
            for row in 0..64 {
                let from = ((row & 1) << 1)
                    | (row >> 1 & 1)
                    | ((row >> 2 & 1) << 4)
                    | ((row >> 3 & 1) << 5)
                    | ((row >> 4 & 1) << 2)
                    | ((row >> 5 & 1) << 13)
                    | ((j & 1) << 6)
                    | ((j >> 1 & 1) << 3)
                    | ((j >> 2 & 1) << 9)
                    | ((j >> 3 & 1) << 7)
                    | ((j >> 4 & 1) << 8)
                    | ((j >> 5 & 1) << 10)
                    | ((j >> 6 & 1) << 11)
                    | ((j >> 7 & 1) << 12);
                q0[(g * 256 + j) * 64 + row] = source[262144 + g * 16384 + from];
            }
            for n in 0..64 {
                let from = (j & 1)
                    | ((j >> 1 & 1) << 1)
                    | ((j >> 2 & 1) << 2)
                    | ((j >> 3 & 1) << 4)
                    | ((j >> 4 & 1) << 5)
                    | ((j >> 5 & 1) << 11)
                    | ((j >> 6 & 1) << 12)
                    | ((j >> 7 & 1) << 13)
                    | ((n & 1) << 6)
                    | ((n >> 1 & 1) << 7)
                    | ((n >> 2 & 1) << 8)
                    | ((n >> 3 & 1) << 3)
                    | ((n >> 4 & 1) << 9)
                    | ((n >> 5 & 1) << 10);
                q2[(g * 64 + n) * 256 + j] = source[393216 + g * 16384 + from];
            }
        }
    }
    Ok([a, q0, q2])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_dimensions_and_truncation_are_errors() {
        assert!(tile_blocked(&[0; 512], 15, 32).is_err());
        assert!(tile_blocked(&[0; 512], usize::MAX - 15, 32).is_err());
        assert!(n_pair(&[0; 512], 16, 32).is_err());
        assert!(n_pair(&[0; 1023], 32, 32).is_err());
        assert!(input_lift(&[0; 1023]).is_err());
        assert!(bias_order(&[0; 8191], 1).is_err());
        assert!(vit_qkv(&[0; 128]).is_err());
        assert!(ffwd(&[0; 1024]).is_err());
    }
}
