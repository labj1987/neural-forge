//! CPU-only byte comparison of the load-time transforms with upstream C++.
use neural_forge_amd_network::weights;
use std::process::{Command, ExitCode};

fn fixture(count: usize) -> Vec<u8> {
    (0..count).map(|i| ((i * 73) ^ (i >> 3) ^ (i >> 11)) as u8).collect()
}

fn run() -> Result<(), String> {
    let oracle = std::env::args_os().nth(1).ok_or("supply the CPU-only weight-oracle executable")?;
    let reference = Command::new(oracle).output().map_err(|e| e.to_string())?;
    if !reference.status.success() {
        return Err(String::from_utf8_lossy(&reference.stderr).into_owned());
    }
    let mut rust: Vec<_> = (0..=255).collect();
    weights::requantize(&mut rust);
    for (n, k) in [(32, 32), (128, 32), (32, 128), (96, 32), (1536, 512), (3072, 1024), (4096, 1024)] {
        let tiled = weights::tile_blocked(&fixture(n * k), n, k)?;
        rust.extend(&tiled);
        rust.extend(weights::n_pair(&tiled, n, k)?);
    }
    for heads in [1, 4, 16] {
        let input: Vec<_> = (0..heads * 4096).flat_map(|i| ((i % 0x7c00) as u16).to_le_bytes()).collect();
        rust.extend(weights::bias_order(&input, heads)?);
    }
    rust.extend(weights::input_lift(&fixture(1024))?);
    rust.extend(weights::vit_qkv(&fixture(128 + 3072 * 1024))?);
    for matrix in weights::ffwd(&fixture(524288))? {
        rust.extend(matrix);
    }
    if rust != reference.stdout {
        let offset = rust.iter().zip(&reference.stdout).position(|(a, b)| a != b);
        return Err(format!("AMD weight transforms differ, first mismatch {offset:?}; lengths {}/{}", rust.len(), reference.stdout.len()));
    }
    println!("{} transformed bytes identical to upstream C++; no DLL, model, or GPU used", rust.len());
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
