//! Explicit-path, CPU-only model preparation for the card comparison folder.
use std::path::PathBuf;
fn main() -> Result<(), String> {
    let started = std::time::Instant::now();
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: prepare NVNGX_DLSSNR_DLL OUTPUT_DIR MAX_PACK_MIB".into());
    }
    let limit = args[2]
        .to_str()
        .and_then(|s| s.parse::<usize>().ok())
        .and_then(|n| n.checked_mul(1 << 20))
        .filter(|&n| n > 0)
        .ok_or("MAX_PACK_MIB must be a positive integer")?;
    for model in neural_forge_amd_network::preparation::prepare_dll(&PathBuf::from(&args[0]), &PathBuf::from(&args[1]), limit)? {
        println!("{}\t{}\t{}\t{}", model.model.name(), model.bytes, model.sha256, model.path.display());
    }
    eprintln!("AMD model preparation: {:.3} s, {} worker threads", started.elapsed().as_secs_f64(), rayon::current_num_threads());
    Ok(())
}
