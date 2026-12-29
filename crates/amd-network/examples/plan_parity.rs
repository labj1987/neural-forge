//! CPU-only comparison with the ORIGINAL nr_native_plan.cpp, not a card test.
use neural_forge_amd_network::{plan::Plan, Model};
use std::process::{Command, ExitCode};

fn run() -> Result<(), String> {
    let oracle = std::env::args_os().nth(1).ok_or("supply the test-only C++ plan-oracle executable")?;
    let fixed = [
        [1920, 1080],
        [2560, 1440],
        [1918, 1078],
        [1921, 1081],
        [2561, 1441],
        [1707, 960],
        [2720, 1530],
        [2240, 1260],
        [5120, 1440],
        [1, 1],
        [319, 321],
        [320, 320],
        [16384, 16384],
        [1, 16384],
        [16384, 1],
    ];
    let mut cases = fixed.to_vec();
    // Boundary coverage around the input probe, reduction levels and four-pixel tiles.
    for w in [31, 32, 33, 63, 64, 65, 319, 320, 321, 1079, 1080, 1081, 1439, 1440, 1441] {
        for h in [31, 63, 320, 1080, 1441] {
            cases.push([w, h]);
        }
    }
    let mut random = 0x4e46_414d_u32;
    for _ in 0..128 {
        random = random.wrapping_mul(1664525).wrapping_add(1013904223);
        let w = 1 + random % 16384;
        random = random.wrapping_mul(1664525).wrapping_add(1013904223);
        cases.push([w, 1 + random % 16384]);
    }
    let mut compared = 0;
    for model in Model::ALL {
        for size in &cases {
            let plan = Plan::new(*size, model)?;
            let original = Command::new(&oracle)
                .arg(size[0].to_string())
                .arg(size[1].to_string())
                .arg(if model.is_small() { "small" } else { "full" })
                .output()
                .map_err(|e| e.to_string())?;
            if !original.status.success() {
                return Err(String::from_utf8_lossy(&original.stderr).into_owned());
            }
            let rust = format!("{} {} {} {} {}\n{}", plan.working[0], plan.working[1], plan.reductions[0], plan.reductions[1], plan.fingerprint, plan.text());
            if rust.as_bytes() != original.stdout {
                return Err(format!("plan differs: {} {}x{}", model.name(), size[0], size[1]));
            }
            compared += 1;
        }
    }
    for size in [[0, 1], [1, 0], [16385, 1080], [u32::MAX, u32::MAX]] {
        if Plan::new(size, Model::Full).is_ok() {
            return Err("invalid source extent admitted".into());
        }
    }
    println!("{compared} native plans byte-identical to the original C++ planner; invalid dimensions rejected");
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
