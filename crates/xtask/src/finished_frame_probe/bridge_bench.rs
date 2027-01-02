//! Same-card bridge measurements, using the existing pan producer and v1 probe consumer.
use super::{require, Result};
use std::collections::BTreeMap;
use std::io::Write;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

struct Running(Child);
impl Drop for Running {
    fn drop(&mut self) {
        if !matches!(self.0.try_wait(), Ok(Some(_))) {
            crate::sh::kill(-(self.0.id() as i32), libc::SIGTERM);
        }
        let _ = self.0.wait();
    }
}

fn rows(text: &str) -> Result<Vec<(u64, u128)>> {
    text.lines()
        .map(|line| {
            let mut cols = line.split(',');
            Ok((cols.next().ok_or("source missing")?.parse()?, cols.next().ok_or("timestamp missing")?.parse()?))
        })
        .collect()
}

struct Summary {
    frames: usize,
    game_fps: f64,
    sent_fps: f64,
    p50: f64,
    p99: f64,
}

fn summary(present: &str, received: &str) -> Result<Summary> {
    let sources: BTreeMap<_, _> = rows(present)?.into_iter().collect();
    let received = rows(received)?;
    let first = *sources.values().next().ok_or("no game frames")?;
    let mut ages = Vec::new();
    let mut times = Vec::new();
    let mut previous = 0;
    let mut last_source_time = 0;
    for (id, done) in received {
        require(id > previous, "source_present went backwards")?;
        previous = id;
        let sent = *sources.get(&id).ok_or("viewer source missing from producer")?;
        require(done >= sent, "clock went backwards")?;
        last_source_time = sent;
        // Exclude preparation and the five-second game-steadiness gate.
        if sent - first >= 15_000_000_000 {
            ages.push((done - sent) as f64 / 1e6);
            times.push(done);
        }
    }
    require(times.len() > 20, "fewer than 21 measured frames")?;
    let (p50, p99) = super::quantiles(&mut ages, 99);
    let elapsed = (*times.last().unwrap() - times[0]) as f64 / 1e9;
    let game: Vec<_> = sources.values().copied().filter(|time| time - first >= 15_000_000_000).collect();
    require(game.len() > 1 && game.windows(2).all(|pair| pair[1] >= pair[0]), "producer clock went backwards")?;
    require(game.last().unwrap().saturating_sub(last_source_time) < 1_000_000_000, "viewer stopped receiving before the producer ended")?;
    let game_elapsed = (game.last().unwrap() - game[0]) as f64 / 1e9;
    Ok(Summary { frames: ages.len(), game_fps: (game.len() - 1) as f64 / game_elapsed, sent_fps: (ages.len() - 1) as f64 / elapsed, p50, p99 })
}

pub(super) fn run(args: &[String]) -> Result<()> {
    require(args.len() == 3, "usage: finished-frame-probe --bridge-bench BIN_DIR PAN OUTPUT.tsv")?;
    let binaries = std::fs::canonicalize(&args[0])?;
    let model = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap()).join(".local/share"))
        .join("neural-forge/model");
    for name in ["full", "small"] {
        require(model.join(name).join("manifest.json").is_file(), &format!("{} missing", model.join(name).display()))?;
    }
    let scratch = crate::sh::mktemp_d(Path::new("target/neural-forge-bridge-")).map_err(|e| e.to_string())?;
    let root = std::fs::canonicalize(scratch.path())?;
    let mut output = std::fs::File::create(&args[2])?;
    writeln!(output, "model\twidth\theight\tframes\tgame_fps\tsent_fps\tdelay_p50_ms\tdelay_p99_ms\tnetwork_frames")?;
    let mut invalid_model = false;
    for (network, name) in [(0, "full"), (1, "small")] {
        for (width, height) in [(1280, 720), (2560, 1440)] {
            let run = root.join(format!("{name}-{width}"));
            std::fs::create_dir_all(run.join("data/neural-forge"))?;
            std::fs::create_dir_all(run.join("config/neural-forge"))?;
            std::fs::set_permissions(&run, std::os::unix::fs::PermissionsExt::from_mode(0o700))?;
            std::fs::DirBuilder::new().create(run.join("runtime"))?;
            std::fs::set_permissions(run.join("runtime"), std::os::unix::fs::PermissionsExt::from_mode(0o700))?;
            std::os::unix::fs::symlink(&model, run.join("data/neural-forge/model"))?;
            std::fs::write(run.join("config/neural-forge/config.ini"), format!("set_placement=3\nset_second_gpu_present=1\nset_network={network}\n"))?;
            // Explicit layer manifest, no installation or user's XDG state is touched.
            let manifest = serde_json::json!({"file_format_version":"1.2.0", "layer":{
                "name":"VK_LAYER_neuralforge_neural", "type":"GLOBAL", "library_path":binaries.join("libneural_forge_layer.so"),
                "api_version":"1.3.277", "implementation_version":"1", "description":"Neural Forge bridge measurement"}});
            std::fs::write(run.join("neural_forge_layer.json"), serde_json::to_vec(&manifest)?)?;
            let socket = run.join("viewer.sock");
            let viewer_log = std::fs::File::create(run.join("viewer.log"))?;
            let mut viewer = Running(
                Command::new(std::env::current_exe()?)
                    .args(["finished-frame-probe", "--sink"])
                    .arg(&socket)
                    .arg("--once")
                    .arg("--metrics")
                    .arg(run.join("received.csv"))
                    .env_remove("NEURAL_FORGE_ENABLE")
                    .stdout(viewer_log.try_clone()?)
                    .stderr(viewer_log)
                    .process_group(0)
                    .spawn()?,
            );
            let deadline = Instant::now() + Duration::from_secs(5);
            while !socket.exists() {
                require(Instant::now() < deadline, "viewer never listened")?;
                std::thread::sleep(Duration::from_millis(10));
            }
            let pan_log = std::fs::File::create(run.join("pan.log"))?;
            // Use the current instrumented pan for both old and new libraries.
            let pan = std::fs::canonicalize(&args[1])?;
            // Reuse the game runner's tested session-authority lookup, including GNOME's
            // Xwayland file when the externally scheduled command has no XAUTHORITY.
            let session = crate::game_reg::Env::real();
            let authority = crate::game_reg::x_authority(&session);
            let desktop =
                std::env::var_os("DISPLAY").is_some_and(|value| !value.is_empty()) || (authority.is_some() && Path::new("/tmp/.X11-unix/X0").exists());
            let mut launch = if desktop {
                println!("bridge source: existing X11 display, own window only");
                Command::new(&pan)
            } else {
                println!("bridge source: private Xvfb");
                let mut command = Command::new("xvfb-run");
                command.args(["-a", "-s", "-screen 0 2880x1800x24"]).arg(&pan);
                command
            };
            if desktop {
                launch.env("DISPLAY", &session.display);
            }
            if let Some(authority) = authority {
                launch.env("XAUTHORITY", authority);
            }
            let mut producer = Running(
                launch
                    .args([
                        "--width",
                        &width.to_string(),
                        "--height",
                        &height.to_string(),
                        "--frames",
                        "0",
                        "--seconds",
                        "35",
                        "--repeat-frame",
                        "1",
                        "--frame-ms",
                        "1",
                        "--present-mode",
                        "immediate",
                        "--present-times",
                    ])
                    .arg(run.join("present.csv"))
                    .env("HOME", &run)
                    .env("TMPDIR", &run)
                    .env("XDG_RUNTIME_DIR", run.join("runtime"))
                    .env("XDG_DATA_HOME", run.join("data"))
                    .env("XDG_CONFIG_HOME", run.join("config"))
                    .env("XDG_STATE_HOME", run.join("state"))
                    .env("XDG_CACHE_HOME", run.join("cache"))
                    .env("NEURAL_FORGE_SHM", run.join("neural-forge-shm.bin"))
                    .env("NEURAL_FORGE_LOG", run.join("layer.log"))
                    .env("NEURAL_FORGE_ENABLE", "1")
                    .env("NEURAL_FORGE_TARGET_EXE", "pan")
                    .env("NEURAL_FORGE_PREUPSCALE", "model")
                    .env_remove("NEURAL_FORGE_DISABLE")
                    .env("NEURAL_FORGE_OFFLOAD_GPU", "same")
                    .env("NEURAL_FORGE_OFFLOAD_TRIAL", "off")
                    .env("NEURAL_FORGE_SECOND_GPU_SINK", &socket)
                    .env("VK_LAYER_PATH", &run)
                    .env("VK_INSTANCE_LAYERS", "VK_LAYER_neuralforge_neural")
                    .stdout(Stdio::null())
                    .stderr(pan_log)
                    .process_group(0)
                    .spawn()?,
            );
            let deadline = Instant::now() + Duration::from_secs(150);
            loop {
                if let Some(code) = producer.0.try_wait()? {
                    require(code.success(), &format!("pan failed: {}", std::fs::read_to_string(run.join("pan.log"))?))?;
                    break;
                }
                require(Instant::now() < deadline, "pan timed out")?;
                std::thread::sleep(Duration::from_millis(100));
            }
            // END follows teardown. Do not leave a viewer or a private X server behind.
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                if let Some(code) = viewer.0.try_wait()? {
                    require(code.success(), "viewer failed")?;
                    break;
                }
                if Instant::now() >= deadline {
                    let mut why = String::from("viewer END timed out");
                    for file in ["pan.log", "viewer.log", "layer.log"] {
                        let log = std::fs::read_to_string(run.join(file)).unwrap_or_default();
                        let mut lines: Vec<_> = log.lines().rev().take(20).collect();
                        lines.reverse();
                        why += &format!("\n{file} (last 20 lines):\n{}", lines.join("\n"));
                    }
                    return Err(why.into());
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            let mapping = neural_forge_protocol::mapping::open_path(run.join("neural-forge-shm.bin").to_str().unwrap())?;
            let evaluations = neural_forge_protocol::load64(&mapping.header().server_frames_lo, &mapping.header().server_frames_hi);
            let log = std::fs::read_to_string(run.join("layer.log"))?;
            require(!log.contains("no longer shows the frames"), "bridge failed during the measurement")?;
            if evaluations <= 50 || !log.contains(&format!("{name} network")) {
                eprintln!("{name} {width}x{height} did not run ({evaluations} evaluations): {log}");
                invalid_model = true;
                continue; // Other model/resolution cases still produce their valid result rows.
            }
            let Summary { frames: n, game_fps, sent_fps: fps, p50, p99 } =
                summary(&std::fs::read_to_string(run.join("present.csv"))?, &std::fs::read_to_string(run.join("received.csv"))?)?;
            if evaluations < n as u64 {
                eprintln!("{name} {width}x{height}: {evaluations} actual evaluations for {n} measured frames; result rejected");
                invalid_model = true;
                continue;
            }
            writeln!(output, "{name}\t{width}\t{height}\t{n}\t{game_fps:.2}\t{fps:.2}\t{p50:.3}\t{p99:.3}\t{evaluations}")?;
            output.flush()?;
            println!(
                "{name} {width}x{height}: game {game_fps:.2} fps, {n} sent at {fps:.2} fps, delay {p50:.3}/{p99:.3} ms p50/p99, {evaluations} evaluations"
            );
        }
    }
    drop(scratch);
    require(!invalid_model, "one or more bridge model/resolution cases had insufficient actual model evaluations")
}

pub(super) fn self_test() -> Result<()> {
    let present: String = (1..=80).map(|i| format!("{i},{}\n", i * 1_000_000_000u128)).collect();
    let received: String = (1..=80).filter(|i| i % 2 == 0).map(|i| format!("{i},{}\n", i * 1_000_000_000u128 + 12_000_000)).collect();
    let Summary { frames: n, game_fps, sent_fps: fps, p50, p99 } = summary(&present, &received)?;
    require(n == 33 && game_fps == 1.0 && fps == 0.5 && p50 == 12.0 && p99 == 12.0, "bridge summary source join/warmup/rate failed")?;
    require(summary(&present, "2,2000000001\n1,1000000001\n").is_err(), "backward source accepted")
}

/// Run the existing layer suite with both validation modes, with no message suppression.
pub(super) fn tests(args: &[String]) -> Result<()> {
    let card = args.iter().any(|arg| arg == "--card");
    let review = args.iter().any(|arg| arg == "--review");
    require(args.len() <= 2 && args.iter().all(|arg| arg == "--card" || arg == "--review"), "usage: finished-frame-probe --bridge-tests [--card] [--review]")?;
    if card {
        let gpu = super::Gpu::new("0")?;
        gpu.describe();
        require(gpu.properties.vendor_id == 0x10de, "card bridge checks require the NVIDIA card, not a software ICD")?;
    }
    let scratch = crate::sh::mktemp_d(Path::new("target/neural-forge-validation-")).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(scratch.path().join("cache"))?;
    let settings = std::fs::canonicalize(scratch.path())?.join("vk_layer_settings.txt");
    std::fs::write(&settings, "khronos_validation.report_flags = error,warn,perf,info\nkhronos_validation.debug_action = VK_DBG_LAYER_ACTION_LOG_MSG\nkhronos_validation.enable_message_limit = false\nkhronos_validation.validate_sync = true\n")?;
    let icds = if card {
        None
    } else {
        let icds: Vec<_> = std::fs::read_dir("/usr/share/vulkan/icd.d")?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("lvp_icd") && n.to_string_lossy().ends_with(".json")))
            .collect();
        require(!icds.is_empty(), "lavapipe ICD missing")?;
        Some(icds.iter().map(|p| p.to_string_lossy()).collect::<Vec<_>>().join(":"))
    };
    if card && review {
        cargo(&["fmt", "--all"], &[])?;
    }
    // Repeat each new upload regression in a fresh process too. With both ICDs visible,
    // later instances in the broad process can expose only lavapipe; that is not card proof.
    let cases = if card {
        vec![
            ("bridge_", false),
            ("bridge_failed_upload_closes", false),
            ("bridge_refresh_returns", false),
            ("bridge_upload_destroys_resources", false),
            ("bridge_dma_does_not_hold", true),
            ("a_viewer_process", true),
        ]
    } else {
        vec![("", false)]
    };
    let mut clean = true;
    for (filter, ignored) in cases {
        let mut command = Command::new("cargo");
        command.args(["test", "--offline", "--locked", "--release", "-p", "neural-forge-layer", "--target-dir", "target/bridge-check"]);
        if card {
            command.args(["--lib", filter]);
        }
        command.args(["--", "--test-threads=1"]);
        if ignored {
            command.arg("--ignored");
        }
        if card {
            command.arg("--nocapture").env("NEURAL_FORGE_TEST_VIEWER", std::env::current_exe()?);
        }
        if let Some(icds) = &icds {
            command.env("VK_DRIVER_FILES", icds);
        }
        command
            .env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
            .env("VK_LAYER_SETTINGS_PATH", &settings)
            .env("VK_LAYER_VALIDATE_SYNC", "1")
            .env("XDG_CACHE_HOME", settings.parent().unwrap().join("cache"))
            .env("NEURAL_FORGE_REQUIRE_VULKAN", "1")
            .env_remove("LP_NATIVE_VECTOR_WIDTH")
            .env_remove("GALLIUM_OVERRIDE_CPU_CAPS");
        command.env("TMPDIR", temporary_root()?);
        // A failed integration test can leave a viewer alive. It must not keep an
        // inherited output pipe open and prevent wait_with_output from ever returning.
        let log_path = scratch.path().join(format!("tests-{filter}-{ignored}.log"));
        let log = std::fs::File::create(&log_path)?;
        command.stdout(log.try_clone()?).stderr(log).process_group(0);
        let mut child = command.spawn()?;
        let deadline = Instant::now() + Duration::from_secs(300);
        let status = loop {
            if let Some(status) = child.try_wait()? {
                break status;
            }
            if Instant::now() >= deadline {
                eprintln!("bridge: test process exceeded five minutes; ending its own process group");
                crate::sh::kill(-(child.id() as i32), libc::SIGKILL);
                break child.wait()?;
            }
            std::thread::sleep(Duration::from_millis(100));
        };
        // Also end any orphan viewer after its test process exits, before removing scratch.
        crate::sh::kill(-(child.id() as i32), libc::SIGKILL);
        let output = std::fs::read_to_string(&log_path)?;
        print!("{output}");
        clean &= status.success();
        let validation = output.contains("CreateInstance-status-message");
        if !validation {
            eprintln!("bridge: validation was not loaded");
        }
        clean &= validation;
        for message in ["Validation Error", "Validation Warning", "Validation Performance Warning"] {
            clean &= !output.contains(message);
        }
    }
    if review {
        if card {
            review_card()?;
        } else {
            review_cpu(icds.as_deref().unwrap())?;
        }
    }
    require(clean, "layer tests or Vulkan validation failed (all independent phases were attempted)")
}

/// Keep the repository's existing checks together in one externally scheduled compute job.
fn review_cpu(icds: &str) -> Result<()> {
    cargo(&["fmt", "--all"], &[])?;
    cargo(&["fmt", "--all", "--manifest-path", "third_party/vk-layer-for-rust/Cargo.toml", "--check"], &[])?;
    cargo(
        &[
            "clippy",
            "--offline",
            "--locked",
            "-p",
            "neural-forge-layer",
            "-p",
            "xtask",
            "--all-targets",
            "--target-dir",
            "target/bridge-review",
            "--",
            "-D",
            "warnings",
        ],
        &[],
    )?;
    cargo(&["xtask", "finished-frame-probe", "--self-test"], &[])?;
    cargo(&["xtask", "check-namespace"], &[])?;
    cargo(&["test", "--offline", "--locked", "-p", "neural-forge-cli", "--test", "install", "--target-dir", "target/bridge-review"], &[])?;
    cargo(&["test", "--offline", "--locked", "-p", "neural-forge-protocol", "--target-dir", "target/bridge-review"], &[])?;
    cargo(
        &[
            "build",
            "--offline",
            "--locked",
            "--release",
            "-p",
            "neural-forge-layer",
            "-p",
            "xtask",
            "--examples",
            "--bins",
            "--lib",
            "--target-dir",
            "target/bridge-after",
        ],
        &[],
    )?;
    let layer = std::fs::canonicalize("target/bridge-after/release/libneural_forge_layer.so")?;
    cargo(&["xtask", "smoke-test"], &[("VK_DRIVER_FILES", icds), ("NEURAL_FORGE_SMOKE_SO", layer.to_str().unwrap()), ("NEURAL_FORGE_OFFLOAD_GPU", "off")])
}

fn cargo(args: &[&str], env: &[(&str, &str)]) -> Result<()> {
    println!("bridge check: cargo {}", args.join(" "));
    let status = Command::new("cargo").args(args).env("CARGO_NET_OFFLINE", "true").env("TMPDIR", temporary_root()?).envs(env.iter().copied()).status()?;
    require(status.success(), "a bridge review check failed")
}

fn temporary_root() -> Result<PathBuf> {
    let path = crate::root().join("target/neural-forge-bridge-scratch");
    require(neural_forge_protocol::private_dir::ensure_private_parent_dir(path.join("owned").to_str().unwrap()), "bridge scratch directory is not private")?;
    Ok(path)
}

/// One externally reserved card job: validated bridge tests above, original interop probe,
/// and matched before/after matrices. Builds and the instrumented pan are prepared by --review.
fn review_card() -> Result<()> {
    super::run(&["--gpu".into(), "0".into(), "--sync".into(), "timeline".into()])?;
    cargo(
        &[
            "build",
            "--offline",
            "--locked",
            "--release",
            "-p",
            "neural-forge-layer",
            "-p",
            "xtask",
            "--examples",
            "--bins",
            "--lib",
            "--target-dir",
            "target/bridge-after",
        ],
        &[],
    )?;
    let pan = "target/bridge-after/release/examples/pan";
    let before = run(&["target/bridge-baseline".into(), pan.into(), "docs/bridge-before.tsv".into()])
        .inspect_err(|e| eprintln!("baseline bridge measurement failed: {e}"));
    let after = run(&["target/bridge-after/release".into(), pan.into(), "docs/bridge-after.tsv".into()])
        .inspect_err(|e| eprintln!("repaired bridge measurement failed: {e}"));
    // A failed baseline must not prevent the repaired-code measurement or the required checks.
    // Recheck the final fixture/tool edits on lavapipe too, using its explicit ICD.
    let checks = tests(&["--review".into()]);
    before.and(after).and(checks)
}
