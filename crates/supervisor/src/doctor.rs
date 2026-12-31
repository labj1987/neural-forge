//! `neural-forge-cli doctor` and the GUI's Diagnose button: every check that can name why neural
//! rendering is not running, shared by both front ends.
//!
//! Each check reads one thing (a file, a header field, a command's output), and every finding says
//! what it read (`evidence`) and one concrete fix. Everything a check reads is a field of [`Roots`]:
//! [`Roots::system`] names the real paths and runs the real commands, and the tests build the same
//! tree in a temporary directory and hand in the commands' text, so no test reads the real XDG
//! dirs, `/proc`, the kernel log or the GPU.
//!
//! Logs are read by their own grammar: the layer's state log through
//! `neural_forge_protocol::state_log` (exact kinds, the newest matching line is the verdict), the
//! kernel log by the driver's exact `NVRM: Xid` prefix.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use neural_forge_protocol::state_log;

/// How bad a finding is. Ordered, so the worst sorts first ([`sort_worst_first`]); only `Failure`
/// makes `doctor` exit non-zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Ok,
    Info,
    Warning,
    Failure,
}

impl Severity {
    pub fn label(self) -> &'static str {
        match self {
            Severity::Ok => "ok",
            Severity::Info => "info",
            Severity::Warning => "warning",
            Severity::Failure => "FAILURE",
        }
    }
}

/// One check's verdict.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    /// A short id for the check (`manifest`, `xid`, ...).
    pub check: &'static str,
    pub severity: Severity,
    pub summary: String,
    /// What the check read: a path, a line, a field.
    pub evidence: String,
    /// One concrete thing to do about it.
    pub fix: Option<String>,
    /// The evidence as the report shows it ([`render_report_text`]), when it differs from what is shown on
    /// screen: a game's launch options reduced to Neural Forge's own part.
    pub report_evidence: Option<String>,
}

impl Finding {
    fn new(check: &'static str, severity: Severity, summary: impl Into<String>, evidence: impl Into<String>, fix: Option<String>) -> Self {
        Self { check, severity, summary: summary.into(), evidence: evidence.into(), fix, report_evidence: None }
    }
}

/// What running an external command gave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CommandOutput {
    /// It ran and succeeded: its standard output.
    Ran(String),
    /// It ran and failed, or could not be run for another reason than being absent: why.
    Failed(String),
    /// It is not installed.
    Missing,
}

/// Runs an external command with the given arguments.
pub type Command = Box<dyn Fn(&[&str]) -> CommandOutput>;

/// Whether the game's Steam launch options carry `NEURAL_FORGE_ENABLE=1 %command%`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LaunchOptionState {
    Present,
    /// Missing for the named game; `option` is the launch option to set for it.
    Missing {
        game: String,
        option: String,
    },
    /// No installed Steam game has it.
    NoneEnabled,
}

/// The launch option to set by hand when the game is not known.
const GENERIC_OPTION: &str = "NEURAL_FORGE_ENABLE=1 NEURAL_FORGE_TARGET_EXE=<the game's .exe> %command%";

/// How long an external command (`nvidia-smi`, `journalctl`) may run: a wedged GPU can hang
/// `nvidia-smi` for minutes, and the doctor, the report and the GUI's buttons wait on it.
const COMMAND_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Every root path and every command the checks read, so tests can drive them from fixtures.
pub struct Roots {
    /// `/proc`: `driver/nvidia/gpus/*/information`, and `self/status` for the groups.
    pub proc_root: PathBuf,
    /// `/sys`: `module/nvidia/version`.
    pub sys_root: PathBuf,
    /// `/etc/group`, for the `input` group's id.
    pub group_file: PathBuf,
    pub config_file: PathBuf,
    /// The raw `XDG_DATA_HOME`: the layer manifest lives in its `vulkan/implicit_layer.d`.
    pub data_home: PathBuf,
    pub data_dir: PathBuf,
    /// `$XDG_STATE_HOME/neural-forge`: the layer's state log.
    pub state_dir: PathBuf,
    pub config_dir: PathBuf,
    pub binaries_dir: PathBuf,
    pub model_dir: PathBuf,
    /// The channel (`channel_path`).
    pub shm_path: PathBuf,
    /// `nvidia-smi`.
    pub nvidia_smi: Command,
    /// Read-only Vulkan backend admission query; fixtures never touch a real driver.
    pub network_driver: Box<dyn Fn() -> Result<Vec<crate::driver::Adapter>, String> + Send + Sync>,
    /// `journalctl`.
    pub journalctl: Command,
    /// Whether the launch option is set, when something knows; `None` derives it from
    /// [`Roots::steam_roots`].
    pub launch_option_state: Option<LaunchOptionState>,
    /// The Steam installations ([`crate::steam::roots`]): their games and launch options.
    pub steam_roots: Vec<crate::steam::Root>,
    /// The library folders NVIDIA's driver may keep `nvidia/wine/_nvngx.dll` in
    /// ([`crate::proton_tool::DRIVER_LIB_DIRS`]).
    pub driver_lib_dirs: Vec<PathBuf>,
    /// Where the NGX wrapper's rings are ([`crate::proton_tool::RING_DIR`]).
    pub ring_dir: PathBuf,
}

/// Runs `program` with `args`, its standard output on success. Killed after `timeout`.
pub(crate) fn run_command(program: &str, args: &[&str], timeout: std::time::Duration) -> CommandOutput {
    use std::io::Read;
    use std::process::Stdio;
    let mut child = match std::process::Command::new(program).args(args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return CommandOutput::Missing,
        Err(e) => return CommandOutput::Failed(e.to_string()),
        Ok(child) => child,
    };
    // The pipes are drained while waiting, so a long output cannot block the child. Into a buffer the caller can take
    // without the thread: a process the child started (and left running) can keep the pipe open after it exits.
    type Drained = (std::thread::JoinHandle<()>, std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
    let drain = |pipe: Option<Box<dyn Read + Send>>| -> Drained {
        let buf = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let into = buf.clone();
        let thread = std::thread::spawn(move || {
            let Some(mut pipe) = pipe else { return };
            let mut chunk = [0u8; 8192];
            while let Ok(n @ 1..) = pipe.read(&mut chunk) {
                into.lock().unwrap_or_else(std::sync::PoisonError::into_inner).extend_from_slice(&chunk[..n]);
            }
        });
        (thread, buf)
    };
    let stdout = drain(child.stdout.take().map(|p| Box::new(p) as Box<dyn Read + Send>));
    let stderr = drain(child.stderr.take().map(|p| Box::new(p) as Box<dyn Read + Send>));
    let deadline = std::time::Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) if std::time::Instant::now() >= deadline => {
                let _ = child.kill();
                // A process in an uninterruptible driver sleep (a wedged GPU) does not die at once,
                // and a child it forked can keep the pipes open: it is reaped, and its pipes drained,
                // on a thread of its own, so the caller returns now.
                std::thread::spawn(move || {
                    let _ = child.wait();
                    let _ = stdout.0.join();
                    let _ = stderr.0.join();
                });
                return CommandOutput::Failed(format!("did not finish within {} s and was stopped", timeout.as_secs()));
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(20)),
            Err(e) => break Err(e.to_string()),
        }
    };
    // The child has ended: what is left in the pipes comes at once, unless a process it left running holds them. That
    // one is not waited for (its drain threads end when it closes them); what was read by then is the output.
    let grace = std::time::Instant::now() + std::time::Duration::from_millis(500);
    while !(stdout.0.is_finished() && stderr.0.is_finished()) && std::time::Instant::now() < grace {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let take = |d: &Drained| std::mem::take(&mut *d.1.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
    let (stdout, stderr) = (take(&stdout), take(&stderr));
    match status {
        Err(why) => CommandOutput::Failed(why),
        Ok(status) if status.success() => CommandOutput::Ran(String::from_utf8_lossy(&stdout).into_owned()),
        Ok(status) => {
            let stderr = String::from_utf8_lossy(&stderr);
            let first = stderr.lines().find(|l| !l.trim().is_empty()).unwrap_or("no message");
            CommandOutput::Failed(format!("{status} ({first})"))
        }
    }
}

/// [`run_command`] for `program`, each set of arguments run once (the doctor and the report ask
/// `nvidia-smi` and `journalctl` the same questions), and none again once one has timed out.
fn cached_command(program: &'static str) -> Command {
    let cache: std::cell::RefCell<Vec<(Vec<String>, CommandOutput)>> = std::cell::RefCell::default();
    Box::new(move |args| {
        let key: Vec<String> = args.iter().map(|a| a.to_string()).collect();
        if let Some((_, out)) = cache.borrow().iter().find(|(k, _)| *k == key) {
            return out.clone();
        }
        // A program that already hung (a wedged GPU hangs every nvidia-smi query) is not waited
        // for again: the doctor and the report each ask it more than one question.
        if let Some((_, out)) = cache.borrow().iter().find(|(_, out)| matches!(out, CommandOutput::Failed(why) if why.contains("was stopped"))) {
            return out.clone();
        }
        let out = run_command(program, args, COMMAND_TIMEOUT);
        cache.borrow_mut().push((key, out.clone()));
        out
    })
}

impl Roots {
    /// The real system: this user's XDG dirs, `/proc`, `/sys`, the configured channel, and the real
    /// `nvidia-smi` and `journalctl`.
    pub fn system() -> Self {
        let cfg = crate::Config::load();
        let binaries = if cfg.binaries.is_empty() { crate::paths::binaries_dir() } else { cfg.binaries.clone() };
        Self {
            proc_root: "/proc".into(),
            sys_root: "/sys".into(),
            group_file: "/etc/group".into(),
            config_file: crate::paths::config_file().into(),
            data_home: crate::paths::data_home().into(),
            data_dir: crate::paths::data_dir().into(),
            state_dir: crate::paths::state_dir().into(),
            config_dir: crate::paths::config_dir().into(),
            binaries_dir: binaries.into(),
            model_dir: crate::model::model_dir().into(),
            shm_path: crate::channel_path(&cfg).into(),
            nvidia_smi: cached_command("nvidia-smi"),
            network_driver: Box::new(crate::driver::probe),
            journalctl: cached_command("journalctl"),
            launch_option_state: None,
            steam_roots: crate::steam::roots(),
            driver_lib_dirs: crate::proton_tool::DRIVER_LIB_DIRS.iter().map(PathBuf::from).collect(),
            ring_dir: crate::proton_tool::RING_DIR.into(),
        }
    }

    fn manifest_path(&self) -> PathBuf {
        self.data_home.join("vulkan/implicit_layer.d").join(crate::install::MANIFEST)
    }
}

/// The finding for games left on a renamed copy's old name: "is" for one entry, "are" for several.
fn orphan_message(o: &crate::compat_tool::Orphaned) -> String {
    format!(
        "{} {} set to {}, which is not installed, while its renamed copy {} is: a rename stopped before their games moved, so Steam runs them with another Proton",
        o.games.iter().map(|g| crate::compat_tool::app_label(g)).collect::<Vec<_>>().join(", "),
        if o.games.len() == 1 { "is" } else { "are" },
        o.name,
        o.to
    )
}

/// Every finding, worst first.
pub fn run(roots: &Roots) -> Vec<Finding> {
    let mut out = vec![check_config(roots), check_ngx_dll(roots), check_model(roots), check_user_dirs(roots)];
    let manifest = check_manifest(roots);
    let manifest_ok = manifest.severity == Severity::Ok;
    out.push(manifest);
    let drivers = (roots.network_driver)();
    let amd_only = drivers.as_ref().is_ok_and(|a| a.iter().any(|a| a.vendor == 0x1002) && !a.iter().any(|a| a.vendor == 0x10de));
    let binary_only = drivers.as_ref().is_ok_and(|a| {
        a.iter().any(|a| a.nvidia == Ok(neural_forge_network::launch::Kind::Binary))
            && !a.iter().any(|a| a.nvidia == Ok(neural_forge_network::launch::Kind::Cuda))
    });
    if !amd_only && !binary_only {
        out.extend(check_gpu(roots));
    }
    out.extend(check_nvidia_driver(drivers.as_ref().ok().map(Vec::as_slice).unwrap_or(&[]), &roots.model_dir));
    if drivers.as_ref().is_ok_and(|a| a.iter().any(|a| a.amd.is_ok())) {
        let cfg = crate::Config::load_from(&roots.config_file.to_string_lossy());
        let small = cfg.settings.get("set_network").is_some_and(|v| v.trim() == "1");
        let model = if small { neural_forge_amd_network::Model::Small } else { neural_forge_amd_network::Model::Full };
        let path = roots.model_dir.join("amd").join(format!("{}.bin", model.name()));
        if !path.is_file() {
            out.push(Finding::new(
                "amd-model",
                Severity::Failure,
                "The selected AMD model pack is missing",
                path.display().to_string(),
                Some("Prepare your own nvngx_dlssnr.dll again in Setup.".into()),
            ));
        }
    }
    out.extend(check_amd_driver(drivers));
    let gpus = if amd_only || binary_only { Gpus::Missing } else { query_gpus(roots) };
    out.extend(check_compute_capability(&gpus));
    let events = state_log::read_dir_events(&roots.state_dir);
    let session = events.as_ref().ok().and_then(|e| last_session(e));
    match neural_forge_protocol::mapping::open_existing(&roots.shm_path.to_string_lossy()) {
        Ok(None) => {
            out.push(Finding::new(
                "channel",
                Severity::Info,
                "no settings channel yet: no game and no Neural Forge window has opened it since the computer started",
                roots.shm_path.display().to_string(),
                None,
            ));
            out.extend(check_vram(&gpus, None, false));
            out.push(check_never_started(roots, manifest_ok));
            out.extend(check_device_lost(None, session.as_deref()));
            out.extend(check_cannot_run(None, session.as_deref()));
        }
        Ok(Some(mapping)) => {
            let hdr = mapping.header();
            out.push(Finding::new("channel", Severity::Ok, "the settings channel opens", roots.shm_path.display().to_string(), None));
            let running = network_resident(hdr);
            out.extend(check_vram(&gpus, Some(hdr), running));
            out.push(check_attached(roots, hdr, manifest_ok));
            out.extend(check_device_lost(Some(hdr), session.as_deref()));
            out.extend(check_cannot_run(Some(hdr), session.as_deref()));
            out.extend(check_native_status(hdr));
            out.extend(check_offload_status(hdr));
            out.extend(check_game_compat(hdr));
        }
        Err(e) => {
            out.push(Finding::new(
                "channel",
                Severity::Failure,
                format!("the settings channel cannot be opened: {e}"),
                roots.shm_path.display().to_string(),
                Some("Close any game still running an older Neural Forge, then run the check again.".into()),
            ));
            out.extend(check_vram(&gpus, None, false));
            out.extend(check_device_lost(None, session.as_deref()));
            out.extend(check_cannot_run(None, session.as_deref()));
        }
    }
    out.extend(check_steam(roots));
    if !amd_only && !binary_only {
        out.extend(check_proton(roots));
        out.extend(check_ngx_versions(roots));
        out.extend(check_xid(roots));
    }
    out.extend(check_input_group(roots));
    out.extend(check_session_log(roots, events.as_deref().map_err(|e| e.kind()), session.as_deref()));
    if let Ok(events) = events.as_deref() {
        out.extend(check_target_excluded(roots, events));
    }
    sort_worst_first(&mut out);
    out
}

/// Worst first; checks of one severity keep the order they ran in.
pub fn sort_worst_first(findings: &mut [Finding]) {
    findings.sort_by_key(|f| std::cmp::Reverse(f.severity));
}

/// Whether any finding is a real failure (`doctor`'s exit status).
pub fn any_failure(findings: &[Finding]) -> bool {
    findings.iter().any(|f| f.severity == Severity::Failure)
}

/// The findings as text, in the order given, each with its evidence and fix, and a count at the end.
pub fn render_text(findings: &[Finding]) -> String {
    render(findings, false)
}

/// [`render_text`] for the report (`summary.txt`, attached to public issues): with each finding's
/// [`Finding::report_evidence`] where it has one, so no game's own launch options are in it.
pub fn render_report_text(findings: &[Finding]) -> String {
    render(findings, true)
}

fn render(findings: &[Finding], for_report: bool) -> String {
    let mut s = String::new();
    for f in findings {
        s.push_str(&format!("[{}] {}: {}\n", f.severity.label(), f.check, f.summary));
        let evidence = if for_report { f.report_evidence.as_deref().unwrap_or(&f.evidence) } else { &f.evidence };
        for line in evidence.lines() {
            s.push_str(&format!("    {line}\n"));
        }
        if let Some(fix) = &f.fix {
            s.push_str(&format!("    fix: {fix}\n"));
        }
    }
    let count = |sev| findings.iter().filter(|f| f.severity == sev).count();
    s.push_str(&format!(
        "\n{} failure(s), {} warning(s), {} note(s), {} ok\n",
        count(Severity::Failure),
        count(Severity::Warning),
        count(Severity::Info),
        count(Severity::Ok)
    ));
    s
}

// ---- the five original checks ------------------------------------------------------------------

/// `config.ini` holds only the settings changed from their defaults, and nothing on the way from
/// installing to playing writes it, so a missing file is normal. Only one that exists and cannot be read
/// fails: settings cannot be saved then ([`crate::Config::save`] refuses), and the layer runs on the defaults.
fn check_config(roots: &Roots) -> Finding {
    let path = roots.config_file.display().to_string();
    let cfg = crate::Config::load_from(&roots.config_file.to_string_lossy());
    if let Some(why) = cfg.read_error() {
        Finding::new(
            "config",
            Severity::Failure,
            "the config file cannot be read",
            why.to_string(),
            Some("Make it a readable file again (its permissions, its owner), or move it aside to start again from the defaults. Until then no setting can be saved.".into()),
        )
    } else if roots.config_file.exists() {
        Finding::new("config", Severity::Ok, "the saved settings can be read", path, None)
    } else {
        Finding::new("config", Severity::Info, "no saved settings yet: the defaults apply", path, None)
    }
}

fn check_ngx_dll(roots: &Roots) -> Finding {
    let dll = roots.binaries_dir.join("nvngx_dlssnr.dll");
    if dll.exists() {
        Finding::new("nvngx-dll", Severity::Ok, "NVIDIA's nvngx_dlssnr.dll is imported", dll.display().to_string(), None)
    } else {
        Finding::new(
            "nvngx-dll",
            Severity::Info,
            "nvngx_dlssnr.dll is not imported (only needed to extract the model)",
            dll.display().to_string(),
            Some("Only if the model is missing too: `neural-forge-cli import-binaries DIR`.".into()),
        )
    }
}

/// The model directory: every extracted network intact, and the one the Network setting chooses
/// (`set_network` in `config.ini`, the full network when unset) among them.
fn check_model(roots: &Roots) -> Finding {
    use crate::model::{self, Network};
    let dir = roots.model_dir.display().to_string();
    let extract = "Extract it in the Setup tab, or run `neural-forge-cli extract-model DIR` with the folder that holds nvngx_dlssnr.dll.";
    let installed = model::installed_all(&roots.model_dir);
    if installed.is_empty() {
        let why = format!("no network's manifest in {dir} (full/manifest.json or small/manifest.json)");
        return Finding::new("model", Severity::Failure, "the model is not extracted: the network has nothing to load", why, Some(extract.into()));
    }
    let cfg = crate::Config::load_from(&roots.config_file.to_string_lossy());
    let setting = |v: &String| v.trim().parse::<u32>().ok().map(Network::from_setting);
    let chosen = cfg.settings.get("set_network").and_then(setting).unwrap_or(Network::Full);
    // The networks a game will load: the chosen one (all games', and each game's own in games.ini), or the other one
    // where it is not extracted (the layer's `network_to_load`).
    let games_ini = roots.config_file.with_file_name("games.ini");
    let sections = std::fs::read_to_string(&games_ini).map(|t| neural_forge_protocol::games::parse(&t)).unwrap_or_default();
    let present = |n: Network| installed.iter().any(|i| i.network == n);
    let to_load = |n: Network| if present(n) { n } else { installed[0].network };
    let loaded: Vec<Network> = std::iter::once(chosen).chain(sections.values().filter_map(|s| s.get("set_network").and_then(setting))).map(to_load).collect();
    let damaged: Vec<(Network, String)> = installed
        .iter()
        .filter_map(|i| model::check_installed(&model::network_dir(&roots.model_dir, i.network), i.network).err().map(|why| (i.network, why.to_string())))
        .collect();
    // A damaged network a game loads is a failure; one no game loads fails nothing now, and would once chosen.
    if let Some((network, why)) = damaged.iter().find(|(n, _)| loaded.contains(n)) {
        let summary = format!("the extracted {network} is damaged: the network cannot load it");
        return Finding::new("model", Severity::Failure, summary, format!("{dir}: {why}"), Some(format!("Extract it again. {extract}")));
    }
    if let Some((network, why)) = damaged.first() {
        let summary = format!("the extracted {network} is damaged: it cannot load if chosen (the {chosen} is chosen)");
        return Finding::new("model", Severity::Warning, summary, format!("{dir}: {why}"), Some(format!("Extract it again. {extract}")));
    }
    let text = installed.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ");
    if !installed.iter().any(|i| i.network == chosen) {
        let runs = installed[0].network;
        return Finding::new(
            "model",
            Severity::Warning,
            format!("the {chosen} is chosen but not extracted: the {runs} runs instead"),
            format!("{dir}: {text}"),
            Some(if chosen == Network::Small {
                "Your nvngx_dlssnr.dll has no small network (build 310.9.16 carries one): choose the full network in the Setup tab, or extract from a DLL that has it.".into()
            } else {
                format!("Extract the model again. {extract}")
            }),
        );
    }
    Finding::new("model", Severity::Ok, format!("the model is extracted and intact ({text}; the {chosen} is chosen)"), dir, None)
}

/// Whether each user dir is writable, or could be created: the nearest existing ancestor is a
/// writable directory. Only looks: the doctor creates nothing.
fn check_user_dirs(roots: &Roots) -> Finding {
    let dirs = [&roots.config_dir, &roots.data_dir, &roots.state_dir, &roots.binaries_dir];
    let evidence = dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ");
    let writable = |dir: &Path| {
        let existing = dir.ancestors().find(|a| a.exists());
        existing.is_some_and(|a| {
            let Ok(c) = std::ffi::CString::new(a.as_os_str().as_encoded_bytes()) else { return false };
            // SAFETY: `c` is a valid NUL-terminated path for the call's duration.
            a.is_dir() && unsafe { libc::access(c.as_ptr(), libc::W_OK | libc::X_OK) } == 0
        })
    };
    let bad: Vec<String> = dirs.iter().filter(|d| !writable(d)).map(|d| d.display().to_string()).collect();
    if bad.is_empty() {
        Finding::new("user-dirs", Severity::Ok, "the user dirs are writable", evidence, None)
    } else {
        Finding::new(
            "user-dirs",
            Severity::Failure,
            format!("the user dirs are not writable: {}", bad.join(", ")),
            evidence,
            Some("Make them owned by and writable for your user (`ls -ld` each to see which).".into()),
        )
    }
}

// ---- the layer manifest --------------------------------------------------------------------------

fn check_manifest(roots: &Roots) -> Finding {
    const CHECK: &str = "manifest";
    let path = roots.manifest_path();
    let shown = path.display().to_string();
    let install = || Some("Start the Neural Forge AppImage once: it installs the layer for your user.".to_string());
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Finding::new(
                CHECK,
                Severity::Failure,
                "the Vulkan layer is not installed: no game can load it",
                format!("{shown} does not exist"),
                install(),
            );
        }
        Err(e) => return Finding::new(CHECK, Severity::Failure, format!("the layer manifest cannot be read: {e}"), shown, install()),
    };
    let json: serde_json::Value = match serde_json::from_str(&text) {
        Ok(json) => json,
        Err(e) => {
            return Finding::new(
                CHECK,
                Severity::Failure,
                "the layer manifest is not valid JSON: the Vulkan loader ignores it",
                format!("{shown}: {e}"),
                install(),
            );
        }
    };
    let Some(library) = json["layer"]["library_path"].as_str() else {
        return Finding::new(CHECK, Severity::Failure, "the layer manifest names no library", format!("{shown}: no layer.library_path"), install());
    };
    if !Path::new(library).is_file() {
        return Finding::new(
            CHECK,
            Severity::Failure,
            "the layer manifest points at a library that does not exist",
            format!("{shown}: library_path {library}"),
            install(),
        );
    }
    Finding::new(CHECK, Severity::Ok, "the Vulkan layer is installed", format!("{shown} -> {library}"), None)
}

/// Expose exact driver admission failures in the existing doctor's findings;
/// the window displays these same findings without a second probe/parser.
fn check_amd_driver(probe: Result<Vec<crate::driver::Adapter>, String>) -> Vec<Finding> {
    let adapters = match probe {
        Ok(adapters) => adapters,
        Err(why) => return vec![Finding::new("network-driver", Severity::Info, "Vulkan network capabilities could not be queried", why, None)],
    };
    let another_backend = adapters.iter().any(|a| a.vendor == 0x10de || a.amd.is_ok());
    adapters
        .into_iter()
        .filter(|a| a.vendor == 0x1002)
        .map(|a| {
            let (severity, summary) = match a.amd {
                Ok(()) => (Severity::Info, format!("{}: AMD: finished frame only. Inside the upscaler: NVIDIA only", a.name)),
                Err(why) => (if another_backend { Severity::Info } else { Severity::Failure }, format!("{} cannot run the AMD network: {why}", a.name)),
            };
            Finding::new(
                "network-driver",
                severity,
                summary,
                format!("Vulkan vendor {:#06x}, device {:#06x}; read-only physical-device query", a.vendor, a.device),
                None,
            )
        })
        .collect()
}

// ---- the GPU and driver --------------------------------------------------------------------------

fn check_nvidia_driver(adapters: &[crate::driver::Adapter], model: &Path) -> Vec<Finding> {
    use neural_forge_network::launch::Kind;
    adapters
        .iter()
        .filter(|a| a.vendor == 0x10de)
        .map(|a| {
            let (severity, summary, action) = match &a.nvidia {
                Ok(Kind::Cuda) => (Severity::Info, format!("{} offers the CUDA kernel launch route", a.name), None),
                Ok(Kind::Binary) => {
                    let ready =
                        neural_forge_network::kernels::for_device(&model.join("kernels"), a.device).is_ok_and(|p| neural_forge_network::kernels::verified(&p));
                    (
                        Severity::Info,
                        format!("{} offers binary import; {}", a.name, if ready { "NVX kernels prepared" } else { "preparing the network for this driver on first start (kernels missing or stale)" }),
                        (!ready).then(|| "First start prepares the kernels in the background. If a download fails or is refused, check your connection and prepare your nvngx_dlssnr.dll in Setup.".into()),
                    )
                }
                Err(why) => (Severity::Failure, format!("{} cannot run the NVIDIA network: {why}", a.name), None),
            };
            Finding::new("network-driver", severity, summary, "Physical support is not a claim that the game ran the network", action)
        })
        .collect()
}

/// The "Model:" line of every `driver/nvidia/gpus/*/information` under `proc_root`, sorted by bus.
fn gpu_models(proc_root: &Path) -> Vec<(PathBuf, String)> {
    let mut found = Vec::new();
    let Ok(dir) = std::fs::read_dir(proc_root.join("driver/nvidia/gpus")) else { return found };
    for entry in dir.flatten() {
        let info = entry.path().join("information");
        let Ok(text) = std::fs::read_to_string(&info) else { continue };
        if let Some(model) = text.lines().find_map(|l| l.strip_prefix("Model:")) {
            found.push((info, model.trim().to_string()));
        }
    }
    found.sort();
    found
}

fn check_gpu(roots: &Roots) -> Vec<Finding> {
    let version_file = roots.sys_root.join("module/nvidia/version");
    let Ok(version) = std::fs::read_to_string(&version_file) else {
        return vec![Finding::new(
            "nvidia-module",
            Severity::Failure,
            "the NVIDIA kernel module is not loaded: the layer only works on NVIDIA's driver",
            format!("{} does not exist", version_file.display()),
            Some("Install NVIDIA's driver (or boot the kernel it was built for), then reboot.".into()),
        )];
    };
    let version = version.trim().to_string();
    let models = gpu_models(&roots.proc_root);
    if models.is_empty() {
        return vec![Finding::new(
            "gpu",
            Severity::Failure,
            format!("driver {version} is loaded but reports no GPU"),
            format!("no Model: line under {}", roots.proc_root.join("driver/nvidia/gpus").display()),
            Some("Check that the card is seated and powered, and that `nvidia-smi` lists it.".into()),
        )];
    }
    let names = models.iter().map(|(_, m)| m.as_str()).collect::<Vec<_>>().join(", ");
    let evidence = models
        .iter()
        .map(|(p, m)| format!("{}: Model: {m}", p.display()))
        .chain([format!("{}: {version}", version_file.display())])
        .collect::<Vec<_>>()
        .join("\n");
    vec![Finding::new("gpu", Severity::Ok, format!("{names}, driver {version}"), evidence, None)]
}

/// One GPU as `nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free` reports it.
#[derive(Clone, Debug, PartialEq)]
struct Gpu {
    name: String,
    /// `major * 10 + minor`: 89 for 8.9.
    compute: Option<u32>,
    total_mib: Option<u64>,
    free_mib: Option<u64>,
    line: String,
}

/// The query's arguments: one call answers the compute capability and the memory.
const SMI_QUERY: [&str; 2] = ["--query-gpu=name,compute_cap,memory.total,memory.free", "--format=csv,noheader,nounits"];

enum Gpus {
    Listed(Vec<Gpu>),
    Failed(String),
    Missing,
}

fn query_gpus(roots: &Roots) -> Gpus {
    match (roots.nvidia_smi)(&SMI_QUERY) {
        CommandOutput::Ran(text) => Gpus::Listed(text.lines().filter(|l| !l.trim().is_empty()).map(parse_gpu_line).collect()),
        CommandOutput::Failed(why) => Gpus::Failed(why),
        CommandOutput::Missing => Gpus::Missing,
    }
}

/// `"8.9"` as 89; anything else `None`.
fn parse_compute_cap(s: &str) -> Option<u32> {
    let (major, minor) = s.trim().split_once('.')?;
    let (major, minor): (u32, u32) = (major.parse().ok()?, minor.parse().ok()?);
    (minor < 10).then_some(major * 10 + minor)
}

fn parse_gpu_line(line: &str) -> Gpu {
    let fields: Vec<&str> = line.split(',').map(str::trim).collect();
    let number = |i: usize| fields.get(i).and_then(|f| f.parse().ok());
    Gpu {
        name: fields.first().copied().unwrap_or_default().to_string(),
        compute: fields.get(1).and_then(|f| parse_compute_cap(f)),
        total_mib: number(2),
        free_mib: number(3),
        line: line.trim().to_string(),
    }
}

/// The lowest compute capability the network runs on: its kernels are PTX for `sm_89`
/// (`crates/ptx/src/ptxgen.rs`, `Ptx::new`) using FP8 (e4m3) tensor-core
/// instructions (`mma.sync...e4m3`, e.g. `mlp_e4m3.rs`), and the device needs `VK_EXT_shader_float8`
/// (`crates/network/src/device_contract.rs`). PTX for sm_89 is only compiled by the driver for 8.9 and newer,
/// and FP8 tensor cores start with Ada (RTX 40): an RTX 20 (7.5) or 30 (8.6) cannot run it at all.
pub const MIN_COMPUTE_CAPABILITY: u32 = 89;

fn check_compute_capability(gpus: &Gpus) -> Vec<Finding> {
    const CHECK: &str = "compute-capability";
    let list = match gpus {
        // No nvidia-smi: nothing to say (the driver check above covers the driver itself).
        Gpus::Missing => return Vec::new(),
        Gpus::Failed(why) => {
            return vec![Finding::new(
                CHECK,
                Severity::Info,
                "nvidia-smi failed, so the GPU's compute capability is unknown",
                format!("nvidia-smi {}: {why}", SMI_QUERY.join(" ")),
                Some(format!("Run `nvidia-smi {}` to see why.", SMI_QUERY.join(" "))),
            )];
        }
        Gpus::Listed(list) => list,
    };
    let evidence = list.iter().map(|g| format!("nvidia-smi: {}", g.line)).collect::<Vec<_>>().join("\n");
    let shown = |c: u32| format!("{}.{}", c / 10, c % 10);
    let able: Vec<&Gpu> = list.iter().filter(|g| g.compute.is_some_and(|c| c >= MIN_COMPUTE_CAPABILITY)).collect();
    if let Some(gpu) = able.first() {
        return vec![Finding::new(
            CHECK,
            Severity::Ok,
            format!("{} has compute capability {}", gpu.name, shown(gpu.compute.unwrap_or_default())),
            evidence,
            None,
        )];
    }
    match list.iter().find(|g| g.compute.is_some()) {
        Some(gpu) => vec![Finding::new(
            CHECK,
            Severity::Failure,
            format!(
                "{} (compute capability {}) cannot run the network: it needs an RTX 40-series or newer GPU (compute capability {} or higher, for its FP8 tensor-core kernels)",
                gpu.name,
                shown(gpu.compute.unwrap_or_default()),
                shown(MIN_COMPUTE_CAPABILITY)
            ),
            evidence,
            Some("There is no workaround on this card: the network needs an RTX 40-series or newer GPU.".into()),
        )],
        None => vec![Finding::new(CHECK, Severity::Info, "nvidia-smi reported no readable compute capability", evidence, None)],
    }
}

// ---- VRAM ----------------------------------------------------------------------------------------

// What the network needs at a size (`NETWORK_VRAM_MIB`, measured, linear in the pixel count between and beyond the
// measured sizes; the small network takes about 45 MiB less).
use neural_forge_protocol::vram_need::{network_need, NETWORK_VRAM_MIB};

/// Whether a game's layer is presenting now: its heartbeat (one beat per present) moves within half a second. A
/// closed game leaves its last values in the channel, `native_running` among them.
fn layer_alive(hdr: &neural_forge_protocol::ShmHeader) -> bool {
    let first = hdr.layer_heartbeat.load(Ordering::Relaxed);
    let until = std::time::Instant::now() + std::time::Duration::from_millis(500);
    while std::time::Instant::now() < until {
        std::thread::sleep(std::time::Duration::from_millis(20));
        if hdr.layer_heartbeat.load(Ordering::Relaxed) != first {
            return true;
        }
    }
    false
}

/// Whether the network is resident in a game running now: a hold runs it (before the upscaler, after DLSS or both;
/// `native_running` covers only the first) or the model server (the `present` placement) runs with the model up,
/// and the layer's heartbeat moves. The server's state is the running game's: a new game's session resets it
/// (`capture::reset_session`), and a server that stops says so.
fn network_resident(hdr: &neural_forge_protocol::ShmHeader) -> bool {
    use neural_forge_protocol::enums::{preupscale_state::network_runs, server_state};
    let server = hdr.server_state.load(Ordering::Relaxed) == server_state::RUNNING && hdr.model_up.load(Ordering::Relaxed) == 1;
    (network_runs(hdr.preupscale_state.load(Ordering::Relaxed)) || server) && layer_alive(hdr)
}

/// The size the network runs at: DLSS's input before the upscaler, else on the finished frame the size of the
/// model's last answer there (`answered_w`), else the raster the layer sends it (`layer_width`: the frame scaled
/// by the Model resolution at the finished frame, not the frame itself, which is `frame_width`).
fn network_size(h: &neural_forge_protocol::ShmHeader) -> Option<(u32, u32)> {
    let pre = (h.preupscale_width.load(Ordering::Relaxed), h.preupscale_height.load(Ordering::Relaxed));
    let answered = (h.answered_w.load(Ordering::Relaxed), h.answered_h.load(Ordering::Relaxed));
    let sent = (h.layer_width.load(Ordering::Relaxed), h.layer_height.load(Ordering::Relaxed));
    [pre, answered, sent].into_iter().find(|&(w, h)| w != 0 && h != 0)
}

/// `running`: the network is resident in a game that is running now (`native_running` and [`layer_alive`]).
fn check_vram(gpus: &Gpus, hdr: Option<&neural_forge_protocol::ShmHeader>, running: bool) -> Vec<Finding> {
    const CHECK: &str = "vram";
    let Gpus::Listed(list) = gpus else { return Vec::new() };
    let Some(gpu) = list.iter().find(|g| g.compute.is_some_and(|c| c >= MIN_COMPUTE_CAPABILITY)).or(list.first()) else { return Vec::new() };
    let (Some(total), Some(free)) = (gpu.total_mib, gpu.free_mib) else { return Vec::new() };
    let size = hdr.and_then(network_size);
    let evidence = format!("nvidia-smi: {}: {free} MiB free of {total} MiB", gpu.name);
    let Some((w, h)) = size else {
        return vec![Finding::new(
            CHECK,
            Severity::Info,
            format!(
                "{free} MiB of {total} MiB VRAM free; the network needs about {} MiB at {}x{} to {} MiB at {}x{}, more above",
                NETWORK_VRAM_MIB[0].2, NETWORK_VRAM_MIB[0].0, NETWORK_VRAM_MIB[0].1, NETWORK_VRAM_MIB[3].2, NETWORK_VRAM_MIB[3].0, NETWORK_VRAM_MIB[3].1
            ),
            evidence,
            None,
        )];
    };
    let estimate = network_need(w, h);
    let need = estimate.mib;
    let evidence = format!("{evidence}\nthe layer's last frame: {w}x{h}; the network needs about {need} MiB there ({})", estimate.basis());
    if running {
        // Already resident: what is free is what is left beside it.
        return vec![Finding::new(CHECK, Severity::Ok, format!("the network is running at {w}x{h}; {free} MiB VRAM still free"), evidence, None)];
    }
    if free < need {
        return vec![Finding::new(
            CHECK,
            Severity::Warning,
            format!("only {free} MiB VRAM free, below the {need} MiB the network needs at {w}x{h}: building it can fail"),
            evidence,
            Some("Lower the game's resolution or DLSS quality mode, or its texture quality, to leave the network room.".into()),
        )];
    }
    vec![Finding::new(CHECK, Severity::Ok, format!("{free} MiB VRAM free, enough for the network at {w}x{h} ({need} MiB)"), evidence, None)]
}

// ---- the channel: attachment, device loss, the native backend's status ----------------------------

fn check_attached(roots: &Roots, hdr: &neural_forge_protocol::ShmHeader, manifest_ok: bool) -> Finding {
    const CHECK: &str = "layer-attached";
    let beats = hdr.layer_heartbeat.load(Ordering::Relaxed);
    let attached = hdr.layer_attached.load(Ordering::Relaxed) != 0;
    let frames = neural_forge_protocol::load64(&hdr.layer_frames_lo, &hdr.layer_frames_hi);
    let evidence = format!("{}: layer_attached={}, layer_heartbeat={beats}, layer_frames={frames}", roots.shm_path.display(), u32::from(attached));
    if attached || beats != 0 {
        let game = hdr.game_name();
        let game = if game.is_empty() { "a game".to_string() } else { game };
        return Finding::new(CHECK, Severity::Ok, format!("{game}'s layer attached to the channel since it was created ({frames} frames)"), evidence, None);
    }
    check_never_attached(roots, manifest_ok, evidence)
}

/// The game on the channel against its entry in the tested games (`crate::compat`): its setup notes, and whether
/// the model runs where it ran in testing. Nothing without a game.
fn check_game_compat(hdr: &neural_forge_protocol::ShmHeader) -> Option<Finding> {
    const CHECK: &str = "tested-game";
    let name = hdr.game_name();
    let scope = hdr.running_game.load(Ordering::Relaxed);
    if name.is_empty() && scope == 0 {
        return None;
    }
    let shown = if name.is_empty() { format!("Steam app {scope}") } else { name.clone() };
    let Some(game) = crate::compat::for_header(hdr) else {
        return Some(Finding::new(
            CHECK,
            Severity::Info,
            format!("{shown} is not among the tested games: where the model runs in it is not known yet"),
            format!("{} games in the built-in list (`neural-forge-cli games --tested`)", crate::compat::games().len()),
            None,
        ));
    };
    let evidence = game.details().trim_end().to_string();
    let notes = (!game.notes.is_empty()).then(|| game.notes.join(" "));
    let state = hdr.preupscale_state.load(Ordering::Relaxed);
    let expected: Vec<crate::compat::Placement> = [Some(game.placement), game.placement_rr].into_iter().flatten().collect();
    // Only a game running now, with the Placement setting on Auto, is compared: a setting that moves the model (the
    // passes' own placements split it before and after DLSS: holding both), or a closed game's last state, says nothing
    // about the game; nor does waiting for DLSS or a pause with it (a menu, a loading screen), nor a game not on a
    // Neural Forge Proton (the Proton check says that).
    use neural_forge_protocol::enums::preupscale_state::{HOLDING_BOTH, IDENTIFIED, NO_WRAPPER, PAUSED, WAITING};
    let comparable = layer_alive(hdr)
        && hdr.placement.load(Ordering::Relaxed) == neural_forge_protocol::enums::placement::AUTO
        && ![WAITING, PAUSED, NO_WRAPPER, HOLDING_BOTH].contains(&state);
    if comparable && !expected.iter().any(|p| p.preupscale_state() == state) {
        // Identified but not held: the layer says why.
        let reason = hdr.preupscale_reason();
        let why = if state == IDENTIFIED && !reason.is_empty() { format!(" (\"{reason}\")") } else { String::new() };
        return Some(Finding::new(
            CHECK,
            Severity::Warning,
            format!(
                "{}: the model runs {} now{why}, but in testing it ran {}",
                game.name,
                crate::shm_status::preupscale_state_name(state),
                game.placement_text()
            ),
            evidence,
            Some(notes.unwrap_or_else(|| "Check the game's DLSS settings (Super Resolution on), then attach Save report to a bug report.".into())),
        ));
    }
    Some(Finding::new(CHECK, Severity::Ok, format!("{} is a tested game. {}", game.name, game.status_line()), evidence, notes))
}

/// No game's layer has attached: the likely causes, most likely first, and the fix for the first.
/// No channel file yet: no game has started with the layer since the computer started (the layer creates the
/// channel), which is no fault; the causes [`check_never_attached`] lists are the evidence, should one have.
fn check_never_started(roots: &Roots, manifest_ok: bool) -> Finding {
    let attached = check_never_attached(roots, manifest_ok, "no channel file".to_string());
    Finding::new(
        attached.check,
        Severity::Info,
        "no game has started with Neural Forge since the computer started",
        attached.evidence.replace("likely causes:", "if one did, the likely causes:"),
        attached.fix,
    )
}

fn check_never_attached(roots: &Roots, manifest_ok: bool, evidence: String) -> Finding {
    const CHECK: &str = "layer-attached";
    let mut causes = Vec::new();
    let launch = roots.launch_option_state.clone().or_else(|| steam_launch_state(&crate::steam::games(&roots.steam_roots)));
    match &launch {
        Some(LaunchOptionState::Present) => {}
        Some(LaunchOptionState::Missing { game, .. }) => causes.push(format!("{game}'s Steam launch options lack `NEURAL_FORGE_ENABLE=1`")),
        Some(LaunchOptionState::NoneEnabled) => causes.push("no installed Steam game has `NEURAL_FORGE_ENABLE=1` in its launch options".to_string()),
        None => causes.push(format!("the game's Steam launch options may lack `{GENERIC_OPTION}`")),
    }
    causes.push("the game was already running when Neural Forge was installed or updated: restart it".to_string());
    if !manifest_ok {
        causes.push("the layer manifest is missing or broken (see the manifest finding)".to_string());
    }
    let numbered = causes.iter().enumerate().map(|(i, c)| format!("{}. {c}", i + 1)).collect::<Vec<_>>().join("\n");
    let fix = match &launch {
        Some(LaunchOptionState::Missing { game, option }) => {
            format!("Set {game}'s launch options to `{option}` (Steam: the game's Properties > General), then start it.")
        }
        Some(LaunchOptionState::NoneEnabled) => format!(
            "Switch the game on in the Setup tab's Steam games list (or `neural-forge-cli enable GAME`) with Steam closed, then start it. By hand: `{GENERIC_OPTION}`."
        ),
        _ => format!("Check the game's launch options for `{GENERIC_OPTION}`, then start the game again (a running game keeps the layer it started with)."),
    };
    Finding::new(
        CHECK,
        Severity::Warning,
        "no game's layer has attached since the channel was created (this boot)",
        format!("{evidence}\nlikely causes:\n{numbered}"),
        Some(fix),
    )
}

// ---- Steam: which games launch with Neural Forge ---------------------------------------------------

/// [`LaunchOptionState::Present`] when any installed game that can load the layer (not the
/// Flatpak Steam's) launches with Neural Forge on, [`LaunchOptionState::NoneEnabled`] when none
/// does; `None` without any Steam game.
fn steam_launch_state(games: &[crate::steam::Game]) -> Option<LaunchOptionState> {
    if games.is_empty() {
        return None;
    }
    let on = games.iter().any(|g| g.unsupported().is_none() && crate::steam::enabled(&g.root.path, &g.appid));
    Some(if on { LaunchOptionState::Present } else { LaunchOptionState::NoneEnabled })
}

/// The first launch options of `game` that switch Neural Forge on, from any account.
fn enabled_options(game: &crate::steam::Game) -> Option<String> {
    crate::steam::launch_options(&game.root.path, &game.appid).into_iter().filter_map(|a| a.options).find(|o| crate::launch_options::is_enabled(o))
}

/// The NGX file versions ([`crate::ngx_versions`]): the driver's core, what each game loaded in its last run (the
/// wrapper's record), and the NGX DLLs present in each switched-on game's folder and prefix. Always a note: it is
/// there so a bug report shows which DLSS files a game runs: an over-the-air update, a game's own update or a DLL the user
/// replaced.
fn check_ngx_versions(roots: &Roots) -> Vec<Finding> {
    use crate::ngx_versions as nv;
    let games = crate::steam::games(&roots.steam_roots);
    let on: Vec<&crate::steam::Game> = games.iter().filter(|g| g.unsupported().is_none() && enabled_options(g).is_some()).collect();
    let dirs: Vec<&Path> = roots.driver_lib_dirs.iter().map(PathBuf::as_path).collect();
    let core = crate::proton_tool::driver_core(&dirs);
    let records = nv::read_records(&roots.state_dir, std::time::SystemTime::now());
    let dirs: Vec<(PathBuf, PathBuf)> = on.iter().map(|g| (g.dir(), g.library.join("steamapps/compatdata").join(&g.appid).join("pfx/drive_c"))).collect();
    let files: Vec<nv::GameFiles> =
        on.iter().zip(&dirs).map(|(g, (game_dir, drive_c))| nv::GameFiles { name: &g.name, appid: &g.appid, game_dir, drive_c }).collect();
    let without = records.iter().filter(|(_, _, r)| r.no_feature()).count();
    let mut out =
        vec![Finding::new("ngx-versions", Severity::Info, versions_summary(records.len(), without), nv::render(core.as_deref(), &records, &files), None)];
    // Each switched-on game's NEURAL_FORGE_NGX_CORE, as the shell gives it to the game.
    let cores: Vec<(&str, &str, String)> = on
        .iter()
        .filter_map(|g| Some((g.appid.as_str(), g.name.as_str(), crate::launch_options::value(&enabled_options(g)?, "NEURAL_FORGE_NGX_CORE")?)))
        .collect();
    out.extend(core_name_findings(&cores, &records));
    out
}

/// The NGX versions finding's summary: `records` games recorded, `without` of them with no DLSS feature in their last run.
fn versions_summary(records: usize, without: usize) -> String {
    match (records, without) {
        (0, _) => "NGX versions: no game has recorded its loaded DLSS files yet".to_string(),
        (n, 0) => format!("NGX versions: {n} game(s) recorded their loaded DLSS files"),
        (n, w) => format!(
            "NGX versions: {n} game(s) recorded their loaded DLSS files; in {w} of them the last run created no DLSS feature (or not yet, while the game still runs)"
        ),
    }
}

/// NVIDIA's DLSS DLLs take calls only from a module whose path holds a lower-case `nvngx.dll`
/// ([`crate::proton_tool::NGX_RUNTIME_MARK`], docs/PROTON_NGX.md): a core named otherwise (by `NEURAL_FORGE_NGX_CORE`)
/// gets every call refused and DLSS never starts. Warned about from a switched-on game's launch options and from the
/// core a game's last run loaded (the wrapper's record), once per game: a game warned about from its launch options gets
/// no second warning from its record.
fn core_name_findings(cores: &[(&str, &str, String)], records: &[(String, Option<std::time::Duration>, crate::ngx_versions::Record)]) -> Vec<Finding> {
    use crate::proton_tool::NGX_RUNTIME_MARK;
    const CHECK: &str = "ngx-core-name";
    let why = format!("NVIDIA's DLSS DLLs refuse calls from a core whose path lacks a lower-case \u{201c}{NGX_RUNTIME_MARK}\u{201d}, so DLSS never starts");
    let mut out = Vec::new();
    let mut warned: Vec<&str> = Vec::new();
    for (appid, name, core) in cores {
        if !core.contains(NGX_RUNTIME_MARK) {
            warned.push(appid);
            out.push(Finding::new(
                CHECK,
                Severity::Warning,
                format!("{name}'s launch options load NVIDIA's NGX core from {core}: {why}"),
                format!("{name} ({appid}): NEURAL_FORGE_NGX_CORE={core}"),
                Some("Name the file _nvngx.dll (any folder), or take NEURAL_FORGE_NGX_CORE out of the launch options.".into()),
            ));
        }
    }
    for (file, age, r) in records {
        // The record's file is `<app id>-<exe>.txt`.
        if warned.iter().any(|appid| file.strip_prefix(appid).is_some_and(|rest| rest.starts_with('-'))) {
            continue;
        }
        if let Some(m) = r.modules.iter().find(|m| m.role == "core" && !m.path.contains(NGX_RUNTIME_MARK)) {
            out.push(Finding::new(
                CHECK,
                Severity::Warning,
                format!("{} ran NVIDIA's NGX core from {} in its last run: {why}", r.exe, m.path),
                format!("{file} (written {}): core {}", crate::ngx_versions::ago(*age), m.path),
                Some("Name the file _nvngx.dll (any folder), or take NEURAL_FORGE_NGX_CORE out of the game's launch options.".into()),
            ));
        }
    }
    out
}

/// Since 4.0 the layer works only in games run with a Neural Forge Proton (`proton_tool`): the NGX wrapper must be
/// installed and match the driver's NGX core both ways ([`compare_exports`]); each copy must be on Wine 10 or newer,
/// hold the installed wrapper and pass the static check of its wrapper chain ([`chain_findings`]); each switched-on
/// game (but a native Linux one) must be set to such a Proton; and a running game's ring must be of the version the
/// layer reads.
fn check_proton(roots: &Roots) -> Vec<Finding> {
    use crate::proton_tool;
    const CHECK: &str = "proton";
    let mut out = Vec::new();
    let wrapper = roots.data_dir.join(proton_tool::WRAPPER);
    let ours = match std::fs::read(&wrapper) {
        Ok(b) => proton_tool::pe_export_names(&b),
        Err(_) => {
            return vec![Finding::new(
                CHECK,
                Severity::Failure,
                "the NGX wrapper for Proton is not installed: no game can hand Neural Forge DLSS's parameters",
                wrapper.display().to_string(),
                Some("Install Neural Forge again from its AppImage (the Setup tab or `neural-forge-cli install --appdir`).".into()),
            )];
        }
    };
    let dirs: Vec<&Path> = roots.driver_lib_dirs.iter().map(PathBuf::as_path).collect();
    match proton_tool::driver_core(&dirs) {
        None if !dirs.is_empty() => out.push(Finding::new(
            CHECK,
            Severity::Failure,
            "NVIDIA's NGX core for Proton (nvidia/wine/_nvngx.dll) is not installed with the driver: DLSS does not run under Proton",
            dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", "),
            Some("Install the NVIDIA driver's full package (its Wine NGX files), then restart the game.".into()),
        )),
        None => {}
        Some(core) => out.extend(compare_exports(&core, ours.as_deref())),
    }
    let digest = std::fs::read(&wrapper).ok().map(|b| crate::install::digest(&b));
    for root in roots.steam_roots.iter().filter(|r| !r.flatpak) {
        let tools = proton_tool::tools(&root.path);
        for t in &tools {
            if let Err(why) = proton_tool::unix_pid_support(&t.dir) {
                out.push(Finding::new(
                    CHECK,
                    Severity::Failure,
                    format!("{} cannot hand Neural Forge DLSS's parameters: {why}", t.name),
                    t.dir.display().to_string(),
                    Some("Remove it in the Setup tab (or `neural-forge-cli proton-tool remove`) and make a copy of Proton 10 or newer.".into()),
                ));
            }
            out.extend(chain_findings(t, digest.as_deref()));
            if digest.as_ref().is_some_and(|d| *d != t.wrapper_sha256) {
                out.push(Finding::new(
                    CHECK,
                    Severity::Warning,
                    format!("{} holds another NGX wrapper than this Neural Forge's: games run with it may not hand the layer DLSS's parameters", t.name),
                    format!("{}: wrapper {} (installed: {})", t.dir.display(), short(&t.wrapper_sha256), short(digest.as_deref().unwrap_or_default())),
                    Some("Start Neural Forge (or run `neural-forge-cli install --appdir` or `neural-forge-cli proton-tool update`): that puts the new wrapper in every copy.".into()),
                ));
            }
            if proton_tool::steam_cloud_blind(t) {
                // The name Make again gives it: its source's current version's while the source is there, else its own.
                let to = proton_tool::remade_name(t);
                let fix = if proton_tool::source_gone(t) {
                    match proton_tool::rename_plan(t) {
                        proton_tool::RenamePlan::Merge(there) => format!(
                            "Close Steam, then use Make again in the Setup tab (or `neural-forge-cli proton-tool update`): its source {} is no longer installed and {} is a copy of the same version, so the games move to {} and this copy is removed. Steam syncs their saves when Steam starts or the game next runs.",
                            t.source.display(),
                            there.name,
                            there.name
                        ),
                        proton_tool::RenamePlan::Clash(path) => format!(
                            "Its source {} is no longer installed, so Make again would rename the copy to {to}, but {} is another tool: remove or rename that tool, then close Steam and use Make again in the Setup tab (or `neural-forge-cli proton-tool update`).",
                            t.source.display(),
                            path.display()
                        ),
                        _ => format!(
                            "Close Steam, then use Make again in the Setup tab (or `neural-forge-cli proton-tool update`): its source {} is no longer installed, so the copy (which holds its own files) is renamed to {to} in place and its games move with it. Steam syncs their saves when Steam starts or the game next runs.",
                            t.source.display()
                        ),
                    }
                } else {
                    format!(
                        "Close Steam, then use Make again in the Setup tab (or `neural-forge-cli proton-tool update`): the new copy is named {to} and its games move to it. Steam syncs their saves when Steam starts or the game next runs."
                    )
                };
                out.push(Finding::new(
                    CHECK,
                    Severity::Warning,
                    format!(
                        "Steam Cloud can't sync the saves games keep in the Proton prefix while they run with {}: Steam does that only for a tool whose name contains \u{201c}Proton\u{201d}",
                        t.name
                    ),
                    t.dir.display().to_string(),
                    Some(fix),
                ));
            }
            if proton_tool::source_changed(t) {
                out.push(Finding::new(
                    CHECK,
                    Severity::Info,
                    format!("{} was made from an older {} than is installed now", t.name, t.source.display()),
                    t.dir.display().to_string(),
                    Some("Close Steam, then make it again in the Setup tab (or `neural-forge-cli proton-tool update`): its games move to the new copy.".into()),
                ));
            } else if proton_tool::source_gone(t) && std::fs::read_to_string(t.dir.join("proton")).is_ok_and(|s| !proton_tool::has_current_overrides(&s)) {
                out.push(Finding::new(
                    CHECK,
                    Severity::Warning,
                    format!(
                        "{} was made by an older Neural Forge from {}, which is no longer installed: its script cannot be made again, so its NGX wrapper loads NVIDIA's core from the driver's folder",
                        t.name,
                        t.source.display()
                    ),
                    t.dir.display().to_string(),
                    Some("Switch its games off, choose an installed Proton for them in Steam, and switch them on again: that makes a new copy.".into()),
                ));
            } else if proton_tool::source_gone(t) && !proton_tool::steam_cloud_blind(t) {
                // (Named without "Proton", it is renamed: the Steam Cloud finding above says so.)
                out.push(Finding::new(
                    CHECK,
                    Severity::Info,
                    format!("{} was made from {}, which is no longer installed: the copy keeps working as it is", t.name, t.source.display()),
                    t.dir.display().to_string(),
                    Some("Nothing to do. For a newer Proton, switch the game off, choose that Proton for it in Steam, and switch it on again.".into()),
                ));
            }
            if !proton_tool::needs_remake(t) && !proton_tool::source_gone(t) && proton_tool::links_changed(t) {
                out.push(Finding::new(
                    CHECK,
                    Severity::Warning,
                    format!("{} shares files with {} that Steam changed in place since the copy was made: it no longer matches the version it records", t.name, t.source.display()),
                    t.dir.display().to_string(),
                    Some("Close Steam, then make it again in the Setup tab (or `neural-forge-cli proton-tool create` for its source): the copy then holds the source's current files.".into()),
                ));
            }
        }
        for o in crate::compat_tool::orphaned_mappings(&root.path) {
            out.push(Finding::new(
                CHECK,
                Severity::Warning,
                orphan_message(&o),
                proton_tool::tools_dir(&root.path).join(&o.to).display().to_string(),
                Some(format!(
                    "Close Steam, then run `neural-forge-cli proton-tool update` (or switch the game off and on again in Neural Forge): the games move to {}.",
                    o.to
                )),
            ));
        }
        for game in crate::steam::games(std::slice::from_ref(root)).iter().filter(|g| enabled_options(g).is_some()) {
            let own = proton_tool::mapped_tool(&root.path, &game.appid).filter(|m| !m.is_empty());
            if own.is_none() && crate::steam::installed_build(game) == crate::steam::Build::Linux {
                // A native Linux game runs without Proton: the wrapper does not apply.
                continue;
            }
            // Without a Proton of its own the game runs with Steam's default for every game (mapping "0").
            let default = || proton_tool::mapped_tool(&root.path, "0").filter(|m| !m.is_empty());
            let mapped = own.clone().or_else(default);
            let ok = mapped.as_ref().is_some_and(|m| tools.iter().any(|t| &t.name == m));
            let evidence = match (&own, &mapped) {
                (Some(m), _) => format!("{} ({}): {m}", game.name, game.appid),
                (None, Some(m)) => format!("{} ({}): {m} (Steam's default for every game)", game.name, game.appid),
                (None, None) => format!("{} ({}): Steam's default Proton", game.name, game.appid),
            };
            if ok {
                out.push(Finding::new(CHECK, Severity::Ok, format!("{} runs with a Neural Forge Proton", game.name), evidence, None));
            } else {
                out.push(Finding::new(
                    CHECK,
                    Severity::Warning,
                    format!("{} is switched on but isn't on the Neural Forge Proton: if it uses DLSS, the model stays off in it", game.name),
                    evidence,
                    Some(format!(
                        "Close Steam and switch {} off and on again in Neural Forge's Setup tab (or `neural-forge-cli enable {}`): that sets its Proton.",
                        game.name, game.appid
                    )),
                ));
            }
        }
    }
    // A running game's ring the layer did not open: a wrapper of another ring version (an older copy).
    for (path, pid, version) in proton_tool::open_rings(&roots.ring_dir) {
        if version == Some(proton_tool::RING_VERSION) {
            continue;
        }
        out.push(Finding::new(
            "ngx-ring",
            Severity::Warning,
            format!(
                "a running game (process {pid}) has an NGX wrapper that writes {}, and this Neural Forge's layer reads version {}: it gets no DLSS parameters",
                version.map_or("something that is not a ring".to_string(), |v| format!("ring version {v}")),
                proton_tool::RING_VERSION
            ),
            path.display().to_string(),
            Some("Close the game, start Neural Forge (it puts its wrapper in every copy), then start the game again.".into()),
        ));
    }
    out
}

use crate::proton_tool::short;

/// The static check of a copy's wrapper chain ([`crate::proton_tool::check_chain`]), as findings: a failure when it is
/// broken, a warning when it is degraded, a note when its Wine is newer than those whose load order was read, else one
/// passed finding that names what was checked. Nothing runs: a run through the copy's Wine needs a prefix (about 7 s
/// and 640 MB to make one on the test machine), more than a diagnosis should cost; the wrapper checks at run time that
/// it got NVIDIA's core, and its record (NGX versions) says which core it loaded.
fn chain_findings(t: &crate::proton_tool::Tool, installed: Option<&str>) -> Vec<Finding> {
    use crate::proton_tool;
    let source = if proton_tool::source_gone(t) {
        Source::Gone
    } else if proton_tool::source_changed(t) {
        Source::Newer
    } else {
        Source::Same
    };
    chain_verdict(t, &proton_tool::check_chain(t, installed), source)
}

/// Where a copy's source Proton stands, for [`chain_verdict`]'s fix: Neural Forge makes a copy's script again from its
/// source's only while the source is there at the version the copy was made from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Source {
    Same,
    Newer,
    Gone,
}

/// [`chain_findings`] for a check already made.
fn chain_verdict(t: &crate::proton_tool::Tool, c: &crate::proton_tool::Chain, source: Source) -> Vec<Finding> {
    const CHECK: &str = "proton-chain";
    let evidence = |items: &[String]| format!("{}: {}", t.dir.display(), items.join("; "));
    let remake = match source {
        Source::Gone => "Switch its games off, choose an installed Proton for them in Steam, and switch them on again: that makes a new copy.",
        Source::Newer => "Close Steam, then make it again in the Setup tab (or `neural-forge-cli proton-tool update`): its source has a newer version now, and its games move to the new copy.",
        Source::Same => "Close Steam, then make it again in the Setup tab (or `neural-forge-cli proton-tool create` for its source).",
    };
    let degraded_fix = match source {
        Source::Same => "Start Neural Forge (or run `neural-forge-cli install --appdir`): it puts its wrapper in every copy and makes their scripts again from their sources'. If this stays, make the copy again.".to_string(),
        _ => format!("Starting Neural Forge puts its wrapper back, but cannot make this copy's script again from its source. {remake}"),
    };
    let mut out = Vec::new();
    if !c.broken.is_empty() {
        out.push(Finding::new(
            CHECK,
            Severity::Failure,
            format!("{}: games run with it do not get Neural Forge's NGX wrapper, so the model stays off where they use DLSS", t.name),
            evidence(&c.broken),
            Some(remake.to_string()),
        ));
    }
    if !c.degraded.is_empty() {
        out.push(Finding::new(
            CHECK,
            Severity::Warning,
            format!("{}: its NGX wrapper chain is not as this Neural Forge sets it up", t.name),
            evidence(&c.degraded),
            Some(degraded_fix),
        ));
    }
    if let Some(u) = &c.unverified {
        out.push(Finding::new(
            CHECK,
            Severity::Info,
            format!("{}: {u}", t.name),
            evidence(&c.passed),
            Some(
                "Nothing to do unless DLSS stops working with it: the wrapper checks at run time that it got NVIDIA's core, and the NGX versions say which core each game loaded. Update Neural Forge when a newer one is out."
                    .into(),
            ),
        ));
    }
    // On a Wine too old or unreadable, `check_proton`'s failure stands alone: the chain does not check out then.
    if out.is_empty() && !c.wine_unsupported {
        out.push(Finding::new(CHECK, Severity::Ok, format!("{}: its NGX wrapper chain checks out", t.name), evidence(&c.passed), None));
    }
    out
}

/// The wrapper's exports (`ours`, `None` when unreadable) against NVIDIA's core at `core`, both ways: a function the
/// wrapper implements itself ([`crate::proton_tool::HOOKED`]) missing from the core stops the wrapper loading (a
/// failure); another missing one is answered with NGX's failure code (a warning); a core function the wrapper does
/// not export never reaches the core (a failure: NGX may need it).
fn compare_exports(core: &Path, ours: Option<&[String]>) -> Vec<Finding> {
    use crate::proton_tool::HOOKED;
    const CHECK: &str = "proton";
    let theirs = std::fs::read(core).ok().and_then(|b| crate::proton_tool::pe_export_names(&b)).unwrap_or_default();
    let (Some(ours), false) = (ours, theirs.is_empty()) else {
        return vec![Finding::new(
            CHECK,
            Severity::Failure,
            "the NGX wrapper's or the driver's NGX core's functions could not be read: games under a Neural Forge Proton may run without DLSS",
            core.display().to_string(),
            Some("Install Neural Forge again from its AppImage, and check the driver's nvidia/wine/_nvngx.dll.".into()),
        )];
    };
    let list = |names: &[&String]| names.iter().take(8).map(|s| s.as_str()).collect::<Vec<_>>().join(", ");
    // The wrapper's own `DllMain` is exported by the toolchain; it is the DLL's entry point, not an NGX function.
    let not_forwarded: Vec<&String> = theirs.iter().filter(|n| !ours.contains(n)).collect();
    let (hooked_gone, stubbed): (Vec<&String>, Vec<&String>) =
        ours.iter().filter(|n| n.as_str() != "DllMain" && !theirs.contains(n)).partition(|n| HOOKED.contains(&n.as_str()));
    let mut out = Vec::new();
    if !hooked_gone.is_empty() {
        out.push(Finding::new(
            CHECK,
            Severity::Failure,
            format!("this driver's NGX core lacks {} function(s) the NGX wrapper watches: the wrapper does not load, and games under a Neural Forge Proton run without DLSS", hooked_gone.len()),
            format!("{}: {}", core.display(), list(&hooked_gone)),
            Some("Update Neural Forge; until then use the driver version it was released with.".into()),
        ));
    }
    if !stubbed.is_empty() {
        out.push(Finding::new(
            CHECK,
            Severity::Warning,
            format!("this driver's NGX core lacks {} function(s) the NGX wrapper forwards: a game that calls one gets NGX's failure code", stubbed.len()),
            format!("{}: {}", core.display(), list(&stubbed)),
            Some("Update Neural Forge for this driver, or use the driver version it was released with.".into()),
        ));
    }
    if !not_forwarded.is_empty() {
        out.push(Finding::new(
            CHECK,
            Severity::Failure,
            format!(
                "this driver's NGX core has {} function(s) the NGX wrapper does not forward: games under a Neural Forge Proton may run without DLSS",
                not_forwarded.len()
            ),
            format!("{}: {}", core.display(), list(&not_forwarded)),
            Some("Update Neural Forge; until then use the driver version it was released with.".into()),
        ));
    }
    if out.is_empty() {
        out.push(Finding::new(
            CHECK,
            Severity::Ok,
            format!("the NGX wrapper forwards all {} of the driver's NGX core's functions, and the core has every one it exports", theirs.len()),
            core.display().to_string(),
            None,
        ));
    }
    out
}

/// The Steam installations and every installed game's Neural Forge state. A Flatpak-only Steam is
/// a failure: its games run in a sandbox that does not see the layer installed on the host.
fn check_steam(roots: &Roots) -> Vec<Finding> {
    const CHECK: &str = "steam";
    let steam = &roots.steam_roots;
    if steam.is_empty() {
        return vec![Finding::new(
            CHECK,
            Severity::Info,
            "no Steam installation found",
            "no steamapps/ under ~/.local/share/Steam, ~/.steam/steam, the Flatpak or the Snap root",
            None,
        )];
    }
    let mut out = Vec::new();
    let root_list = steam.iter().map(|r| format!("{}{}", r.path.display(), if r.flatpak { " (Flatpak)" } else { "" })).collect::<Vec<_>>().join("\n");
    if crate::steam::only_flatpak(steam) {
        out.push(Finding::new(
            CHECK,
            Severity::Failure,
            "Steam is the Flatpak build, the layer is not visible to it",
            root_list.clone(),
            Some("Install your distribution's Steam package (not the Flatpak) and run the games from it.".into()),
        ));
    }
    let games = crate::steam::games(steam);
    let options: Vec<Option<String>> = games.iter().map(enabled_options).collect();
    let usable = |g: &crate::steam::Game| g.unsupported().is_none();
    let on = games.iter().zip(&options).filter(|(g, o)| usable(g) && o.is_some()).count();
    let list = games
        .iter()
        .zip(&options)
        .map(|(g, o)| {
            let flatpak = if usable(g) { "" } else { " [Flatpak Steam]" };
            format!("{} {} ({}){flatpak}: {}", if o.is_some() { "on " } else { "off" }, g.name, g.appid, g.library.display())
        })
        .collect::<Vec<_>>()
        .join("\n");
    let evidence = format!("Steam: {root_list}\n{list}");
    let usable_games = games.iter().filter(|g| usable(g)).count();
    if games.is_empty() {
        out.push(Finding::new(CHECK, Severity::Info, "no installed Steam games found", evidence.clone(), None));
    } else if on == 0 {
        out.push(Finding::new(
            CHECK,
            Severity::Info,
            format!("none of {usable_games} installed Steam games that can load the layer launches with Neural Forge"),
            evidence.clone(),
            Some("Switch a game on in the Setup tab's Steam games list (or `neural-forge-cli enable GAME`) with Steam closed.".into()),
        ));
    } else {
        out.push(Finding::new(CHECK, Severity::Ok, format!("{on} of {usable_games} installed Steam games launch with Neural Forge"), evidence.clone(), None));
    }
    // Switched on in the Flatpak Steam: it cannot work there, whatever the native Steam does.
    let flatpak_on: Vec<String> =
        games.iter().zip(&options).filter(|(g, o)| !usable(g) && o.is_some()).map(|(g, _)| format!("{} ({})", g.name, g.appid)).collect();
    if !flatpak_on.is_empty() && !crate::steam::only_flatpak(steam) {
        out.push(Finding::new(
            "steam-flatpak-games",
            Severity::Warning,
            format!("switched on in the Flatpak Steam, whose games cannot load the layer: {}", flatpak_on.join(", ")),
            evidence.clone(),
            Some("Install those games in your distribution's Steam (not the Flatpak) and switch them on there.".into()),
        ));
    }
    // On in a game that ships anti-cheat: the layer is not hidden from it.
    let anti_cheat: Vec<(&crate::steam::Game, Vec<&'static str>)> =
        games.iter().zip(&options).filter(|(g, o)| usable(g) && o.is_some()).map(|(g, _)| (g, g.anti_cheat())).filter(|(_, found)| !found.is_empty()).collect();
    if !anti_cheat.is_empty() {
        let names = anti_cheat.iter().map(|(g, found)| format!("{} ({})", g.name, crate::anti_cheat::list(found))).collect::<Vec<_>>().join(", ");
        let detail = anti_cheat
            .iter()
            .map(|(g, found)| format!("{} ({}) in {}: {}", g.name, g.appid, g.dir().display(), crate::anti_cheat::list(found)))
            .collect::<Vec<_>>()
            .join("\n");
        out.push(Finding::new(
            "steam-anti-cheat",
            Severity::Warning,
            format!("on in games that ship anti-cheat: {names}"),
            format!("{detail}\n{}", crate::anti_cheat::RISK),
            Some("Play these offline or start them without the anti-cheat where the game offers it, or switch Neural Forge off for them in the Setup tab (or `neural-forge-cli disable GAME`).".into()),
        ));
    }
    // On without a target: a store launcher or helper that presents first can take the effect.
    let cfg = crate::Config::load_from(&roots.config_file.to_string_lossy());
    let finder = crate::steam::TargetFinder::new(&games);
    let untargeted: Vec<(&crate::steam::Game, String)> = games
        .iter()
        .zip(&options)
        .filter(|(g, o)| usable(g) && o.as_deref().is_some_and(|o| !crate::launch_options::has_target(o)))
        .map(|(g, o)| (g, crate::launch_options::merge(o.as_deref().unwrap_or_default(), &crate::steam::target_for_in(&cfg, g, &finder))))
        .collect();
    if !untargeted.is_empty() {
        let names = untargeted.iter().map(|(g, _)| g.name.as_str()).collect::<Vec<_>>().join(", ");
        let wanted = untargeted.iter().map(|(g, o)| format!("{}: {o}", g.name)).collect::<Vec<_>>().join("\n");
        let ours = untargeted.iter().map(|(g, o)| format!("{}: {}", g.name, crate::launch_options::neural_forge_part(o))).collect::<Vec<_>>().join("\n");
        let mut finding = Finding::new(
            "steam-target",
            Severity::Warning,
            format!("on without the game's executable as its target, so a launcher or helper can take the effect: {names}"),
            format!("{evidence}\nlaunch options to set:\n{wanted}"),
            Some("With Steam closed, switch each game off and on again in the Setup tab, or run `neural-forge-cli enable GAME`; or set the launch options listed above by hand.".into()),
        );
        finding.report_evidence =
            Some(format!("{evidence}\nlaunch options to set (Neural Forge's part; the game's own options are left out of the report):\n{ours}"));
        out.push(finding);
    }
    out
}

/// The newest session in the state log: the events of the process that last engaged (or, with no
/// engagement at all, the process that wrote last), oldest first.
fn last_session(events: &[state_log::Event]) -> Option<Vec<state_log::Event>> {
    let pid = events.iter().rev().find(|e| e.kind == state_log::ATTACH).or(events.last())?.pid;
    // A pid is reused across boots; the session is this pid's run of lines since its last attach.
    let mut session: Vec<state_log::Event> = Vec::new();
    for e in events {
        if e.pid != pid {
            continue;
        }
        if e.kind == state_log::ATTACH && session.iter().any(|s| s.kind == state_log::ATTACH) {
            session.clear();
        }
        session.push(e.clone());
    }
    Some(session)
}

/// Unix seconds as `YYYY-MM-DD HH:MM:SS UTC`.
fn utc(secs: u64) -> String {
    let (days, rem) = (secs / 86_400, secs % 86_400);
    // Howard Hinnant's civil_from_days.
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02} UTC", rem / 3600, rem % 3600 / 60, rem % 60)
}

fn event_line(e: &state_log::Event) -> String {
    format!("{} {} (pid {}) {}: {}", utc(e.time), e.process, e.pid, e.kind, e.message)
}

fn check_device_lost(hdr: Option<&neural_forge_protocol::ShmHeader>, session: Option<&[state_log::Event]>) -> Vec<Finding> {
    let at = hdr.map_or(0, |h| h.device_lost_at.load(Ordering::Relaxed));
    let logged = session.and_then(|s| s.iter().rev().find(|e| e.kind == state_log::DEVICE_LOST));
    let mut evidence = Vec::new();
    if at != 0 {
        evidence.push(format!("channel: device_lost_at={at} ({})", utc(u64::from(at))));
    }
    if let Some(e) = logged {
        evidence.push(format!("state log: {}", event_line(e)));
    }
    if evidence.is_empty() {
        // Only what was actually read is evidence: with neither the channel nor a session, nothing is known.
        let read: Vec<&str> =
            [hdr.map(|_| "channel: device_lost_at=0"), session.map(|_| "state log: no device-lost line in the last session")].into_iter().flatten().collect();
        if read.is_empty() {
            return Vec::new();
        }
        return vec![Finding::new("device-lost", Severity::Ok, "the GPU device was not lost in the last game session", read.join("\n"), None)];
    }
    vec![Finding::new(
        "device-lost",
        Severity::Failure,
        "the GPU device was lost during the last game session: the layer went inert, and the game likely froze or crashed",
        evidence.join("\n"),
        Some("Look at the kernel log finding for the Xid at that time, then restart the game (a lost device does not come back).".into()),
    )]
}

fn check_cannot_run(hdr: Option<&neural_forge_protocol::ShmHeader>, session: Option<&[state_log::Event]>) -> Vec<Finding> {
    let reason = hdr.map(neural_forge_protocol::ShmHeader::layer_reason).filter(|r| r.starts_with(state_log::CANNOT_RUN_PREFIX));
    let logged = session.and_then(|s| s.iter().rev().find(|e| e.kind == state_log::NATIVE_UNAVAILABLE));
    let line = reason.clone().or_else(|| logged.map(|e| e.message.clone()));
    let Some(line) = line else { return Vec::new() };
    let first = line.trim_prefix(state_log::CANNOT_RUN_PREFIX).to_string();
    let mut evidence = Vec::new();
    if let Some(r) = &reason {
        evidence.push(format!("channel: layer_reason \"{r}\""));
    }
    if let Some(e) = logged {
        evidence.push(format!("state log: {}", event_line(e)));
    }
    // The application's own Vulkan version, not the GPU: that program ran without the model, and no
    // driver changes it (Proton's DXVK and vkd3d-proton ask for Vulkan 1.3).
    if first.starts_with(INSTANCE_TOO_OLD) {
        let program = logged.map(|e| e.process.clone()).filter(|p| !p.is_empty());
        let who = program.unwrap_or_else(|| "the last program".to_string());
        return vec![Finding::new(
            "device-requirements",
            Severity::Warning,
            format!("{who} ran without the model: {first}"),
            evidence.join("\n"),
            Some("Nothing to fix in Neural Forge or the driver: that program creates its Vulkan instance for an older version. Games under Proton ask for Vulkan 1.3 and are not affected.".into()),
        )];
    }
    vec![Finding::new(
        "device-requirements",
        Severity::Failure,
        format!("the GPU cannot run the network: it lacks {first}"),
        evidence.join("\n"),
        Some(format!("The selected device/driver must offer {first}. The network-driver finding lists the available backend and its missing features.")),
    )]
}

/// The start of the native backend's reason when the application's instance asks for a Vulkan version
/// below the network's (nf_native_device_supported).
const INSTANCE_TOO_OLD: &str = "the application's instance asks for Vulkan";

/// The native backend's own status line when it says the network is not running.
fn check_native_status(hdr: &neural_forge_protocol::ShmHeader) -> Vec<Finding> {
    let reason = hdr.layer_reason();
    let Some(why) = reason.strip_prefix("native network not running: ") else { return Vec::new() };
    vec![Finding::new(
        "native-status",
        Severity::Warning,
        format!("the native network was not running in the last game: {why}"),
        format!("channel: layer_reason \"{reason}\""),
        Some("Fix what the line names; the layer retries on its own, and a game restart starts it fresh.".into()),
    )]
}

/// The model on a second GPU (`NEURAL_FORGE_OFFLOAD_GPU`), from the layer's status line: where it ran, or why it was
/// given up and went back to the game's GPU.
fn check_offload_status(hdr: &neural_forge_protocol::ShmHeader) -> Vec<Finding> {
    let reason = hdr.layer_reason();
    let evidence = format!("channel: layer_reason \"{reason}\"");
    if let Some(rest) = reason.strip_prefix("second GPU: given up (") {
        let why = rest.rsplit_once("); ").map_or(rest, |(w, _)| w);
        return vec![Finding::new(
            "offload",
            Severity::Warning,
            format!("the model on the second GPU was given up in the last game: {why}"),
            evidence,
            Some("The log's [offload] lines say more. Unset NEURAL_FORGE_OFFLOAD_GPU to run the model on the game's GPU.".into()),
        )];
    }
    if let Some(rest) = reason.strip_prefix("second GPU: stalled: ") {
        return vec![Finding::new(
            "offload",
            Severity::Warning,
            format!("the second GPU stalled in the last game: {rest}"),
            evidence,
            Some("The model goes back to the game's GPU once that frame finishes; if it never does it stays off for the session. Unset NEURAL_FORGE_OFFLOAD_GPU to run it on the game's GPU.".into()),
        )];
    }
    if let Some(rest) = reason.strip_prefix("second GPU: ") {
        return vec![Finding::new("offload", Severity::Info, format!("the model on the second GPU: {rest}"), evidence, None)];
    }
    Vec::new()
}

// ---- the kernel log ------------------------------------------------------------------------------

/// The arguments: this boot's kernel messages, with ISO times.
const JOURNAL_ARGS: [&str; 5] = ["-k", "-b", "--no-pager", "-o", "short-iso"];

/// One `NVRM: Xid` line.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Xid {
    time: String,
    number: u32,
    process: Option<String>,
    line: String,
}

/// Parses `<time> <host> kernel: NVRM: Xid (PCI:0000:01:00): 109, pid=..., name=X, ...`. Only the
/// driver's exact prefix counts: a line that merely mentions an Xid is not one.
fn parse_xid(line: &str) -> Option<Xid> {
    let at = line.find("NVRM: Xid (")?;
    let rest = &line[at..];
    let after = &rest[rest.find("): ")? + 3..];
    let number = after.split(',').next()?.trim().parse().ok()?;
    let process = after.split(", ").find_map(|f| f.strip_prefix("name=")).map(|n| n.trim_end_matches(',').to_string());
    let time = line.split_whitespace().next().unwrap_or_default().to_string();
    Some(Xid { time, number, process, line: without_host(line.trim()) })
}

/// A `journalctl -o short-iso` line without its host name field (`<time> <host> kernel: ...` becomes
/// `<time> kernel: ...`): the report must not carry the machine's name.
fn without_host(line: &str) -> String {
    let mut parts = line.splitn(3, ' ');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(time), Some(_host), Some(rest)) if rest.starts_with("kernel:") => format!("{time} {rest}"),
        _ => line.to_string(),
    }
}

/// This boot's `NVRM: Xid` lines from the kernel log, oldest first, or why they could not be read:
/// the diagnostic report's `xid.txt`.
pub fn xid_lines(roots: &Roots) -> String {
    let command = format!("journalctl {}", JOURNAL_ARGS.join(" "));
    match (roots.journalctl)(&JOURNAL_ARGS) {
        CommandOutput::Ran(text) => {
            let lines: Vec<String> = text.lines().filter_map(parse_xid).map(|x| x.line).collect();
            if lines.is_empty() {
                format!("{command}: no NVRM: Xid line this boot\n")
            } else {
                format!("{command}:\n{}\n", lines.join("\n"))
            }
        }
        CommandOutput::Failed(why) => format!("{command}: could not be read: {why}\n"),
        CommandOutput::Missing => format!("{command}: journalctl is not installed\n"),
    }
}

/// What the README's Known issues say about an Xid number.
fn xid_meaning(number: u32) -> Option<&'static str> {
    match number {
        109 => Some(
            "CTX_SWITCH_TIMEOUT, a GPU hang: a widely reported NVIDIA Linux driver bug under Proton, also seen in games with no DLSS or neural rendering at all",
        ),
        119 => Some("a GPU hang: a widely reported NVIDIA Linux driver bug under Proton, also seen in games with no DLSS or neural rendering at all"),
        13 | 32 => {
            Some("a GPU fault; seen intermittently in Remnant II and the Black Myth: Wukong Benchmark Tool with frame generation on (README, Known issues)")
        }
        _ => None,
    }
}

/// How many of the newest Xid lines are reported.
const XID_SHOWN: usize = 3;

fn check_xid(roots: &Roots) -> Vec<Finding> {
    const CHECK: &str = "xid";
    let command = format!("journalctl {}", JOURNAL_ARGS.join(" "));
    let text = match (roots.journalctl)(&JOURNAL_ARGS) {
        CommandOutput::Ran(text) => text,
        CommandOutput::Failed(why) => {
            return vec![Finding::new(
                CHECK,
                Severity::Info,
                "the kernel log could not be read, so GPU faults (Xid) are unknown",
                format!("{command}: {why}"),
                Some(format!("Run `sudo {command} | grep 'NVRM: Xid'`, or add yourself to the systemd-journal group.")),
            )];
        }
        CommandOutput::Missing => {
            return vec![Finding::new(
                CHECK,
                Severity::Info,
                "journalctl is not installed, so GPU faults (Xid) are unknown",
                command,
                Some("Run `sudo dmesg | grep 'NVRM: Xid'`.".into()),
            )];
        }
    };
    let xids: Vec<Xid> = text.lines().filter_map(parse_xid).collect();
    if xids.is_empty() {
        return vec![Finding::new(CHECK, Severity::Ok, "no NVIDIA Xid (GPU fault) in this boot's kernel log", command, None)];
    }
    let newest: Vec<&Xid> = xids.iter().rev().take(XID_SHOWN).collect();
    let mut numbers: Vec<u32> = Vec::new();
    for x in &newest {
        if !numbers.contains(&x.number) {
            numbers.push(x.number);
        }
    }
    let latest = newest[0];
    let mut evidence = format!("{command}: {} Xid line(s) this boot, newest first:", xids.len());
    for x in &newest {
        evidence.push_str(&format!("\n{}", x.line));
    }
    for n in &numbers {
        if let Some(meaning) = xid_meaning(*n) {
            evidence.push_str(&format!("\nXid {n}: {meaning}"));
        }
    }
    let who = latest.process.as_deref().map_or(String::new(), |p| format!(" in {p}"));
    vec![Finding::new(
        CHECK,
        Severity::Warning,
        format!("the GPU faulted this boot: newest Xid {} at {}{who}", latest.number, latest.time),
        evidence,
        Some(match latest.number {
            109 | 119 => "Update the NVIDIA driver; README, Known issues (Xid 109/119) lists the workarounds other users report.".to_string(),
            _ => "Note the game and settings, try the game again without frame generation, and report it with this output.".to_string(),
        }),
    )]
}

// ---- the hotkey ----------------------------------------------------------------------------------

/// The toggle key reads `/dev/input` through evdev, which needs the `input` group (keyboards are
/// `root:input` with no uaccess ACL); without it the layer falls back to XInput2, which works on an
/// X11 or XWayland desktop but not inside gamescope (`crates/layer/src/hotkey.rs`). Only a note.
fn check_input_group(roots: &Roots) -> Vec<Finding> {
    const CHECK: &str = "input-group";
    let status_file = roots.proc_root.join("self/status");
    let groups: Option<Vec<u32>> = std::fs::read_to_string(&status_file)
        .ok()
        .and_then(|s| s.lines().find_map(|l| l.strip_prefix("Groups:")).map(|g| g.split_whitespace().filter_map(|n| n.parse().ok()).collect()));
    let input_gid: Option<u32> = std::fs::read_to_string(&roots.group_file).ok().and_then(|s| {
        s.lines().find_map(|l| {
            let mut f = l.split(':');
            (f.next() == Some("input")).then(|| f.nth(1).and_then(|g| g.parse().ok())).flatten()
        })
    });
    let (Some(groups), Some(gid)) = (groups, input_gid) else { return Vec::new() };
    let evidence = format!(
        "{}: Groups: {}; {}: input is gid {gid}",
        status_file.display(),
        groups.iter().map(u32::to_string).collect::<Vec<_>>().join(" "),
        roots.group_file.display()
    );
    if groups.contains(&gid) {
        return vec![Finding::new(CHECK, Severity::Ok, "you are in the input group: the toggle key works everywhere", evidence, None)];
    }
    vec![Finding::new(
        CHECK,
        Severity::Info,
        "you are not in the input group: the in-game toggle key works on an X11 or XWayland desktop, but not inside gamescope",
        evidence,
        Some("Only for gamescope: `sudo usermod -aG input $USER`, then log out and back in.".into()),
    )]
}

// ---- the state log -------------------------------------------------------------------------------

/// The layer's `target-excluded` events: a process the game's `NEURAL_FORGE_TARGET_EXE` left out
/// made a game-sized swapchain. Only the newest one counts (an older one is an older session), and
/// only when no process engaged from ten minutes before it on (the target's own process in that
/// session, or a later session that worked), and it is no launcher or helper: then the game most
/// likely ran as that executable and the target missed it. The finding names it and the exact fix.
fn check_target_excluded(roots: &Roots, events: &[state_log::Event]) -> Vec<Finding> {
    const CHECK: &str = "target-excluded";
    const SESSION_SECS: u64 = 600;
    let Some(newest) = events.iter().rev().find(|e| e.kind == state_log::TARGET_EXCLUDED) else { return Vec::new() };
    let name = newest.process.as_str();
    if neural_forge_protocol::processes::launcher_like(name) || neural_forge_protocol::processes::game_helper(name) {
        return Vec::new();
    }
    if events.iter().any(|e| e.kind == state_log::ATTACH && e.time.saturating_add(SESSION_SECS) >= newest.time) {
        return Vec::new();
    }
    let missed = [newest];
    let games = crate::steam::games(&roots.steam_roots);
    let cfg = crate::Config::load_from(&roots.config_file.to_string_lossy());
    missed
        .iter()
        .map(|e| {
            let exe = &e.process;
            let fix = match crate::steam::games_for_exe(&games, exe).as_slice() {
                [game] => {
                    // The targets the game has plus the one left out: `--target-exe` replaces the list.
                    let mut targets: Vec<String> =
                        crate::steam::target_for(&cfg, game).split(',').map(str::trim).filter(|t| !t.is_empty()).map(str::to_string).collect();
                    if !targets.iter().any(|t| t.eq_ignore_ascii_case(exe)) {
                        targets.push(exe.clone());
                    }
                    format!(
                        "With Steam closed, run `neural-forge-cli enable {} --target-exe {}` (or add {exe} in the Setup tab's target editor for {}), then start the game.",
                        game.appid,
                        crate::launch_options::shell_quote(&targets.join(",")),
                        game.name
                    )
                }
                _ => format!(
                    "Add {exe} to `NEURAL_FORGE_TARGET_EXE` in the game's launch options: `neural-forge-cli enable GAME --target-exe {}`, with the \
                     game's other targets in front, comma-separated (the option replaces the list), then start the game.",
                    crate::launch_options::shell_quote(exe)
                ),
            };
            Finding::new(
                CHECK,
                Severity::Warning,
                format!("the game ran but its target excluded {exe}, so Neural Forge stayed off in it"),
                event_line(e),
                Some(fix),
            )
        })
        .collect()
}

fn check_session_log(roots: &Roots, events: Result<&[state_log::Event], std::io::ErrorKind>, session: Option<&[state_log::Event]>) -> Vec<Finding> {
    const CHECK: &str = "last-session";
    let file = roots.state_dir.join(state_log::FILE_NAME);
    let shown = file.display().to_string();
    match events {
        Err(std::io::ErrorKind::NotFound) => {
            return vec![Finding::new(
                CHECK,
                Severity::Info,
                "no game has run with this version's layer yet (no state log)",
                format!("{shown} does not exist"),
                None,
            )];
        }
        Err(kind) => return vec![Finding::new(CHECK, Severity::Info, format!("the layer's state log cannot be read: {kind}"), shown, None)],
        Ok(_) => {}
    }
    let Some(session) = session.filter(|s| !s.is_empty()) else {
        return vec![Finding::new(CHECK, Severity::Info, "the layer's state log holds no events", shown, None)];
    };
    let first = &session[0];
    let header = format!("{shown}: the last session, {} (pid {}) from {}", first.process, first.pid, utc(first.time));
    let mut out = Vec::new();
    // The newest of the network's failure and recovery lines is the verdict.
    if let Some(e) = session.iter().rev().find(|e| e.kind == state_log::NATIVE_FAILED || e.kind == state_log::NATIVE_RECOVERED) {
        if e.kind == state_log::NATIVE_FAILED {
            out.push(Finding::new(
                CHECK,
                Severity::Warning,
                format!("the network failed in the last session and did not recover: {}", e.message),
                format!("{header}\n{}", event_line(e)),
                Some("Fix what the line names (a missing model: extract it in Setup; out of memory: lower the resolution), then restart the game.".into()),
            ));
        }
    }
    if let Some(e) = session.iter().rev().find(|e| e.kind == state_log::FENCE_TIMEOUT) {
        out.push(Finding::new(
            CHECK,
            Severity::Warning,
            "a GPU wait timed out in the last session (a driver stall without device loss): the game stuttered or froze",
            format!("{header}\n{}", event_line(e)),
            Some("Check the kernel log finding for an Xid at that time; if there is none, report this output.".into()),
        ));
    }
    if let Some(e) = session.iter().rev().find(|e| e.kind == state_log::DUPLICATE) {
        out.push(Finding::new(
            CHECK,
            Severity::Warning,
            "two copies of the layer were loaded in the last session; the second stayed inert",
            format!("{header}\n{}", event_line(e)),
            Some("Remove the extra implicit-layer manifest the line names (only the installed one should remain).".into()),
        ));
    }
    if out.is_empty() {
        let errors = [state_log::DEVICE_LOST, state_log::NATIVE_UNAVAILABLE];
        // Device loss and a device that cannot run the network have their own findings.
        let engaged = session.iter().any(|e| e.kind == state_log::ATTACH);
        let clean = !session.iter().any(|e| errors.contains(&e.kind.as_str()));
        let summary = match (engaged, clean) {
            (true, true) => "the last session engaged with no errors".to_string(),
            (true, false) => "the last session engaged; its errors are reported above".to_string(),
            (false, _) => "the last session wrote events but never engaged (the game never rendered steadily)".to_string(),
        };
        let lines = session.iter().map(event_line).collect::<Vec<_>>().join("\n");
        out.push(Finding::new(CHECK, if engaged { Severity::Ok } else { Severity::Info }, summary, format!("{header}\n{lines}"), None));
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_orphan_finding_agrees_in_number() {
        let one = crate::compat_tool::Orphaned { name: "a-NeuralForge".into(), to: "Proton-a-NeuralForge".into(), games: vec!["0".into()] };
        assert!(orphan_message(&one).starts_with("the default for every game is set to a-NeuralForge,"), "{}", orphan_message(&one));
        let two = crate::compat_tool::Orphaned { games: vec!["0".into(), "5".into()], ..one };
        assert!(orphan_message(&two).starts_with("the default for every game, app 5 are set to"), "{}", orphan_message(&two));
    }

    use super::*;

    /// The network's size for the VRAM check: on the finished frame the model's own raster (#63: half the frame at
    /// the Model resolution Performance), never the presented frame's.
    #[test]
    fn the_networks_size_is_the_models_raster_not_the_frames() {
        let h = neural_forge_protocol::ShmHeader::default();
        h.init_defaults();
        assert_eq!(network_size(&h), None);
        h.frame_width.store(2048, Ordering::Relaxed);
        h.frame_height.store(1536, Ordering::Relaxed);
        assert_eq!(network_size(&h), None, "the frame's size alone says nothing of the network's");
        h.layer_width.store(1024, Ordering::Relaxed);
        h.layer_height.store(768, Ordering::Relaxed);
        assert_eq!(network_size(&h), Some((1024, 768)));
        h.answered_w.store(1024, Ordering::Relaxed);
        h.answered_h.store(768, Ordering::Relaxed);
        h.layer_width.store(2048, Ordering::Relaxed);
        h.layer_height.store(1536, Ordering::Relaxed);
        assert_eq!(network_size(&h), Some((1024, 768)), "what the model answered at, over a raster just changed");
        h.preupscale_width.store(1188, Ordering::Relaxed);
        h.preupscale_height.store(891, Ordering::Relaxed);
        assert_eq!(network_size(&h), Some((1188, 891)), "held before the upscaler: DLSS's input");
    }

    /// The doctor summary of the NGX versions, with the caveat for a game still running.
    #[test]
    fn versions_summary_says_or_not_yet() {
        assert!(versions_summary(0, 0).contains("no game"));
        assert!(!versions_summary(3, 0).contains("no DLSS feature"));
        assert!(versions_summary(3, 1).ends_with("in 1 of them the last run created no DLSS feature (or not yet, while the game still runs)"));
    }

    fn chain_tool() -> crate::proton_tool::Tool {
        crate::proton_tool::Tool {
            name: "GE-Proton11-12-NeuralForge".into(),
            dir: "/c/GE-Proton11-12-NeuralForge".into(),
            source: "/c/GE-Proton11-12".into(),
            source_version: "GE-Proton11-12".into(),
            wrapper_sha256: "ab".into(),
            linked: None,
        }
    }

    /// A copy on a Wine too old (or unreadable) gets no "checks out" beside doctor's Wine failure; one that passes does.
    #[test]
    fn no_passing_chain_beside_an_unsupported_wine() {
        let t = chain_tool();
        let passed = crate::proton_tool::Chain { passed: vec!["_nvngx=b".into()], ..Default::default() };
        let ok = chain_verdict(&t, &passed, Source::Same);
        assert_eq!((ok.len(), ok[0].severity), (1, Severity::Ok));
        let old = crate::proton_tool::Chain { wine_unsupported: true, ..passed };
        assert!(chain_verdict(&t, &old, Source::Same).is_empty());
    }

    /// The fix for a degraded chain: starting Neural Forge remakes the script only while the source is there unchanged.
    #[test]
    fn degraded_chain_fix_follows_the_source() {
        let t = chain_tool();
        let c = crate::proton_tool::Chain { degraded: vec!["its proton script does not set ...".into()], ..Default::default() };
        let fix = |s| chain_verdict(&t, &c, s)[0].fix.clone().unwrap();
        assert!(fix(Source::Same).starts_with("Start Neural Forge"));
        assert!(fix(Source::Newer).contains("cannot make this copy's script again") && fix(Source::Newer).contains("proton-tool update"));
        assert!(fix(Source::Gone).contains("switch them on again"));
        let broken = crate::proton_tool::Chain { broken: vec!["no _nvngx=b".into()], ..Default::default() };
        assert!(chain_verdict(&t, &broken, Source::Newer)[0].fix.as_deref().unwrap().contains("proton-tool update"));
    }

    /// A core whose path lacks lower-case nvngx.dll (NVIDIA's DLSS DLLs refuse its calls) is warned about from the record.
    #[test]
    fn warns_about_a_core_path_without_nvngx_dll() {
        let record = |core: &str| {
            crate::ngx_versions::parse_record(&format!(
                "neural-forge-ngx-modules 1\nwrapper=4.6.2\nexe=g.exe\nstage=core-loaded\ncore\t_nvngx.dll\t1.0.0.0\t{core}\n"
            ))
            .unwrap()
        };
        let records = vec![
            ("1-g.txt".to_string(), None, record(r"C:\windows\system32\neural-forge\_nvngx.dll")),
            ("2-g.txt".to_string(), None, record(r"C:\nfc\_nvngx_core.dll")),
        ];
        let found = core_name_findings(&[], &records);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!((found[0].check, found[0].severity), ("ngx-core-name", Severity::Warning));
        assert!(found[0].summary.contains(r"C:\nfc\_nvngx_core.dll") && found[0].evidence.starts_with("2-g.txt"), "{found:?}");
        // One warning per game: the launch option's, not the record's too; a good core in the options says nothing.
        let cores = [("2", "Game", r"C:\nfc\_nvngx_core.dll".to_string()), ("1", "Other", r"C:\x\_nvngx.dll".to_string())];
        let found = core_name_findings(&cores, &records);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].summary.starts_with("Game's launch options"), "{found:?}");
        assert!(core_name_findings(&[("22", "G", "/x/core.dll".to_string())], &records).len() == 2, "another app id's record still warns");
    }
    use std::sync::atomic::AtomicU64;

    /// A fixture tree: every root under one temporary directory, the commands answering `smi`/`journal`.
    struct Fixture {
        dir: PathBuf,
        roots: Roots,
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn fixture(smi: CommandOutput, journal: CommandOutput) -> Fixture {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir =
            std::env::temp_dir().join(format!("neural-forge-doctor-{}-{}", std::process::id(), COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&dir);
        // The channel's directory must be private, as the real runtime dir is.
        std::fs::create_dir_all(dir.join("run")).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir.join("run"), std::fs::Permissions::from_mode(0o700)).unwrap();
        let roots = Roots {
            proc_root: dir.join("proc"),
            sys_root: dir.join("sys"),
            group_file: dir.join("etc/group"),
            config_file: dir.join("config/neural-forge/config.ini"),
            data_home: dir.join("data"),
            data_dir: dir.join("data/neural-forge"),
            state_dir: dir.join("state/neural-forge"),
            config_dir: dir.join("config/neural-forge"),
            binaries_dir: dir.join("data/neural-forge/binaries"),
            model_dir: dir.join("data/neural-forge/model"),
            shm_path: dir.join("run/shm.bin"),
            nvidia_smi: Box::new(move |_| smi.clone()),
            network_driver: Box::new(|| Ok(Vec::new())),
            journalctl: Box::new(move |_| journal.clone()),
            launch_option_state: None,
            steam_roots: Vec::new(),
            driver_lib_dirs: Vec::new(),
            ring_dir: dir.join("shm"),
        };
        Fixture { dir, roots }
    }

    #[test]
    fn amd_driver_findings_keep_exact_missing_features_and_do_not_claim_runtime_support() {
        let adapter = |amd| crate::driver::Adapter { name: "RDNA 4 fixture".into(), vendor: 0x1002, device: 0x7550, amd, nvidia: Err("not NVIDIA".into()) };
        let missing = check_amd_driver(Ok(vec![adapter(Err("AMD network requires shaderFloat8".into()))]));
        assert_eq!(missing[0].severity, Severity::Failure);
        assert!(missing[0].summary.contains("shaderFloat8"));
        let capable = check_amd_driver(Ok(vec![adapter(Ok(()))]));
        assert_eq!(capable[0].severity, Severity::Info);
        assert!(capable[0].summary.contains("AMD: finished frame only. Inside the upscaler: NVIDIA only"));
        let other = crate::driver::Adapter {
            name: "NVIDIA fixture".into(),
            vendor: 0x10de,
            device: 1,
            amd: Err("not AMD".into()),
            nvidia: Ok(neural_forge_network::launch::Kind::Cuda),
        };
        let mixed = check_amd_driver(Ok(vec![adapter(Err("RDNA 4 required".into())), other]));
        assert_eq!(mixed[0].severity, Severity::Info, "an unsupported secondary GPU must not fail the usable NVIDIA system");
    }

    #[test]
    fn amd_only_diagnosis_does_not_ask_for_nvidia_driver_or_proton_wrapper() {
        let mut f = quiet();
        f.roots.network_driver = Box::new(|| {
            Ok(vec![crate::driver::Adapter { name: "RDNA 4 fixture".into(), vendor: 0x1002, device: 0x7550, amd: Ok(()), nvidia: Err("not NVIDIA".into()) }])
        });
        f.roots.nvidia_smi = Box::new(|_| panic!("AMD diagnosis must not run nvidia-smi"));
        let findings = run(&f.roots);
        assert!(findings.iter().all(|f| !matches!(f.check, "nvidia-module" | "proton" | "compute-capability")));
        assert!(findings.iter().any(|f| f.summary.contains("AMD: finished frame only")));
    }

    fn quiet() -> Fixture {
        fixture(CommandOutput::Missing, CommandOutput::Ran(String::new()))
    }

    fn write(path: &Path, text: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    /// The channel at the fixture's path, as a game's layer would leave it.
    fn channel(f: &Fixture) -> neural_forge_protocol::mapping::Mapping {
        neural_forge_protocol::mapping::open_path(&f.roots.shm_path.to_string_lossy()).unwrap()
    }

    fn find<'a>(findings: &'a [Finding], check: &str) -> Vec<&'a Finding> {
        findings.iter().filter(|f| f.check == check).collect()
    }

    /// 4.0 needs the NGX wrapper installed and matching the driver's NGX core: a missing wrapper, or a core with a
    /// function the wrapper does not forward, is a failure; one it fully forwards is fine.
    #[test]
    fn the_ngx_wrapper_must_be_installed_and_forward_the_driver_s_core() {
        let mut f = fixture(CommandOutput::Missing, CommandOutput::Missing);
        let missing = check_proton(&f.roots);
        assert_eq!((missing[0].check, missing[0].severity), ("proton", Severity::Failure));
        assert!(missing[0].summary.contains("not installed"), "{}", missing[0].summary);
        // The test binary itself as both DLLs: not PE32+ exports, so the core reads as unreadable (a failure).
        let wrapper = f.roots.data_dir.join(crate::proton_tool::WRAPPER);
        std::fs::create_dir_all(wrapper.parent().unwrap()).unwrap();
        std::fs::write(&wrapper, b"MZ").unwrap();
        let lib = f.dir.join("lib");
        std::fs::create_dir_all(lib.join("nvidia/wine")).unwrap();
        std::fs::write(lib.join("nvidia/wine/_nvngx.dll"), b"MZ").unwrap();
        f.roots.driver_lib_dirs = vec![lib.clone()];
        let unreadable = check_proton(&f.roots);
        assert_eq!(unreadable[0].severity, Severity::Failure, "{unreadable:?}");
        std::fs::remove_file(lib.join("nvidia/wine/_nvngx.dll")).unwrap();
        let no_core = check_proton(&f.roots);
        assert!(no_core[0].summary.contains("not installed with the driver"), "{no_core:?}");
    }

    /// A minimal PE32+ exporting `names`.
    fn pe(names: &[&str]) -> Vec<u8> {
        let mut b = vec![0u8; 0x2000];
        b[..2].copy_from_slice(b"MZ");
        b[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        b[0x80..0x84].copy_from_slice(b"PE\0\0");
        b[0x86..0x88].copy_from_slice(&1u16.to_le_bytes());
        b[0x94..0x96].copy_from_slice(&240u16.to_le_bytes());
        let opt = 0x98;
        b[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes());
        b[opt + 112..opt + 116].copy_from_slice(&0x1000u32.to_le_bytes());
        let sh = opt + 240;
        b[sh + 8..sh + 12].copy_from_slice(&0x1e00u32.to_le_bytes());
        b[sh + 12..sh + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        b[sh + 20..sh + 24].copy_from_slice(&0x200u32.to_le_bytes());
        b[0x200 + 24..0x200 + 28].copy_from_slice(&(names.len() as u32).to_le_bytes());
        b[0x200 + 32..0x200 + 36].copy_from_slice(&0x1040u32.to_le_bytes());
        let mut at = 0x600;
        for (k, name) in names.iter().enumerate() {
            b[0x240 + 4 * k..0x244 + 4 * k].copy_from_slice(&((at - 0x200 + 0x1000) as u32).to_le_bytes());
            b[at..at + name.len()].copy_from_slice(name.as_bytes());
            at += name.len() + 1;
        }
        b
    }

    /// Both directions: a core function the wrapper does not forward and a watched one the core lacks are failures; a
    /// forwarded one the core lacks is a warning (the wrapper answers it with NGX's failure code).
    #[test]
    fn the_wrapper_and_the_core_are_compared_both_ways() {
        let f = quiet();
        let core = f.dir.join("core.dll");
        let hooked: Vec<&str> = crate::proton_tool::HOOKED.to_vec();
        let ours: Vec<String> = hooked.iter().chain(&["NVSDK_NGX_A", "NVSDK_NGX_B"]).map(|s| s.to_string()).collect();
        std::fs::write(&core, pe(&[hooked.as_slice(), &["NVSDK_NGX_A", "NVSDK_NGX_C"]].concat())).unwrap();
        let v = compare_exports(&core, Some(&ours));
        let by = |sev| v.iter().filter(|f| f.severity == sev).collect::<Vec<_>>();
        assert_eq!(by(Severity::Warning).len(), 1, "{v:#?}");
        assert!(by(Severity::Warning)[0].evidence.ends_with(": NVSDK_NGX_B") && by(Severity::Warning)[0].summary.contains("failure code"));
        assert_eq!(by(Severity::Failure).len(), 1, "{v:#?}");
        assert!(by(Severity::Failure)[0].evidence.ends_with(": NVSDK_NGX_C") && by(Severity::Failure)[0].summary.contains("does not forward"));
        std::fs::write(&core, pe(&hooked[1..])).unwrap();
        let v = compare_exports(&core, Some(&ours[..hooked.len()]));
        assert_eq!((v.len(), v[0].severity), (1, Severity::Failure), "{v:#?}");
        assert!(v[0].summary.contains("does not load") && v[0].evidence.ends_with(hooked[0]), "{v:#?}");
        std::fs::write(&core, pe(&hooked)).unwrap();
        let v = compare_exports(&core, Some(&ours[..hooked.len()]));
        assert_eq!((v.len(), v[0].severity), (1, Severity::Ok), "{v:#?}");
        // The wrapper's own DllMain export is its entry point, not an NGX function the core should have.
        let with_entry: Vec<String> = ours[..hooked.len()].iter().cloned().chain(["DllMain".to_string()]).collect();
        let v = compare_exports(&core, Some(&with_entry));
        assert_eq!((v.len(), v[0].severity), (1, Severity::Ok), "{v:#?}");
        assert_eq!(compare_exports(&core, None)[0].severity, Severity::Failure, "an unreadable wrapper");
    }

    /// A copy on old Wine, a copy holding another wrapper, a copy whose source is gone and a running game's ring of
    /// another version are each said.
    #[test]
    fn copies_and_rings_that_cannot_work_are_reported() {
        let mut f = quiet();
        let wrapper = f.roots.data_dir.join(crate::proton_tool::WRAPPER);
        write(&wrapper, "MZ new");
        let steam = f.dir.join("steam");
        let copy = steam.join("compatibilitytools.d/GE-Proton9-27-NeuralForge");
        write(&copy.join(crate::proton_tool::MARKER), "source=/nowhere\nsource_version=GE-Proton9-27\nwrapper_sha256=0123456789abcdef\n");
        write(&copy.join("files/lib/wine/x86_64-unix/ntdll.so"), "\0wine-9.0\0");
        f.roots.steam_roots = vec![crate::steam::Root { path: steam, flatpak: false }];
        write(&f.roots.ring_dir.join(format!("neural-forge-ngx-{}.ring", std::process::id())), "NFNGXRG1\x01\0\0\0");
        let v = check_proton(&f.roots);
        let has = |sev, text: &str| v.iter().any(|x| x.severity == sev && x.summary.contains(text));
        assert!(has(Severity::Failure, "GE-Proton9-27-NeuralForge cannot hand Neural Forge DLSS's parameters: it is built on Wine 9.0"), "{v:#?}");
        assert!(has(Severity::Warning, "holds another NGX wrapper"), "{v:#?}");
        assert!(has(Severity::Info, "which is no longer installed: the copy keeps working"), "{v:#?}");
        assert!(!has(Severity::Info, "was made from an older"), "a source that is gone is not a newer one: {v:#?}");
        assert!(v.iter().any(|x| x.check == "ngx-ring" && x.summary.contains("ring version 1")), "{v:#?}");
        assert!(!has(Severity::Warning, "Steam Cloud"), "a GE copy's name says Proton: {v:#?}");
    }

    /// A copy named without "Proton" whose source is gone says what Make again does as the code does it: a copy of the
    /// same version under the new name takes its games, another tool there stops the rename.
    #[test]
    fn a_renamed_copy_s_fix_follows_what_make_again_does() {
        let mut f = quiet();
        write(&f.roots.data_dir.join(crate::proton_tool::WRAPPER), "MZ");
        let steam = f.dir.join("steam");
        let tools = steam.join("compatibilitytools.d");
        let marker = |source: &str| format!("source={source}\nsource_version=experimental-11.0\nwrapper_sha256=ab\n");
        let old = tools.join("experimental-11.0-NeuralForge");
        write(&old.join(crate::proton_tool::MARKER), &marker("/gone/Proton - Experimental"));
        write(&old.join("files/lib/wine/x86_64-unix/ntdll.so"), "\0wine-11.0\0");
        f.roots.steam_roots = vec![crate::steam::Root { path: steam, flatpak: false }];
        let fix = |f: &Fixture| {
            let v = check_proton(&f.roots);
            let found = v.iter().find(|x| x.severity == Severity::Warning && x.summary.contains("Steam Cloud can't sync")).unwrap_or_else(|| panic!("{v:#?}"));
            found.fix.clone().unwrap()
        };
        assert!(fix(&f).contains("renamed to Proton-experimental-11.0-NeuralForge in place"));
        // A Neural Forge copy of that version from another path: the games move to it and this copy goes.
        let new = tools.join("Proton-experimental-11.0-NeuralForge");
        write(&new.join(crate::proton_tool::MARKER), &marker("/elsewhere/Proton - Experimental"));
        write(&new.join("files/lib/wine/x86_64-unix/ntdll.so"), "\0wine-11.0\0");
        write(&new.join("proton"), "#!/usr/bin/env python3\n");
        write(&new.join("compatibilitytool.vdf"), &crate::proton_tool::manifest("Proton-experimental-11.0-NeuralForge"));
        let text = fix(&f);
        assert!(text.contains("the games move to Proton-experimental-11.0-NeuralForge and this copy is removed"), "{text}");
        // Another tool under the name: not renamed.
        std::fs::remove_file(new.join(crate::proton_tool::MARKER)).unwrap();
        let text = fix(&f);
        assert!(text.contains("is another tool"), "{text}");
    }

    /// Games set to a missing `X-NeuralForge` while the renamed copy is there (a rename that stopped before the games
    /// moved) are reported with the way out.
    #[test]
    fn games_left_on_the_old_name_of_a_renamed_copy_are_reported() {
        let mut f = quiet();
        write(&f.roots.data_dir.join(crate::proton_tool::WRAPPER), "MZ");
        let steam = f.dir.join("steam");
        let copy = steam.join("compatibilitytools.d/Proton-experimental-11.0-NeuralForge");
        write(&copy.join(crate::proton_tool::MARKER), "source=/gone\nsource_version=experimental-11.0\nwrapper_sha256=ab\n");
        write(&copy.join("files/lib/wine/x86_64-unix/ntdll.so"), "\0wine-11.0\0");
        write(
            &steam.join("config/config.vdf"),
            "\"InstallConfigStore\"\n{\n\t\"Software\"\n\t{\n\t\t\"Valve\"\n\t\t{\n\t\t\t\"Steam\"\n\t\t\t{\n\t\t\t\t\"CompatToolMapping\"\n\t\t\t\t{\n\t\t\t\t\t\"0\"\n\t\t\t\t\t{\n\t\t\t\t\t\t\"name\"\t\t\"experimental-11.0-NeuralForge\"\n\t\t\t\t\t}\n\t\t\t\t}\n\t\t\t}\n\t\t}\n\t}\n}\n",
        );
        f.roots.steam_roots = vec![crate::steam::Root { path: steam, flatpak: false }];
        let v = check_proton(&f.roots);
        let found = v.iter().find(|x| x.summary.contains("which is not installed")).unwrap_or_else(|| panic!("{v:#?}"));
        assert_eq!(found.severity, Severity::Warning);
        assert!(found.summary.contains("the default for every game") && found.summary.contains("Proton-experimental-11.0-NeuralForge"), "{found:#?}");
        assert!(found.fix.as_deref().unwrap().contains("the games move to Proton-experimental-11.0-NeuralForge"), "{found:#?}");
    }

    /// A switched-on game without a Proton of its own runs with Steam's default for every game: on a Neural Forge copy
    /// there, it is on the Neural Forge Proton.
    #[test]
    fn a_game_on_the_default_neural_forge_proton_is_on_it() {
        let mut f = quiet();
        write(&f.roots.data_dir.join(crate::proton_tool::WRAPPER), "MZ");
        let steam = f.dir.join("steam");
        let copy = steam.join("compatibilitytools.d/Proton-experimental-11.0-NeuralForge");
        write(&copy.join(crate::proton_tool::MARKER), "source=/gone\nsource_version=experimental-11.0\nwrapper_sha256=ab\n");
        write(&copy.join("files/lib/wine/x86_64-unix/ntdll.so"), "\0wine-11.0\0");
        write(
            &steam.join("config/config.vdf"),
            "\"InstallConfigStore\"\n{\n\t\"Software\"\n\t{\n\t\t\"Valve\"\n\t\t{\n\t\t\t\"Steam\"\n\t\t\t{\n\t\t\t\t\"CompatToolMapping\"\n\t\t\t\t{\n\t\t\t\t\t\"0\"\n\t\t\t\t\t{\n\t\t\t\t\t\t\"name\"\t\t\"Proton-experimental-11.0-NeuralForge\"\n\t\t\t\t\t}\n\t\t\t\t}\n\t\t\t}\n\t\t}\n\t}\n}\n",
        );
        write(
            &steam.join("steamapps/appmanifest_4242.acf"),
            "\"AppState\"\n{\n\t\"appid\"\t\t\"4242\"\n\t\"name\"\t\t\"Game\"\n\t\"installdir\"\t\t\"Game\"\n}\n",
        );
        write(&steam.join("steamapps/common/Game/Game.exe"), "MZ");
        write(
            &steam.join("userdata/1/config/localconfig.vdf"),
            "\"UserLocalConfigStore\"\n{\n\t\"Software\"\n\t{\n\t\t\"Valve\"\n\t\t{\n\t\t\t\"Steam\"\n\t\t\t{\n\t\t\t\t\"apps\"\n\t\t\t\t{\n\t\t\t\t\t\"4242\"\n\t\t\t\t\t{\n\t\t\t\t\t\t\"LaunchOptions\"\t\t\"NEURAL_FORGE_ENABLE=1 %command%\"\n\t\t\t\t\t}\n\t\t\t\t}\n\t\t\t}\n\t\t}\n\t}\n}\n",
        );
        f.roots.steam_roots = vec![crate::steam::Root { path: steam, flatpak: false }];
        let v = check_proton(&f.roots);
        let found = v.iter().find(|x| x.summary.starts_with("Game ")).unwrap_or_else(|| panic!("{v:#?}"));
        assert_eq!((found.severity, found.summary.as_str()), (Severity::Ok, "Game runs with a Neural Forge Proton"), "{found:#?}");
        assert!(found.evidence.contains("Steam's default for every game"), "{found:#?}");
    }

    /// A copy an older Neural Forge named without "Proton" (#71) is said, with the name Make again gives it.
    #[test]
    fn a_copy_named_without_proton_is_reported_for_steam_cloud() {
        let mut f = quiet();
        write(&f.roots.data_dir.join(crate::proton_tool::WRAPPER), "MZ");
        let steam = f.dir.join("steam");
        let source = f.dir.join("lib/steamapps/common/Proton - Experimental");
        write(&source.join("proton"), "#!/bin/sh\n");
        write(&source.join("version"), "1 experimental-11.0-20261105c-x86_64\n");
        let copy = steam.join("compatibilitytools.d/experimental-11.0-20261105c-x86_64-NeuralForge");
        write(
            &copy.join(crate::proton_tool::MARKER),
            &format!("source={}\nsource_version=experimental-11.0-20261105c-x86_64\nwrapper_sha256=ab\n", source.display()),
        );
        write(&copy.join("files/lib/wine/x86_64-unix/ntdll.so"), "\0wine-11.0\0");
        f.roots.steam_roots = vec![crate::steam::Root { path: steam, flatpak: false }];
        let v = check_proton(&f.roots);
        let found = v.iter().find(|x| x.severity == Severity::Warning && x.summary.contains("Steam Cloud can't sync")).unwrap_or_else(|| panic!("{v:#?}"));
        assert!(found.summary.contains("experimental-11.0-20261105c-x86_64-NeuralForge"), "{found:#?}");
        assert!(found.fix.as_deref().unwrap().contains("Proton-experimental-11.0-20261105c-x86_64-NeuralForge"), "{found:#?}");
        // The source moved on since: Make again makes the copy of its current version, so that is the name said.
        write(&source.join("version"), "1 experimental-11.0-20261112a-x86_64\n");
        let v = check_proton(&f.roots);
        let found = v.iter().find(|x| x.severity == Severity::Warning && x.summary.contains("Steam Cloud can't sync")).unwrap_or_else(|| panic!("{v:#?}"));
        let fix = found.fix.as_deref().unwrap();
        assert!(fix.contains("the new copy is named Proton-experimental-11.0-20261112a-x86_64-NeuralForge"), "{found:#?}");
        assert!(!fix.contains("20261105c"), "{found:#?}");
        assert!(v.iter().any(|x| x.severity == Severity::Info && x.summary.contains("was made from an older")), "{v:#?}");
        // The source gone: renamed in place under its own version's name.
        std::fs::remove_dir_all(&source).unwrap();
        let v = check_proton(&f.roots);
        let found = v.iter().find(|x| x.severity == Severity::Warning && x.summary.contains("Steam Cloud can't sync")).unwrap_or_else(|| panic!("{v:#?}"));
        let fix = found.fix.as_deref().unwrap();
        assert!(
            fix.contains("is no longer installed") && fix.contains("renamed to Proton-experimental-11.0-20261105c-x86_64-NeuralForge in place"),
            "{found:#?}"
        );
        assert!(fix.contains("Make again") && fix.contains("when Steam starts or the game next runs"), "{found:#?}");
        assert!(!v.iter().any(|x| x.summary.contains("the copy keeps working as it is")), "not \"nothing to do\": {v:#?}");
    }

    /// A running game whose copy still holds the wrapper of the ring version before (no subrects) is said; one of the
    /// version this layer reads is not.
    #[test]
    fn a_ring_of_the_version_before_is_reported() {
        let f = quiet();
        write(&f.roots.data_dir.join(crate::proton_tool::WRAPPER), "MZ");
        let ring = f.roots.ring_dir.join(format!("neural-forge-ngx-{}.ring", std::process::id()));
        write(&ring, "NFNGXRG1\x02\0\0\0");
        let v = check_proton(&f.roots);
        let found = v.iter().find(|x| x.check == "ngx-ring").expect("reported");
        assert!(found.summary.contains("ring version 2") && found.summary.contains("reads version 3"), "{found:#?}");
        let mut current = b"NFNGXRG1".to_vec();
        current.extend(crate::proton_tool::RING_VERSION.to_le_bytes());
        std::fs::write(&ring, current).unwrap();
        assert!(!check_proton(&f.roots).iter().any(|x| x.check == "ngx-ring"), "the version read");
    }

    fn one<'a>(findings: &'a [Finding], check: &str) -> &'a Finding {
        let found = find(findings, check);
        assert_eq!(found.len(), 1, "{check}: {findings:#?}");
        found[0]
    }

    fn manifest(f: &Fixture, library: &Path) {
        write(
            &f.roots.data_home.join("vulkan/implicit_layer.d/neural_forge_layer.json"),
            &format!(r#"{{"layer": {{"name": "VK_LAYER_neuralforge_neural", "library_path": "{}"}}}}"#, library.display()),
        );
    }

    #[test]
    fn severities_sort_worst_first_and_only_failure_fails() {
        let mut v = vec![
            Finding::new("a", Severity::Ok, "", "", None),
            Finding::new("b", Severity::Failure, "", "", None),
            Finding::new("c", Severity::Info, "", "", None),
            Finding::new("d", Severity::Warning, "", "", None),
            Finding::new("e", Severity::Failure, "", "", None),
        ];
        sort_worst_first(&mut v);
        assert_eq!(v.iter().map(|f| f.check).collect::<String>(), "bedca");
        assert!(any_failure(&v));
        assert!(!any_failure(&v[2..]));
    }

    #[test]
    fn the_text_has_each_finding_with_its_evidence_and_fix_and_a_count() {
        let v = vec![
            Finding::new("model", Severity::Failure, "the model is missing", "line one\nline two", Some("extract it".into())),
            Finding::new("gpu", Severity::Ok, "RTX 5070", "/proc/x", None),
        ];
        let text = render_text(&v);
        assert!(
            text.starts_with("[FAILURE] model: the model is missing\n    line one\n    line two\n    fix: extract it\n[ok] gpu: RTX 5070\n    /proc/x\n"),
            "{text}"
        );
        assert!(text.ends_with("1 failure(s), 0 warning(s), 0 note(s), 1 ok\n"), "{text}");
    }

    #[test]
    fn the_original_checks_report_a_missing_config_and_model() {
        let f = quiet();
        let v = run(&f.roots);
        // Nothing on the way from installing to playing writes config.ini: missing means the defaults apply.
        assert_eq!(one(&v, "config").severity, Severity::Info);
        assert_eq!(one(&v, "config").summary, "no saved settings yet: the defaults apply");
        assert_eq!(one(&v, "model").severity, Severity::Failure);
        assert_eq!(one(&v, "nvngx-dll").severity, Severity::Info, "the DLL is only needed to extract");
        assert_eq!(one(&v, "user-dirs").severity, Severity::Ok, "they can be created");
        assert_eq!(one(&v, "channel").severity, Severity::Info, "no channel yet");
        // Worst first.
        assert!(v.windows(2).all(|w| w[0].severity >= w[1].severity));
    }

    #[test]
    fn a_present_config_and_model_are_ok() {
        let f = quiet();
        write(&f.roots.config_file, "");
        let bytes = [1u8; 16];
        let tensors = [crate::model::Tensor { name: "block0.layer0.layer".into(), block: 0, layer: 0, parameter: "layer".into(), bytes: &bytes }];
        let put = |network| {
            let dir = crate::model::network_dir(&f.roots.model_dir, network);
            for (rel, data) in crate::model::build_model(&tensors, network, [310, 9, 16, 0], "00").unwrap() {
                std::fs::create_dir_all(dir.join(&rel).parent().unwrap()).unwrap();
                std::fs::write(dir.join(&rel), data).unwrap();
            }
        };
        put(crate::model::Network::Full);
        write(&f.roots.binaries_dir.join("nvngx_dlssnr.dll"), "");
        let v = run(&f.roots);
        assert_eq!(one(&v, "config").severity, Severity::Ok);
        assert_eq!(one(&v, "model").summary, "the model is extracted and intact (full network, build 310.9.16.0; the full network is chosen)");
        assert_eq!(one(&v, "nvngx-dll").severity, Severity::Ok);
        // The small network chosen but not extracted: the full one runs, and the doctor says so.
        write(&f.roots.config_file, "set_network=1\n");
        let m = one(&run(&f.roots), "model").clone();
        assert_eq!((m.severity, m.summary.as_str()), (Severity::Warning, "the small network is chosen but not extracted: the full network runs instead"));
        put(crate::model::Network::Small);
        assert_eq!(
            one(&run(&f.roots), "model").summary,
            "the model is extracted and intact (full network, build 310.9.16.0; small network, build 310.9.16.0; the small network is chosen)"
        );
        // A stage file that no longer matches the manifest: damaged, not OK.
        let stages = crate::model::network_dir(&f.roots.model_dir, crate::model::Network::Small).join("model");
        let first = std::fs::read_dir(stages).unwrap().flatten().map(|e| e.path()).find(|p| std::fs::metadata(p).unwrap().len() > 0).unwrap();
        std::fs::write(&first, [9u8; 16]).unwrap();
        let m = one(&run(&f.roots), "model").clone();
        assert_eq!((m.severity, m.summary.as_str()), (Severity::Failure, "the extracted small network is damaged: the network cannot load it"));
        // Damaged but not chosen: a warning, until a game's own setting chooses it.
        write(&f.roots.config_file, "set_network=0\n");
        let m = one(&run(&f.roots), "model").clone();
        assert_eq!(
            (m.severity, m.summary.as_str()),
            (Severity::Warning, "the extracted small network is damaged: it cannot load if chosen (the full network is chosen)")
        );
        write(&f.roots.config_file.with_file_name("games.ini"), "[1091500]\nset_network=1\n");
        assert_eq!(one(&run(&f.roots), "model").severity, Severity::Failure, "a game's own setting loads it");
    }

    #[test]
    fn a_config_that_exists_but_cannot_be_read_fails() {
        let f = quiet();
        // A directory where the file goes: it exists, and reading it fails with something other than NotFound.
        std::fs::create_dir_all(&f.roots.config_file).unwrap();
        let c = check_config(&f.roots);
        assert_eq!((c.severity, c.summary.as_str()), (Severity::Failure, "the config file cannot be read"));
        assert!(c.evidence.contains("cannot be read"), "{}", c.evidence);
        assert!(c.fix.as_deref().is_some_and(|fix| fix.contains("move it aside")), "{:?}", c.fix);
        // Readable again: OK.
        std::fs::remove_dir(&f.roots.config_file).unwrap();
        write(&f.roots.config_file, "set_intensity=0.5\n");
        assert_eq!(check_config(&f.roots).severity, Severity::Ok);
    }

    #[test]
    fn the_manifest_must_exist_parse_and_point_at_the_library() {
        let f = quiet();
        let check = || check_manifest(&f.roots);
        assert!(check().summary.contains("not installed"));
        write(&f.roots.data_home.join("vulkan/implicit_layer.d/neural_forge_layer.json"), "{ not json");
        assert!(check().summary.contains("not valid JSON"));
        write(&f.roots.data_home.join("vulkan/implicit_layer.d/neural_forge_layer.json"), r#"{"layer": {}}"#);
        assert!(check().summary.contains("names no library"));
        let library = f.dir.join("lib/neural-forge/libneural_forge_layer.so");
        manifest(&f, &library);
        let missing = check();
        assert_eq!(missing.severity, Severity::Failure);
        assert!(missing.summary.contains("does not exist") && missing.evidence.contains("libneural_forge_layer.so"));
        write(&library, "");
        assert_eq!(check().severity, Severity::Ok);
    }

    #[test]
    fn the_gpu_model_and_driver_version_are_read() {
        let f = quiet();
        write(&f.roots.sys_root.join("module/nvidia/version"), "615.78.08\n");
        write(&f.roots.proc_root.join("driver/nvidia/gpus/0000:01:00.0/information"), "Model: \t\t NVIDIA GeForce RTX 5070\nIRQ:   16\n");
        let v = check_gpu(&f.roots);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].severity, Severity::Ok);
        assert_eq!(v[0].summary, "NVIDIA GeForce RTX 5070, driver 615.78.08");
        assert!(v[0].evidence.contains("information: Model: NVIDIA GeForce RTX 5070"));
    }

    #[test]
    fn a_missing_kernel_module_is_its_own_failure() {
        let f = quiet();
        write(&f.roots.proc_root.join("driver/nvidia/gpus/0000:01:00.0/information"), "Model: RTX\n");
        let v = check_gpu(&f.roots);
        assert_eq!((v[0].check, v[0].severity), ("nvidia-module", Severity::Failure));
        write(&f.roots.sys_root.join("module/nvidia/version"), "615.78.08\n");
        std::fs::remove_dir_all(f.roots.proc_root.join("driver")).unwrap();
        let v = check_gpu(&f.roots);
        assert_eq!((v[0].check, v[0].severity), ("gpu", Severity::Failure));
    }

    #[test]
    fn compute_capability_parses_as_major_times_ten_plus_minor() {
        assert_eq!(parse_compute_cap("8.9"), Some(89));
        assert_eq!(parse_compute_cap(" 12.0 "), Some(120));
        assert_eq!(parse_compute_cap("8.6"), Some(86));
        assert_eq!(parse_compute_cap("[N/A]"), None);
        assert_eq!(parse_compute_cap("8.10"), None);
        let gpu = parse_gpu_line("NVIDIA GeForce RTX 5070, 12.0, 12227, 10718");
        assert_eq!((gpu.compute, gpu.total_mib, gpu.free_mib), (Some(120), Some(12227), Some(10718)));
    }

    #[test]
    fn a_card_below_8_9_is_unsupported_and_no_nvidia_smi_says_nothing() {
        let smi = |text: &str| query_gpus(&fixture(CommandOutput::Ran(text.into()), CommandOutput::Missing).roots);
        let v = check_compute_capability(&smi("NVIDIA GeForce RTX 3080, 8.6, 10240, 9000\n"));
        assert_eq!(v[0].severity, Severity::Failure);
        assert!(v[0].summary.contains("RTX 3080 (compute capability 8.6) cannot run the network"), "{}", v[0].summary);
        assert!(v[0].evidence.contains("nvidia-smi: NVIDIA GeForce RTX 3080, 8.6"));
        let v = check_compute_capability(&smi("NVIDIA GeForce RTX 4060, 8.9, 8188, 7000\n"));
        assert_eq!(v[0].severity, Severity::Ok);
        let v = check_compute_capability(&smi("NVIDIA GeForce RTX 5070, 12.0, 12227, 10718\n"));
        assert_eq!(v[0].summary, "NVIDIA GeForce RTX 5070 has compute capability 12.0");
        // A 30-series beside a 40-series: the able card counts.
        let v = check_compute_capability(&smi("NVIDIA GeForce RTX 3060, 8.6, 12288, 11000\nNVIDIA GeForce RTX 4090, 8.9, 24564, 23000\n"));
        assert_eq!(v[0].severity, Severity::Ok);
        assert!(check_compute_capability(&Gpus::Missing).is_empty());
        assert_eq!(check_compute_capability(&Gpus::Failed("exit status: 9".into()))[0].severity, Severity::Info);
    }

    #[test]
    fn the_game_on_the_channel_is_checked_against_the_tested_games() {
        use neural_forge_protocol::enums::preupscale_state;
        let hdr = neural_forge_protocol::ShmHeader::default();
        hdr.init_defaults();
        assert!(check_game_compat(&hdr).is_none(), "no game, nothing to say");
        hdr.set_game_name("Unknown.exe");
        let f = check_game_compat(&hdr).unwrap();
        assert_eq!(f.severity, Severity::Info);
        assert!(f.summary.starts_with("Unknown.exe is not among the tested games"), "{}", f.summary);
        hdr.set_game_name("Cyberpunk2077.exe");
        hdr.running_game.store(1091500, Ordering::Relaxed);
        let f = check_game_compat(&hdr).unwrap();
        assert_eq!(f.severity, Severity::Ok);
        assert!(f.summary.starts_with("Cyberpunk 2077 is a tested game. Tested in "), "{}", f.summary);
        // Running now on the finished frame, though tested before the upscaler and after DLSS: a warning.
        hdr.preupscale_state.store(preupscale_state::IDENTIFIED, Ordering::Relaxed);
        let beat = std::sync::atomic::AtomicBool::new(true);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                while beat.load(Ordering::Relaxed) {
                    hdr.layer_heartbeat.fetch_add(1, Ordering::Relaxed);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
            });
            let f = check_game_compat(&hdr).unwrap();
            assert_eq!(f.severity, Severity::Warning, "{}", f.summary);
            assert!(f.summary.contains("the model runs DLSS input identified, not holding now, but in testing it ran before the upscaler"), "{}", f.summary);
            hdr.preupscale_state.store(preupscale_state::HOLDING_AFTER, Ordering::Relaxed);
            assert_eq!(check_game_compat(&hdr).unwrap().severity, Severity::Ok, "after DLSS is its Ray Reconstruction placement");
            hdr.preupscale_state.store(preupscale_state::WAITING, Ordering::Relaxed);
            assert_eq!(check_game_compat(&hdr).unwrap().severity, Severity::Ok, "waiting (a menu) is not compared");
            hdr.preupscale_state.store(preupscale_state::NO_WRAPPER, Ordering::Relaxed);
            assert_eq!(check_game_compat(&hdr).unwrap().severity, Severity::Ok, "no wrapper is the Proton check's");
            hdr.preupscale_state.store(preupscale_state::HOLDING_BOTH, Ordering::Relaxed);
            assert_eq!(check_game_compat(&hdr).unwrap().severity, Severity::Ok, "the passes' own placements are a setting");
            hdr.preupscale_state.store(preupscale_state::IDENTIFIED, Ordering::Relaxed);
            hdr.set_preupscale_reason("the render size changed");
            let f = check_game_compat(&hdr).unwrap();
            assert!(f.summary.contains("not holding now (\"the render size changed\"), but"), "{}", f.summary);
            beat.store(false, Ordering::Relaxed);
        });
    }

    #[test]
    fn vram_below_the_networks_need_at_the_games_size_warns() {
        assert_eq!(network_need(1485, 836).mib, 377);
        assert_eq!(network_need(1920, 1080).mib, 500);
        assert_eq!(network_need(2560, 1440).mib, 729);
        // Beyond 4K the need keeps growing with the pixel count (it is not the 4K figure).
        assert_eq!(network_need(7680, 4320).mib, 5119);
        let gpus = |free: u64| Gpus::Listed(vec![parse_gpu_line(&format!("NVIDIA GeForce RTX 5070, 12.0, 12227, {free}"))]);
        let hdr = neural_forge_protocol::ShmHeader::default();
        hdr.init_defaults();
        // No game size yet: a note.
        assert_eq!(check_vram(&gpus(500), Some(&hdr), false)[0].severity, Severity::Info);
        hdr.preupscale_width.store(2228, Ordering::Relaxed);
        hdr.preupscale_height.store(1253, Ordering::Relaxed);
        let low = check_vram(&gpus(500), Some(&hdr), false);
        assert_eq!(low[0].severity, Severity::Warning);
        assert!(low[0].summary.contains("below the 607 MiB the network needs at 2228x1253"), "{}", low[0].summary);
        assert!(low[0].evidence.ends_with("the network needs about 607 MiB there (measured 607 MiB at 2228x1253)"), "{}", low[0].evidence);
        // An ultrawide frame between two measured sizes: interpolated (918 MiB), not the 4K figure (1415).
        hdr.preupscale_width.store(3440, Ordering::Relaxed);
        hdr.preupscale_height.store(1440, Ordering::Relaxed);
        let wide = check_vram(&gpus(1000), Some(&hdr), false);
        assert_eq!(wide[0].severity, Severity::Ok, "{}", wide[0].summary);
        assert_eq!(wide[0].summary, "1000 MiB VRAM free, enough for the network at 3440x1440 (918 MiB)");
        assert!(wide[0].evidence.contains("from the 729 MiB measured at 2560x1440 and the 1415 MiB at 3840x2160"), "{}", wide[0].evidence);
        hdr.preupscale_width.store(2228, Ordering::Relaxed);
        hdr.preupscale_height.store(1253, Ordering::Relaxed);
        assert_eq!(check_vram(&gpus(4000), Some(&hdr), false)[0].severity, Severity::Ok);
        // Running: the network is already in what is used.
        let running = check_vram(&gpus(300), Some(&hdr), true);
        assert_eq!(running[0].severity, Severity::Ok);
        assert!(running[0].summary.starts_with("the network is running at 2228x1253"), "{}", running[0].summary);
    }

    /// A closed game's channel keeps `native_running` set: only a moving heartbeat says the network is resident.
    #[test]
    fn a_closed_games_channel_is_not_a_running_network() {
        let hdr = neural_forge_protocol::ShmHeader::default();
        hdr.init_defaults();
        hdr.layer_heartbeat.store(309419, Ordering::Relaxed);
        assert!(!layer_alive(&hdr));
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    hdr.layer_heartbeat.fetch_add(1, Ordering::Relaxed);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
            });
            assert!(layer_alive(&hdr));
            stop.store(true, Ordering::Relaxed);
        });
    }

    /// The network runs after DLSS too (Ray Reconstruction, the `upscaled` placement), where `native_running` stays 0:
    /// the VRAM check must not warn that the running network may fail to build.
    #[test]
    fn a_hold_after_dlss_is_a_running_network() {
        use neural_forge_protocol::enums::preupscale_state::*;
        let hdr = neural_forge_protocol::ShmHeader::default();
        hdr.init_defaults();
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    hdr.layer_heartbeat.fetch_add(1, Ordering::Relaxed);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
            });
            for (state, runs) in [(HOLDING, true), (HOLDING_AFTER, true), (HOLDING_BOTH, true), (WAITING, false), (IDENTIFIED, false), (PAUSED, false)] {
                hdr.preupscale_state.store(state, Ordering::Relaxed);
                hdr.native_running.store(u32::from(state == HOLDING), Ordering::Relaxed);
                assert_eq!(network_resident(&hdr), runs, "state {state}");
            }
            // The model at the present placement: the model server runs it, no hold does.
            hdr.server_state.store(neural_forge_protocol::enums::server_state::RUNNING, Ordering::Relaxed);
            hdr.model_up.store(1, Ordering::Relaxed);
            assert!(network_resident(&hdr), "a running model server with the model up");
            hdr.model_up.store(0, Ordering::Relaxed);
            assert!(!network_resident(&hdr), "a server whose model failed to load");
            stop.store(true, Ordering::Relaxed);
        });
    }

    #[test]
    fn a_layer_that_never_attached_lists_the_causes_in_order() {
        let mut f = quiet();
        let mapping = channel(&f);
        let v = check_attached(&f.roots, mapping.header(), false);
        assert_eq!(v.severity, Severity::Warning);
        assert!(v.evidence.contains("NEURAL_FORGE_TARGET_EXE=<the game's .exe>"), "the advice names the target: {}", v.evidence);
        let (launch, restart, manifest) = (
            v.evidence.find("1. the game's Steam launch options may lack").unwrap(),
            v.evidence.find("2. the game was already running").unwrap(),
            v.evidence.find("3. the layer manifest").unwrap(),
        );
        assert!(launch < restart && restart < manifest);
        // Known missing for a game: named, first, and the fix says where.
        let option = "NEURAL_FORGE_ENABLE=1 NEURAL_FORGE_TARGET_EXE=Cyberpunk2077.exe %command%".to_string();
        f.roots.launch_option_state = Some(LaunchOptionState::Missing { game: "Cyberpunk 2077".into(), option });
        let v = check_attached(&f.roots, mapping.header(), true);
        assert!(v.evidence.contains("1. Cyberpunk 2077's Steam launch options lack"), "{}", v.evidence);
        assert!(!v.evidence.contains("3."), "an installed manifest is not a cause");
        assert_eq!(
            v.fix.unwrap(),
            "Set Cyberpunk 2077's launch options to `NEURAL_FORGE_ENABLE=1 NEURAL_FORGE_TARGET_EXE=Cyberpunk2077.exe %command%` (Steam: the game's Properties > General), then start it."
        );
        f.roots.launch_option_state = Some(LaunchOptionState::Present);
        assert!(check_attached(&f.roots, mapping.header(), true).evidence.contains("1. the game was already running"));
        // A heartbeat: attached.
        mapping.header().layer_heartbeat.store(3, Ordering::Relaxed);
        mapping.header().set_game_name("GTA5_Enhanced.exe");
        let v = check_attached(&f.roots, mapping.header(), true);
        assert_eq!(v.severity, Severity::Ok);
        assert!(v.summary.starts_with("GTA5_Enhanced.exe's layer attached"));
    }

    /// A Steam root under the fixture with one library holding `games` (appid, name, launch options).
    fn steam(f: &mut Fixture, sub: &str, flatpak: bool, games: &[(&str, &str, Option<&str>)]) {
        let root = f.dir.join(sub);
        let lib = root.display().to_string();
        write(&root.join("steamapps/libraryfolders.vdf"), &format!("\"libraryfolders\"\n{{\n\t\"0\"\n\t{{\n\t\t\"path\"\t\t\"{lib}\"\n\t}}\n}}\n"));
        let mut apps = String::new();
        for (appid, name, options) in games {
            write(
                &root.join(format!("steamapps/appmanifest_{appid}.acf")),
                &format!("\"AppState\"\n{{\n\t\"appid\"\t\t\"{appid}\"\n\t\"name\"\t\t\"{name}\"\n\t\"installdir\"\t\t\"{name}\"\n}}\n"),
            );
            if let Some(options) = options {
                apps.push_str(&format!("\t\t\t\t\t\"{appid}\"\n\t\t\t\t\t{{\n\t\t\t\t\t\t\"LaunchOptions\"\t\t\"{options}\"\n\t\t\t\t\t}}\n"));
            }
        }
        write(
            &root.join("userdata/1/config/localconfig.vdf"),
            &format!(
                "\"UserLocalConfigStore\"\n{{\n\t\"Software\"\n\t{{\n\t\t\"Valve\"\n\t\t{{\n\t\t\t\"Steam\"\n\t\t\t{{\n\t\t\t\t\"apps\"\n\t\t\t\t{{\n{apps}\t\t\t\t}}\n\t\t\t}}\n\t\t}}\n\t}}\n}}\n"
            ),
        );
        f.roots.steam_roots.push(crate::steam::Root { path: root, flatpak });
    }

    #[test]
    fn steam_games_are_listed_with_their_state() {
        let mut f = quiet();
        steam(
            &mut f,
            "steam",
            false,
            &[
                ("3240220", "Grand Theft Auto V Enhanced", Some("MANGOHUD=1 NEURAL_FORGE_ENABLE=1 NEURAL_FORGE_TARGET_EXE=GTA5_Enhanced.exe %command%")),
                ("990080", "Hogwarts Legacy", None),
                ("1493710", "Proton Experimental", None),
            ],
        );
        let v = check_steam(&f.roots);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].severity, Severity::Ok);
        assert_eq!(v[0].summary, "1 of 2 installed Steam games launch with Neural Forge", "Proton is not a game");
        assert!(v[0].evidence.contains("on  Grand Theft Auto V Enhanced (3240220)"), "{}", v[0].evidence);
        assert!(v[0].evidence.contains("off Hogwarts Legacy (990080)"), "{}", v[0].evidence);
    }

    #[test]
    fn no_enabled_game_is_a_cause_of_a_layer_that_never_attached() {
        let mut f = quiet();
        steam(&mut f, "steam", false, &[("990080", "Hogwarts Legacy", Some("gamemoderun %command%"))]);
        let v = check_steam(&f.roots);
        assert_eq!(v[0].severity, Severity::Info);
        assert!(v[0].fix.as_deref().unwrap().contains("neural-forge-cli enable"));
        let mapping = channel(&f);
        let v = check_attached(&f.roots, mapping.header(), true);
        assert!(v.evidence.contains("1. no installed Steam game has `NEURAL_FORGE_ENABLE=1`"), "{}", v.evidence);
        assert!(v.fix.unwrap().starts_with("Switch the game on in the Setup tab"));
        // An explicit state from the caller wins over the derived one.
        f.roots.launch_option_state = Some(LaunchOptionState::Present);
        assert!(check_attached(&f.roots, mapping.header(), true).evidence.contains("1. the game was already running"));
    }

    #[test]
    fn an_enabled_game_drops_the_launch_option_cause() {
        let mut f = quiet();
        steam(&mut f, "steam", false, &[("3240220", "GTA", Some("NEURAL_FORGE_ENABLE=1 %command%"))]);
        let mapping = channel(&f);
        assert!(check_attached(&f.roots, mapping.header(), true).evidence.contains("1. the game was already running"));
    }

    #[test]
    fn a_flatpak_only_steam_is_a_failure_and_a_native_one_is_not() {
        let mut f = quiet();
        steam(&mut f, "flatpak", true, &[("3240220", "GTA", Some("NEURAL_FORGE_ENABLE=1 %command%"))]);
        let v = check_steam(&f.roots);
        let flat = v.iter().find(|x| x.severity == Severity::Failure).expect("flatpak failure");
        assert_eq!(flat.summary, "Steam is the Flatpak build, the layer is not visible to it");
        assert!(flat.evidence.contains("(Flatpak)"));
        steam(&mut f, "native", false, &[]);
        assert!(check_steam(&f.roots).iter().all(|x| x.severity != Severity::Failure), "a native Steam next to the Flatpak one sees the layer");
    }

    #[test]
    fn a_game_on_without_its_target_is_a_warning_with_the_options_to_set() {
        let mut f = quiet();
        steam(&mut f, "steam", false, &[("3240220", "Grand Theft Auto V Enhanced", Some("NEURAL_FORGE_ENABLE=1 %command% --launcher-skip"))]);
        write(&f.dir.join("steam/steamapps/common/Grand Theft Auto V Enhanced/GTA5_Enhanced.exe"), "");
        let v = check_steam(&f.roots);
        let w = one(&v, "steam-target");
        assert_eq!(w.severity, Severity::Warning);
        assert!(
            w.evidence.contains("Grand Theft Auto V Enhanced: NEURAL_FORGE_ENABLE=1 NEURAL_FORGE_TARGET_EXE=GTA5_Enhanced.exe %command% --launcher-skip"),
            "{}",
            w.evidence
        );
    }

    /// The report (public issues) carries only Neural Forge's part of a game's launch options; the screen keeps them.
    #[test]
    fn the_report_leaves_a_games_own_launch_options_out() {
        let mut f = quiet();
        let options = "NEURAL_FORGE_ENABLE=1 API_KEY=s3cret %command% +connect 1.2.3.4:27015 +password hunter2";
        steam(&mut f, "steam", false, &[("3240220", "Grand Theft Auto V Enhanced", Some(options))]);
        write(&f.dir.join("steam/steamapps/common/Grand Theft Auto V Enhanced/GTA5_Enhanced.exe"), "");
        let v = check_steam(&f.roots);
        let screen = render_text(&v);
        assert!(screen.contains("+password hunter2") && screen.contains("API_KEY=s3cret"), "{screen}");
        let report = render_report_text(&v);
        assert!(!report.contains("hunter2") && !report.contains("s3cret") && !report.contains("1.2.3.4"), "{report}");
        assert!(
            report.contains(
                "Grand Theft Auto V Enhanced: NEURAL_FORGE_ENABLE=1 NEURAL_FORGE_TARGET_EXE=GTA5_Enhanced.exe <other options omitted> %command% <other options omitted>"
            ),
            "{report}"
        );
        // Every other finding reads the same in both.
        let others: Vec<Finding> = v.into_iter().filter(|x| x.check != "steam-target").collect();
        assert_eq!(render_text(&others), render_report_text(&others));
    }

    #[test]
    fn a_game_on_that_ships_anti_cheat_is_a_warning() {
        let mut f = quiet();
        steam(
            &mut f,
            "steam",
            false,
            &[
                ("2399830", "ARK Survival Ascended", Some("NEURAL_FORGE_ENABLE=1 NEURAL_FORGE_TARGET_EXE=ArkAscended.exe %command%")),
                ("1172470", "Apex Legends", None),
            ],
        );
        write(&f.dir.join("steam/steamapps/common/ARK Survival Ascended/ShooterGame/Binaries/Win64/BattlEye/BEClient_x64.dll"), "");
        write(&f.dir.join("steam/steamapps/common/Apex Legends/EasyAntiCheat/Settings.json"), "");
        let v = check_steam(&f.roots);
        let w = one(&v, "steam-anti-cheat");
        assert_eq!(w.severity, Severity::Warning);
        assert_eq!(w.summary, "on in games that ship anti-cheat: ARK Survival Ascended (BattlEye)", "a game that is off is not named");
        assert!(w.evidence.contains(crate::anti_cheat::RISK));
        assert!(w.fix.as_deref().unwrap().contains("neural-forge-cli disable GAME"));
        std::fs::remove_dir_all(f.dir.join("steam/steamapps/common/ARK Survival Ascended/ShooterGame")).unwrap();
        assert!(check_steam(&f.roots).iter().all(|x| x.check != "steam-anti-cheat"));
    }

    #[test]
    fn a_game_switched_on_in_the_flatpak_steam_next_to_a_native_one_is_a_warning() {
        let mut f = quiet();
        steam(&mut f, "native", false, &[("990080", "Hogwarts Legacy", None)]);
        steam(&mut f, "flatpak", true, &[("3240220", "GTA", Some("NEURAL_FORGE_ENABLE=1 NEURAL_FORGE_TARGET_EXE=a.exe %command%"))]);
        let v = check_steam(&f.roots);
        assert_eq!(one(&v, "steam").severity, Severity::Info, "the Flatpak game does not count as on");
        assert!(one(&v, "steam-flatpak-games").summary.contains("GTA (3240220)"));
    }

    #[test]
    fn a_hung_command_is_stopped() {
        let start = std::time::Instant::now();
        let out = run_command("sleep", &["30"], std::time::Duration::from_millis(300));
        // A command whose child keeps the pipes open after the command itself is killed.
        let held = run_command("sh", &["-c", "sleep 30 & sleep 30"], std::time::Duration::from_millis(300));
        assert!(matches!(&held, CommandOutput::Failed(why) if why.contains("stopped")), "{held:?}");
        assert!(matches!(&out, CommandOutput::Failed(why) if why.contains("stopped")), "{out:?}");
        assert!(start.elapsed() < std::time::Duration::from_secs(5));
        assert_eq!(run_command("printf", &["x"], COMMAND_TIMEOUT), CommandOutput::Ran("x".into()));
        // Exited, but a process it left running holds its output open: not waited for, what it printed is the output.
        let started = std::time::Instant::now();
        assert_eq!(run_command("sh", &["-c", "sleep 30 & printf y"], COMMAND_TIMEOUT), CommandOutput::Ran("y".into()));
        assert!(started.elapsed() < std::time::Duration::from_secs(5), "{:?}", started.elapsed());
        assert_eq!(run_command("neural-forge-no-such-program", &[], COMMAND_TIMEOUT), CommandOutput::Missing);
    }

    #[test]
    fn no_channel_file_is_reported_without_creating_one() {
        let f = quiet();
        let findings = run(&f.roots);
        assert_eq!(one(&findings, "channel").severity, Severity::Info);
        // No channel: no game started since boot, which is no fault (not "has not attached since the channel was created").
        let attached = one(&findings, "layer-attached");
        assert_eq!((attached.severity, attached.summary.as_str()), (Severity::Info, "no game has started with Neural Forge since the computer started"));
        assert!(attached.evidence.contains("if one did, the likely causes:"), "{}", attached.evidence);
        assert!(!f.roots.shm_path.exists(), "the doctor created the channel");
        assert!(!f.roots.state_dir.exists() && !f.roots.binaries_dir.exists(), "the doctor created user dirs");
    }

    #[test]
    fn a_process_the_target_left_out_is_reported_with_the_fix() {
        let mut f = quiet();
        steam(&mut f, "steam", false, &[("306130", "ESO", Some("NEURAL_FORGE_ENABLE=1 NEURAL_FORGE_TARGET_EXE=eso.exe %command%"))]);
        write(&f.dir.join("steam/steamapps/common/ESO/game/client/eso64.exe"), "");
        // eso.exe chosen by hand as the target (`enable ESO --target-exe eso.exe`).
        write(&f.roots.config_file, "target_exe_306130=eso.exe\n");
        let excluded = event(100, 7, "target-excluded", "NEURAL_FORGE_TARGET_EXE=eso.exe leaves out eso64.exe").replace("\tGame.exe\t", "\teso64.exe\t");
        let events: Vec<state_log::Event> = excluded.lines().filter_map(state_log::parse_line).collect();
        assert_eq!(events.len(), 1, "{excluded}");
        let v = check_target_excluded(&f.roots, &events);
        assert_eq!(v.len(), 1);
        assert!(v[0].summary.contains("excluded eso64.exe"), "{}", v[0].summary);
        // The game's own target kept in front of the one left out (the option replaces the list).
        assert!(v[0].fix.as_deref().unwrap().contains("`neural-forge-cli enable 306130 --target-exe eso.exe,eso64.exe`"), "{:?}", v[0].fix);
        assert_eq!(v[0].evidence.matches(" UTC").count(), 1, "the time once: {}", v[0].evidence);
        // A name with a space is quoted, so the pasted command passes it as one argument.
        let mut g = quiet();
        steam(&mut g, "steam", false, &[("219990", "Grim Dawn", Some("NEURAL_FORGE_ENABLE=1 NEURAL_FORGE_TARGET_EXE=x64/GrimDawn.exe %command%"))]);
        write(&g.dir.join("steam/steamapps/common/Grim Dawn/Grim Dawn.exe"), "");
        write(&g.roots.config_file, "target_exe_219990=Launcher.exe\n");
        let spaced = event(100, 7, "target-excluded", "x").replace("\tGame.exe\t", "\tGrim Dawn.exe\t");
        let events: Vec<state_log::Event> = spaced.lines().filter_map(state_log::parse_line).collect();
        let v = check_target_excluded(&g.roots, &events);
        assert!(v[0].fix.as_deref().unwrap().contains("`neural-forge-cli enable 219990 --target-exe 'Launcher.exe,Grim Dawn.exe'`"), "{:?}", v[0].fix);
        // A process engaged in the same session (the target's own) or later: nothing to say.
        let attach = event(200, 8, "attach", "engaged");
        let events: Vec<state_log::Event> = format!("{excluded}{attach}").lines().filter_map(state_log::parse_line).collect();
        assert!(check_target_excluded(&f.roots, &events).is_empty());
        let before = event(1, 8, "attach", "engaged");
        let events: Vec<state_log::Event> = format!("{before}{excluded}").lines().filter_map(state_log::parse_line).collect();
        assert!(check_target_excluded(&f.roots, &events).is_empty(), "the target attached in the same session");
        // An older session's exclusion is aged out by a newer one that worked.
        let much_later = event(5000, 9, "attach", "engaged");
        let events: Vec<state_log::Event> = format!("{excluded}{much_later}").lines().filter_map(state_log::parse_line).collect();
        assert!(check_target_excluded(&f.roots, &events).is_empty());
        // A launcher that made a swapchain is never the advice.
        let launcher = event(100, 7, "target-excluded", "x").replace("\tGame.exe\t", "\tBethesda.net_Launcher.exe\t");
        let events: Vec<state_log::Event> = launcher.lines().filter_map(state_log::parse_line).collect();
        assert!(check_target_excluded(&f.roots, &events).is_empty());
        // A damaged line's time near the end of u64: no overflow (a panic in a debug build), and an
        // attach logged at that time still counts as later.
        let far = event(u64::MAX - 1, 8, "attach", "engaged");
        let events: Vec<state_log::Event> = format!("{excluded}{far}").lines().filter_map(state_log::parse_line).collect();
        assert_eq!(events.len(), 2, "{far}");
        assert!(check_target_excluded(&f.roots, &events).is_empty());
    }

    #[test]
    fn no_steam_is_only_a_note() {
        let f = quiet();
        let v = check_steam(&f.roots);
        assert_eq!((v.len(), v[0].severity), (1, Severity::Info));
        assert_eq!(v[0].summary, "no Steam installation found");
    }

    #[test]
    fn the_reports_xid_lines_are_only_the_drivers_own() {
        let journal = "2026-10-10T14:15:00-04:00 rig kernel: NVRM: Xid (PCI:0000:01:00): 109, pid=1, name=Game.exe, channel 0x15\n\
                       2026-10-10T14:16:00-04:00 rig kernel: usb 1-1: not an NVRM: Xid line\n";
        let f = fixture(CommandOutput::Missing, CommandOutput::Ran(journal.into()));
        let text = xid_lines(&f.roots);
        assert!(text.contains("): 109, pid=1"), "{text}");
        assert!(!text.contains("usb 1-1"), "{text}");
        let f = fixture(CommandOutput::Missing, CommandOutput::Ran("nothing\n".into()));
        assert!(xid_lines(&f.roots).ends_with("no NVRM: Xid line this boot\n"));
        let f = fixture(CommandOutput::Missing, CommandOutput::Failed("exit status: 1 (No journal files were opened)".into()));
        assert!(xid_lines(&f.roots).contains("could not be read: exit status: 1"));
    }

    fn event(time: u64, pid: u32, kind: &str, message: &str) -> String {
        state_log::format_line(time, pid, "Game.exe", kind, message)
    }

    #[test]
    fn device_loss_is_read_from_the_channel_and_from_the_state_log() {
        let f = quiet();
        let mapping = channel(&f);
        let hdr = mapping.header();
        assert_eq!(check_device_lost(Some(hdr), None)[0].severity, Severity::Ok);
        assert_eq!(check_device_lost(Some(hdr), None)[0].evidence, "channel: device_lost_at=0");
        assert!(check_device_lost(None, None).is_empty(), "nothing read, nothing claimed");
        hdr.device_lost_at.store(1_760_119_200, Ordering::Relaxed);
        let v = check_device_lost(Some(hdr), None);
        assert_eq!(v[0].severity, Severity::Failure);
        assert!(v[0].summary.starts_with("the GPU device was lost during the last game session"));
        assert!(v[0].evidence.contains("device_lost_at=1760119200 (2025-10-10 18:00:00 UTC)"), "{}", v[0].evidence);
        // From the log alone (the channel is gone after a reboot).
        let session: Vec<_> = [event(1, 7, state_log::ATTACH, "engaged"), event(2, 7, state_log::DEVICE_LOST, "VK_ERROR_DEVICE_LOST")]
            .iter()
            .filter_map(|l| state_log::parse_line(l))
            .collect();
        let v = check_device_lost(None, Some(&session));
        assert_eq!(v[0].severity, Severity::Failure);
        assert!(v[0].evidence.contains("state log: 1970-01-01 00:00:02 UTC Game.exe (pid 7) device-lost"));
    }

    #[test]
    fn a_device_that_cannot_run_the_network_is_reported_from_layer_reason_or_the_log() {
        let f = quiet();
        let mapping = channel(&f);
        let hdr = mapping.header();
        assert!(check_cannot_run(Some(hdr), None).is_empty());
        hdr.set_layer_reason("device cannot run the network: VK_EXT_shader_float8");
        let v = check_cannot_run(Some(hdr), None);
        assert_eq!(v[0].severity, Severity::Failure);
        assert_eq!(v[0].summary, "the GPU cannot run the network: it lacks VK_EXT_shader_float8");
        // Another status line that merely mentions the words is not this.
        hdr.set_layer_reason("native network: the device cannot run the network: later");
        assert!(check_cannot_run(Some(hdr), None).is_empty());
        let session: Vec<_> = [event(1, 7, state_log::NATIVE_UNAVAILABLE, "device cannot run the network: shaderInt64")]
            .iter()
            .filter_map(|l| state_log::parse_line(l))
            .collect();
        assert_eq!(check_cannot_run(None, Some(&session))[0].summary, "the GPU cannot run the network: it lacks shaderInt64");
        // The application's instance version is that program's, not the GPU's: a warning naming it, no driver advice.
        let old: Vec<_> = [event(
            1,
            7,
            state_log::NATIVE_UNAVAILABLE,
            "device cannot run the network: the application's instance asks for Vulkan 1.1; the network needs an instance for Vulkan 1.3",
        )]
        .iter()
        .filter_map(|l| state_log::parse_line(l))
        .collect();
        let v = check_cannot_run(None, Some(&old));
        assert_eq!(v[0].severity, Severity::Warning);
        assert!(
            v[0].summary.ends_with("ran without the model: the application's instance asks for Vulkan 1.1; the network needs an instance for Vulkan 1.3"),
            "{}",
            v[0].summary
        );
        assert!(!v[0].fix.as_deref().unwrap_or("").contains("Update the NVIDIA driver"), "{:?}", v[0].fix);
    }

    #[test]
    fn the_offload_status_line_says_where_the_model_ran_or_why_it_came_back() {
        let hdr = neural_forge_protocol::ShmHeader::default();
        hdr.set_layer_reason("native network running");
        assert!(check_offload_status(&hdr).is_empty());
        hdr.set_layer_reason("second GPU: the model runs on NVIDIA GeForce RTX 5080, each frame shown one frame later");
        assert_eq!(check_offload_status(&hdr)[0].severity, Severity::Info);
        hdr.set_layer_reason("second GPU: stalled: a frame on X did not finish; waiting for it, the frames go out without the model");
        assert_eq!(check_offload_status(&hdr)[0].severity, Severity::Warning);
        hdr.set_layer_reason("second GPU: given up (a frame took 1.2s on the other GPU); the model runs on the game's GPU");
        let v = check_offload_status(&hdr);
        assert_eq!(v[0].severity, Severity::Warning);
        assert!(v[0].summary.ends_with("a frame took 1.2s on the other GPU"), "{}", v[0].summary);
    }

    #[test]
    fn the_native_status_line_warns_only_when_the_network_is_not_running() {
        let hdr = neural_forge_protocol::ShmHeader::default();
        hdr.set_layer_reason("native network running");
        assert!(check_native_status(&hdr).is_empty());
        hdr.set_layer_reason("native network not running: no model at /m: extract it in the Setup tab (neural-forge-cli extract-model)");
        let v = check_native_status(&hdr);
        assert_eq!(v[0].severity, Severity::Warning);
        assert!(v[0].summary.ends_with("no model at /m: extract it in the Setup tab (neural-forge-cli extract-model)"));
    }

    const XID_LOG: &str = "\
2026-10-10T10:25:59-04:00 test-host kernel: NVRM: Xid (PCI:0000:01:00): 13, pid=1, name=Wukong.exe, Graphics Exception
2026-10-10T10:26:00-04:00 test-host kernel: usb 1-1: a line that says Xid (PCI:0000:01:00): 99, but is not the driver's
2026-10-10T14:03:24-04:00 test-host kernel: NVRM: Xid (PCI:0000:01:00): 32, pid=2, name=Remnant2.exe, Channel ID 0x15
2026-10-10T14:15:00-04:00 test-host kernel: NVRM: Xid (PCI:0000:01:00): 109, pid=860236, name=HogwartsLegacy., channel 0x00000015, errorString CTX SWITCH TIMEOUT, Info 0x1c018
";

    #[test]
    fn xid_lines_are_parsed_by_the_drivers_exact_prefix() {
        let x = parse_xid(XID_LOG.lines().nth(3).unwrap()).unwrap();
        assert_eq!((x.time.as_str(), x.number, x.process.as_deref()), ("2026-10-10T14:15:00-04:00", 109, Some("HogwartsLegacy.")));
        assert_eq!(parse_xid(XID_LOG.lines().nth(1).unwrap()), None, "the substring trap");
        assert_eq!(parse_xid("NVRM: Xid (PCI:0000:01:00): notanumber, pid=1"), None);
    }

    #[test]
    fn the_newest_xids_are_reported_with_the_readmes_meaning() {
        let f = fixture(CommandOutput::Missing, CommandOutput::Ran(XID_LOG.into()));
        let v = check_xid(&f.roots);
        assert_eq!(v[0].severity, Severity::Warning);
        assert_eq!(v[0].summary, "the GPU faulted this boot: newest Xid 109 at 2026-10-10T14:15:00-04:00 in HogwartsLegacy.");
        assert!(v[0].evidence.contains("3 Xid line(s) this boot"), "{}", v[0].evidence);
        assert!(v[0].evidence.contains("Xid 109: CTX_SWITCH_TIMEOUT, a GPU hang: a widely reported NVIDIA Linux driver bug under Proton"));
        assert!(v[0].evidence.contains("Xid 32: a GPU fault"));
        assert!(!v[0].evidence.contains(": 99,"), "the substring trap is not reported");
        let clean = fixture(CommandOutput::Missing, CommandOutput::Ran("2026-10-10T10:00:00-04:00 host kernel: Linux version 7.2\n".into()));
        assert_eq!(check_xid(&clean.roots)[0].severity, Severity::Ok);
    }

    #[test]
    fn an_unreadable_kernel_log_says_so_and_gives_the_command() {
        let f = fixture(CommandOutput::Missing, CommandOutput::Failed("exit status: 1 (No journal files were opened due to insufficient permissions.)".into()));
        let v = check_xid(&f.roots);
        assert_eq!(v[0].severity, Severity::Info);
        assert!(v[0].evidence.contains("insufficient permissions"));
        assert!(v[0].fix.as_deref().unwrap().contains("journalctl -k -b --no-pager -o short-iso | grep 'NVRM: Xid'"));
        let f = fixture(CommandOutput::Missing, CommandOutput::Missing);
        assert!(check_xid(&f.roots)[0].fix.as_deref().unwrap().contains("dmesg"));
    }

    #[test]
    fn the_input_group_is_only_a_note() {
        let f = quiet();
        assert!(check_input_group(&f.roots).is_empty(), "nothing to read, nothing said");
        write(&f.roots.group_file, "inputx:x:5:\ninput:x:994:\nplugdev:x:46:\n");
        write(&f.roots.proc_root.join("self/status"), "Name:\tx\nGroups:\t4 27 46 \n");
        let v = check_input_group(&f.roots);
        assert_eq!(v[0].severity, Severity::Info);
        assert!(v[0].evidence.contains("input is gid 994"), "not the `inputx` group: {}", v[0].evidence);
        write(&f.roots.proc_root.join("self/status"), "Groups:\t4 994\n");
        assert_eq!(check_input_group(&f.roots)[0].severity, Severity::Ok);
    }

    #[test]
    fn the_last_session_is_the_last_attached_process_and_its_last_native_line_is_the_verdict() {
        let f = quiet();
        let log = [
            event(10, 100, state_log::ATTACH, "engaged"),
            event(11, 100, state_log::NATIVE_FAILED, "an older session's failure"),
            event(20, 200, state_log::NATIVE_FAILED, "no model at /m"),
            event(21, 200, state_log::ATTACH, "engaged"),
            event(22, 200, state_log::NATIVE_RECOVERED, "the network is built again"),
            // A launcher that never engaged writes after the game: not the session.
            event(30, 300, state_log::NATIVE_UNAVAILABLE, "device cannot run the network: x"),
        ]
        .concat();
        write(&f.roots.state_dir.join(state_log::FILE_NAME), &log);
        let events = state_log::read_dir_events(&f.roots.state_dir).unwrap();
        let session = last_session(&events).unwrap();
        assert_eq!(session.iter().map(|e| e.time).collect::<Vec<_>>(), [20, 21, 22]);
        let v = check_session_log(&f.roots, Ok(events.as_slice()), Some(&session));
        assert_eq!((v.len(), v[0].severity), (1, Severity::Ok), "recovered: the newest line is the verdict: {v:#?}");
        // Failed after recovering: the failure is the verdict.
        let mut failed = session.clone();
        failed.extend(state_log::parse_line(&event(23, 200, state_log::NATIVE_FAILED, "building the network for 3840x2160 failed: out of device memory")));
        let v = check_session_log(&f.roots, Ok(events.as_slice()), Some(&failed));
        assert_eq!(v[0].severity, Severity::Warning);
        assert!(v[0].summary.ends_with("building the network for 3840x2160 failed: out of device memory"));
    }

    #[test]
    fn a_fence_timeout_and_a_duplicate_copy_in_the_last_session_warn() {
        let f = quiet();
        let session: Vec<_> = [
            event(1, 5, state_log::ATTACH, "engaged"),
            event(2, 5, state_log::FENCE_TIMEOUT, "fence wait timed out after 5s at capture; stages, newest first: a < b"),
            event(3, 5, state_log::DUPLICATE, "another copy is already loaded from /opt/x.so"),
        ]
        .iter()
        .filter_map(|l| state_log::parse_line(l))
        .collect();
        let v = check_session_log(&f.roots, Ok(session.as_slice()), Some(&session));
        assert_eq!(v.len(), 2);
        assert!(v.iter().all(|f| f.severity == Severity::Warning));
        assert!(v[0].evidence.contains("stages, newest first: a < b"));
        assert!(v[1].evidence.contains("/opt/x.so"));
    }

    #[test]
    fn no_state_log_is_a_note() {
        let f = quiet();
        let v = run(&f.roots);
        let s = one(&v, "last-session");
        assert_eq!(s.severity, Severity::Info);
        assert!(s.summary.contains("no state log"));
    }

    #[test]
    fn run_reads_the_session_through_to_the_device_loss_and_fails() {
        let f = quiet();
        write(
            &f.roots.state_dir.join(state_log::FILE_NAME),
            &[event(1, 9, state_log::ATTACH, "engaged"), event(2, 9, state_log::DEVICE_LOST, "VK_ERROR_DEVICE_LOST")].concat(),
        );
        let v = run(&f.roots);
        assert_eq!(one(&v, "device-lost").severity, Severity::Failure);
        assert_eq!(one(&v, "last-session").summary, "the last session engaged; its errors are reported above");
        assert_eq!(v[0].severity, Severity::Failure);
    }

    #[test]
    fn utc_formats_unix_seconds() {
        assert_eq!(utc(0), "1970-01-01 00:00:00 UTC");
        assert_eq!(utc(951_782_400), "2000-02-29 00:00:00 UTC");
        assert_eq!(utc(1_791_656_100), "2026-10-10 18:15:00 UTC");
    }
}
