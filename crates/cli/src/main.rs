//! `neural-forge-cli` -- the command-line front end: config, the NVIDIA DLL import and the model
//! extraction, install/uninstall, the live settings channel (`shmctl`), settings profiles and the
//! Steam games' launch options (`games`, `enable`, `disable`) and per-game settings (`game-settings`). Shares
//! its logic with the GUI through `neural_forge_supervisor` and `neural_forge_protocol`.

mod game_settings;
mod shmctl;

use std::process::ExitCode;

use neural_forge_supervisor::model::Network;
use neural_forge_supervisor::{paths, Config};

fn usage() {
    eprintln!("{}", usage_text());
}

fn usage_text() -> &'static str {
    "usage: neural-forge-cli <command>\n\n\
         commands:\n\
         \x20 init                 create the default config\n\
         \x20 status               show the config, channel and model\n\
         \x20 doctor               say why neural rendering is or is not running: the\n\
         \x20                     install, GPU, driver, kernel log and the last session\n\
         \x20 config               print the effective config\n\
         \x20 import-binaries DIR  copy NVIDIA's nvngx_dlssnr.dll into the user data dir\n\
         \x20 extract-model DIR [--network full|small]\n\
         \x20                     write the model directory from nvngx_dlssnr.dll\n\
         \x20                     (DIR holds it, or is the DLL) into the user data dir:\n\
         \x20                     every network the DLL carries, or only the one named\n\
         \x20 install --appdir DIR install an extracted AppImage AppDir into\n\
         \x20                     persistent user storage\n\
         \x20 uninstall [--purge]  remove unchanged tracked installed files; --purge also\n\
         \x20                     takes Neural Forge out of every game's Steam launch\n\
         \x20                     options (not while Steam runs) and removes its copies\n\
         \x20                     of localconfig.vdf, its Proton builds, config, data\n\
         \x20                     (the DLL, the model), state and /tmp/neural-forge-$UID\n\
         \x20 shmctl <sub>         raw status/set/toggle/capture against a running\n\
         \x20                     instance's live SHM header (see `shmctl help`)\n\
         \x20 profile <sub>        save/load/list/delete named settings profiles\n\
         \x20                     (see `profile help`)\n\
         \x20 game-settings <sub>  list/show/set/clear a game's own settings, which it\n\
         \x20                     uses over the settings for all games (see\n\
         \x20                     `game-settings help`)\n\
         \x20 games                list installed Steam games and whether Neural Forge\n\
         \x20                     is on in their launch options\n\
         \x20 games --tested [GAME] list the tested games (where the model runs, HDR,\n\
         \x20                     known issues, the version last seen working), or\n\
         \x20                     one game's facts\n\
         \x20 enable GAME [--target-exe EXE[,EXE...]|auto] [--anti-cheat-ok]\n\
         \x20                     turn Neural Forge on in GAME's Steam launch options for\n\
         \x20                     the game's own executable (found from Steam's data;\n\
         \x20                     --target-exe names it, remembered for GAME; auto finds it\n\
         \x20                     again). GAME: appid, exact name, or a unique part of a\n\
         \x20                     name; Steam must be closed, else the string to paste is shown.\n\
         \x20                     A game that ships anti-cheat needs --anti-cheat-ok\n\
         \x20 disable GAME         take Neural Forge back out of GAME's launch options\n\
         \x20 report [--appid ID] [--trace FILE]\n\
         \x20                     write a diagnostic report zip to the desktop (home, user\n\
         \x20                     and host names redacted; it lists your installed Steam\n\
         \x20                     games and their library folders); ID: the game's Steam\n\
         \x20                     app id, for its Proton version; FILE: a trace the layer\n\
         \x20                     recorded (NEURAL_FORGE_TRACE)\n\
         \x20 ngx-audit [CORE] [--driver-dir DIR]\n\
         \x20                     check the driver's NGX core for Proton against what the\n\
         \x20                     NGX wrapper was built for (after a driver update)\n\
         \x20 proton-tool [list|create SOURCE|update|remove NAME]\n\
         \x20                     make a copy of an installed Proton that hands Neural\n\
         \x20                     Forge DLSS's own parameters (see `proton-tool --help`)"
}

fn profile_usage() {
    eprintln!(
        "usage: neural-forge-cli profile <list|save|load|delete>\n\n\
         \x20 list          print every saved profile name\n\
         \x20 save <name>   snapshot the running instance's current settings as <name>\n\
         \x20 load <name>   apply <name>'s settings to the running instance and persist\n\
         \x20               them to config.ini\n\
         \x20 delete <name> remove a saved profile\n\n\
         Profiles live in $XDG_CONFIG_HOME/neural-forge/profiles.ini. `save`/`load`\n\
         attach to the live SHM mapping the same way `shmctl` does (config.ini's\n\
         shm=, else $NEURAL_FORGE_SHM, else the default under /tmp/neural-forge-$UID)."
    );
}

fn cmd_profile_list() -> ExitCode {
    let profiles = neural_forge_supervisor::profiles::load_all();
    if profiles.is_empty() {
        println!("no saved profiles ({})", neural_forge_supervisor::profiles::profiles_file());
        return ExitCode::SUCCESS;
    }
    for name in profiles.keys() {
        println!("{name}");
    }
    ExitCode::SUCCESS
}

fn cmd_profile_save(name: &str) -> ExitCode {
    if let Some(why) = neural_forge_supervisor::profiles::invalid_name(name) {
        eprintln!("profile save: {why}");
        return ExitCode::FAILURE;
    }
    let channel_cfg = Config::load();
    let mapping = match neural_forge_supervisor::open_channel(&channel_cfg) {
        Ok(mapping) => mapping,
        Err(e) => {
            eprintln!("profile save: {e}: {}", neural_forge_supervisor::channel_path(&channel_cfg));
            return ExitCode::FAILURE;
        }
    };
    neural_forge_supervisor::apply_saved_settings(&channel_cfg, &mapping);
    let settings = neural_forge_protocol::persist::snapshot(mapping.header());
    match neural_forge_supervisor::profiles::save_profile(name, settings) {
        Ok(()) => {
            println!("saved profile {name:?} to {}", neural_forge_supervisor::profiles::profiles_file());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("profile save: failed to write {}: {e}", neural_forge_supervisor::profiles::profiles_file());
            ExitCode::FAILURE
        }
    }
}

fn cmd_profile_load(name: &str) -> ExitCode {
    let profiles = neural_forge_supervisor::profiles::load_all();
    let Some(settings) = profiles.get(name) else {
        eprintln!("profile load: no such profile {name:?} (see `profile list`)");
        return ExitCode::FAILURE;
    };
    let channel_cfg = Config::load();
    let mapping = match neural_forge_supervisor::open_channel(&channel_cfg) {
        Ok(mapping) => mapping,
        Err(e) => {
            eprintln!("profile load: {e}: {}", neural_forge_supervisor::channel_path(&channel_cfg));
            return ExitCode::FAILURE;
        }
    };
    neural_forge_supervisor::apply_saved_settings(&channel_cfg, &mapping);
    let header = mapping.header();
    neural_forge_protocol::persist::apply(header, settings);
    // Matches the GUI's own reset-settings flow: applying to the live header alone
    // only affects the running session, so also fold the new values into config.ini
    // via a fresh snapshot (picks up every persisted setting, not just what this
    // profile happened to list) so the change survives a reboot too.
    if let Err(e) = neural_forge_supervisor::save_settings(header) {
        eprintln!("profile load: applied to the running instance, but saving config.ini failed: {e}");
        return ExitCode::FAILURE;
    }
    println!("loaded profile {name:?}");
    ExitCode::SUCCESS
}

fn cmd_profile_delete(name: &str) -> ExitCode {
    match neural_forge_supervisor::profiles::delete_profile(name) {
        Ok(true) => {
            println!("deleted profile {name:?}");
            ExitCode::SUCCESS
        }
        Ok(false) => {
            eprintln!("profile delete: no such profile {name:?} (see `profile list`)");
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("profile delete: failed to write {}: {e}", neural_forge_supervisor::profiles::profiles_file());
            ExitCode::FAILURE
        }
    }
}

fn cmd_profile(args: &[String]) -> ExitCode {
    match (args.first().map(String::as_str), args.get(1)) {
        (Some("list"), _) => cmd_profile_list(),
        (Some("save"), Some(name)) => cmd_profile_save(name),
        (Some("load"), Some(name)) => cmd_profile_load(name),
        (Some("delete"), Some(name)) => cmd_profile_delete(name),
        (Some("help"), _) | (None, _) => {
            profile_usage();
            ExitCode::SUCCESS
        }
        _ => {
            profile_usage();
            ExitCode::FAILURE
        }
    }
}

/// Writes the diagnostic report (`neural_forge_supervisor::report`) and prints where it went.
fn cmd_report(appid: Option<&str>, trace: Option<&str>) -> ExitCode {
    let cfg = Config::load();
    // The channel looked at the way `shmctl status` looks at it (read-only), for the same text.
    let (status, game) = neural_forge_supervisor::shm_status::look(&cfg);
    if let Some(trace) = trace.filter(|t| !std::path::Path::new(t).is_file()) {
        eprintln!("report: {trace} is not a file");
        return ExitCode::from(2);
    }
    match neural_forge_supervisor::report::save(&status, &game, appid, trace.map(std::path::Path::new)) {
        Ok(path) => {
            println!("wrote {}", path.display());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("report: writing the report failed: {e}");
            ExitCode::FAILURE
        }
    }
}

fn default_config() -> Config {
    // `shm` stays unset: the channel then follows $NEURAL_FORGE_SHM or the default (see
    // `neural_forge_supervisor::channel_path`) rather than pinning today's default for good.
    let mut cfg = Config::default();
    cfg.binaries = paths::binaries_dir();
    cfg
}

fn cmd_init() -> ExitCode {
    if std::path::Path::new(&paths::config_file()).exists() {
        println!("config already exists: {}", paths::config_file());
        return ExitCode::SUCCESS;
    }
    match default_config().save() {
        Ok(()) => {
            println!("wrote {}", paths::config_file());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("failed to write config: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_config() -> ExitCode {
    let cfg = Config::load();
    println!("config_file={}", paths::config_file());
    println!("data_dir={}", paths::data_dir());
    println!("state_dir={}", paths::state_dir());
    println!("binaries={}", cfg.binaries);
    println!("shm={}", neural_forge_supervisor::channel_path(&cfg));
    println!("model_dir={}", neural_forge_supervisor::model::model_dir());
    for (k, v) in &cfg.settings {
        println!("{k}={v}");
    }
    ExitCode::SUCCESS
}

fn cmd_status() -> ExitCode {
    println!("config: {}", paths::config_file());
    println!("channel: {}", neural_forge_supervisor::channel_path(&Config::load()));
    let dir = neural_forge_supervisor::model::model_dir();
    match neural_forge_supervisor::model::installed_text(std::path::Path::new(&dir)) {
        Some(networks) => println!("model: {networks} in {dir}"),
        None => println!("model: not extracted (see `neural-forge-cli extract-model DIR`)"),
    }
    println!("state: {}", paths::state_dir());
    ExitCode::SUCCESS
}

/// Every check of `neural_forge_supervisor::doctor`, worst first; non-zero only on a real failure.
fn cmd_doctor() -> ExitCode {
    let findings = neural_forge_supervisor::doctor::run(&neural_forge_supervisor::doctor::Roots::system());
    print!("{}", neural_forge_supervisor::doctor::render_text(&findings));
    if neural_forge_supervisor::doctor::any_failure(&findings) {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn cmd_ngx_audit(core: Option<&str>, driver_dir: Option<&str>) -> ExitCode {
    use neural_forge_supervisor::proton_tool;
    let core = match core {
        Some(c) => std::path::PathBuf::from(c),
        None => {
            let dirs: Vec<&std::path::Path> = proton_tool::DRIVER_LIB_DIRS.iter().map(std::path::Path::new).collect();
            match proton_tool::driver_core(&dirs) {
                Some(c) => c,
                None => {
                    eprintln!(
                        "ngx-audit: NVIDIA's NGX core for Proton (nvidia/wine/_nvngx.dll) is not installed in {}",
                        proton_tool::DRIVER_LIB_DIRS.join(", ")
                    );
                    return ExitCode::FAILURE;
                }
            }
        }
    };
    let report = neural_forge_supervisor::ngx_audit::audit(&core, driver_dir.map(std::path::Path::new));
    print!("{}", report.text());
    if report.passed() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn cmd_install(appdir: &str) -> ExitCode {
    use neural_forge_supervisor::{proton_tool, steam};
    match neural_forge_supervisor::install::install(std::path::Path::new(appdir)) {
        Ok(report) => {
            println!("Installed Neural Forge. CLI: {}", report.cli_path.display());
            // Every Neural Forge Proton gets the wrapper just installed.
            let mut failed = false;
            for root in steam::roots().into_iter().filter(|r| !r.flatpak) {
                for (name, done) in proton_tool::refresh_wrappers(&root.path, &proton_tool::installed_wrapper()) {
                    match done {
                        Ok(done) => {
                            if let Some(line) = done.message(&name) {
                                println!("{line}");
                            }
                        }
                        Err(e) if e.starts_with("skipped:") => println!("{name}: {e}"),
                        Err(e) => {
                            failed = true;
                            eprintln!("{name}: the new NGX wrapper could not be put in: {e}");
                        }
                    }
                }
            }
            if failed {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(e) => {
            eprintln!("install failed: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_uninstall(purge: bool) -> ExitCode {
    if purge {
        return match neural_forge_supervisor::install::purge() {
            Ok(purged) => {
                for game in &purged.switched_off {
                    println!("switched Neural Forge off in the launch options of {game}");
                }
                for file in &purged.unchecked {
                    println!("could not read {}: check its games' launch options in Steam for NEURAL_FORGE_ variables", file.display());
                }
                for path in &purged.removed {
                    println!("removed {}", path.display());
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("purge failed: {e}");
                ExitCode::FAILURE
            }
        };
    }
    match neural_forge_supervisor::install::uninstall() {
        Ok(preserved) => {
            for path in &preserved {
                println!("preserved changed/missing file: {}", path.display());
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("uninstall failed: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_import_binaries(dir: &str) -> ExitCode {
    use neural_forge_supervisor::model;
    let src = std::path::Path::new(dir);
    if !src.is_dir() {
        eprintln!("not a directory: {dir}");
        return ExitCode::FAILURE;
    }
    // Only `nvngx_dlssnr.dll`: the model's weights are extracted from it (`extract-model`).
    let name = model::DLL_NAME;
    if !src.join(name).is_file() {
        eprintln!("no {name} in {dir}: nothing imported");
        return ExitCode::FAILURE;
    }
    let dest = paths::binaries_dir();
    match model::import_dll(src, std::path::Path::new(&dest)) {
        Ok((_, build)) => {
            println!("imported {name} (build {build}) to {dest}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("failed to import {name}: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_extract_model(source: &str, network: Option<Network>) -> ExitCode {
    use neural_forge_supervisor::model;
    let root = model::model_dir();
    let (source, root) = (std::path::Path::new(source), std::path::Path::new(&root));
    let result = model::extract_and_prepare(source, root, network);
    match result {
        Ok(setup) => {
            match setup.nvk {
                Ok(Some(path)) => println!("Prepared NVX kernels at {}", path.display()),
                Ok(None) => {}
                Err(why) => eprintln!("NVX kernels not prepared: {why}"),
            }
            match setup.amd {
                Ok(prepared) => println!("Prepared {} AMD model packs from the same DLL.", prepared.len()),
                Err(why) => eprintln!("AMD models not prepared: {why}"),
            }
            let all = setup.extracted;
            for done in &all.networks {
                println!("extracted the {} of build {} ({} tensors, {} bytes) to {}", done.network, done.build, done.tensors, done.bytes, done.dir.display());
                if !done.verified {
                    let verified: Vec<String> =
                        model::VERIFIED.iter().filter(|(n, _)| *n == done.network).map(|(_, v)| format!("{}.{}.{}", v[0], v[1], v[2])).collect();
                    println!(
                        "The {} of build {} has not been compared with NVIDIA's runtime (verified builds: {}).",
                        done.network,
                        done.build,
                        verified.join(", ")
                    );
                }
            }
            for (network, why) in &all.refused {
                println!("The DLL's {network} was not extracted: {why}");
            }
            if all.networks.iter().all(|d| d.network != Network::Full) && network.is_none() {
                println!("The full network, the default, is not extracted: the layer runs the small one.");
            }
            ExitCode::SUCCESS
        }
        Err(model::ModelError::Shape(report)) => {
            eprintln!("extract-model refused the DLL:\n{report}");
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("extract-model failed: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Notes about the Steam install that apply to every game: missing, Flatpak-only, or running.
fn steam_notes(roots: &[neural_forge_supervisor::steam::Root]) {
    use neural_forge_supervisor::steam;
    if roots.is_empty() {
        println!("Steam was not found (looked in ~/.local/share/Steam, ~/.steam/steam, the Flatpak and the Snap)");
    } else if steam::only_flatpak(roots) {
        println!("Steam is the Flatpak build: the games it runs cannot see Neural Forge's Vulkan layer");
    }
    if steam::steam_running(std::path::Path::new("/proc")) {
        println!("Steam is running: close it before `enable`/`disable` (it rewrites its settings on exit)");
    }
}

fn cmd_games() -> ExitCode {
    use neural_forge_supervisor::steam;
    let roots = steam::roots();
    steam_notes(&roots);
    let games = steam::games(&roots);
    if games.is_empty() {
        return ExitCode::SUCCESS;
    }
    let cfg = Config::load();
    let finder = steam::TargetFinder::new(&games);
    println!("{:>8}  {:<3}  name  (library)  target executable", "appid", "on");
    for game in &games {
        let on = if steam::enabled(&game.root.path, &game.appid) { "yes" } else { "no" };
        let target = match game.unsupported() {
            Some(why) => format!("cannot be switched on: {why}"),
            None => match steam::target_for_in(&cfg, game, &finder) {
                t if t.is_empty() => "not found".to_string(),
                t if steam::chosen_target(&cfg, &game.appid).is_some() => format!("{t} (chosen by hand)"),
                t => t,
            },
        };
        let anti_cheat = match game.anti_cheat() {
            found if found.is_empty() => String::new(),
            found => format!("  [anti-cheat: {}]", neural_forge_supervisor::anti_cheat::list(&found)),
        };
        let tested = match neural_forge_supervisor::compat::find(game.appid.parse().ok(), "") {
            Some(facts) => format!("  [tested: {}]", facts.placement.describe()),
            None => String::new(),
        };
        println!("{:>8}  {:<3}  {}  ({})  {target}{anti_cheat}{tested}", game.appid, on, game.name, game.library.display());
    }
    ExitCode::SUCCESS
}

/// `games --tested [GAME]`: the built-in compatibility facts (`neural_forge_supervisor::compat`).
fn cmd_tested(query: Option<&str>) -> ExitCode {
    use neural_forge_supervisor::compat;
    let games = compat::games();
    let Some(query) = query else {
        println!("{:>8}  {:<40}  {:<6}  where the model runs; last verified", "appid", "game", "HDR");
        for g in games {
            let id = g.steam_appid.map_or_else(|| "-".to_string(), |id| id.to_string());
            println!("{id:>8}  {:<40}  {:<6}  {}; {}", g.name, g.hdr.key(), g.placement_text(), g.verified_text());
        }
        println!("\n`neural-forge-cli games --tested GAME` shows a game's setup notes and known issues.");
        return ExitCode::SUCCESS;
    };
    let q = query.trim().to_lowercase();
    let found: Vec<&compat::Game> = match q.parse::<u32>() {
        Ok(id) => games.iter().filter(|g| g.steam_appid == Some(id)).collect(),
        Err(_) => match games.iter().find(|g| g.name.to_lowercase() == q) {
            Some(exact) => vec![exact],
            None => games.iter().filter(|g| g.name.to_lowercase().contains(&q)).collect(),
        },
    };
    match found.as_slice() {
        [one] => {
            print!("{}", one.details());
            ExitCode::SUCCESS
        }
        [] => {
            eprintln!("{query:?} is not a tested game; `neural-forge-cli games --tested` lists them");
            ExitCode::FAILURE
        }
        many => {
            eprintln!("{query:?} names {} tested games: {}", many.len(), many.iter().map(|g| g.name.as_str()).collect::<Vec<_>>().join(", "));
            ExitCode::FAILURE
        }
    }
}

/// The target to enable `game` with: `chosen` (remembered in config.ini for the game; `auto`
/// forgets it), else the remembered one, else the one found from Steam's data.
fn target_for_enable(game: &neural_forge_supervisor::steam::Game, chosen: &str) -> Result<String, String> {
    use neural_forge_supervisor::steam;
    let key = steam::chosen_target_key(&game.appid);
    let chosen = chosen.trim();
    // Saved only when it changes.
    let cfg = Config::update(|cfg| match chosen {
        "auto" => cfg.settings.remove(&key).is_some(),
        "" => false,
        _ => cfg.settings.insert(key.clone(), chosen.to_string()).as_deref() != Some(chosen),
    })
    .map_err(|e| format!("saving config.ini failed: {e}"))?;
    if !chosen.is_empty() && chosen != "auto" {
        return Ok(chosen.to_string());
    }
    match steam::target_for(&cfg, game) {
        t if t.is_empty() => {
            Err(format!("{}'s executable was not found in {}; name it with --target-exe (the .exe the game runs)", game.name, game.dir().display()))
        }
        t => Ok(t),
    }
}

/// `anti_cheat_ok`: switch on a game that ships anti-cheat (`enable --anti-cheat-ok`).
/// The game's Proton after its launch options ([`neural_forge_supervisor::compat`]): a Neural Forge Proton when
/// switched on (its copy made first, with the notice), the earlier one back when switched off.
/// What `proton-tool update` says after a copy was renamed, merged or made again: the games moved and any note.
fn print_update_extras(done: &neural_forge_supervisor::compat_tool::Updated) {
    use neural_forge_supervisor::compat_tool::app_label;
    if !done.moved.is_empty() {
        println!("  moved to it: {}", done.moved.iter().map(|a| app_label(a)).collect::<Vec<_>>().join(", "));
    }
    if let Some(note) = &done.note {
        println!("  note: {note}");
    }
}

fn set_game_proton(game: &neural_forge_supervisor::steam::Game, on: bool) -> ExitCode {
    use neural_forge_supervisor::{compat_tool, proton_tool, steam};
    let root = &game.root.path;
    let running = steam::steam_running(std::path::Path::new("/proc"));
    if on {
        match compat_tool::switch_on(root, &steam::libraries(root), &game.appid, &proton_tool::installed_wrapper(), running) {
            Ok(None) => {
                println!("{} is a native Linux game: it runs without Proton, so its Proton is left as it is.", game.name);
                ExitCode::SUCCESS
            }
            Ok(Some(done)) => {
                if done.made {
                    println!("{}\n", proton_tool::NOTICE);
                }
                println!("{} runs with {} now (it ran with {}).", game.name, done.tool, done.previous.as_deref().unwrap_or("Steam's default Proton"));
                if let Some(note) = &done.note {
                    println!("Note: {note}");
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("{}'s Proton was not changed: {e}. Without a Neural Forge Proton the model stays off in a DLSS game.", game.name);
                ExitCode::FAILURE
            }
        }
    } else {
        match compat_tool::switch_off(root, &game.appid, running) {
            Ok(Some(previous)) => {
                println!("{} runs with {} again.", game.name, if previous.is_empty() { "Steam's default Proton" } else { &previous });
                ExitCode::SUCCESS
            }
            Ok(None) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("{e}");
                ExitCode::FAILURE
            }
        }
    }
}

fn cmd_set_game(query: &str, action: neural_forge_supervisor::steam::Action, anti_cheat_ok: bool) -> ExitCode {
    use neural_forge_supervisor::steam::{self, Action, FindError, Outcome};
    let roots = steam::roots();
    let games = steam::games(&roots);
    let game = match steam::find(&games, query) {
        Ok(game) => game,
        Err(FindError::NotFound) => {
            steam_notes(&roots);
            eprintln!("no installed Steam game matches {query:?} (see `neural-forge-cli games`)");
            return ExitCode::FAILURE;
        }
        Err(FindError::Ambiguous(candidates)) => {
            eprintln!("{query:?} matches more than one game; use the appid or more of the name:");
            for (name, appid) in candidates {
                eprintln!("  {appid:>8}  {name}");
            }
            return ExitCode::FAILURE;
        }
    };
    if let (Action::Enable { .. }, Some(why)) = (&action, game.unsupported()) {
        eprintln!("{} cannot be switched on: {why}. Install it in your distribution's Steam instead.", game.name);
        return ExitCode::FAILURE;
    }
    if matches!(action, Action::Enable { .. }) {
        let anti_cheat = game.anti_cheat();
        if !anti_cheat.is_empty() && !anti_cheat_ok {
            eprintln!("{}: {}", game.name, neural_forge_supervisor::anti_cheat::warning(&anti_cheat));
            eprintln!("Nothing was changed. To switch it on anyway: neural-forge-cli enable {} --anti-cheat-ok", game.appid);
            return ExitCode::FAILURE;
        }
        if !anti_cheat.is_empty() {
            println!("{} ships anti-cheat ({}): switching it on anyway (--anti-cheat-ok)", game.name, neural_forge_supervisor::anti_cheat::list(&anti_cheat));
        }
    }
    let action = match action {
        Action::Enable { target_exe } => match target_for_enable(game, &target_exe) {
            Ok(target_exe) => Action::Enable { target_exe },
            Err(why) => {
                eprintln!("{why}");
                return ExitCode::FAILURE;
            }
        },
        Action::Disable => Action::Disable,
    };
    let verb = if matches!(action, Action::Disable) { "off" } else { "on" };
    let manual_hint = |manual: &str| {
        if manual.is_empty() {
            eprintln!("Clear the game's launch options in Steam (Properties -> Launch Options).");
        } else {
            eprintln!("Set the game's launch options in Steam (Properties -> Launch Options) to:\n{manual}");
        }
    };
    match steam::apply_now(&game.root.path, &game.appid, &action) {
        Outcome::Changed(edits) => {
            for edit in edits {
                println!("{}: {:?} -> {:?}\n  in {} (previous copy: {})", game.name, edit.before, edit.after, edit.file.display(), edit.backup.display());
            }
            println!("Neural Forge is {verb} for {} ({})", game.name, game.appid);
            set_game_proton(game, verb == "on")
        }
        Outcome::Unchanged => {
            println!("Neural Forge was already {verb} for {} ({})", game.name, game.appid);
            set_game_proton(game, verb == "on")
        }
        Outcome::SteamRunning { manual } => {
            eprintln!("Steam is running, and would overwrite the change when it exits. Close Steam and run this again, or:");
            manual_hint(&manual);
            ExitCode::FAILURE
        }
        Outcome::Failed { reason, manual } => {
            eprintln!("could not change the launch options safely: {reason}");
            manual_hint(&manual);
            ExitCode::FAILURE
        }
    }
}

/// A command line, parsed and checked before anything runs.
#[derive(Debug, PartialEq, Eq)]
enum Command {
    Init,
    Status,
    Doctor,
    Config,
    ImportBinaries(String),
    /// `network` None extracts every network the DLL carries ([`neural_forge_supervisor::model::extract_all`]).
    ExtractModel {
        source: String,
        network: Option<Network>,
    },
    Install(String),
    Uninstall {
        purge: bool,
    },
    Shmctl(Vec<String>),
    Profile(Vec<String>),
    GameSettings(Vec<String>),
    Games,
    /// `games --tested [GAME]`: the built-in compatibility facts, all or one game's.
    Tested(Option<String>),
    Enable {
        game: String,
        target_exe: String,
        /// `--anti-cheat-ok`: switch on a game that ships anti-cheat.
        anti_cheat_ok: bool,
    },
    Disable(String),
    /// The Steam app id and a trace file to include, when given.
    Report {
        appid: Option<String>,
        trace: Option<String>,
    },
    ProtonTool(ProtonToolCmd),
    /// `ngx-audit`: the core to check (the driver's when `None`) and the folder of its DLSS feature DLLs (the core's
    /// when `None`).
    NgxAudit {
        core: Option<String>,
        driver_dir: Option<String>,
    },
    /// `--help`/`-h`: the whole usage (`None`) or one command's.
    Help(Option<String>),
}

/// `proton-tool`'s subcommands.
#[derive(Debug, PartialEq, Eq)]
enum ProtonToolCmd {
    List,
    Create(String),
    Update,
    Remove(String),
}

/// Why a command line was refused: printed with the matching usage, exit code 2.
#[derive(Debug, PartialEq, Eq)]
struct UsageError {
    command: Option<String>,
    message: String,
}

fn is_help(arg: &str) -> bool {
    matches!(arg, "--help" | "-h" | "help")
}

/// Parses `args` (without the program name). Every argument must be recognised: a typo such as
/// `uninstall --purg` is refused rather than ignored, and `<command> --help` only prints help.
fn parse(args: &[String]) -> Result<Command, UsageError> {
    let Some(command) = args.first() else {
        return Err(UsageError { command: None, message: "no command given".into() });
    };
    let rest: Vec<&str> = args[1..].iter().map(String::as_str).collect();
    let err = |message: String| UsageError { command: Some(command.clone()), message };
    if is_help(command) {
        return match rest.as_slice() {
            [] => Ok(Command::Help(None)),
            [topic] if command_usage(topic).is_some() => Ok(Command::Help(Some((*topic).to_string()))),
            _ => Err(UsageError { command: None, message: format!("no help for {:?}", rest.join(" ")) }),
        };
    }
    if command_usage(command).is_none() {
        return Err(UsageError { command: None, message: format!("unknown command: {command}") });
    }
    if rest.first().is_some_and(|a| matches!(*a, "--help" | "-h"))
        || (rest.first() == Some(&"help") && matches!(command.as_str(), "shmctl" | "profile" | "game-settings"))
    {
        return if rest.len() == 1 { Ok(Command::Help(Some(command.clone()))) } else { Err(err(format!("unexpected argument {:?}", rest[1]))) };
    }
    let unexpected = |extra: &[&str]| err(format!("unexpected argument {:?}", extra[0]));
    let one = |what: &str| match rest.as_slice() {
        [value] if !value.starts_with('-') => Ok((*value).to_string()),
        [] => Err(err(format!("{command} takes {what}"))),
        [value] => Err(err(format!("unknown option {value:?}"))),
        [_, extra @ ..] => Err(unexpected(extra)),
    };
    let none = |cmd: Command| if rest.is_empty() { Ok(cmd) } else { Err(err(format!("unexpected argument {:?}", rest[0]))) };
    match command.as_str() {
        "init" => none(Command::Init),
        "status" => none(Command::Status),
        "doctor" => none(Command::Doctor),
        "config" => none(Command::Config),
        "import-binaries" => one("a directory").map(Command::ImportBinaries),
        "extract-model" => {
            let (network, source) = match rest.as_slice() {
                [source] => (None, *source),
                ["--network", name, source] | [source, "--network", name] => (Some(*name), *source),
                [] => return Err(err("extract-model takes a directory or the DLL".into())),
                [_, "--network"] | ["--network", _] => return Err(err("--network takes full or small".into())),
                [_, other, ..] if *other != "--network" => return Err(unexpected(&rest[1..])),
                [_, _, _, extra @ ..] => return Err(unexpected(extra)),
                _ => return Err(err("extract-model takes DIR [--network full|small]".into())),
            };
            if source.starts_with('-') {
                return Err(err(format!("unknown option {source:?}")));
            }
            let network = match network {
                None => None,
                Some(name) => Some(Network::parse(name).ok_or_else(|| err(format!("unknown network {name:?} (full or small)")))?),
            };
            Ok(Command::ExtractModel { source: source.to_string(), network })
        }
        "install" => match rest.as_slice() {
            ["--appdir", dir] => Ok(Command::Install((*dir).to_string())),
            ["--appdir"] | [] => Err(err("install takes --appdir DIR".into())),
            [first, ..] if *first != "--appdir" => Err(err(format!("unknown option {first:?}"))),
            [_, _, extra @ ..] => Err(unexpected(extra)),
            _ => Err(err("install takes --appdir DIR".into())),
        },
        "uninstall" => match rest.as_slice() {
            [] => Ok(Command::Uninstall { purge: false }),
            ["--purge"] => Ok(Command::Uninstall { purge: true }),
            ["--purge", extra @ ..] => Err(unexpected(extra)),
            [other, ..] => Err(err(format!("unknown option {other:?}"))),
        },
        "shmctl" => shmctl::check_args(&args[1..]).map(|()| Command::Shmctl(args[1..].to_vec())).map_err(err),
        "game-settings" => game_settings::check_args(&rest).map(|()| Command::GameSettings(args[1..].to_vec())).map_err(err),
        "profile" => {
            let ok = match rest.as_slice() {
                [] | ["list"] => true,
                ["save" | "load" | "delete", name] => !name.starts_with('-'),
                _ => false,
            };
            if ok {
                Ok(Command::Profile(args[1..].to_vec()))
            } else {
                Err(err(format!("unexpected arguments: {}", rest.join(" "))))
            }
        }
        "games" => match rest.as_slice() {
            [] => Ok(Command::Games),
            ["--tested"] => Ok(Command::Tested(None)),
            ["--tested", words @ ..] if words.iter().all(|w| !w.starts_with('-')) => Ok(Command::Tested(Some(words.join(" ")))),
            [other, ..] => Err(err(format!("unexpected argument {other:?}"))),
        },
        "enable" | "disable" => {
            let mut words = Vec::new();
            let mut target_exe = String::new();
            let mut anti_cheat_ok = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i] {
                    "--target-exe" if command == "enable" => match rest.get(i + 1) {
                        Some(exe) => {
                            target_exe = (*exe).to_string();
                            i += 1;
                        }
                        None => return Err(err("--target-exe takes an executable name".into())),
                    },
                    "--anti-cheat-ok" if command == "enable" => anti_cheat_ok = true,
                    option if option.starts_with('-') => return Err(err(format!("unknown option {option:?}"))),
                    word => words.push(word),
                }
                i += 1;
            }
            if words.is_empty() {
                return Err(err(format!("{command} takes a game: its appid or name")));
            }
            let game = words.join(" ");
            Ok(if command == "enable" { Command::Enable { game, target_exe, anti_cheat_ok } } else { Command::Disable(game) })
        }
        "report" => {
            let (mut appid, mut trace) = (None, None);
            let mut words = rest.iter();
            while let Some(word) = words.next() {
                match *word {
                    "--appid" if appid.is_none() => match words.next() {
                        Some(id) if !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()) => appid = Some((*id).to_string()),
                        Some(id) => return Err(err(format!("--appid takes a Steam app id (digits), got {id:?}"))),
                        None => return Err(err("--appid takes a Steam app id".into())),
                    },
                    "--trace" if trace.is_none() => match words.next() {
                        Some(file) if !file.is_empty() => trace = Some((*file).to_string()),
                        _ => return Err(err("--trace takes the trace file (NEURAL_FORGE_TRACE's)".into())),
                    },
                    "--appid" | "--trace" => return Err(err(format!("{word} is given twice"))),
                    other if other.starts_with('-') => return Err(err(format!("unknown option {other:?}"))),
                    other => return Err(err(format!("unexpected argument {other:?}"))),
                }
            }
            Ok(Command::Report { appid, trace })
        }
        "ngx-audit" => {
            let (mut core, mut driver_dir) = (None, None);
            let mut words = rest.iter();
            while let Some(word) = words.next() {
                match *word {
                    "--driver-dir" if driver_dir.is_none() => match words.next() {
                        Some(dir) if !dir.is_empty() && !dir.starts_with('-') => driver_dir = Some((*dir).to_string()),
                        _ => return Err(err("--driver-dir takes the folder of NVIDIA's DLSS DLLs (nvidia/wine)".into())),
                    },
                    "--driver-dir" => return Err(err("--driver-dir is given twice".into())),
                    other if other.starts_with('-') => return Err(err(format!("unknown option {other:?}"))),
                    other if core.is_none() => core = Some(other.to_string()),
                    other => return Err(err(format!("unexpected argument {other:?}"))),
                }
            }
            Ok(Command::NgxAudit { core, driver_dir })
        }
        "proton-tool" => match rest.as_slice() {
            [] | ["list"] => Ok(Command::ProtonTool(ProtonToolCmd::List)),
            ["update"] => Ok(Command::ProtonTool(ProtonToolCmd::Update)),
            ["create", source @ ..] if !source.is_empty() => Ok(Command::ProtonTool(ProtonToolCmd::Create(source.join(" ")))),
            ["remove", name @ ..] if !name.is_empty() => Ok(Command::ProtonTool(ProtonToolCmd::Remove(name.join(" ")))),
            ["create" | "remove"] => Err(err(format!("{} takes a name", rest[0]))),
            _ => Err(err(format!("unexpected arguments: {}", rest.join(" ")))),
        },
        _ => unreachable!("command_usage knows every command"),
    }
}

/// One command's usage line, `None` for a command that does not exist.
fn command_usage(command: &str) -> Option<&'static str> {
    Some(match command {
        "init" => "usage: neural-forge-cli init\n  create the default config",
        "status" => "usage: neural-forge-cli status\n  show the config, channel and model",
        "doctor" => "usage: neural-forge-cli doctor\n  say why neural rendering is or is not running (the install, GPU, driver, kernel log and the\n  last game session), worst first; exits 1 only on a failure",
        "config" => "usage: neural-forge-cli config\n  print the effective config",
        "import-binaries" => "usage: neural-forge-cli import-binaries DIR\n  copy NVIDIA's nvngx_dlssnr.dll from DIR into the user data dir",
        "extract-model" => "usage: neural-forge-cli extract-model DIR [--network full|small]\n  write the model directory from nvngx_dlssnr.dll (DIR holds it, or is the DLL): every network\n  the DLL carries, replacing what was extracted before. Build 310.9.16 carries two: full, the\n  71-block network every build has (stronger shading and depth), and small, 31 blocks (faster,\n  subtler); older builds have only full. --network extracts only that one and leaves the other\n  as it is. Which one runs is the Network setting (the Setup tab, `shmctl set network 0|1`; full\n  by default); a game already running switches to a newly chosen one at once, and picks up a\n  newly extracted model when it next starts",
        "install" => "usage: neural-forge-cli install --appdir DIR\n  install an extracted AppImage AppDir into persistent user storage",
        "uninstall" => {
            "usage: neural-forge-cli uninstall [--purge]\n  remove unchanged tracked installed files; --purge also takes Neural Forge out of\n  every game's Steam launch options (it refuses, removing nothing, while Steam runs)\n  and removes its copies of each account's localconfig.vdf, its own Proton builds\n  (compatibilitytools.d/*-NeuralForge, putting back each game's earlier Proton), config, data (the DLL, the model), state and\n  /tmp/neural-forge-$UID"
        }
        "games" => "usage: neural-forge-cli games [--tested [GAME]]\n  list installed Steam games (appid, Neural Forge on/off, name, library, the executable\n  Neural Forge targets, the anti-cheat the game's folder ships, and whether it is a tested\n  game). --tested lists the tested games instead: where the model runs (with and without\n  Ray Reconstruction), HDR and the version each was last seen working in; with GAME (an\n  appid, or a part of a name) every fact about that game, its setup notes and known issues",
        "enable" => {
            "usage: neural-forge-cli enable GAME [--target-exe EXE[,EXE...]|auto] [--anti-cheat-ok]\n  turn Neural Forge on in GAME's Steam launch options, keeping the options already there,\n  with NEURAL_FORGE_TARGET_EXE set to the game's own executable, so no launcher or helper\n  can take the effect. The executable is found from Steam's data and the game's folder;\n  --target-exe names it instead and is remembered for GAME (also when the GUI switches it\n  on); --target-exe auto forgets it. GAME is an appid, an exact name or a unique part of a\n  name. Steam must be closed (it rewrites its settings on exit); otherwise the launch\n  options to paste are printed. A game whose folder ships anti-cheat (Easy Anti-Cheat,\n  BattlEye and others) is only switched on with --anti-cheat-ok: Neural Forge does not hide\n  its layer, and the anti-cheat may refuse the game or ban the account."
        }
        "disable" => "usage: neural-forge-cli disable GAME\n  take Neural Forge back out of GAME's Steam launch options (see `enable --help`)",
        "report" => {
            "usage: neural-forge-cli report [--appid ID] [--trace FILE]\n  write neural-forge-report-<time>.zip to the desktop: a summary (version, GPU, driver,\n  kernel, session, the game and its Proton -- found from the game the channel names, or\n  from ID, its Steam app id -- whether it is a tested game, the HDR verdict with the\n  desktop's HDR state, and the doctor's findings, which list your installed Steam\n  games and their library folders, and of a game's launch options only Neural Forge's\n  part), config.ini, the model's manifest, the layer's logs,\n  this boot's GPU fault (Xid) lines, the channel's status, the game's entry in the\n  tested games and the newest capture pair. --trace adds a trace file the layer\n  recorded (NEURAL_FORGE_TRACE's; also taken from that variable when it is set here).\n  The home directory, user name and host name are replaced with ~, <user> and <host>;\n  nothing is uploaded"
        }
        "ngx-audit" => {
            "usage: neural-forge-cli ngx-audit [CORE] [--driver-dir DIR]\n  \
             check NVIDIA's NGX core for Proton (CORE, by default the driver's nvidia/wine/_nvngx.dll) against\n  \
             what Neural Forge's NGX wrapper was built for: the functions it exports and their numbers, the ones\n  \
             the wrapper hooks, which ones find their caller's folder from their return address (read from the\n  \
             core's code), and that the DLSS DLLs in DIR (by default CORE's folder) still refuse callers outside\n  \
             nvngx.dll. Prints one OK or FAIL line per check; exits 1 on any FAIL. Run it after a driver update:\n  \
             a FAIL means the wrapper needs updating before games under a Neural Forge Proton run on this driver"
        }
        "proton-tool" => {
            "usage: neural-forge-cli proton-tool [list | create SOURCE | update | remove NAME]\n  \
             list: the Protons a copy can be made from and the copies Neural Forge made (outdated ones marked).\n  \
             create SOURCE: copy the installed Proton SOURCE (its name in Steam, its version name or its folder)\n  \
             into Steam's compatibilitytools.d as <version>-NeuralForge (Proton-<version>-NeuralForge when the\n  \
             version does not say Proton: Steam syncs Steam Cloud saves in the prefix only for a tool named so):\n  \
             hard links on the same drive, with Neural Forge's NGX wrapper as _nvngx.dll so the layer reads\n  \
             DLSS's own parameters. Restart Steam, then choose it per game in Properties > Compatibility. PROTON_NO_NEURAL_FORGE_NGX=1 in a game's\n  \
             launch options turns the wrapper off for that game. Only a Proton built on Wine 10 or newer\n  \
             (Proton 10 or newer, GE-Proton10 or newer) can be copied.\n  \
             update: make every outdated copy again from its source's current version, with the installed\n  \
             NGX wrapper. A copy of a new version, or one named without Proton, gets a new name: with Steam\n  \
             closed, the games set to the old copy are moved to the new one and the old copy is removed (never one a running game uses).\n  \
             A copy named without Proton whose source is gone is renamed in place instead (Steam closed), its games moved.\n  \
             remove NAME: delete a copy Neural Forge made (not while a game runs with it)"
        }
        "shmctl" => "",
        "profile" => "",
        "game-settings" => "",
        _ => return None,
    })
}

fn print_help(command: Option<&str>) {
    match command {
        None => usage(),
        Some("shmctl") => shmctl::usage(),
        Some("profile") => profile_usage(),
        Some("game-settings") => game_settings::usage(),
        Some(command) => eprintln!("{}", command_usage(command).unwrap_or_default()),
    }
}

/// `proton-tool` ([`neural_forge_supervisor::proton_tool`]) on the native Steam root.
fn cmd_proton_tool(sub: ProtonToolCmd) -> ExitCode {
    use neural_forge_supervisor::{proton_tool, steam};
    let Some(root) = steam::roots().into_iter().find(|r| !r.flatpak) else {
        eprintln!("no native Steam installation found (the Flatpak build cannot load the layer)");
        return ExitCode::FAILURE;
    };
    let root = &root.path;
    let libraries = steam::libraries(root);
    let wrapper = proton_tool::installed_wrapper();
    match sub {
        ProtonToolCmd::List => {
            println!("Protons a copy can be made from:");
            for s in proton_tool::sources(root, &libraries) {
                // A Proton the wrapper cannot run under is listed with why, not offered.
                let refused = proton_tool::unix_pid_support(&s.dir).err().map(|why| format!(" -- cannot be copied: {why}")).unwrap_or_default();
                println!("  {} ({}) in {}{refused}", s.display, s.version, s.dir.display());
            }
            println!("Copies made by Neural Forge:");
            for t in proton_tool::tools(root) {
                let note = if proton_tool::steam_cloud_blind(&t) {
                    " (outdated: `proton-tool update`; its name lacks \"Proton\", so Steam Cloud does not sync the saves games keep in its prefix)"
                } else if proton_tool::outdated(&t) {
                    " (outdated: `proton-tool update`)"
                } else {
                    ""
                };
                println!("  {}{note} from {}", t.name, t.source.display());
            }
            ExitCode::SUCCESS
        }
        ProtonToolCmd::Create(query) => {
            let sources = proton_tool::sources(root, &libraries);
            let q = query.to_lowercase();
            let names = |s: &proton_tool::Source| {
                [s.display.to_lowercase(), s.version.to_lowercase(), s.dir.file_name().map_or(String::new(), |n| n.to_string_lossy().to_lowercase())]
            };
            let hits: Vec<&proton_tool::Source> = sources.iter().filter(|s| names(s).contains(&q)).collect();
            let [source] = hits.as_slice() else {
                eprintln!("{} Proton(s) match {query:?}; `proton-tool list` shows their names", hits.len());
                return ExitCode::FAILURE;
            };
            println!("{}\n", proton_tool::NOTICE);
            match proton_tool::create(root, source, &wrapper) {
                Ok(made) => {
                    let copied = if made.copied > 0 { format!(" ({} MB copied: another drive)", made.copied >> 20) } else { String::new() };
                    let verb = if made.replaced { "Made again:" } else { "Made" };
                    println!(
                        "{verb} {} from {}{copied}. Restart Steam, then choose it per game in Properties > Compatibility.",
                        made.tool.name, source.display
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("could not make the copy: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        ProtonToolCmd::Update => {
            let mut failed = false;
            let running = steam::steam_running(std::path::Path::new("/proc"));
            // Games left on a name a rename stopped before moving them go to the renamed copy.
            match neural_forge_supervisor::compat_tool::repair_orphans(root, running) {
                Ok(found) => {
                    for o in found {
                        let games: Vec<String> = o.games.iter().map(|g| neural_forge_supervisor::compat_tool::app_label(g)).collect();
                        println!("{}: moved to {} (the copy was renamed already): {}", o.name, o.to, games.join(", "));
                    }
                }
                Err(e) => {
                    failed = true;
                    eprintln!("{e}");
                }
            }
            for t in proton_tool::tools(root).into_iter().filter(proton_tool::outdated) {
                match neural_forge_supervisor::compat_tool::update(root, &t, &wrapper, running) {
                    Ok(done) if done.to == done.from => {
                        println!("{}: made again (its source's current version, the installed NGX wrapper)", t.name);
                        print_update_extras(&done);
                    }
                    Ok(done) if done.renamed => {
                        println!("{}: renamed to {} (its source is gone; the copy holds its own files)", t.name, done.to);
                        print_update_extras(&done);
                    }
                    Ok(done) if done.merged => {
                        println!("{}: moved its games to {} (a copy of the same version)", t.name, done.to);
                        print_update_extras(&done);
                        match done.kept {
                            Some(why) => {
                                failed = true;
                                eprintln!("  {} is kept: {why}", t.name);
                            }
                            None => println!("  removed {}", t.name),
                        }
                    }
                    Ok(done) => {
                        println!("{}: made {} from the current version", t.name, done.to);
                        print_update_extras(&done);
                        match done.kept {
                            Some(why) => {
                                failed = true;
                                eprintln!("  {} is kept: {why}", t.name);
                            }
                            None => println!("  removed {}", t.name),
                        }
                    }
                    Err(e) => {
                        failed = true;
                        eprintln!("{}: {e}", t.name);
                    }
                }
            }
            if failed {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        ProtonToolCmd::Remove(name) => match proton_tool::remove(root, &name) {
            Ok(t) => {
                println!("Removed {}. Games set to it need another Proton chosen in Steam.", t.name);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("{e}");
                ExitCode::FAILURE
            }
        },
    }
}

fn main() -> ExitCode {
    // Rings of games that are gone (the layer never opened them): never a running game's.
    neural_forge_supervisor::proton_tool::sweep_dead_rings(std::path::Path::new(neural_forge_supervisor::proton_tool::RING_DIR));
    // `args_os`: `args()` panics on an argument that is not valid UTF-8 (a path, say).
    let args: Vec<String> = std::env::args_os().skip(1).map(|a| a.to_string_lossy().into_owned()).collect();
    let command = match parse(&args) {
        Ok(command) => command,
        Err(e) => {
            eprintln!("neural-forge-cli: {}\n", e.message);
            print_help(e.command.as_deref());
            return ExitCode::from(2);
        }
    };
    match command {
        Command::Init => cmd_init(),
        Command::Status => cmd_status(),
        Command::Doctor => cmd_doctor(),
        Command::Config => cmd_config(),
        Command::ImportBinaries(dir) => cmd_import_binaries(&dir),
        Command::ExtractModel { source, network } => cmd_extract_model(&source, network),
        Command::Install(appdir) => cmd_install(&appdir),
        Command::Uninstall { purge } => cmd_uninstall(purge),
        Command::Shmctl(args) => shmctl::run(&args),
        Command::Profile(args) => cmd_profile(&args),
        Command::GameSettings(args) => game_settings::run(&args),
        Command::Games => cmd_games(),
        Command::Tested(game) => cmd_tested(game.as_deref()),
        Command::Enable { game, target_exe, anti_cheat_ok } => {
            cmd_set_game(&game, neural_forge_supervisor::steam::Action::Enable { target_exe }, anti_cheat_ok)
        }
        Command::Disable(game) => cmd_set_game(&game, neural_forge_supervisor::steam::Action::Disable, false),
        Command::Report { appid, trace } => cmd_report(appid.as_deref(), trace.as_deref()),
        Command::ProtonTool(sub) => cmd_proton_tool(sub),
        Command::NgxAudit { core, driver_dir } => cmd_ngx_audit(core.as_deref(), driver_dir.as_deref()),
        Command::Help(command) => {
            print_help(command.as_deref());
            ExitCode::SUCCESS
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_str(line: &str) -> Result<Command, UsageError> {
        parse(&line.split_whitespace().map(String::from).collect::<Vec<_>>())
    }

    #[test]
    fn the_overview_says_what_extract_model_writes_as_its_own_help_does() {
        let overview = usage_text();
        assert!(!overview.contains("default: small"), "extract-model has no choice of default: it writes every network");
        assert!(overview.contains("every network the DLL carries"), "{overview}");
        assert!(command_usage("extract-model").unwrap().contains("every network\n  the DLL carries"));
    }

    #[test]
    fn proton_tool_takes_a_subcommand() {
        assert_eq!(parse_str("proton-tool"), Ok(Command::ProtonTool(ProtonToolCmd::List)));
        assert_eq!(parse_str("proton-tool create Proton-GE Latest"), Ok(Command::ProtonTool(ProtonToolCmd::Create("Proton-GE Latest".into()))));
        assert_eq!(
            parse_str("proton-tool remove GE-Proton11-12-NeuralForge"),
            Ok(Command::ProtonTool(ProtonToolCmd::Remove("GE-Proton11-12-NeuralForge".into())))
        );
        assert_eq!(parse_str("proton-tool update"), Ok(Command::ProtonTool(ProtonToolCmd::Update)));
        assert!(parse_str("proton-tool create").is_err());
        assert!(parse_str("proton-tool wipe").is_err());
        assert_eq!(parse_str("proton-tool --help"), Ok(Command::Help(Some("proton-tool".into()))));
    }

    #[test]
    fn uninstall_help_only_prints_help() {
        assert_eq!(parse_str("uninstall --help"), Ok(Command::Help(Some("uninstall".into()))));
        assert_eq!(parse_str("uninstall -h"), Ok(Command::Help(Some("uninstall".into()))));
        assert_eq!(parse_str("uninstall"), Ok(Command::Uninstall { purge: false }));
        assert_eq!(parse_str("uninstall --purge"), Ok(Command::Uninstall { purge: true }));
    }

    #[test]
    fn a_misspelt_or_extra_argument_is_refused() {
        let e = parse_str("uninstall --purg").unwrap_err();
        assert_eq!(e.command.as_deref(), Some("uninstall"));
        assert!(e.message.contains("--purg"), "{}", e.message);
        assert!(parse_str("uninstall --purge now").is_err());
        assert!(parse_str("init now").is_err());
        assert!(parse_str("status --verbose").is_err());
        assert!(parse_str("import-binaries a b").is_err());
        assert!(parse_str("import-binaries").is_err());
        assert!(parse_str("install --appdir a b").is_err());
        assert!(parse_str("install --app a").is_err());
        assert!(parse_str("profile save").is_err());
        assert!(parse_str("profile save a b").is_err());
        assert!(parse_str("shmctl set intensity").is_err());
        assert!(parse_str("shmctl status now").is_err());
        assert!(parse_str("bogus").is_err());
        assert!(parse_str("report --appid").is_err());
        assert!(parse_str("report --appid gta").is_err());
        assert!(parse_str("report --appid 1 2").is_err());
        assert!(parse_str("report --app 1").is_err());
        assert!(parse_str("report now").is_err());
        assert!(parse_str("").is_err());
    }

    #[test]
    fn init_help_and_the_other_help_forms() {
        assert_eq!(parse_str("init --help"), Ok(Command::Help(Some("init".into()))));
        assert_eq!(parse_str("--help"), Ok(Command::Help(None)));
        assert_eq!(parse_str("help install"), Ok(Command::Help(Some("install".into()))));
        assert_eq!(parse_str("shmctl help"), Ok(Command::Help(Some("shmctl".into()))));
        assert_eq!(parse_str("profile --help"), Ok(Command::Help(Some("profile".into()))));
        assert!(parse_str("init --help extra").is_err());
    }

    #[test]
    fn well_formed_commands_parse() {
        assert_eq!(parse_str("init"), Ok(Command::Init));
        assert_eq!(parse_str("install --appdir /x"), Ok(Command::Install("/x".into())));
        assert_eq!(parse_str("extract-model /d"), Ok(Command::ExtractModel { source: "/d".into(), network: None }));
        assert_eq!(parse_str("extract-model /d --network small"), Ok(Command::ExtractModel { source: "/d".into(), network: Some(Network::Small) }));
        assert_eq!(parse_str("extract-model --network full /d"), Ok(Command::ExtractModel { source: "/d".into(), network: Some(Network::Full) }));
        assert!(parse_str("extract-model /d --network tiny").is_err());
        assert!(parse_str("extract-model /d --network").is_err());
        assert!(parse_str("extract-model /d --small").is_err());
        assert!(parse_str("extract-model --network small").is_err());
        assert_eq!(parse_str("profile load gta"), Ok(Command::Profile(vec!["load".into(), "gta".into()])));
        assert_eq!(parse_str("profile"), Ok(Command::Profile(vec![])));
        assert_eq!(parse_str("shmctl set intensity 0.5"), Ok(Command::Shmctl(vec!["set".into(), "intensity".into(), "0.5".into()])));
        assert_eq!(parse_str("report"), Ok(Command::Report { appid: None, trace: None }));
        assert_eq!(parse_str("report --appid 3240220"), Ok(Command::Report { appid: Some("3240220".into()), trace: None }));
        assert_eq!(
            parse_str("report --trace /tmp/cp.nftrace --appid 1091500"),
            Ok(Command::Report { appid: Some("1091500".into()), trace: Some("/tmp/cp.nftrace".into()) })
        );
        assert!(parse_str("report --trace").is_err());
        assert!(parse_str("report --appid 1 --appid 2").is_err());
        assert_eq!(parse_str("report --help"), Ok(Command::Help(Some("report".into()))));
        assert_eq!(parse_str("shmctl capture --frames 3"), Ok(Command::Shmctl(vec!["capture".into(), "--frames".into(), "3".into()])));
    }

    #[test]
    fn ngx_audit_takes_a_core_and_a_driver_dir() {
        assert_eq!(parse_str("ngx-audit"), Ok(Command::NgxAudit { core: None, driver_dir: None }));
        assert_eq!(parse_str("ngx-audit /x/_nvngx.dll"), Ok(Command::NgxAudit { core: Some("/x/_nvngx.dll".into()), driver_dir: None }));
        assert_eq!(
            parse_str("ngx-audit --driver-dir /d /x/_nvngx.dll"),
            Ok(Command::NgxAudit { core: Some("/x/_nvngx.dll".into()), driver_dir: Some("/d".into()) })
        );
        assert!(parse_str("ngx-audit --driver-dir").is_err());
        assert!(parse_str("ngx-audit --driver-dir /d --driver-dir /e").is_err());
        assert!(parse_str("ngx-audit a b").is_err());
        assert!(parse_str("ngx-audit --core a").is_err());
        assert_eq!(parse_str("ngx-audit --help"), Ok(Command::Help(Some("ngx-audit".into()))));
    }

    #[test]
    fn game_settings_commands_parse() {
        let words = |line: &str| line.split_whitespace().map(String::from).collect::<Vec<_>>();
        assert_eq!(parse_str("game-settings"), Ok(Command::GameSettings(vec![])));
        assert_eq!(parse_str("game-settings list"), Ok(Command::GameSettings(words("list"))));
        assert_eq!(parse_str("game-settings show 570"), Ok(Command::GameSettings(words("show 570"))));
        assert_eq!(parse_str("game-settings set exe:game.exe intensity 0.5"), Ok(Command::GameSettings(words("set exe:game.exe intensity 0.5"))));
        assert_eq!(parse_str("game-settings clear 570"), Ok(Command::GameSettings(words("clear 570"))));
        assert_eq!(parse_str("game-settings clear 570 intensity"), Ok(Command::GameSettings(words("clear 570 intensity"))));
        assert_eq!(parse_str("game-settings help"), Ok(Command::Help(Some("game-settings".into()))));
        assert!(parse_str("game-settings list now").is_err());
        assert!(parse_str("game-settings show").is_err());
        assert!(parse_str("game-settings set 570 intensity").is_err());
        assert!(parse_str("game-settings clear").is_err());
        assert!(parse_str("game-settings clear 570 a b").is_err());
        assert!(parse_str("game-settings forget 570").is_err());
    }

    #[test]
    fn game_commands_parse() {
        assert_eq!(parse_str("games"), Ok(Command::Games));
        assert!(parse_str("games now").is_err());
        assert_eq!(parse_str("games --tested"), Ok(Command::Tested(None)));
        assert_eq!(parse_str("games --tested red dead"), Ok(Command::Tested(Some("red dead".into()))));
        assert!(parse_str("games --tested --all").is_err());
        assert_eq!(parse_str("enable 3240220"), Ok(Command::Enable { game: "3240220".into(), target_exe: String::new(), anti_cheat_ok: false }));
        assert_eq!(
            parse_str("enable grand theft auto --target-exe GTA5_Enhanced.exe"),
            Ok(Command::Enable { game: "grand theft auto".into(), target_exe: "GTA5_Enhanced.exe".into(), anti_cheat_ok: false })
        );
        assert_eq!(
            parse_str("enable ark --anti-cheat-ok --target-exe ArkAscended.exe"),
            Ok(Command::Enable { game: "ark".into(), target_exe: "ArkAscended.exe".into(), anti_cheat_ok: true })
        );
        assert!(parse_str("disable ark --anti-cheat-ok").is_err(), "disable needs no acknowledgement");
        assert_eq!(parse_str("disable Hogwarts Legacy"), Ok(Command::Disable("Hogwarts Legacy".into())));
        assert!(parse_str("enable").is_err());
        assert!(parse_str("enable gta --target-exe").is_err());
        assert!(parse_str("disable gta --target-exe x.exe").is_err(), "disable takes no target");
        assert!(parse_str("disable --force gta").is_err());
        assert_eq!(parse_str("enable --help"), Ok(Command::Help(Some("enable".into()))));
        assert_eq!(parse_str("help games"), Ok(Command::Help(Some("games".into()))));
    }
}
