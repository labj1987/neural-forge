// Copyright 2023 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Modified for Neural Forge (2026): the pinned toolchain's rustfmt, a fixed copyright year, imara-diff 0.2;
// the vk.xml generators in Rust (genvk/, was Python); frozen Rust loader ABI, no bindgen (UPSTREAM.md).

mod genvk;

use imara_diff::{Algorithm, BasicLineDiffPrinter, Diff, InternedInput, UnifiedDiffConfig};
use log::{debug, info};
use std::{
    env,
    fs::{self, File},
    io::{self, Write},
    path::{Path, PathBuf},
    process::{Command, ExitCode, Stdio},
    sync::mpsc,
    thread,
};
use tempfile::TempDir;

use clap::Parser;

type Task = Box<dyn FnOnce() + Send + 'static>;

/// The toolchain rustup picks here: the pinned one (rust-toolchain.toml).
fn toolchain() -> String {
    let output = Command::new("rustup")
        .args(["show", "active-toolchain"])
        .output()
        .expect("Could not spawn `rustup` command");
    assert!(
        output.status.success(),
        "`rustup show active-toolchain` failed: {:?}",
        output
    );
    let line = String::from_utf8(output.stdout).expect("rustup's output is not valid `utf-8`");
    line.split_whitespace()
        .next()
        .expect("rustup named no toolchain")
        .to_owned()
}

fn create_file_all(path: impl AsRef<Path>) -> io::Result<File> {
    if let Some(parent) = path.as_ref().parent() {
        fs::create_dir_all(parent)?;
    }
    File::create(path)
}

/// Generates `target` from the registry `vk_xml` into `out_dir`, formatted with the pinned
/// toolchain's rustfmt.
fn run_vulkan_layer_genvk(target: genvk::Target, vk_xml: &Path, out_dir: &Path) {
    let output_file_path = out_dir.join(target.path());
    info!("Generating {}...", output_file_path.display());
    let registry = fs::read_to_string(vk_xml)
        .unwrap_or_else(|e| panic!("Failed to read {}: {e}", vk_xml.display()));
    let generated = genvk::generate(&registry, target);

    let mut rustfmt = Command::new("rustup")
        .args(["run", &toolchain(), "rustfmt", "--emit=stdout", "--quiet"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("Could not spawn rustfmt");
    let mut stdin = rustfmt.stdin.take().expect("rustfmt has no stdin");
    let writer = thread::spawn(move || stdin.write_all(generated.as_bytes()));
    let output = rustfmt.wait_with_output().unwrap();
    writer.join().unwrap().unwrap();
    assert!(output.status.success(), "Format failed.");
    let mut output_file = create_file_all(&output_file_path).unwrap();
    output_file.write_all(&output.stdout).unwrap();
    info!("{} completes generation.", output_file_path.display());
}

#[derive(Parser)]
struct Cli {
    /// Run in 'check' mode. Exits with 0 if the generated code is the same as the existing local
    /// files. Exits with 1 and prints a diff if it is different.
    #[arg(long)]
    check: bool,
}

fn main() -> ExitCode {
    env_logger::Builder::new()
        .filter_level(log::LevelFilter::Trace)
        .init();
    let cli = Cli::parse();

    let cargo_manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    assert!(cargo_manifest_dir.is_absolute());
    let mut project_root_dir = cargo_manifest_dir;
    assert!(project_root_dir.pop());

    let mut _tempdir: Option<TempDir> = None;
    let target_root_dir = if cli.check {
        let dir = tempfile::tempdir().expect("Should create the temporary directory successfully.");
        let path = dir.path().to_owned();
        _tempdir = Some(dir);
        path
    } else {
        project_root_dir.clone()
    };

    let mut tasks: Vec<Task> = vec![];

    let vulkan_layer_src_dir = target_root_dir.join("vulkan-layer/src");
    let (completed_files_tx, completed_files_rx) = mpsc::channel();
    let vk_xml_path = project_root_dir.join("scripts/vk.xml");

    for target in genvk::Target::ALL {
        let vk_xml_path = vk_xml_path.clone();
        let out_dir = vulkan_layer_src_dir.clone();
        let completed_files_tx = completed_files_tx.clone();
        tasks.push(Box::new(move || {
            run_vulkan_layer_genvk(target, &vk_xml_path, &out_dir);
            completed_files_tx
                .send(PathBuf::from(target.path()))
                .unwrap_or_else(|e| {
                    panic!("Failed to send completed file for {}: {}", target.path(), e)
                });
        }));
    }
    drop(completed_files_tx);
    let threads = tasks.into_iter().map(thread::spawn).collect::<Vec<_>>();
    let exit_code = if cli.check {
        let has_diff = thread::scope(move |s| {
            let (diff_message_tx, diff_message_rx) = mpsc::channel();
            while let Ok(completed_file) = completed_files_rx.recv() {
                s.spawn({
                    let before_path = PathBuf::from_iter([
                        project_root_dir.clone(),
                        PathBuf::from("vulkan-layer"),
                        PathBuf::from("src"),
                        completed_file.clone(),
                    ]);
                    let after_path = PathBuf::from_iter([
                        target_root_dir.clone(),
                        PathBuf::from("vulkan-layer"),
                        PathBuf::from("src"),
                        completed_file.clone(),
                    ]);
                    let diff_message_tx = diff_message_tx.clone();
                    move || {
                        debug!(
                            "Comparing {} and {}",
                            before_path.display(),
                            after_path.display()
                        );
                        let before = if before_path.exists() {
                            fs::read_to_string(&before_path).unwrap_or_else(|e| {
                                panic!(
                                    "Failed to read {} as before for diff: {}",
                                    before_path.display(),
                                    e
                                )
                            })
                        } else {
                            info!("File to diff {} doesn't exist.", before_path.display());
                            "".to_owned()
                        };
                        let after = if after_path.exists() {
                            fs::read_to_string(&after_path).unwrap_or_else(|e| {
                                panic!(
                                    "Failed to read {} as after for diff: {}",
                                    after_path.display(),
                                    e
                                )
                            })
                        } else {
                            info!("File to diff {} doesn't exist.", after_path.display());
                            "".to_owned()
                        };
                        let input = InternedInput::new(before.as_str(), after.as_str());
                        let mut diff = Diff::compute(Algorithm::Histogram, &input);
                        diff.postprocess_lines(&input);
                        let diff_message = if diff.count_additions() + diff.count_removals() == 0 {
                            None
                        } else {
                            let mut message = completed_file.to_string_lossy().into_owned();
                            message.push('\n');
                            let printer = BasicLineDiffPrinter(&input.interner);
                            message.push_str(
                                &diff
                                    .unified_diff(&printer, UnifiedDiffConfig::default(), &input)
                                    .to_string(),
                            );
                            Some(message)
                        };
                        diff_message_tx.send(diff_message).unwrap_or_else(|e| {
                            panic!(
                                "Failed to send the diff message for {}: {}",
                                completed_file.display(),
                                e
                            )
                        });
                    }
                });
            }
            drop(diff_message_tx);
            let mut has_diff = false;
            let mut num_of_files = 0;
            while let Ok(diff_message) = diff_message_rx.recv() {
                num_of_files += 1;
                if let Some(message) = diff_message {
                    has_diff = true;
                    println!("{}", message);
                }
            }
            if !has_diff {
                info!("{} files would be left unchanged.", num_of_files);
            }
            has_diff
        });
        if has_diff {
            ExitCode::from(1)
        } else {
            ExitCode::from(0)
        }
    } else {
        ExitCode::from(0)
    };
    for thread in threads {
        thread.join().unwrap();
    }
    exit_code
}
