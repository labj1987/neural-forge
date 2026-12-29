# Rust source and retained non-Rust files

The application host, Vulkan layer/framework, native network owners, tensor
preparation, PTX generators and development tasks are Rust. The C++ network,
volk, vendor C headers and their build/fetch step are removed. The external
frozen C++ build and comparison oracle stay in `~/scratch/nf-golden` until release.
The AMD crate/model preparation is imported; its production frame connection
and the NVK launch path remain open in `.tracker/NFRUST-REPORT.md`.

The remaining languages and data have specific jobs:

| Files | Reason retained |
|---|---|
| GLSL and committed SPIR-V | Vulkan compute programs executed by the GPU. Normal builds embed the checked binaries; shader development uses pinned glslang and spirv-val. |
| PTX strings emitted by Rust | Device instructions imported by Vulkan; their generators and host launch code are Rust. |
| `data/AppRun`, `build-appimage.sh`, deploy-rig's `remote.sh` | The allowed shell entry/packaging/remote bootstrap scripts. Development tasks are Rust xtask commands. |
| Layer framework `scripts/vk.xml` | The exact Vulkan 1.3.281 normative API specification used by its Rust hook generator. It is specification data, with its Khronos notice, rather than vendor executable source or C headers. |
| MinGW linker/runtime for the NGX wrapper | The Windows DLL is Rust; the GNU target uses its established PE linker/import/runtime libraries. This is independent of the retired C++ network. |
| JSON/TOML/YAML, Windows export definitions, desktop/AppStream metadata | Configuration, schema, build/export and platform registration data. |
| AMD model lists, checksums, activation table and optimized XOR differences | The accepted reference's structural/conversion inputs. Original weights are extracted only from the user's explicit DLL; no base model or NVIDIA DLL is shipped. |
| Ignored AMD original-source CPU comparison harnesses | Test-only snippets compiled against an explicitly supplied external ORIGINAL checkout/oracle templates. Rewriting the comparator as another Rust port would remove its independent reference. They are never normal build/test prerequisites. |

No tracked Python script remains. No C/C++ source/header file or bindgen step
is needed by the application, its normal tests or its hook generator. The
framework's proven loader ABI definitions and layout assertions are Rust source.

The root licence remains AGPL-3.0-or-later. Original OpenDLSS-NR and DLSSNR-AMD
MIT texts and credits remain in their normal crate directories and in the
licence bundle; the transcribed Khronos structures retain their MIT notice.
