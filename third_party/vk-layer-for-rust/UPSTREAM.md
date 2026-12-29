# vk-layer-for-rust, taken into Neural Forge

The framework Neural Forge's Vulkan layer (`crates/layer`) is built on: Google's `vulkan-layer` crate, which
writes a Vulkan layer in safe Rust (dispatch tables, the loader's layer interface, and hooks generated for every
command in the Vulkan registry).

- Upstream: https://github.com/google/vk-layer-for-rust
- Taken from commit `102d87cd9781c045b232e77eef198eed75ce8a8c` (2025-05-27, upstream's newest when it was taken
  in on 2026-10-22).
- License: Apache-2.0 (`LICENSE`; shipped in the AppImage's `THIRD_PARTY_LICENSES.txt`). Every file changed here
  says so in a "Modified for Neural Forge" note under its licence header, as the licence asks.

Until 3.8.6 the layer used it as a git dependency at that commit. Since then this directory holds it and it is
this project's own code: upstream is no longer tracked.

## What is here

- `vulkan-layer/`: the framework. `src/bindings/vk_layer/generated*`, `src/layer_trait/generated.rs` and
  `src/global_simple_intercept/generated.rs` are generated; everything else is written by hand.
- `vulkan-layer-macros/`: its procedural macros (`auto_deviceinfo_impl` and the others).
- `scripts/`: the Rust hook generator over the committed `vk.xml` registry specification.
  The loader ABI is frozen Rust in `vulkan-layer/src/bindings/vk_layer/loader_abi*`,
  preserved from the previously verified bindgen output with compile-time layout assertions.
- `Cargo.toml`, `Cargo.lock`: their own workspace, apart from Neural Forge's (the root workspace excludes this
  directory and depends on `vulkan-layer` by path). Its tests need their own build settings (they unwind; the
  root workspace aborts on panic) and run one at a time: several share mock expectations held in statics.
- `LICENSE`, `README.md` (upstream's), `rustfmt.toml`.

## Working on it

- Edit the files here directly. Mark each file changed for the first time with a "Modified for Neural Forge"
  note under its licence header, and list notable changes in `CHANGELOG.md`. Credit anything ported from a later
  upstream commit by that commit.
- Check: `cargo clippy --locked --workspace --all-targets [--all-features] -- -D warnings` and
  `cargo test --locked --workspace --all-features -- --test-threads=1`, in this directory. CI runs both.
- The hook-generated files are never edited by hand: change the generator and run
  `cargo xtask vk-layer-codegen` from the root (`--check` compares; CI runs it).
  It reads `scripts/vk.xml`, copied from the previously pinned Khronos registry at
  `38899bf6` (Vulkan 1.3.281, matching ash 0.38.0). This specification data is not
  executable source and cannot be replaced with Rust without losing the registry contract.
  The generator needs only Rust and rustfmt, with no vendor C headers or libclang.

## Left out when it was taken in

- `examples/hello-world`, the `Android.bp` files, upstream's CI and formatting setup (`.github/`,
  `Makefile.toml`, `Pipfile`, `pyproject.toml`, `taplo.toml`, `yamlfmt.yml`), `CONTRIBUTING.md` (Google's CLA),
  and the `third_party/Vulkan-Headers` submodule (the generator fetches it instead).
- From `scripts/`: `ci.rs` and `list_files/` (upstream's CI runner and licence-header lister) and the
  dependencies only they used.

## Changes made when it was taken in

1. **Workspace.** The members are `vulkan-layer`, `vulkan-layer-macros` and `scripts`; `Cargo.lock` is upstream's
   with the entries of what was left out removed, every other version as upstream had it.
2. **Manifests.** `vulkan-layer` and `vulkan-layer-macros` declare `license = "Apache-2.0"` and upstream as their
   `repository`, with a copy of `LICENSE` in each crate's directory, so the licence listing and cargo-deny find
   both. All three crates are `publish = false`.
3. **Warnings under Rust 1.99** (CI's `-D warnings`; as a git dependency its warnings were not shown):
   `LazyCollection::get` returns `Cow<'_, T>`; the tests compare function pointers by address (`as usize`), as
   upstream's other tests already did; `unstable_api` re-exports `Feature` and `CheckEmpty` only with the
   `unstable` feature, where the module is public (without it nothing used them).
4. **The generator uses only pinned tools.** It formatted with whatever nightly rustfmt was installed; it uses the
   pinned toolchain's now. `rustfmt.toml` keeps only its stable option, and the generator wraps its comment list of
   unhandled commands at 100 columns itself (the one thing nightly's `wrap_comments` changed). The copyright year
   in generated files is fixed at upstream's 2025 instead of the current year. Regenerated, every generated file is
   byte-identical to upstream's.

## Changes since

1. **ash 0.38 and Vulkan 1.3.281** (2026-10-22; was ash 0.37.3 and 1.3.251). The generator names ash 0.38's
   per-extension function tables (`ash::khr::swapchain::{InstanceFn, DeviceFn}` in place of
   `vk::KhrSwapchainFn`), giving instance and device dispatch each its own; it reads `len="1"` (a pointer to one
   element, which newer registries spell out) and knows QNX's `_screen_buffer`. Regenerated, the hooks cover the
   commands of the 30 header versions in between. The hand-written code follows ash 0.38: structures carry the
   lifetime of what they point at (`vk::BaseInStructure<'a>` in the chain iterators, `'static` where the layer's
   loader structures hold raw pointers), the builders' `::builder()`/`.build()` are `::default()` and gone, the
   core function tables are `ash::DeviceFnV1_0` and the others, and the tests' mocks name every lifetime the
   trait elides.
2. **Newer dependencies** (2026-10-26). `Cargo.lock` follows the weekly dependency round like the root one.
   thiserror 2, mockall 0.15, parking_lot 0.13, syn 3, bindgen 0.73 (with prettyplease 0.3) and imara-diff 0.2
   needed no change to the hand-written code except the generator's diff printer (imara-diff 0.2's
   `Diff::compute` and `unified_diff`). bindgen 0.73 writes the bindings' layout checks as compile-time
   assertions in place of `#[test]` functions; regenerated, nothing else in the generated files changed.
3. **Fixes from the 2026-10-28 review.** `vkEnumeratePhysicalDeviceGroups` reads the groups only when the caller
   passed an array for them: a count query (the array NULL, as an application asks how many there are) read
   through the NULL pointer. The mock driver enumerates one group per physical device, and a test makes both
   queries. With a create-device hook that returns `Unhandled`, the extension list the next `vkCreateDevice` was
   given (the application's, without the layer's own) is kept until `create_device_info` has read the same create
   info: it pointed at a list already freed. `vkDestroyDevice` and `vkDestroyInstance` drop the layer's own
   device and instance data before they call the next layer's: its Drop (how a layer sees the destroy) ran on a
   device or instance already destroyed. Tests with two layers check the order.
4. **A command's aliases when its name resolves to NULL** (2026-10-28). An extension alias of a core command
   (`vkCmdPipelineBarrier2KHR`, `vkCmdBeginRenderingKHR`) is dispatched through the core table, which was loaded
   under the core name only. Below a layer that resolves that name to NULL (the validation layer does, on a 1.2
   device that enabled the extension), an `Unhandled` call reached ash's panicking stub. The generator now emits
   `command_aliases` from the registry's aliases, and the loaders (the core tables and the extensions') try them
   in turn when a name resolves to NULL.
5. **Fixes from the 2026-10-30 review.** The hooks for a `VkBool32` array (`cmd_set_color_write_enable_ext`,
   `cmd_set_color_blend_enable_ext`) took their iterator as `T: Iterator<Item = bool> + 'static`, though it reads
   the application's array, valid only for the call: a hook could keep it and read freed memory from safe code.
   The bound is gone (the generator's `vk_xml_util.py`, now `genvk/vk_xml.rs`), and a `compile_fail` doctest in
   `layer_trait.rs` holds it. And
   `vkGetInstanceProcAddr` gated a physical-device command of a device extension
   (`vkGetPhysicalDeviceFragmentShadingRatesKHR`, `vkGetPhysicalDeviceToolPropertiesEXT` below 1.3) on the
   instance's enabled extensions, which never hold a device extension, so a hook on one was never returned. It is
   now available as a device command is: when the layer supports the extension or the next layer resolves it. The
   generator emits `Extension::is_device_extension` from the registry's `type="device"` for that.
6. **A hook's error from a command that fills an array of handles** (2026-11-09 review). For
   vkAllocateCommandBuffers, vkAllocateDescriptorSets, vkCreate*Pipelines and vkCreateSharedSwapchainsKHR, a hook's
   `Handled(Err(code))` returned the code and left the application's array as it was; the spec has a failed
   allocation or creation set every entry to `VK_NULL_HANDLE`, and an application may free or destroy the whole
   array after the error. Neural Forge's always-on `vkAllocateCommandBuffers` hook hit this on every out-of-memory
   failure. The generator now writes `VK_NULL_HANDLE` into every entry before it returns the error; a test with a
   pre-filled array holds it.
7. **vkGetInstanceProcAddr's hook, the next vkCreateDevice, success codes with an output** (2026-11-09 review).
   `InstanceHooks::get_instance_proc_addr` was consulted only when the global hooks named vkGetInstanceProcAddr,
   which they never can (`GlobalHooks` has only `create_instance`), so a layer that hooked it was never asked; it
   is now consulted when the layer's hooked instance commands for that instance name it, as `get_instance_proc_addr`'s
   documentation says. The next layer's vkCreateDevice was transmuted to a non-nullable function pointer before the
   layer's hook ran, undefined behaviour if the next layer resolved it to NULL; it stays an `Option` and only the
   path that calls it fails with `VK_ERROR_INITIALIZATION_FAILED` on NULL. The instance hooks' test mock answers
   vkGetInstanceProcAddr with `Unhandled` by default, and the mock driver can resolve a command to NULL, for the
   tests of both. A hook's `VkResult<T>` cannot carry a success code other than `VK_SUCCESS` together with the
   output (`VK_SUBOPTIMAL_KHR` with an image index, `VK_PIPELINE_COMPILE_REQUIRED` with pipelines): the generator
   documents that on each such hook method instead of changing the trait.
8. **The generator in Rust** (2026-11-21). The vk.xml generators were Python (`vulkan_layer_genvk/`, run by
   `codegen.rs`) on Khronos's registry framework (`registry/reg.py` and `generator.py` from the fetched
   Vulkan-Headers). They are Rust now, in `scripts/genvk/` (`roxmltree` reads `vk.xml`): `registry.rs` does what
   the framework did for them (drop what is not for the `vulkan` API, pick the versions and the extensions whose
   `supported` names it, sort them as `regSortFeatures` does, tag what each requires, then hand each feature's
   new commands over in order, an alias after the command it aliases, with the success codes of what was
   required), and `vk_xml.rs`, `layer_trait.rs` and `global_simple_intercept.rs` are the generators line for
   line. The generated files are byte-identical before rustfmt, and so is the output for Vulkan-Headers 1.3.231,
   1.3.250, 1.3.296, 1.4.304, 1.4.313 and 1.4.321 (1.4.335 and newer stop both at the same point: a type ash 0.38
   does not have). The Python unit tests are `genvk`'s tests, on a fixture taken from 1.3.281's `vk.xml`.
   Regenerating needs no Python.
   The registry logic follows Khronos `reg.py` 1.3.281 and was checked identical up to vk.xml 1.4.321; a header bump past
   that may need `registry.rs` updated (1.4.335 and 1.4.368 already stop with errors).
9. **Loader create-info sizes for the Rust network** (2026-12-28). The public
   `loader_create_info_size` returns the sizes of this framework's existing
   loader-private instance/device chain nodes. The network uses them when
   shallow-copying an application's device-create chain, without duplicating
   the loader's layouts or relying on vendor C headers at build time.

10. **Retired C header tooling** (2026-12-28). The loader ABI's existing bindgen
    output and layout assertions are frozen as ordinary Rust source, without ABI
    changes. The hook generator retains the exact XML specification it used before;
    bindgen, libclang discovery, header downloads and symlinks are removed.

11. **Standard string parsing** (2026-12-29). The generators implement `FromStr`
    for `Extension` and `VulkanCommand`, retaining `TryFrom<&str>` as a delegate
    for existing callers. This resolves Rust 1.101 Clippy without suppressing a lint.
