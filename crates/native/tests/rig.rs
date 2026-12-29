//! The network through the C API on a real GPU, against `dlss5vk parity --dump` of the same frame:
//! the device made with `device_extend`, the network opened on a queue of a compute-only family (as
//! the layer opens it), the recorded graph run from a graphics-family queue's primary (buffers shared
//! between the two), and the head compared byte for byte.
//!
//! Runs only with `NEURAL_FORGE_NATIVE_RIG=<dump dir>` (holding `features.f32` and `head.f32` of a
//! 1486x836 frame); `NEURAL_FORGE_NATIVE_MODEL` overrides the model directory (default: the full
//! network's directory in the user data dir, `neural-forge/model/full`). The same variable runs the rebuild test (a small build, then a large one
//! on the same network), the fallback to barriers, the chain watchdog's count across builds, sizes that
//! cannot be built, the graph recorded into the application's buffer (`record_graph_at`), the
//! graph's captures with shared activations and the device-creation tests. Each network drains the device before it closes ([`Drained`]). With
//! `NEURAL_FORGE_NATIVE_HEADS=<dir>` too, the heads at every size the layer builds are compared with a
//! saved run there (or saved, the first time): run once on a known-good build, then on the change.
//!
//! One network per process at a time (`nf_native_open` refuses a second): the tests take [`ONE`] so
//! the harness's threads run them one after another.

use ash::vk;
use neural_forge_native::{device_extend, device_supported, Frame, Network, OpenInfo, HOLD_SLOTS};
use std::path::{Path, PathBuf};

#[path = "support/cpp_golden.rs"]
mod cpp_golden;
#[path = "support/launch_trace.rs"]
mod launch_trace;

fn network_loader(g: &Gpu) -> vk::PFN_vkGetInstanceProcAddr {
    let real = g._entry.static_fn().get_instance_proc_addr;
    if std::env::var_os("NEURAL_FORGE_NATIVE_TRACE").is_some() {
        launch_trace::loader(real)
    } else {
        real
    }
}

const WIDTH: u32 = 1486;
const HEIGHT: u32 = 836;

/// Held by every test for its whole run: one network (and one rig device) at a time.
static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct RigGuard {
    _guard: std::sync::MutexGuard<'static, ()>,
}
impl Drop for RigGuard {
    fn drop(&mut self) {
        let cache = rig_cache_path(false);
        let _ = std::fs::remove_dir_all(cache);
    }
}
fn one_at_a_time() -> RigGuard {
    RigGuard { _guard: ONE.lock().unwrap_or_else(std::sync::PoisonError::into_inner) }
}

fn rig_cache_path(heads: bool) -> PathBuf {
    std::env::temp_dir().join(format!("neural-forge-native-rig-{}{}", if heads { "heads-" } else { "" }, std::process::id()))
}

#[test]
fn frozen_heads_can_start_after_another_native_test_used_the_cache() {
    let _one = one_at_a_time();
    std::fs::create_dir_all(rig_cache_path(false)).unwrap();
    let heads = rig_cache_path(true);
    std::fs::create_dir(&heads).expect("exclusive frozen-head scratch after an ordinary network cache");
    std::fs::remove_dir(heads).unwrap();
}

/// An instance kept for the whole process, never destroyed. Without it the loader unloads the NVIDIA
/// driver whenever a test destroys the last instance and loads it again for the next, and after about ten
/// such loads in one process the driver no longer loads at all ("libnvidia-tls.so: cannot allocate memory
/// in static TLS block"): the next test finds no NVIDIA GPU.
static KEEP_DRIVER_LOADED: std::sync::OnceLock<(ash::Entry, vk::Instance)> = std::sync::OnceLock::new();

struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    physical: vk::PhysicalDevice,
    family: u32,
    /// Prefer a compute-only family; NVX also admits a combined family.
    compute: u32,
    compute_index: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
}

fn gpu() -> Gpu {
    gpu_from_contract(false)
}

fn gpu_from_contract(rust: bool) -> Gpu {
    let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
    KEEP_DRIVER_LOADED.get_or_init(|| {
        // SAFETY: the system Vulkan loader.
        let entry = unsafe { ash::Entry::load() }.expect("Vulkan loader");
        // SAFETY: valid create info.
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }.unwrap();
        (entry, instance.handle())
    });
    // SAFETY: the system Vulkan loader.
    let entry = unsafe { ash::Entry::load() }.expect("Vulkan loader");
    // SAFETY: valid create info.
    let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }.unwrap();
    // SAFETY: live instance.
    let physical = unsafe { instance.enumerate_physical_devices() }
        .unwrap()
        .into_iter()
        // SAFETY: live instance and device.
        .find(|&p| unsafe { instance.get_physical_device_properties(p) }.vendor_id == 0x10de)
        .expect("an NVIDIA GPU");
    // SAFETY: as above.
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    let family = families.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)).unwrap() as u32;
    let compute = families
        .iter()
        .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE) && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        .map_or(family, |index| index as u32);
    let compute_index = families[compute as usize].queue_count.min(2) - 1;
    let gipa = entry.static_fn().get_instance_proc_addr;
    // SAFETY: the loader's gipa for this instance.
    unsafe { device_supported(gipa, instance.handle(), vk::API_VERSION_1_3, physical) }.expect("device support");
    let priorities = [1.0f32; 2];
    // The network loads on queue 0; use a second queue when that family offers one.
    let mut queues = vec![vk::DeviceQueueCreateInfo::default().queue_family_index(compute).queue_priorities(&priorities[..=compute_index as usize])];
    if family != compute {
        queues.push(vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities[..1]));
    }
    let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
    // SAFETY: valid create info, outlives the extension.
    let device = if rust {
        // SAFETY: same live next loader and valid input as the C++ path.
        let extension = unsafe { neural_forge_network::device_contract::device_extend(gipa, instance.handle(), vk::API_VERSION_1_3, physical, &info) }
            .expect("Rust extend");
        unsafe { instance.create_device(physical, &extension.info, None) }.expect("vkCreateDevice with Rust network requirements")
    } else {
        let extension = unsafe { device_extend(gipa, instance.handle(), vk::API_VERSION_1_3, physical, &info) }.expect("extend");
        // SAFETY: the extended create info is valid while `extension` lives.
        unsafe { instance.create_device(physical, &extension.info, None) }.expect("vkCreateDevice with the network's additions")
    };
    // SAFETY: as above.
    let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
    Gpu { _entry: entry, instance, device, physical, family, compute, compute_index, memory }
}

impl Gpu {
    fn host_buffer(&self, bytes: u64, usage: vk::BufferUsageFlags) -> (vk::Buffer, vk::DeviceMemory, *mut u8) {
        // SAFETY: live device; valid create infos.
        unsafe {
            let buffer = self.device.create_buffer(&vk::BufferCreateInfo::default().size(bytes).usage(usage), None).unwrap();
            let req = self.device.get_buffer_memory_requirements(buffer);
            let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let index = (0..self.memory.memory_type_count)
                .find(|&i| req.memory_type_bits & (1 << i) != 0 && self.memory.memory_types[i as usize].property_flags.contains(want))
                .unwrap();
            let memory = self.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(index), None).unwrap();
            self.device.bind_buffer_memory(buffer, memory, 0).unwrap();
            let ptr = self.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap().cast();
            (buffer, memory, ptr)
        }
    }
}

/// Whether the networks are opened with counter chaining (`NEURAL_FORGE_NATIVE_CHAIN=0`: barriers).
fn chain_wanted() -> bool {
    std::env::var("NEURAL_FORGE_NATIVE_CHAIN").map_or(true, |v| v != "0")
}

/// A network that drains its device before it closes: dropped on any path (a failed assertion's unwinding
/// included), it waits for the device to be idle first, so nothing it recorded is pending when it is
/// destroyed (`Network::open`'s contract).
struct Drained<'a> {
    net: Network,
    device: &'a ash::Device,
}

impl Drop for Drained<'_> {
    fn drop(&mut self) {
        // SAFETY: the device is live (it outlives the network, whose field drops after this).
        let _ = unsafe { self.device.device_wait_idle() };
    }
}

impl std::ops::Deref for Drained<'_> {
    type Target = Network;
    fn deref(&self) -> &Network {
        &self.net
    }
}

impl std::ops::DerefMut for Drained<'_> {
    fn deref_mut(&mut self) -> &mut Network {
        &mut self.net
    }
}

/// The network on the rig's device, loading on the compute family's queue 0 (as the layer opens it).
fn open_network<'a>(g: &'a Gpu, model: &Path, chain: bool) -> Drained<'a> {
    let cache = rig_cache_path(false);
    let open = OpenInfo {
        gipa: network_loader(g),
        instance: g.instance.handle(),
        physical: g.physical,
        device: g.device.handle(),
        queue_family: g.compute,
        queue_index: 0,
        frame_family: g.family,
        model_dir: model,
        cache_dir: &cache,
        chain,
        fence_timeout_ms: 5000,
        init_dispatchable: None,
        queue_lock: None,
        queue_user: std::ptr::null_mut(),
        buffer_device_address_ext: false,
    };
    // SAFETY: the device was made with device_extend; the compute family's queue 0 is the network's alone.
    Drained { net: unsafe { Network::open(&open) }.expect("open"), device: &g.device }
}

/// The network on the rig's device, loading on the compute family's queue 0 (as the layer opens it).
fn open_cpp_network<'a>(g: &'a Gpu, model: &Path, chain: bool) -> cpp_golden::Network<'a> {
    let cache = rig_cache_path(false);
    let open = OpenInfo {
        gipa: network_loader(g),
        instance: g.instance.handle(),
        physical: g.physical,
        device: g.device.handle(),
        queue_family: g.compute,
        queue_index: 0,
        frame_family: g.family,
        model_dir: model,
        cache_dir: &cache,
        chain,
        fence_timeout_ms: 5000,
        init_dispatchable: None,
        queue_lock: None,
        queue_user: std::ptr::null_mut(),
        buffer_device_address_ext: false,
    };
    // SAFETY: the device was made with device_extend; the compute family's queue 0 is the network's alone.
    unsafe { cpp_golden::Network::open(&open, &g.device) }.expect("open frozen C++ oracle")
}

/// Forgets a fall back to barriers when dropped: the tests after one that falls back (passing or
/// failing) open their networks as asked.
struct ForgetFallBack;

impl Drop for ForgetFallBack {
    fn drop(&mut self) {
        neural_forge_native::forget_fall_back();
    }
}

fn model_dir() -> PathBuf {
    std::env::var_os("NEURAL_FORGE_NATIVE_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var("HOME").unwrap()).join(".local/share/neural-forge/model/full"))
}

/// A build after a smaller one on the same network: the kernels outlive the graph, and their split-K
/// scratch must be sized again for the larger graph, not kept from the first build.
#[test]
fn a_larger_build_after_a_smaller_one_on_one_network() {
    if std::env::var_os("NEURAL_FORGE_NATIVE_RIG").is_none() {
        eprintln!("NEURAL_FORGE_NATIVE_RIG unset: skipped");
        return;
    }
    let _one = one_at_a_time();
    let model = model_dir();
    let g = gpu();
    let mut net = open_network(&g, &model, chain_wanted());
    // SAFETY: nothing of a previous build exists.
    let small = unsafe { net.build(1280, 720) }.expect("the 1280x720 build");
    eprintln!("1280x720: {small:?}");
    // SAFETY: the small build's graph was never submitted.
    let large = unsafe { net.build(3840, 2160) }.expect("the 3840x2160 build after the 1280x720 one");
    eprintln!("3840x2160: {large:?}");
    assert_eq!(large.chained, u32::from(chain_wanted()), "chained as asked");
    assert!(large.field_width >= 3840 && large.field_height >= 2160);
    let d = &g.device;
    // SAFETY: live device and handles; the graph's frame completes before anything is destroyed.
    unsafe {
        let queue = d.get_device_queue(g.family, 0);
        let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family), None).unwrap();
        let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
        d.cmd_fill_buffer(cmd, large.features, 0, vk::WHOLE_SIZE, 0);
        let to_compute = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ);
        d.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[to_compute],
            &[],
            &[],
        );
        d.cmd_execute_commands(cmd, &[net.graph_commands()]);
        d.end_command_buffer(cmd).unwrap();
        d.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence).unwrap();
        d.wait_for_fences(&[fence], true, 5_000_000_000).expect("the 3840x2160 graph completes");
        assert_eq!(net.chain_timeouts().0, 0);
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
        drop(net);
        d.destroy_device(None);
        g.instance.destroy_instance(None);
    }
}

/// Two frame sizes built together (per-pass model resolution before the upscaler): both graphs run one
/// after the other in one submit, and the smaller one's head is the head of the same size built alone,
/// on the same features.
#[test]
fn two_sizes_built_together_each_give_the_head_of_their_size_alone() {
    if std::env::var_os("NEURAL_FORGE_NATIVE_RIG").is_none() {
        eprintln!("NEURAL_FORGE_NATIVE_RIG unset: skipped");
        return;
    }
    let _one = one_at_a_time();
    let model = model_dir();
    let g = gpu();
    let mut net = open_network(&g, &model, chain_wanted());
    let d = &g.device;
    // Runs `graphs` (each with its features filled with a fixed pattern first) in one submit and returns each
    // head as read back.
    let run = |net: &Network, frames: &[(Frame, vk::CommandBuffer)]| -> Vec<Vec<f32>> {
        // SAFETY: live device and handles; the submit completes before anything is read or destroyed.
        unsafe {
            let queue = d.get_device_queue(g.family, 0);
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family), None).unwrap();
            let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            let mut staging = Vec::new();
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            for (frame, graph) in frames {
                let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
                let (src, src_mem, src_ptr) = g.host_buffer(frame.features_bytes, usage);
                let values: Vec<f32> = (0..frame.features_bytes / 4).map(|i| ((i * 2654435761 % 1000) as f32 / 1000.0 - 0.5) * 0.25).collect();
                std::ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), src_ptr, values.len() * 4);
                let (dst, dst_mem, dst_ptr) = g.host_buffer(frame.head_bytes, usage);
                let all = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
                d.cmd_copy_buffer(cmd, src, frame.features, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: frame.features_bytes }]);
                d.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[all],
                    &[],
                    &[],
                );
                d.cmd_execute_commands(cmd, &[*graph]);
                d.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[all],
                    &[],
                    &[],
                );
                d.cmd_copy_buffer(cmd, frame.head, dst, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: frame.head_bytes }]);
                staging.push((src, src_mem, dst, dst_mem, dst_ptr, frame.head_bytes));
            }
            d.end_command_buffer(cmd).unwrap();
            d.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence).unwrap();
            d.wait_for_fences(&[fence], true, 10_000_000_000).expect("the graphs complete");
            assert_eq!(net.chain_timeouts().0, 0);
            let heads = staging
                .iter()
                .map(|&(src, src_mem, dst, dst_mem, ptr, bytes)| {
                    let head = std::slice::from_raw_parts(ptr.cast::<f32>(), (bytes / 4) as usize).to_vec();
                    d.destroy_buffer(src, None);
                    d.free_memory(src_mem, None);
                    d.destroy_buffer(dst, None);
                    d.free_memory(dst_mem, None);
                    head
                })
                .collect();
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            heads
        }
    };
    // SAFETY: nothing of a previous build exists.
    let both = unsafe { net.build_sizes(&[(960, 540), (480, 270)]) }.expect("the two sizes build together");
    assert!(both[0].field_width >= 960 && both[1].field_width >= 480 && both[1].field_width < both[0].field_width);
    assert!(both.iter().all(|f| f.chained == u32::from(chain_wanted())), "chained as asked");
    let together = run(&net.net, &[(both[0], net.graph_commands_at(0)), (both[1], net.graph_commands_at(1))]);
    assert!(together.iter().flatten().all(|v| v.is_finite()), "finite heads");
    // SAFETY: the two graphs' submit completed.
    let alone = unsafe { net.build(480, 270) }.expect("the small size alone");
    let single = run(&net.net, &[(alone, net.graph_commands())]);
    let worst = together[1].iter().zip(&single[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("480x270 built with 960x540 against alone: largest difference {worst}");
    assert!(worst <= 1e-3, "the smaller graph built beside the larger one gives its own size's head: {worst}");
    drop(net);
    // SAFETY: the network is closed; nothing is pending.
    unsafe {
        d.destroy_device(None);
        g.instance.destroy_instance(None);
    }
}

#[test]
fn the_network_through_the_c_api_matches_dlss5vk() {
    let _one = one_at_a_time();
    let Some(dump) = std::env::var_os("NEURAL_FORGE_NATIVE_RIG").map(PathBuf::from) else {
        eprintln!("NEURAL_FORGE_NATIVE_RIG unset: skipped");
        return;
    };
    let model = model_dir();
    let features = std::fs::read(dump.join("features.f32")).unwrap();
    let expected = std::fs::read(dump.join("head.f32")).unwrap();
    let g = gpu();
    let t = std::time::Instant::now();
    let mut net = open_network(&g, &model, chain_wanted());
    let opened = t.elapsed();
    // SAFETY: nothing of a previous build exists.
    let frame = unsafe { net.build(WIDTH, HEIGHT) }.expect("build");
    eprintln!("open {:?}, build {:?}, frame {frame:?}", opened, t.elapsed() - opened);
    eprintln!("weights on the GPU: {:?}", net.weight_bytes());
    assert_eq!((frame.field_width, frame.field_height), (1536, 896));
    assert_eq!(frame.chained, u32::from(chain_wanted()), "chained as asked (a fall back left from another test would test only barriers)");
    assert_eq!(features.len() as u64, u64::from(frame.field_width) * u64::from(frame.field_height) * 64);
    let head_bytes = u64::from(frame.field_width) * u64::from(frame.field_height) * 16;
    assert_eq!(expected.len() as u64, head_bytes);

    let d = &g.device;
    let (up, up_mem, up_ptr) = g.host_buffer(features.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC);
    let (down, down_mem, down_ptr) = g.host_buffer(head_bytes, vk::BufferUsageFlags::TRANSFER_DST);
    // SAFETY: mapped for at least that many bytes.
    unsafe { std::ptr::copy_nonoverlapping(features.as_ptr(), up_ptr, features.len()) };
    // SAFETY: live device and handles throughout; every buffer outlives the waits below.
    unsafe {
        let queue = d.get_device_queue(g.family, 0);
        let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family), None).unwrap();
        let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        let queries = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None).unwrap();
        let period = g.instance.get_physical_device_properties(g.physical).limits.timestamp_period as f64;
        for run in 0..5 {
            std::ptr::write_bytes(down_ptr, 0, head_bytes as usize);
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            d.cmd_copy_buffer(cmd, up, frame.features, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: features.len() as u64 }]);
            let to_compute = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ);
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[to_compute],
                &[],
                &[],
            );
            d.cmd_reset_query_pool(cmd, queries, 0, 2);
            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, queries, 0);
            d.cmd_execute_commands(cmd, &[net.graph_commands()]);
            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, queries, 1);
            let to_copy = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[to_copy],
                &[],
                &[],
            );
            d.cmd_copy_buffer(cmd, frame.head, down, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: head_bytes }]);
            d.end_command_buffer(cmd).unwrap();
            d.reset_fences(&[fence]).unwrap();
            let t = std::time::Instant::now();
            d.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence).unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
            let mut stamps = [0u64; 2];
            d.get_query_pool_results(queries, 0, &mut stamps, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).unwrap();
            eprintln!("run {run}: graph {:.3} ms GPU", (stamps[1] - stamps[0]) as f64 * period / 1e6);
            let got = std::slice::from_raw_parts(down_ptr, head_bytes as usize);
            let differing = got.as_chunks::<4>().0.iter().zip(expected.as_chunks::<4>().0.iter()).filter(|(a, b)| a != b).count();
            eprintln!(
                "run {run}: {:?} incl. copies, {differing} of {} head values differ, chain timeouts {:?}",
                t.elapsed(),
                expected.len() / 4,
                net.chain_timeouts()
            );
            assert_eq!(differing, 0, "the head differs from dlss5vk's");
            assert_eq!(net.chain_timeouts().0, 0);
        }
        // Back to back, the graph alone (the GPU at its working clocks, as dlss5vk bench measures).
        for primary in [false, true] {
            let mut times = Vec::new();
            for _ in 0..40 {
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
                d.cmd_reset_query_pool(cmd, queries, 0, 2);
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, queries, 0);
                if primary {
                    // SAFETY: `cmd` is a primary of the frame family being recorded here; the previous run's
                    // submit was waited on.
                    net.record_graph(cmd).unwrap();
                } else {
                    d.cmd_execute_commands(cmd, &[net.graph_commands()]);
                }
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, queries, 1);
                d.end_command_buffer(cmd).unwrap();
                d.reset_fences(&[fence]).unwrap();
                d.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence).unwrap();
                d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
                let mut stamps = [0u64; 2];
                d.get_query_pool_results(queries, 0, &mut stamps, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).unwrap();
                times.push((stamps[1] - stamps[0]) as f64 * period / 1e6);
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            eprintln!(
                "graph back to back ({}), 40 runs: min {:.3} ms, median {:.3} ms",
                if primary { "recorded into the primary" } else { "secondary" },
                times[0],
                times[20]
            );
        }
        assert_eq!(net.chain_timeouts().0, 0);
        d.destroy_query_pool(queries, None);
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
        drop(net);
        for (b, m) in [(up, up_mem), (down, down_mem)] {
            d.destroy_buffer(b, None);
            d.free_memory(m, None);
        }
        d.destroy_device(None);
        g.instance.destroy_instance(None);
    }
}

/// The fallback to barriers is a switch: the next build records the graph once, without counter
/// chaining, at the size it is asked for.
#[test]
fn the_fallback_to_barriers_builds_once_without_chaining() {
    if std::env::var_os("NEURAL_FORGE_NATIVE_RIG").is_none() {
        eprintln!("NEURAL_FORGE_NATIVE_RIG unset: skipped");
        return;
    }
    let _one = one_at_a_time();
    let _forget = ForgetFallBack;
    let model = model_dir();
    let g = gpu();
    let mut net = open_network(&g, &model, true);
    // SAFETY: nothing of a previous build exists, and nothing of one is ever submitted here.
    unsafe {
        assert_eq!(net.build(640, 360).expect("the first build").chained, 1, "recorded with chaining");
        net.fall_back_to_barriers();
        assert!(net.frame().is_none(), "the chained graph is dropped by the switch");
        let rebuilt = net.build(800, 448).expect("the build after the switch");
        assert_eq!(rebuilt.chained, 0, "recorded with barriers");
        assert!(rebuilt.field_width >= 800 && rebuilt.field_height >= 448, "at the size asked for, not the old one");
        drop(net);
        g.device.destroy_device(None);
        g.instance.destroy_instance(None);
    }
}

/// The head at every size the layer builds, on one network in the order the layer builds them (the
/// output size for the after-the-upscaler path first, then render sizes), with the dump's features
/// tiled over each field. With `NEURAL_FORGE_NATIVE_HEADS=<dir>` each head is compared byte for byte
/// with `head-<W>x<H>.f32` there, or written there when that file does not exist yet: the check that a
/// change to how the network is built (not what it computes) leaves every output byte as it was.
#[test]
fn the_heads_at_the_layers_sizes_match_a_saved_run() {
    let _one = one_at_a_time();
    let (Some(dump), Some(heads)) =
        (std::env::var_os("NEURAL_FORGE_NATIVE_RIG").map(PathBuf::from), std::env::var_os("NEURAL_FORGE_NATIVE_HEADS").map(PathBuf::from))
    else {
        eprintln!("NEURAL_FORGE_NATIVE_RIG or NEURAL_FORGE_NATIVE_HEADS unset: skipped");
        return;
    };
    let model = model_dir();
    let source = std::fs::read(dump.join("features.f32")).unwrap();
    let (source_width, source_height) = (1536usize, 896usize);
    assert_eq!(source.len(), source_width * source_height * 64);
    let g = gpu();
    let mut net = open_network(&g, &model, chain_wanted());
    let d = &g.device;
    let mut mismatches = Vec::new();
    for (width, height) in [(2560, 1440), (1486, 836), (3840, 2160), (2228, 1253)] {
        // SAFETY: the previous size's frame completed (waited on) before this build.
        let frame = unsafe { net.build(width, height) }.expect("build");
        assert_eq!(frame.chained, u32::from(chain_wanted()), "chained as asked: the saved heads are of the graph asked for");
        let (fw, fh) = (frame.field_width as usize, frame.field_height as usize);
        let mut features = vec![0u8; fw * fh * 64];
        for y in 0..fh {
            for x in 0..fw {
                let from = ((y % source_height) * source_width + (x % source_width)) * 64;
                features[(y * fw + x) * 64..][..64].copy_from_slice(&source[from..from + 64]);
            }
        }
        let head_bytes = (fw * fh * 16) as u64;
        let (up, up_mem, up_ptr) = g.host_buffer(features.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC);
        let (down, down_mem, down_ptr) = g.host_buffer(head_bytes, vk::BufferUsageFlags::TRANSFER_DST);
        // SAFETY: live device and handles; the frame completes before anything is destroyed.
        let got = unsafe {
            std::ptr::copy_nonoverlapping(features.as_ptr(), up_ptr, features.len());
            let queue = d.get_device_queue(g.family, 0);
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family), None).unwrap();
            let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            d.cmd_copy_buffer(cmd, up, frame.features, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: features.len() as u64 }]);
            let to_compute = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ);
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[to_compute],
                &[],
                &[],
            );
            d.cmd_execute_commands(cmd, &[net.graph_commands()]);
            let to_copy = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[to_copy],
                &[],
                &[],
            );
            d.cmd_copy_buffer(cmd, frame.head, down, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: head_bytes }]);
            d.end_command_buffer(cmd).unwrap();
            d.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence).unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).expect("the graph completes");
            let got = std::slice::from_raw_parts(down_ptr, head_bytes as usize).to_vec();
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            for (b, m) in [(up, up_mem), (down, down_mem)] {
                d.destroy_buffer(b, None);
                d.free_memory(m, None);
            }
            got
        };
        assert_eq!(net.chain_timeouts().0, 0);
        let saved = heads.join(format!("head-{width}x{height}.f32"));
        match std::fs::read(&saved) {
            Ok(expected) => {
                let differing = got.as_chunks::<4>().0.iter().zip(expected.as_chunks::<4>().0.iter()).filter(|(a, b)| a != b).count();
                eprintln!(
                    "{width}x{height} (field {fw}x{fh}, chained {}): {differing} of {} head values differ from {}",
                    frame.chained,
                    got.len() / 4,
                    saved.display()
                );
                if differing != 0 || expected.len() != got.len() {
                    mismatches.push(format!("{width}x{height}"));
                }
            }
            Err(_) => {
                std::fs::write(&saved, &got).unwrap();
                eprintln!("{width}x{height} (field {fw}x{fh}): written to {}", saved.display());
            }
        }
    }
    drop(net);
    // SAFETY: nothing of the network is left.
    unsafe {
        d.destroy_device(None);
        g.instance.destroy_instance(None);
    }
    assert!(mismatches.is_empty(), "heads differ at {mismatches:?}");
}

/// `device_extend` only reads the application's create info: its own feature structure keeps its flags,
/// the copy the extended chain carries has the network's set, and the device is created with it. An
/// application enabling VK_EXT_buffer_device_address gets its extension feature
/// instead of the incompatible core/KHR buffer-address feature.
#[test]
fn device_extend_copies_the_applications_chain() {
    if std::env::var_os("NEURAL_FORGE_NATIVE_RIG").is_none() {
        eprintln!("NEURAL_FORGE_NATIVE_RIG unset: skipped");
        return;
    }
    let _one = one_at_a_time();
    let g = gpu();
    let gipa = g._entry.static_fn().get_instance_proc_addr;
    let priorities = [1.0f32];
    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(g.family).queue_priorities(&priorities)];
    let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
    let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).push_next(&mut v12).push_next(&mut v11);
    // SAFETY: info retains the application's live feature nodes. Observe them
    // through its shared chain while the extension borrows that create info.
    let original11 = unsafe { &*info.p_next.cast::<vk::PhysicalDeviceVulkan11Features>() };
    let original12 = unsafe { &*original11.p_next.cast::<vk::PhysicalDeviceVulkan12Features>() };
    // SAFETY: valid create info, outliving the extension.
    let extension = unsafe { device_extend(gipa, g.instance.handle(), vk::API_VERSION_1_3, g.physical, &info) }.expect("extend");
    assert_eq!(
        (original12.buffer_device_address, original12.shader_float16, original11.storage_buffer16_bit_access),
        (0, 0, 0),
        "the application's structures are untouched"
    );
    assert!(std::ptr::eq(original11.p_next.cast::<vk::PhysicalDeviceVulkan12Features>(), original12), "and so is their chain");
    // SAFETY: the extended chain is valid while `extension` lives; every node starts with sType and pNext.
    let (mut copied12, mut copied11) = (None, None);
    unsafe {
        let mut node = extension.info.p_next.cast::<vk::BaseInStructure>();
        while !node.is_null() {
            assert_ne!(node.cast::<vk::PhysicalDeviceVulkan12Features>(), std::ptr::from_ref(original12), "not the application's own");
            match (*node).s_type {
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => copied12 = Some(*node.cast::<vk::PhysicalDeviceVulkan12Features>()),
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_FEATURES => copied11 = Some(*node.cast::<vk::PhysicalDeviceVulkan11Features>()),
                _ => {}
            }
            node = (*node).p_next;
        }
    }
    let (c12, c11) = (copied12.expect("the Vulkan 1.2 features' copy"), copied11.expect("the Vulkan 1.1 features' copy"));
    assert_eq!((c12.buffer_device_address, c12.shader_float16, c11.storage_buffer16_bit_access), (1, 1, 1));
    // SAFETY: the extended create info is valid while `extension` lives.
    let device = unsafe { g.instance.create_device(g.physical, &extension.info, None) }.expect("vkCreateDevice with the copied chain");
    drop(extension);
    let ext = [c"VK_EXT_buffer_device_address".as_ptr()];
    let with_ext = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&ext);
    // SAFETY: valid create info.
    let extended = unsafe { device_extend(gipa, g.instance.handle(), vk::API_VERSION_1_3, g.physical, &with_ext) }.expect("the EXT buffer-address route");
    // SAFETY: every node is retained by extended through device creation.
    let ext_device = unsafe {
        let mut node = extended.info.p_next.cast::<vk::BaseInStructure>();
        let mut enabled = false;
        while !node.is_null() {
            match (*node).s_type {
                vk::StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_EXT => {
                    enabled = (*node.cast::<vk::PhysicalDeviceBufferDeviceAddressFeaturesEXT>()).buffer_device_address == vk::TRUE;
                }
                vk::StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES => {
                    assert_eq!((*node.cast::<vk::PhysicalDeviceBufferDeviceAddressFeatures>()).buffer_device_address, vk::FALSE);
                }
                _ => {}
            }
            node = (*node).p_next;
        }
        assert!(enabled);
        g.instance.create_device(g.physical, &extended.info, None).expect("vkCreateDevice with EXT buffer-address features")
    };
    // SAFETY: nothing of either device is in use.
    unsafe {
        device.destroy_device(None);
        ext_device.destroy_device(None);
        g.device.destroy_device(None);
        g.instance.destroy_instance(None);
    }
}

/// The finished-frame sink chains `VkPhysicalDeviceTimelineSemaphoreFeatures` (with the present-id feature
/// behind it, exactly as `Offload::create` does): `device_extend` copies that node node by node, keeps the
/// application's flag, sets the network's flags in separate feature nodes rather than in the
/// timeline struct (the nodes stay distinct by sType), and creates the device with the result.
#[test]
fn device_extend_copies_a_chained_timeline_semaphore_feature() {
    if std::env::var_os("NEURAL_FORGE_NATIVE_RIG").is_none() {
        eprintln!("NEURAL_FORGE_NATIVE_RIG unset: skipped");
        return;
    }
    let _one = one_at_a_time();
    let g = gpu();
    let gipa = g._entry.static_fn().get_instance_proc_addr;
    let priorities = [1.0f32];
    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(g.family).queue_priorities(&priorities)];
    let mut present_id = vk::PhysicalDevicePresentIdFeaturesKHR::default();
    let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);
    timeline.p_next = std::ptr::from_mut(&mut present_id).cast();
    let ext =
        [c"VK_KHR_timeline_semaphore".as_ptr(), c"VK_KHR_present_id".as_ptr(), c"VK_KHR_external_memory_fd".as_ptr(), c"VK_KHR_external_semaphore_fd".as_ptr()];
    let original_timeline = std::ptr::from_ref(&timeline).cast::<vk::BaseInStructure>();
    let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&ext).push_next(&mut timeline);
    // SAFETY: valid create info, outliving the extension; the chain is only read.
    let extension = unsafe { device_extend(gipa, g.instance.handle(), vk::API_VERSION_1_3, g.physical, &info) }.expect("extend");
    let (mut copied_timeline, mut copied_present_id, mut copied_bda) = (None, None, None);
    // SAFETY: the extended chain is valid while `extension` lives; every node starts with sType and pNext.
    unsafe {
        let mut node = extension.info.p_next.cast::<vk::BaseInStructure>();
        while !node.is_null() {
            assert_ne!(node, original_timeline, "not the application's own");
            match (*node).s_type {
                vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES => copied_timeline = Some(node),
                vk::StructureType::PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR => copied_present_id = Some(node),
                vk::StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES => {
                    copied_bda = Some(*node.cast::<vk::PhysicalDeviceBufferDeviceAddressFeatures>())
                }
                _ => {}
            }
            node = (*node).p_next;
        }
    }
    let copied_timeline = copied_timeline.expect("the timeline feature's copy is in the chain");
    let copied_present_id = copied_present_id.expect("and so is the present-id feature's copy behind it");
    assert_eq!(unsafe { *copied_timeline.cast::<vk::PhysicalDeviceTimelineSemaphoreFeatures>() }.timeline_semaphore, 1, "the application's flag is kept");
    assert!(std::ptr::eq(unsafe { (*copied_timeline).p_next }, copied_present_id), "the copy chains the copied present-id node, not the application's");
    assert_ne!(unsafe { (*copied_timeline).p_next }.cast::<vk::PhysicalDevicePresentIdFeaturesKHR>(), &present_id);
    // The Rust copier adds individual required features when no aggregate was supplied.
    let bda = copied_bda.expect("the network's buffer address feature");
    assert_eq!(bda.buffer_device_address, 1);
    // SAFETY: the extended create info is valid while `extension` lives.
    let device = unsafe { g.instance.create_device(g.physical, &extension.info, None) }.expect("vkCreateDevice with the copied chain");
    drop(extension);
    // The application's own structures are untouched, chain and all.
    assert_eq!(timeline.timeline_semaphore, 1);
    assert!(std::ptr::eq(timeline.p_next.cast::<vk::PhysicalDevicePresentIdFeaturesKHR>(), &present_id), "and so is their chain");
    // SAFETY: nothing of either device is in use.
    unsafe {
        device.destroy_device(None);
        g.device.destroy_device(None);
        g.instance.destroy_instance(None);
    }
}

/// The chain a layer gets from the loader: its link node (`VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO`,
/// 48) is copied like any other, and a structure this build does not know is kept, as the application's,
/// at the end of the chain instead of failing the call. A structure the network sets after such a one
/// is refused (it could only be written in place).
#[test]
fn device_extend_keeps_the_loaders_nodes_and_unknown_ones() {
    if std::env::var_os("NEURAL_FORGE_NATIVE_RIG").is_none() {
        eprintln!("NEURAL_FORGE_NATIVE_RIG unset: skipped");
        return;
    }
    let _one = one_at_a_time();
    let g = gpu();
    let gipa = g._entry.static_fn().get_instance_proc_addr;
    let priorities = [1.0f32];
    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(g.family).queue_priorities(&priorities)];
    // An unknown structure: an sType no registry has, followed by nothing the network sets.
    #[repr(C)]
    struct Unknown {
        s_type: vk::StructureType,
        p_next: *const std::ffi::c_void,
        payload: [u64; 4],
    }
    let unknown = Unknown { s_type: vk::StructureType::from_raw(0x7fff_0123), p_next: std::ptr::null(), payload: [7; 4] };
    // The loader's node, as vk_layer.h lays it out: sType, pNext, function, then a union of pointers.
    #[repr(C)]
    struct LoaderNode {
        s_type: vk::StructureType,
        p_next: *const std::ffi::c_void,
        function: u32,
        u: *const std::ffi::c_void,
    }
    let loader =
        LoaderNode { s_type: vk::StructureType::LOADER_DEVICE_CREATE_INFO, p_next: std::ptr::from_ref(&unknown).cast(), function: 0, u: 0x1234 as *const _ };
    let mut v12 = vk::PhysicalDeviceVulkan12Features { p_next: std::ptr::from_ref(&loader).cast_mut().cast(), ..Default::default() };
    let info = vk::DeviceCreateInfo { p_next: std::ptr::from_mut(&mut v12).cast(), ..vk::DeviceCreateInfo::default().queue_create_infos(&queues) };
    // SAFETY: valid create info, outliving the extension; the chain is only read.
    let extension = unsafe { device_extend(gipa, g.instance.handle(), vk::API_VERSION_1_3, g.physical, &info) }
        .expect("the loader's node and an unknown one do not stop the additions");
    let (mut copied_loader, mut tail, mut v12_set) = (None, None, false);
    // SAFETY: the extended chain is valid while `extension` lives.
    unsafe {
        let mut node = extension.info.p_next.cast::<vk::BaseInStructure>();
        while !node.is_null() {
            match (*node).s_type {
                vk::StructureType::LOADER_DEVICE_CREATE_INFO => copied_loader = Some(node),
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => {
                    v12_set = (*node.cast::<vk::PhysicalDeviceVulkan12Features>()).buffer_device_address == 1
                }
                t if t == unknown.s_type => tail = Some(node),
                _ => {}
            }
            node = (*node).p_next;
        }
        let copied_loader = copied_loader.expect("the loader's node is in the chain");
        assert_ne!(copied_loader.cast::<LoaderNode>(), std::ptr::from_ref(&loader), "copied");
        assert_eq!((*copied_loader.cast::<LoaderNode>()).u, loader.u, "with its contents");
    }
    assert_eq!(tail.map(|t| t.cast::<Unknown>()), Some(std::ptr::from_ref(&unknown)), "the unknown structure is the application's own, linked as it is");
    assert!(v12_set);
    assert_eq!((v12.buffer_device_address, loader.p_next), (0, std::ptr::from_ref(&unknown).cast()), "nothing of the application's was written");
    drop(extension);
    // A structure the network sets after the unknown one: refused, not written.
    let mut after = vk::PhysicalDeviceVulkan12Features::default();
    let unknown_first = Unknown { s_type: unknown.s_type, p_next: std::ptr::from_mut(&mut after).cast(), payload: [0; 4] };
    let info = vk::DeviceCreateInfo { p_next: std::ptr::from_ref(&unknown_first).cast(), ..vk::DeviceCreateInfo::default().queue_create_infos(&queues) };
    // SAFETY: as above.
    let refused = unsafe { device_extend(gipa, g.instance.handle(), vk::API_VERSION_1_3, g.physical, &info) };
    assert!(refused.is_err_and(|e| e.contains("after one this build does not know")));
    assert_eq!(after.buffer_device_address, 0);
    // SAFETY: nothing of the device is in use.
    unsafe {
        g.device.destroy_device(None);
        g.instance.destroy_instance(None);
    }
}

/// Bytes of a fixed pattern of small values (the same for every run): features for a size the dump has none of.
fn pattern(bytes: u64) -> Vec<u8> {
    (0..bytes / 4).flat_map(|i| (((i * 2654435761 % 1000) as f32 / 1000.0 - 0.5) * 0.25).to_ne_bytes()).collect()
}

/// One submit on `queue` from `cmd` (begun here, which resets it: its pool allows that): `features` copied
/// into `frame.features`, then what `record` records (the network's commands), then the head copied back.
/// The head's bytes, once the submit completed.
///
/// # Safety
/// `cmd` is a primary of `queue`'s family, not pending; what `record` records is valid there.
unsafe fn run_head(g: &Gpu, queue: vk::Queue, cmd: vk::CommandBuffer, frame: &Frame, features: &[u8], record: impl FnOnce(vk::CommandBuffer)) -> Vec<u8> {
    assert_eq!(features.len() as u64, frame.features_bytes);
    let d = &g.device;
    let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let (up, up_mem, up_ptr) = g.host_buffer(frame.features_bytes, usage);
    let (down, down_mem, down_ptr) = g.host_buffer(frame.head_bytes, usage);
    // SAFETY: live device and handles (this function's contract); the submit completes before anything is read
    // or destroyed.
    unsafe {
        std::ptr::copy_nonoverlapping(features.as_ptr(), up_ptr, features.len());
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        let all = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        let stages = vk::PipelineStageFlags::ALL_COMMANDS;
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
        d.cmd_copy_buffer(cmd, up, frame.features, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: frame.features_bytes }]);
        d.cmd_pipeline_barrier(cmd, stages, stages, vk::DependencyFlags::empty(), &[all], &[], &[]);
        record(cmd);
        d.cmd_pipeline_barrier(cmd, stages, stages, vk::DependencyFlags::empty(), &[all], &[], &[]);
        d.cmd_copy_buffer(cmd, frame.head, down, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: frame.head_bytes }]);
        d.end_command_buffer(cmd).unwrap();
        d.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence).unwrap();
        d.wait_for_fences(&[fence], true, 10_000_000_000).expect("the submit completes");
        let head = std::slice::from_raw_parts(down_ptr, frame.head_bytes as usize).to_vec();
        d.destroy_fence(fence, None);
        for (b, m) in [(up, up_mem), (down, down_mem)] {
            d.destroy_buffer(b, None);
            d.free_memory(m, None);
        }
        head
    }
}

/// Measurement only, with `NEURAL_FORGE_NATIVE_PROFILE=1` too: the graph at 1486x836 on frame d1's features,
/// recorded straight into a primary with a GPU timestamp after every dispatch, 20 times; prints each kernel's
/// median time (per block and kernel, in recording order), each block's and the total. Timestamps after
/// chained dispatches that overlap give each the time from the previous one's end to its own: run with
/// `NEURAL_FORGE_NATIVE_CHAIN=0` too for each kernel alone. `NEURAL_FORGE_NATIVE_PROFILE_SIZE=<w>x<h>` profiles
/// another size on zero features (kernel times don't depend on the values), e.g. 2228x1253, the render size of
/// 3840x2160 output with DLSS Balanced.
#[test]
fn the_graph_profiled_per_kernel() {
    let (Some(dump), true) = (std::env::var_os("NEURAL_FORGE_NATIVE_RIG").map(PathBuf::from), std::env::var_os("NEURAL_FORGE_NATIVE_PROFILE").is_some()) else {
        eprintln!("NEURAL_FORGE_NATIVE_RIG or NEURAL_FORGE_NATIVE_PROFILE unset: skipped");
        return;
    };
    let _one = one_at_a_time();
    let size = std::env::var("NEURAL_FORGE_NATIVE_PROFILE_SIZE").ok().map(|s| {
        let (w, h) = s.split_once('x').expect("NEURAL_FORGE_NATIVE_PROFILE_SIZE is <w>x<h>");
        (w.parse::<u32>().expect("width"), h.parse::<u32>().expect("height"))
    });
    let (width, height) = size.unwrap_or((WIDTH, HEIGHT));
    let g = gpu();
    let mut net = open_network(&g, &model_dir(), chain_wanted());
    // SAFETY: nothing of a previous build exists.
    let frame = unsafe { net.build(width, height) }.expect("build");
    let features = if size.is_some() { vec![0u8; frame.features_bytes as usize] } else { std::fs::read(dump.join("features.f32")).unwrap() };
    let d = &g.device;
    const RUNS: usize = 20;
    let mut runs: Vec<Vec<(String, f64)>> = Vec::new();
    // SAFETY: live device and handles; each submit completes (run_head waits) before its profile is read.
    unsafe {
        let queue = d.get_device_queue(g.family, 0);
        let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family), None).unwrap();
        let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
        for _ in 0..RUNS + 2 {
            run_head(&g, queue, cmd, &frame, &features, |cmd| net.record_graph_profiled(cmd, 4096).expect("record"));
            runs.push(net.profile());
        }
        d.destroy_command_pool(pool, None);
    }
    // The first two warm the clocks and the caches.
    let runs = &runs[2..];
    assert!(runs.iter().all(|r| r.len() == runs[0].len() && !r.is_empty()), "every run times the same dispatches");
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let per_dispatch: Vec<(String, f64)> = (0..runs[0].len()).map(|i| (runs[0][i].0.clone(), median(runs.iter().map(|r| r[i].1).collect()))).collect();
    let total = median(runs.iter().map(|r| r.iter().map(|(_, ms)| ms).sum()).collect());
    let mut by_kernel: Vec<(String, f64, usize)> = Vec::new();
    for (label, ms) in &per_dispatch {
        let kernel = label.split_once(" | ").map_or(label.as_str(), |(_, k)| k).to_string();
        match by_kernel.iter_mut().find(|(k, _, _)| *k == kernel) {
            Some(e) => {
                e.1 += ms;
                e.2 += 1;
            }
            None => by_kernel.push((kernel, *ms, 1)),
        }
    }
    by_kernel.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut by_block: Vec<(String, f64)> = Vec::new();
    for (label, ms) in &per_dispatch {
        let block = label.split_once(" | ").map_or("", |(b, _)| b).to_string();
        match by_block.last_mut() {
            Some(e) if e.0 == block => e.1 += ms,
            _ => by_block.push((block, *ms)),
        }
    }
    eprintln!("profile {width}x{height}: {} dispatches, total {total:.3} ms (median of {RUNS}), chained {}", per_dispatch.len(), frame.chained);
    for (kernel, ms, n) in &by_kernel {
        eprintln!("kernel {ms:8.3} ms {:5.1}% x{n:<4} {kernel}", ms / total * 100.0);
    }
    for (block, ms) in &by_block {
        eprintln!("block {ms:8.3} ms {block}");
    }
    for (label, ms) in &per_dispatch {
        eprintln!("dispatch {ms:8.4} ms {label}");
    }
}

/// This process's use of the GPU's device-local heaps (`VK_EXT_memory_budget`), in bytes.
fn device_local_usage(g: &Gpu) -> u64 {
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    // SAFETY: live instance and physical device; the chain is valid for the call.
    unsafe { g.instance.get_physical_device_memory_properties2(g.physical, &mut props) };
    let heaps = props.memory_properties.memory_heaps;
    let count = props.memory_properties.memory_heap_count as usize;
    (0..count).filter(|&i| heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|i| budget.heap_usage[i]).sum()
}

/// Rebuilding the network for another size returns the last build's memory: ten switches between
/// 1486x836 and 2560x1440 end within 32 MiB of where the first pair did (AMDNR measured another
/// runtime keeping 75-350 MB per new size).
#[test]
fn rebuilds_at_other_sizes_return_their_memory() {
    if std::env::var_os("NEURAL_FORGE_NATIVE_RIG").is_none() {
        eprintln!("NEURAL_FORGE_NATIVE_RIG unset: skipped");
        return;
    }
    let _one = one_at_a_time();
    let g = gpu();
    let mut net = open_network(&g, &model_dir(), chain_wanted());
    let mut after_pair = Vec::new();
    for _ in 0..10 {
        for (w, h) in [(1486, 836), (2560, 1440)] {
            // SAFETY: no graph of an earlier build was submitted.
            unsafe { net.build(w, h) }.expect("build");
        }
        after_pair.push(device_local_usage(&g));
    }
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
    eprintln!("device-local use after each pair: {:?} MiB", after_pair.iter().map(|&b| mib(b).round()).collect::<Vec<_>>());
    let growth = after_pair[after_pair.len() - 1].saturating_sub(after_pair[0]);
    assert!(growth < 32 << 20, "ten rebuild pairs kept {:.0} MiB", mib(growth));
}

/// What sharing the activations saves (`NEURAL_FORGE_NATIVE_SHARED_ACTIVATIONS`, NATIVE_BACKEND.md "Activation
/// memory"): the device-local memory a build takes, with and without, for the size sets the layer builds at 1440p
/// and 4K (each output with DLSS's render size at Quality). Shared never takes more.
#[test]
fn shared_activations_take_less_memory() {
    if std::env::var_os("NEURAL_FORGE_NATIVE_RIG").is_none() {
        eprintln!("NEURAL_FORGE_NATIVE_RIG unset: skipped");
        return;
    }
    let _one = one_at_a_time();
    let g = gpu();
    let mut net = open_network(&g, &model_dir(), chain_wanted());
    let mib = |b: u64| (b as f64 / (1u64 << 20) as f64).round();
    for sizes in [&[(2560, 1440), (1708, 960)][..], &[(3840, 2160), (2560, 1440)][..]] {
        let mut taken = [0u64; 2];
        for (i, shared) in [false, true].into_iter().enumerate() {
            let _shared = SharedActivations::set(shared);
            // SAFETY: no graph of the previous build was submitted. A tiny build first returns the last one's memory.
            unsafe { net.build(64, 64) }.expect("the small build");
            let base = device_local_usage(&g);
            // SAFETY: as above.
            unsafe { net.build_sizes(sizes) }.expect("build");
            taken[i] = device_local_usage(&g).saturating_sub(base);
        }
        eprintln!("{sizes:?}: own allocations {} MiB, shared {} MiB", mib(taken[0]), mib(taken[1]));
        assert!(taken[1] <= taken[0]);
    }
}

/// What a fresh open and build of each network takes (device-local memory, `VK_EXT_memory_budget`), at the sizes of
/// `neural_forge_protocol::vram_need::NETWORK_VRAM_MIB`: the figures the VRAM guard and doctor use. Each open is its own
/// (dropped before the next), measured from before the open to after the build, as the layer measures a fresh build.
/// The small network needs `NEURAL_FORGE_NATIVE_SMALL_MODEL` or the installed `model/small`.
#[test]
fn what_each_network_takes_at_the_tables_sizes() {
    if std::env::var_os("NEURAL_FORGE_NATIVE_RIG").is_none() {
        eprintln!("NEURAL_FORGE_NATIVE_RIG unset: skipped");
        return;
    }
    let _one = one_at_a_time();
    let g = gpu();
    let small = std::env::var_os("NEURAL_FORGE_NATIVE_SMALL_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var("HOME").unwrap()).join(".local/share/neural-forge/model/small"));
    let mib = |b: u64| b >> 20;
    for (w, h, table) in neural_forge_protocol::vram_need::NETWORK_VRAM_MIB {
        let mut taken = [0u64; 2];
        for (i, dir) in [model_dir(), small.clone()].iter().enumerate() {
            let base = device_local_usage(&g);
            let mut net = open_network(&g, dir, chain_wanted());
            // SAFETY: a fresh network; nothing of it was submitted.
            unsafe { net.build(w, h) }.expect("build");
            taken[i] = device_local_usage(&g).saturating_sub(base);
            drop(net);
        }
        eprintln!("{w}x{h}: full {} MiB, small {} MiB (table: full {table} MiB)", mib(taken[0]), mib(taken[1]));
        assert!(taken[1] <= taken[0] + (16 << 20), "{w}x{h}: the small network took more than the full one");
    }
}

/// A build never holds much more than it keeps: its activations are placed by lifetime before the warm-up runs, not
/// allocated each on its own first (which took about twice the kept memory at the moment of the build, and when a game had
/// filled its VRAM budget the driver moved the game's memory to system memory for good). Sampled every millisecond
/// from another thread during builds at DLSS's render sizes of 1440p and 4K output: the peak above the starting use is at
/// most what the build keeps plus 256 MiB (the scratch blocks the tracked recording aliases its activations in).
#[test]
fn a_build_holds_little_more_than_it_keeps() {
    if std::env::var_os("NEURAL_FORGE_NATIVE_RIG").is_none() {
        eprintln!("NEURAL_FORGE_NATIVE_RIG unset: skipped");
        return;
    }
    let _one = one_at_a_time();
    let g = gpu();
    let mut net = open_network(&g, &model_dir(), chain_wanted());
    let mib = |b: u64| b >> 20;
    for (w, h) in [(1486, 836), (2228, 1253), (3840, 2160)] {
        // SAFETY: no graph of the previous build was submitted. A tiny build first returns the last one's memory.
        unsafe { net.build(64, 64) }.expect("the small build");
        let base = device_local_usage(&g);
        let done = std::sync::atomic::AtomicBool::new(false);
        let peak = std::thread::scope(|scope| {
            let sampler = scope.spawn(|| {
                let mut peak = 0;
                while !done.load(std::sync::atomic::Ordering::Relaxed) {
                    peak = peak.max(device_local_usage(&g));
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                peak
            });
            // SAFETY: as above.
            unsafe { net.build(w, h) }.expect("build");
            done.store(true, std::sync::atomic::Ordering::Relaxed);
            sampler.join().unwrap()
        });
        let kept = device_local_usage(&g).saturating_sub(base);
        let above = peak.max(base).saturating_sub(base);
        eprintln!("{w}x{h}: keeps {} MiB, peak {} MiB above the start", mib(kept), mib(above));
        assert!(above <= kept + (256 << 20), "{w}x{h}: peak {} MiB, kept {} MiB", mib(above), mib(kept));
    }
}

/// `NEURAL_FORGE_NATIVE_SHARED_ACTIVATIONS` set for the builds while this lives, and removed when it is dropped on
/// any path (a failed assertion's unwinding included): the tests after one that sets it build as by default.
struct SharedActivations;

impl SharedActivations {
    fn set(shared: bool) -> Self {
        // SAFETY: the variable is read by the builds of the test holding [`ONE`] (as every test here does), on its
        // thread; no other test runs meanwhile.
        unsafe { std::env::set_var("NEURAL_FORGE_NATIVE_SHARED_ACTIVATIONS", if shared { "1" } else { "0" }) };
        SharedActivations
    }
}

impl Drop for SharedActivations {
    fn drop(&mut self) {
        // SAFETY: as in `set`.
        unsafe { std::env::remove_var("NEURAL_FORGE_NATIVE_SHARED_ACTIVATIONS") };
    }
}

/// The graph's boundary captures (copies of every block's and transition's output)
/// with the activations sharing memory by lifetime are, byte for byte, what they are with each activation in its own
/// allocation, and so is the head. Each capture is copied into a buffer of its full size (checked before anything
/// runs), and a copy's source lives until the copy has read it: the copies are uses the lifetimes see.
#[test]
fn captures_with_shared_activations_match_own_allocations() {
    if std::env::var_os("NEURAL_FORGE_NATIVE_RIG").is_none() {
        eprintln!("NEURAL_FORGE_NATIVE_RIG unset: skipped");
        return;
    }
    let _one = one_at_a_time();
    let g = gpu();
    let mut net = open_network(&g, &model_dir(), chain_wanted());
    let d = &g.device;
    // SAFETY: live device and handles; every submit completes (run_head waits) before the captures are read and
    // before the next build drops what it used.
    unsafe {
        let queue = d.get_device_queue(g.family, 0);
        let reset = vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER;
        let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family).flags(reset), None).unwrap();
        let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
        {
            net.set_captures(true);
            let mut runs = Vec::new();
            for shared in [false, true] {
                let _shared = SharedActivations::set(shared);
                let frame = net.build(640, 360).expect("build");
                let captures = net.captures(0);
                assert!(captures.iter().any(|c| c.name == "block-0") && captures.len() > 30, "a capture of every block at least: {}", captures.len());
                for c in &captures {
                    assert!(c.buffer_bytes >= c.bytes, "shared {shared}: {} is copied into a buffer of {} bytes, not its {}", c.name, c.buffer_bytes, c.bytes);
                }
                let graph = net.graph_commands();
                let head = run_head(&g, queue, cmd, &frame, &pattern(frame.features_bytes), |cmd| d.cmd_execute_commands(cmd, &[graph]));
                assert_eq!(net.chain_timeouts().0, 0, "no counter wait gave up");
                let copies: Vec<(String, Vec<u8>)> = captures.iter().map(|c| (c.name.clone(), net.capture(0, &c.name).expect("read back"))).collect();
                runs.push((head, copies));
            }
            let ((own_head, own), (shared_head, shared)) = (&runs[0], &runs[1]);
            let what = "the blocks' outputs";
            eprintln!("{what}: {} captures, {} head values", own.len(), own_head.len() / 4);
            assert_eq!(differing(shared_head, own_head), 0, "{what}: the head differs with shared activations");
            assert_eq!(own.iter().map(|c| &c.0).collect::<Vec<_>>(), shared.iter().map(|c| &c.0).collect::<Vec<_>>());
            for ((name, a), (_, b)) in own.iter().zip(shared) {
                assert_eq!(differing(b, a), 0, "{what}: capture {name} differs with shared activations");
            }
        }
        net.set_captures(false);
        drop(net);
        d.destroy_command_pool(pool, None);
        d.destroy_device(None);
        g.instance.destroy_instance(None);
    }
}

/// How many 4-byte values of `got` differ from `expected` (all of them when the lengths differ).
fn differing(got: &[u8], expected: &[u8]) -> usize {
    if got.len() != expected.len() {
        return got.len().max(expected.len()) / 4;
    }
    got.as_chunks::<4>().0.iter().zip(expected.as_chunks::<4>().0.iter()).filter(|(a, b)| a != b).count()
}

/// GPU-only timings in alternating C++/Rust pairs, after both feature buffers
/// have been uploaded. Both recordings and their operands survive this call.
///
/// # Safety
/// cmd and queue belong to g's graphics family, are idle, and both secondaries
/// are executable on that family. The caller drains on failure as well.
unsafe fn paired_graph_times(g: &Gpu, queue: vk::Queue, cmd: vk::CommandBuffer, graphs: [vk::CommandBuffer; 2]) -> [f64; 2] {
    let d = &g.device;
    // SAFETY: device and query/fence ownership are this helper's contract.
    unsafe {
        let period = f64::from(g.instance.get_physical_device_properties(g.physical).limits.timestamp_period);
        let queries = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None).unwrap();
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        let mut times = [Vec::new(), Vec::new()];
        for pair in 0usize..24 {
            for index in if pair.is_multiple_of(2) { [0, 1] } else { [1, 0] } {
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
                d.cmd_reset_query_pool(cmd, queries, 0, 2);
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, queries, 0);
                d.cmd_execute_commands(cmd, &[graphs[index]]);
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, queries, 1);
                d.end_command_buffer(cmd).unwrap();
                d.reset_fences(&[fence]).unwrap();
                d.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence).unwrap();
                d.wait_for_fences(&[fence], true, 10_000_000_000).expect("paired graph submit completes");
                let mut stamps = [0u64; 2];
                d.get_query_pool_results(queries, 0, &mut stamps, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).unwrap();
                if pair >= 4 {
                    times[index].push((stamps[1] - stamps[0]) as f64 * period / 1e6);
                }
            }
        }
        d.destroy_fence(fence, None);
        d.destroy_query_pool(queries, None);
        times.map(|mut samples| {
            samples.sort_by(f64::total_cmp);
            (samples[9] + samples[10]) / 2.0
        })
    }
}

/// The hold inside DLSS's command buffer (`record_graph_at`): the graph recorded straight into a primary of
/// the frame family, through two hold slots, gives dlss5vk's head as the secondary does; the secondary still
/// does after them (the holds' descriptor sets are their own pools', not the frame recordings'); a hold slot
/// recorded again once its buffer completed (its pool reset) gives it again, and so does the recording for
/// the network's own family. A second size's hold gives that size's secondary's head. An unknown hold slot or
/// size is refused.
#[test]
fn the_graph_recorded_into_the_applications_buffer_gives_the_secondarys_head() {
    let _one = one_at_a_time();
    let Some(dump) = std::env::var_os("NEURAL_FORGE_NATIVE_RIG").map(PathBuf::from) else {
        eprintln!("NEURAL_FORGE_NATIVE_RIG unset: skipped");
        return;
    };
    let model = model_dir();
    let features = std::fs::read(dump.join("features.f32")).unwrap();
    let expected = std::fs::read(dump.join("head.f32")).unwrap();
    let g = gpu();
    let mut net = open_network(&g, &model, chain_wanted());
    // SAFETY: nothing of a previous build exists.
    let frames = unsafe { net.build_sizes(&[(WIDTH, HEIGHT), (640, 360)]) }.expect("build");
    assert!(frames.iter().all(|f| f.chained == u32::from(chain_wanted())), "chained as asked");
    let d = &g.device;
    // SAFETY: live device and handles; every submit completes (run_head waits) before the next records over
    // what it used, and before anything is destroyed.
    unsafe {
        let queue = d.get_device_queue(g.family, 0);
        let own_queue = d.get_device_queue(g.compute, g.compute_index);
        let reset = vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER;
        let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family).flags(reset), None).unwrap();
        let own_pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.compute).flags(reset), None).unwrap();
        let cmds = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(3)).unwrap();
        let own = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(own_pool).command_buffer_count(1)).unwrap()[0];
        let check = |what: &str, net: &Network, head: &[u8]| {
            let n = differing(head, &expected);
            eprintln!("{what}: {n} of {} head values differ from dlss5vk's", expected.len() / 4);
            assert_eq!(n, 0, "{what}: the head differs from dlss5vk's");
            assert_eq!(net.chain_timeouts().0, 0, "{what}: no counter wait gave up");
        };
        let head = run_head(&g, queue, cmds[0], &frames[0], &features, |cmd| net.record_graph_at(0, 0, cmd).expect("hold slot 0"));
        check("hold slot 0", &net, &head);
        let head = run_head(&g, queue, cmds[1], &frames[0], &features, |cmd| net.record_graph_at(0, 1, cmd).expect("hold slot 1"));
        check("hold slot 1", &net, &head);
        let head = run_head(&g, queue, cmds[2], &frames[0], &features, |cmd| d.cmd_execute_commands(cmd, &[net.graph_commands_at(0)]));
        check("the secondary after the holds", &net, &head);
        let head = run_head(&g, queue, cmds[0], &frames[0], &features, |cmd| net.record_graph_at(0, 0, cmd).expect("hold slot 0 again"));
        check("hold slot 0 recorded again", &net, &head);
        let head = run_head(&g, own_queue, own, &frames[0], &features, |cmd| d.cmd_execute_commands(cmd, &[net.graph_commands_own_at(0)]));
        check("the recording for the network's own family", &net, &head);
        // The second size: its hold against its secondary, on the same features.
        let small = pattern(frames[1].features_bytes);
        let held = run_head(&g, queue, cmds[0], &frames[1], &small, |cmd| net.record_graph_at(1, HOLD_SLOTS - 1, cmd).expect("the second size's hold"));
        let secondary = run_head(&g, queue, cmds[1], &frames[1], &small, |cmd| d.cmd_execute_commands(cmd, &[net.graph_commands_at(1)]));
        assert!(held.as_chunks::<4>().0.iter().all(|v| f32::from_ne_bytes(*v).is_finite()), "a finite head");
        assert_eq!(differing(&held, &secondary), 0, "the second size's hold gives its secondary's head");
        // Refused before anything is recorded.
        d.begin_command_buffer(cmds[2], &vk::CommandBufferBeginInfo::default()).unwrap();
        let why = net.record_graph_at(0, HOLD_SLOTS, cmds[2]).expect_err("no hold slot past the last");
        assert!(why.contains("no such hold slot"), "{why}");
        let why = net.record_graph_at(2, 0, cmds[2]).expect_err("no third size");
        assert!(why.contains("not built for that size"), "{why}");
        d.end_command_buffer(cmds[2]).unwrap();
        d.destroy_command_pool(own_pool, None);
        d.destroy_command_pool(pool, None);
        drop(net);
        d.destroy_device(None);
        g.instance.destroy_instance(None);
    }
}

/// A counter-chain timeout in the graph's frames that nothing read before the next build (a size change
/// coming before the hold that checks the count) switches that build to barriers instead of failing it, and
/// leaves no count behind: every build after it succeeds.
#[test]
fn a_chain_timeout_left_from_the_frames_does_not_fail_the_next_builds() {
    if std::env::var_os("NEURAL_FORGE_NATIVE_RIG").is_none() {
        eprintln!("NEURAL_FORGE_NATIVE_RIG unset: skipped");
        return;
    }
    let _one = one_at_a_time();
    let _forget = ForgetFallBack;
    let model = model_dir();
    let g = gpu();
    let mut net = open_network(&g, &model, true);
    // SAFETY: nothing of a build is ever submitted here.
    unsafe {
        assert_eq!(net.build(640, 360).expect("the first build").chained, 1, "recorded with chaining");
        net.fake_chain_timeout(false);
        assert_eq!(net.chain_timeout_count(), 1);
        let rebuilt = net.build(800, 448).expect("the build after a timeout in the frames");
        assert_eq!(rebuilt.chained, 0, "fell back to barriers");
        assert_eq!(net.chain_timeout_count(), 0, "no count left behind");
        assert_eq!(net.build(640, 360).expect("a build after that").chained, 0);
        drop(net);
        g.device.destroy_device(None);
        g.instance.destroy_instance(None);
    }
}

/// A warm-up's own counter-chain timeout: the build falls back to barriers and records with them, and the
/// builds after it succeed.
#[test]
fn a_warm_up_chain_timeout_falls_back_to_barriers() {
    if std::env::var_os("NEURAL_FORGE_NATIVE_RIG").is_none() {
        eprintln!("NEURAL_FORGE_NATIVE_RIG unset: skipped");
        return;
    }
    let _one = one_at_a_time();
    let _forget = ForgetFallBack;
    let model = model_dir();
    let g = gpu();
    let mut net = open_network(&g, &model, true);
    // SAFETY: nothing of a build is ever submitted here.
    unsafe {
        net.fake_chain_timeout(true);
        let frame = net.build_sizes(&[(800, 448), (640, 360)]).expect("built with barriers after the warm-up's timeout");
        assert!(frame.iter().all(|f| f.chained == 0), "recorded with barriers");
        assert_eq!(net.chain_timeout_count(), 0, "no count left behind");
        assert_eq!(net.build(640, 360).expect("a build after that").chained, 0);
        drop(net);
        g.device.destroy_device(None);
        g.instance.destroy_instance(None);
    }
}

/// Sizes that cannot be built (none, a zero width or height) are refused with the current build kept: a
/// refused call frees nothing the caller had no reason to drain first.
#[test]
fn invalid_sizes_keep_the_current_build() {
    if std::env::var_os("NEURAL_FORGE_NATIVE_RIG").is_none() {
        eprintln!("NEURAL_FORGE_NATIVE_RIG unset: skipped");
        return;
    }
    let _one = one_at_a_time();
    let model = model_dir();
    let g = gpu();
    let mut net = open_network(&g, &model, chain_wanted());
    // SAFETY: nothing of a build is ever submitted here.
    unsafe {
        let built = net.build(640, 360).expect("build");
        let graph = net.graph_commands();
        let cases: [&[(u32, u32)]; 4] = [&[], &[(0, 360)], &[(640, 0)], &[(640, 360), (0, 0)]];
        for sizes in cases {
            let why = net.build_sizes(sizes).expect_err("refused");
            assert!(why.starts_with("no "), "{sizes:?}: {why}");
            let kept = net.frame().expect("the build is kept");
            assert_eq!((kept.features, kept.head, kept.field_width, kept.field_height), (built.features, built.head, built.field_width, built.field_height));
            assert_eq!(net.graph_commands(), graph, "{sizes:?}: the recording is kept");
        }
        assert!(net.build(0, 0).is_err());
        assert!(net.frame().is_some(), "kept after a zero build too");
        drop(net);
        g.device.destroy_device(None);
        g.instance.destroy_instance(None);
    }
}

/// Explicit offscreen port check. Run under the GPU lock with an explicit
/// NEURAL_FORGE_NATIVE_MODEL directory; no installed model or XDG state is used.
/// Each backend closes before the other opens, so even large fields fit on the
/// same card. This checks raw heads; the layer's frame/temporal tests are separate.
#[test]
#[ignore = "RTX 5070 offscreen, explicit model directory, and exclusive gpu.lock required"]
fn the_rust_graph_matches_cpp_and_releases_its_allocations() {
    use neural_forge_network::{device, runtime::Runtime};
    use sha2::{Digest, Sha256};
    let digest = |bytes: &[u8]| Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect::<String>();
    let _one = one_at_a_time();
    let model = std::env::var_os("NEURAL_FORGE_NATIVE_MODEL").map(PathBuf::from).expect("set an explicit scratch model directory");
    let cache = std::env::temp_dir().join(format!("neural-forge-port-{}", std::process::id()));
    struct CacheDirectory(PathBuf);
    impl Drop for CacheDirectory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    // An exclusive directory: never clean up a directory this test did not make.
    std::fs::create_dir(&cache).expect("create private transformed-weight cache");
    let _cache = CacheDirectory(cache.clone());
    let g = gpu_from_contract(true);
    let d = &g.device;
    struct Drain<'a>(&'a ash::Device);
    impl Drop for Drain<'_> {
        fn drop(&mut self) {
            // SAFETY: device outlives this guard. This also covers unwinding
            // after an external run_head fence wait fails, before graph drop.
            let _ = unsafe { self.0.device_wait_idle() };
        }
    }
    // SAFETY: matching loader/device/families. The rig's queues are exclusive,
    // and each run_head waits for completion before resources are released.
    let ctx = unsafe {
        device::Context::borrow(&device::Open {
            gipa: network_loader(&g),
            instance: g.instance.handle(),
            physical: g.physical,
            device: d.handle(),
            queue_family: g.compute,
            queue_index: 0,
            frame_family: g.family,
            fence_timeout_ms: 5000,
            init_dispatchable: None,
            init_user: std::ptr::null_mut(),
            queue_lock: None,
            queue_user: std::ptr::null_mut(),
            buffer_device_address_ext: false,
        })
    }
    .expect("borrow rig device");
    let sizes = [[640, 360], [960, 540], [1280, 720], [1486, 836], [1708, 960], [1920, 1080], [2228, 1253], [2560, 1440], [3840, 2160]];
    // The existing diagnostic size selector also permits isolating one failed
    // port case, without weakening the default all-size acceptance check.
    let only = std::env::var("NEURAL_FORGE_NATIVE_PROFILE_SIZE").ok().map(|s| {
        let (w, h) = s.split_once('x').expect("NEURAL_FORGE_NATIVE_PROFILE_SIZE is <w>x<h>");
        [w.parse::<u32>().expect("width"), h.parse::<u32>().expect("height")]
    });
    assert!(only.is_none_or(|size| sizes.contains(&size)), "diagnostic size is outside the acceptance size list");
    let mut slower = Vec::new();
    // SAFETY: live device; command pool is reset only after each submit completes.
    unsafe {
        let pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(g.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .unwrap();
        let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
        let queue = d.get_device_queue(g.family, 0);
        for [width, height] in sizes {
            if only.is_some_and(|size| size != [width, height]) {
                continue;
            }
            let mut expected: Option<Vec<u8>> = None;
            let mut cpp_trace = Vec::new();
            let trace_directory = std::env::var_os("NEURAL_FORGE_NATIVE_TRACE").map(PathBuf::from);
            let mut features = Vec::new();
            for chain in [false, true] {
                let heap_before = device_local_usage(&g);
                let mut net = open_cpp_network(&g, &model, chain);
                let frame = net.build(width, height).expect("C++ build");
                assert_eq!(frame.chained, u32::from(chain), "C++ mode as requested");
                features = pattern(frame.features_bytes);
                let head = run_head(&g, queue, cmd, &frame, &features, |cmd| {
                    if let Some(directory) = &trace_directory {
                        launch_trace::capture_with(&g);
                        launch_trace::begin();
                        net.record_graph(cmd).expect("C++ diagnostic recording");
                        let trace = launch_trace::end();
                        std::fs::create_dir_all(directory).unwrap();
                        std::fs::write(directory.join(format!("cpp-{width}x{height}-chain-{chain}.txt")), trace.join("\n")).unwrap();
                        if !chain {
                            cpp_trace = trace;
                        }
                    } else {
                        d.cmd_execute_commands(cmd, &[net.graph_commands()]);
                    }
                });
                if let Some(directory) = &trace_directory {
                    std::fs::write(
                        directory.join(format!("cpp-{width}x{height}-chain-{chain}-snapshots.txt")),
                        launch_trace::snapshots(&g, directory, &format!("cpp-chain-{chain}")).join("\n"),
                    )
                    .unwrap();
                }
                assert!(head.as_chunks::<4>().0.iter().all(|v| f32::from_ne_bytes(*v).is_finite()), "C++ produced a non-finite head");
                assert_eq!(net.chain_timeout_count(), 0, "C++ counter waits completed");
                eprintln!("C++ {width}x{height} chain={chain}: features {}; head {} bytes {}", digest(&features), head.len(), digest(&head));
                if let Some(previous) = &expected {
                    assert_eq!(differing(&head, previous), 0, "C++ chained and barrier heads differ");
                }
                // Explicit scratch output only. Preserve or compare a golden
                // head without writing into a model directory or installed XDG.
                if let Some(directory) = std::env::var_os("NEURAL_FORGE_NATIVE_HEADS") {
                    let directory = PathBuf::from(directory);
                    std::fs::create_dir_all(&directory).unwrap();
                    let path = directory.join(format!("head-{width}x{height}-chain-{}.f32", u32::from(chain)));
                    if path.exists() {
                        assert_eq!(differing(&head, &std::fs::read(path).unwrap()), 0, "C++ differs from the saved golden head");
                    } else {
                        std::fs::write(path, &head).unwrap();
                    }
                }
                expected = Some(head);
                drop(net);
                let heap_after = device_local_usage(&g);
                eprintln!("C++ {width}x{height} chain={chain}: heap before {heap_before}, after close {heap_after} bytes");
                assert_eq!(heap_after, heap_before, "C++ retained device-local memory after closing");
            }
            let expected = expected.unwrap();
            let heap_before = device_local_usage(&g);
            for chain in [false, true] {
                let mut runtime = Runtime::open(&ctx, &model, &cache, chain).expect("Rust runtime");
                let shared = neural_forge_protocol::env::var("NEURAL_FORGE_NATIVE_SHARED_ACTIVATIONS").as_deref() != Some("0");
                runtime.build_sizes(&[[width, height]], shared).expect("Rust graph build");
                let before_invalid = runtime.frame_at(0).unwrap();
                assert!(runtime.build_sizes(&[[0, height]], shared).is_err());
                assert_eq!(runtime.frame_at(0).unwrap().head, before_invalid.head, "invalid rebuild kept the current graph");
                let graph = runtime.graph().unwrap();
                let _drain = Drain(d);
                assert_eq!(graph.chained(), chain, "Rust mode as requested");
                let f = graph.frame;
                let frame = Frame {
                    field_width: f.field_width,
                    field_height: f.field_height,
                    features: f.features,
                    features_bytes: f.features_bytes,
                    head: f.head,
                    head_bytes: f.head_bytes,
                    blend_scale: f.blend_scale,
                    chained: u32::from(graph.chained()),
                };
                for inline in [false, true] {
                    let got = run_head(&g, queue, cmd, &frame, &features, |cmd| {
                        if let Some(directory) = &trace_directory {
                            launch_trace::begin();
                            graph.record(cmd, true).expect("Rust diagnostic recording");
                            let trace = launch_trace::end();
                            std::fs::write(directory.join(format!("rust-{width}x{height}.txt")), trace.join("\n")).unwrap();
                            eprintln!("launch counts: C++ {}, Rust {}", cpp_trace.len(), trace.len());
                            if let Some(index) = cpp_trace.iter().zip(&trace).position(|(a, b)| a != b) {
                                eprintln!("first differing launch {index}:\nC++ {}\nRust {}", cpp_trace[index], trace[index]);
                            }
                        } else if inline {
                            graph.record(cmd, true).expect("Rust inline recording");
                        } else {
                            d.cmd_execute_commands(cmd, &[graph.commands(false)]);
                        }
                    });
                    if let Some(directory) = &trace_directory {
                        std::fs::write(
                            directory.join(format!("rust-{width}x{height}-snapshots.txt")),
                            launch_trace::snapshots(&g, directory, "rust").join("\n"),
                        )
                        .unwrap();
                    }
                    let n = differing(&got, &expected);
                    assert_eq!(graph.chain_timeout_count(), 0, "Rust counter waits completed");
                    if n != 0 {
                        let mut max = 0f32;
                        let mut sum = 0f64;
                        for (a, b) in got.as_chunks::<4>().0.iter().zip(expected.as_chunks::<4>().0) {
                            let delta = (f32::from_ne_bytes(*a) - f32::from_ne_bytes(*b)).abs();
                            max = max.max(delta);
                            sum += f64::from(delta);
                        }
                        eprintln!("Rust/C++ mismatch: {n} f32 values, max absolute {max:e}, mean absolute {:e}", sum / (expected.len() / 4) as f64);
                        if let Some(directory) = std::env::var_os("NEURAL_FORGE_NATIVE_HEADS") {
                            std::fs::write(PathBuf::from(directory).join(format!("rust-{width}x{height}-inline-{inline}.f32")), &got).unwrap();
                        }
                    }
                    assert_eq!(n, 0, "Rust/C++ {width}x{height}, chain={chain}, inline={inline}: differing bytes");
                    eprintln!("Rust {width}x{height} chain={chain} inline={inline}: exact head");
                }
                if !chain {
                    continue;
                }
                // Keep both live only for paired timings. No other C++ network
                // is open, and Rust's loader tables are per borrowed device.
                let mut cpp = open_cpp_network(&g, &model, true);
                let cpp_frame = cpp.build(width, height).expect("C++ timing build");
                let cpp_head = run_head(&g, queue, cmd, &cpp_frame, &features, |cmd| d.cmd_execute_commands(cmd, &[cpp.graph_commands()]));
                assert_eq!(differing(&cpp_head, &expected), 0, "C++ timing input changed");
                let [cpp_ms, rust_ms] = paired_graph_times(&g, queue, cmd, [cpp.graph_commands(), graph.commands(false)]);
                let ratio = rust_ms / cpp_ms;
                assert_eq!(graph.chain_timeout_count(), 0, "Rust timing counter waits completed");
                eprintln!("paired {width}x{height}: C++ {cpp_ms:.6} ms; Rust {rust_ms:.6} ms; ratio {ratio:.6} (20 alternating pairs, four warm-ups)");
                if ratio > 1.02 {
                    slower.push((width, height, ratio));
                }
                assert_eq!(cpp.chain_timeout_count(), 0, "C++ timing counter waits completed");
                if width == 640 {
                    let mut profile = None;
                    let got = run_head(&g, queue, cmd, &frame, &features, |cmd| {
                        profile = Some(graph.record_profiled_at(0, cmd, true, 4096).expect("Rust profiled recording"));
                    });
                    assert_eq!(differing(&got, &expected), 0, "profiling changed the head");
                    let samples = profile.as_ref().unwrap().results().expect("completed Rust timestamps");
                    assert!(!samples.is_empty() && samples.iter().all(|(_, ms)| ms.is_finite() && *ms >= 0.0));
                    eprintln!("Rust profile: {} GPU dispatch timestamps", samples.len());
                }
                drop(cpp);
                if width == 640 {
                    struct ResetRustPolicy;
                    impl Drop for ResetRustPolicy {
                        fn drop(&mut self) {
                            neural_forge_network::runtime::forget_fall_back();
                        }
                    }
                    let _reset_policy = ResetRustPolicy;
                    runtime.fake_chain_timeout(false);
                    assert_eq!(runtime.chain_timeouts().0, 1, "frame watchdog injection");
                    let rebuilt = runtime.build_sizes(&[[width, height]], shared).expect("rebuild after frame timeout");
                    assert!(!runtime.graph().unwrap().chained(), "frame timeout switched to barriers");
                    assert_eq!(runtime.chain_timeouts().0, 0);
                    assert_eq!(rebuilt[0].head_bytes, frame.head_bytes);
                    // Exercise one live Rust owner, as the layer does. Keeping
                    // this completed watchdog fixture as well would introduce
                    // a third simultaneous model during the C++ comparison.
                    drop(runtime);
                    neural_forge_network::runtime::forget_fall_back();
                    let mut warm_up = Runtime::open(&ctx, &model, &cache, true).expect("warm-up watchdog runtime");
                    warm_up.fake_chain_timeout(true);
                    warm_up.build_sizes(&[[width, height]], shared).expect("warm-up timeout retries with barriers");
                    assert!(!warm_up.graph().unwrap().chained(), "warm-up timeout switched to barriers");
                    assert_eq!(warm_up.chain_timeouts().0, 0);
                    let sizes = [[960, 540], [480, 270]];
                    eprintln!("multi-size before Rust build: heap {}, owned {:?}", device_local_usage(&g), ctx.allocation_stats());
                    let frames = warm_up.build_sizes(&sizes, shared).expect("two sizes on the same Rust owner");
                    eprintln!("multi-size after Rust build: heap {}, owned {:?}", device_local_usage(&g), ctx.allocation_stats());
                    let mut heads = Vec::new();
                    for [w, h] in sizes {
                        let cpp_heap_before = device_local_usage(&g);
                        let mut baseline = open_cpp_network(&g, &model, false);
                        let f = baseline.build(w, h).expect("C++ two-size baseline");
                        heads.push(run_head(&g, queue, cmd, &f, &pattern(f.features_bytes), |cmd| d.cmd_execute_commands(cmd, &[baseline.graph_commands()])));
                        drop(baseline);
                        assert_eq!(device_local_usage(&g), cpp_heap_before, "C++ reference retained heap bytes after close");
                    }
                    for slot in [1, 0, 1] {
                        let f = frames[slot];
                        let frame = Frame {
                            field_width: f.field_width,
                            field_height: f.field_height,
                            features: f.features,
                            features_bytes: f.features_bytes,
                            head: f.head,
                            head_bytes: f.head_bytes,
                            blend_scale: f.blend_scale,
                            chained: 0,
                        };
                        let got = run_head(&g, queue, cmd, &frame, &pattern(frame.features_bytes), |cmd| {
                            d.cmd_execute_commands(cmd, &[warm_up.graph().unwrap().commands_at(slot, false)]);
                        });
                        assert_eq!(differing(&got, &heads[slot]), 0, "serial Rust size slot {slot} differs from C++");
                    }
                    drop(warm_up);
                    eprintln!("multi-size after Rust close: heap {}, owned {:?}", device_local_usage(&g), ctx.allocation_stats());
                    eprintln!("Rust lifecycle: invalid rebuild preserved graph; frame/warm-up watchdogs fell back; two sizes alternated exactly against C++");
                }
            }
            let allocations = ctx.allocation_stats();
            eprintln!("Rust released allocation accounting: {allocations:?}");
            let heap_after = device_local_usage(&g);
            eprintln!("Rust {width}x{height}: heap before {heap_before}, after close {heap_after} bytes");
            assert_eq!(heap_after, heap_before, "Rust retained device-local memory after closing");
            assert_eq!(allocations.live_bytes, 0, "Rust {width}x{height} leaked device memory");
            assert_eq!(allocations.allocated, allocations.freed, "Rust {width}x{height} leaked allocations");
            eprintln!(
                "Rust/C++ {width}x{height}: raw heads identical against C++ barriers and chaining, Rust inline and secondary; zero live Rust allocations"
            );
        }
        d.destroy_command_pool(pool, None);
    }
    drop(ctx);
    // SAFETY: each run_head and graph warm-up completed; all network owners died.
    unsafe {
        d.destroy_device(None);
        g.instance.destroy_instance(None);
    }
    assert!(slower.is_empty(), "Rust exceeds the 2% paired timing limit: {slower:?}");
}

/// Final public native facade proof, separate from the graph/runtime migration
/// probe. Run once per model under exclusive gpu.lock with the external ABI-7
/// oracle and scratch model/cache paths. It never starts a game or installs.
#[test]
#[ignore = "RTX 5070/NVIDIA driver, explicit model/oracle paths, and exclusive gpu.lock required"]
fn the_native_rust_facade_matches_the_frozen_cpp_api() {
    let _one = one_at_a_time();
    let _fallback = ForgetFallBack;
    let model = std::env::var_os("NEURAL_FORGE_NATIVE_MODEL").map(PathBuf::from).expect("explicit model path required");
    let g = gpu();
    let d = &g.device;
    // SAFETY: the private rig device and each queue survive all drained owners;
    // run_head and paired_graph_times wait for every submission they make.
    unsafe {
        let pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(g.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .unwrap();
        let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
        let queue = d.get_device_queue(g.family, 0);
        for (width, height) in [(640, 360), (960, 540), (1280, 720), (1486, 836), (1708, 960), (1920, 1080), (2228, 1253), (2560, 1440), (3840, 2160)] {
            for shared in [false, true] {
                let _shared = SharedActivations::set(shared);
                for chained in [false, true] {
                    let baseline = device_local_usage(&g);
                    let mut reference = open_cpp_network(&g, &model, chained);
                    let reference_frame = reference.build(width, height).unwrap();
                    let features = pattern(reference_frame.features_bytes);
                    let expected = run_head(&g, queue, cmd, &reference_frame, &features, |cmd| d.cmd_execute_commands(cmd, &[reference.graph_commands()]));
                    let mut native = open_network(&g, &model, chained);
                    let probe = native.memory_probe();
                    let frame = native.build(width, height).unwrap();
                    assert_eq!(frame.chained, u32::from(chained));
                    for inline in [false, true] {
                        let head = run_head(&g, queue, cmd, &frame, &features, |cmd| {
                            if inline {
                                native.record_graph_at(0, HOLD_SLOTS - 1, cmd).unwrap();
                            } else {
                                d.cmd_execute_commands(cmd, &[native.graph_commands()]);
                            }
                        });
                        assert!(head == expected, "native facade {width}x{height}, shared={shared}, chained={chained}, inline={inline}");
                        assert_eq!(native.chain_timeout_count(), 0);
                    }
                    let head_before_invalid = frame.head;
                    assert!(native.build_sizes(&[(width, height), (0, height)]).is_err());
                    assert_eq!(native.frame().unwrap().head, head_before_invalid);
                    assert!(native.record_graph_at(0, HOLD_SLOTS, cmd).is_err());
                    let [cpp_ms, rust_ms] = paired_graph_times(&g, queue, cmd, [reference.graph_commands(), native.graph_commands()]);
                    assert!(rust_ms <= cpp_ms * 1.02, "native facade {width}x{height}, shared={shared}, chained={chained}: {rust_ms} ms vs C++ {cpp_ms} ms");
                    eprintln!(
                        "native facade {width}x{height} shared={shared} chain={chained}: exact; 20 timing pairs, C++ {cpp_ms:.6} ms, Rust {rust_ms:.6} ms"
                    );
                    drop(native);
                    assert_eq!(probe.live_bytes(), 0, "native facade retained tracked GPU allocations");
                    drop(reference);
                    assert_eq!(device_local_usage(&g), baseline, "native/oracle pair retained device-local heap");
                }
            }
        }
        d.destroy_command_pool(pool, None);
        d.destroy_device(None);
        g.instance.destroy_instance(None);
    }
}

#[test]
#[ignore = "RTX 5070/NVIDIA driver, explicit model/oracle paths, and exclusive gpu.lock required"]
fn rust_boundary_captures_match_the_frozen_cpp_graph() {
    let _one = one_at_a_time();
    let model = std::env::var_os("NEURAL_FORGE_NATIVE_MODEL").map(PathBuf::from).expect("explicit model path required");
    let g = gpu();
    let d = &g.device;
    // SAFETY: private device and drained submissions throughout the test.
    unsafe {
        let pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(g.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .unwrap();
        let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
        let queue = d.get_device_queue(g.family, 0);
        for (width, height) in [(640, 360), (960, 540)] {
            let mut expected = std::collections::BTreeMap::new();
            let baseline = device_local_usage(&g);
            let mut cpp = open_cpp_network(&g, &model, false);
            cpp.set_captures(true);
            let frame = cpp.build(width, height).unwrap();
            let features = pattern(frame.features_bytes);
            let head = run_head(&g, queue, cmd, &frame, &features, |cmd| d.cmd_execute_commands(cmd, &[cpp.graph_commands()]));
            for c in cpp.captures(0) {
                expected.insert(c.name.clone(), cpp.capture(0, &c.name).unwrap());
            }
            drop(cpp);
            assert_eq!(device_local_usage(&g), baseline);
            for shared in [false, true] {
                for chained in [false, true] {
                    let _shared = SharedActivations::set(shared);
                    let mut rust = open_network(&g, &model, chained);
                    let probe = rust.memory_probe();
                    rust.set_captures(true);
                    let frame = rust.build(width, height).unwrap();
                    assert_eq!(frame.chained, u32::from(chained));
                    let got_head = run_head(&g, queue, cmd, &frame, &features, |cmd| d.cmd_execute_commands(cmd, &[rust.graph_commands()]));
                    assert!(got_head == head, "boundary head {width}x{height}, shared={shared}");
                    let mut got = std::collections::BTreeMap::new();
                    for c in rust.captures(0) {
                        assert!(c.buffer_bytes >= c.bytes);
                        got.insert(c.name.clone(), rust.capture(0, &c.name).unwrap());
                    }
                    assert_eq!(got.keys().collect::<Vec<_>>(), expected.keys().collect::<Vec<_>>(), "capture names {width}x{height}");
                    for (name, bytes) in &expected {
                        assert!(got[name] == *bytes, "boundary {name} at {width}x{height}, shared={shared}");
                    }
                    eprintln!("boundary {width}x{height}, shared={shared}, chained={chained}: {} captures and head exact", got.len());
                    drop(rust);
                    assert_eq!(probe.live_bytes(), 0);
                    assert_eq!(device_local_usage(&g), baseline);
                }
            }
        }
        d.destroy_command_pool(pool, None);
        d.destroy_device(None);
        g.instance.destroy_instance(None);
    }
}

/// The same file-only frozen head proof on CUDA launch and binary import. The
/// external oracle is read-only; no C++ module needs to run on the NVX device.
#[test]
#[ignore = "offscreen NVIDIA card, explicit model/frozen-head paths, and exclusive gpu.lock required"]
fn the_native_facade_matches_saved_heads_on_either_kernel_interface() {
    let _one = one_at_a_time();
    let model = std::env::var_os("NEURAL_FORGE_NATIVE_MODEL").map(PathBuf::from).expect("explicit model path");
    let heads = std::env::var_os("NEURAL_FORGE_NATIVE_HEADS").map(PathBuf::from).expect("explicit read-only frozen heads");
    let cache = rig_cache_path(true);
    std::fs::create_dir(&cache).expect("exclusive scratch cache");
    struct Cache(PathBuf);
    impl Drop for Cache {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cache = Cache(cache);
    let g = gpu_from_contract(true);
    let d = &g.device;
    // SAFETY: private rig handles and queues, completed submissions and explicit
    // recording reset precede each owner close and device teardown.
    unsafe {
        let kind = neural_forge_network::device_contract::device_launch(
            g._entry.static_fn().get_instance_proc_addr,
            g.instance.handle(),
            vk::API_VERSION_1_3,
            g.physical,
        )
        .unwrap();
        let pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(g.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .unwrap();
        let own_pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(g.compute).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .unwrap();
        let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
        let own = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(own_pool).command_buffer_count(1)).unwrap()[0];
        let queue = d.get_device_queue(g.family, 0);
        let own_queue = d.get_device_queue(g.compute, g.compute_index);
        for (w, h) in [(640, 360), (960, 540), (1280, 720), (1486, 836), (1708, 960), (1920, 1080), (2228, 1253), (2560, 1440), (3840, 2160)] {
            for shared in [false, true] {
                let _shared = SharedActivations::set(shared);
                for chain in [false, true] {
                    let expected =
                        std::fs::read(heads.join(format!("head-{w}x{h}-chain-{}.f32", u32::from(chain)))).expect("required frozen head is read, never created");
                    let before = device_local_usage(&g);
                    let mut net = open_network(&g, &model, chain);
                    let probe = net.memory_probe();
                    let f = net.build(w, h).unwrap();
                    let input = pattern(f.features_bytes);
                    assert_eq!(f.head_bytes as usize, expected.len());
                    for inline in [false, true] {
                        let actual = run_head(&g, queue, cmd, &f, &input, |cb| {
                            if inline {
                                net.record_graph_at(0, HOLD_SLOTS - 1, cb).unwrap()
                            } else {
                                d.cmd_execute_commands(cb, &[net.graph_commands()])
                            }
                        });
                        assert!(actual.as_chunks::<4>().0.iter().all(|v| f32::from_ne_bytes(*v).is_finite()));
                        assert!(
                            actual == expected,
                            "{kind:?} {w}x{h} shared={shared} chain={chain} inline={inline}: frozen head differs in {} bytes; first {:?}",
                            differing(&actual, &expected),
                            actual.iter().zip(&expected).position(|(a, b)| a != b)
                        );
                        d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
                    }
                    let actual = run_head(&g, own_queue, own, &f, &input, |cb| d.cmd_execute_commands(cb, &[net.graph_commands_own()]));
                    assert!(actual == expected, "{kind:?} own-family frozen head differs");
                    d.reset_command_buffer(own, vk::CommandBufferResetFlags::empty()).unwrap();
                    assert_eq!(net.chain_timeout_count(), 0);
                    drop(net);
                    assert_eq!(probe.live_bytes(), 0);
                    drop(probe);
                    assert_eq!(device_local_usage(&g), before, "zero added device-local heap after close");
                    eprintln!("frozen head {kind:?} {w}x{h} shared={shared} chain={chain}: inline/secondary/own exact, tracked=0 added_heap=0");
                }
            }
        }
        d.destroy_command_pool(own_pool, None);
        d.destroy_command_pool(pool, None);
        d.destroy_device(None);
        g.instance.destroy_instance(None);
    }
}
