use ash::{vk, Entry};
use neural_forge_protocol::finished_frame::{
    accept_consumer, connect_producer, header, listen_consumer, recv as wire_recv, send as wire_send, Config, End, Frame, Handshake, Hello, Image, Packet,
    Ready, Retire, Retired, Side, Sync as WireSync,
};
use rustix::event::{poll, PollFd, PollFlags, Timespec};
use rustix::net::{self, RecvAncillaryBuffer, RecvAncillaryMessage, SendAncillaryBuffer, SendAncillaryMessage};
use serde_json::{json, Value};
use std::error::Error;
use std::ffi::{CStr, CString};
use std::io::{IoSlice, IoSliceMut};
use std::mem::MaybeUninit;
use std::os::fd::{AsFd, AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, ExitCode};
use std::time::{Duration, Instant};

#[path = "finished_frame_probe/bridge_bench.rs"]
mod bridge_bench;
/// The picture the `pan` example draws.
#[path = "../../layer/examples/pan/picture.rs"]
mod picture;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const FRAMES: u64 = 300;
const TIMEOUT: Duration = Duration::from_secs(5);
const FORMATS: [vk::Format; 5] = [
    vk::Format::B8G8R8A8_UNORM,
    vk::Format::R8G8B8A8_UNORM,
    vk::Format::A2B10G10R10_UNORM_PACK32,
    vk::Format::A2R10G10B10_UNORM_PACK32,
    vk::Format::R16G16B16A16_SFLOAT,
];
fn require(ok: bool, why: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(why.into())
    }
}
fn number(v: &Value, key: &str) -> Result<u64> {
    v[key].as_u64().ok_or_else(|| format!("missing/invalid {key}").into())
}
fn text(v: &Value, key: &str) -> Result<String> {
    v[key].as_str().map(str::to_owned).ok_or_else(|| format!("missing/invalid {key}").into())
}
fn uuid(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn usage() {
    println!(
        "cargo xtask finished-frame-probe [--gpu INDEX|NAME [--sync timeline|binary]]\n  --self-test: CPU-only socket/FD, pattern and slot tests\n  --sink SOCKET [--gpu N] [--frames N] [--once] [--delay-ms N] [--die-holding N] [--save DIR]\n      [--stall-ms N] [--pan [--expect-model]]: the headless\n    consumer of the finished-frame sink (NEURAL_FORGE_SECOND_GPU_SINK); copies every frame to a\n    host buffer, signals its release from the same submit, answers RETIRE and writes PNGs with --save.\n    --once: exit after the producer's END (default: accept another producer).\n    --stall-ms: holds one frame that long every second. --pan: the frames are the layer's `pan` example's (its\n    default picture); each is compared with the picture pan drew, and those with the model's edit and those\n    without are counted apart. --expect-model (with --frames): fails when none of them carries an edit.\n--metrics CSV records source_present, copy-complete UNIX ns and viewer copy ms.\n  --bridge-tests [--card] [--review]: validated layer tests (card: bridge cases only); --review also runs checks or the card measurement matrix.\n  --bridge-bench BIN_DIR PAN OUTPUT.tsv: four same-card model/resolution runs with pan and this viewer.\nEach supported format/handle/sync tuple: 300 frames, 3 images, consumer-kill test.\nImages: optimal tiling, exclusive, TRANSFER_SRC|TRANSFER_DST, 64x48, dedicated allocations.\nDMA_BUF results concern this exact Vulkan tuple, not DRM-modifier/EGL interoperability."
    );
}
pub fn main(args: &[String]) -> ExitCode {
    // The dispatcher has not started threads or loaded Vulkan. Disable our implicit
    // layer before the first loader call, including in the supervisor process.
    unsafe {
        std::env::remove_var("NEURAL_FORGE_ENABLE");
    }
    let result = if args == ["--self-test"] {
        self_test()
    } else if args.iter().any(|s| s == "--help" || s == "-h") {
        usage();
        Ok(())
    } else {
        run(args)
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("FAIL finished-frame-probe: {e}");
            ExitCode::FAILURE
        }
    }
}
fn run(args: &[String]) -> Result<()> {
    if args.first().map(String::as_str) == Some("--bridge-tests") {
        return bridge_bench::tests(&args[1..]);
    }
    if args.first().map(String::as_str) == Some("--bridge-bench") {
        return bridge_bench::run(&args[1..]);
    }
    if args.first().map(String::as_str) == Some("--sink") {
        let (path, opts) = parse_sink_args(args)?;
        return run_sink(&path, &opts);
    }
    if args.first().map(String::as_str) == Some("--consumer") {
        require(args.len() == 2, "invalid consumer invocation")?;
        // Only this descriptor has CLOEXEC cleared by the spawning process.
        let socket = unsafe { OwnedFd::from_raw_fd(args[1].parse()?) };
        rustix::io::fcntl_setfd(&socket, rustix::io::FdFlags::CLOEXEC)?;
        return consumer(&socket);
    }
    if args.first().map(String::as_str) == Some("--case") {
        require(args.len() == 5, "invalid case invocation")?;
        return producer(&args[1], vk::Format::from_raw(args[2].parse()?), args[3] == "dma", args[4] == "timeline");
    }
    let selector = match args {
        [] => "0",
        [flag, gpu] if flag == "--gpu" => gpu,
        [flag, gpu, sync, kind] if flag == "--gpu" && sync == "--sync" && (kind == "timeline" || kind == "binary") => gpu,
        _ => return Err("usage: finished-frame-probe [--gpu INDEX|NAME [--sync timeline|binary]]".into()),
    };
    let only = args.get(3).map(String::as_str);
    let gpu = Gpu::new(selector)?;
    gpu.describe();
    let mut failures = 0;
    let sync = [gpu.semaphore_support(false), gpu.semaphore_support(true)];
    for (timeline, support) in [false, true].into_iter().zip(sync.iter()) {
        println!("CAP semaphore {}: {support}", mode(timeline));
    }
    let mut timings = [Vec::new(), Vec::new()];
    for format in FORMATS {
        for dma in [false, true] {
            let support = match gpu.image_support(format, dma) {
                Ok(support) => support,
                Err(error) => {
                    failures += 1;
                    println!("FAIL image capability {format:?}/{}: {error}", handle_name(dma));
                    continue;
                }
            };
            println!("CAP image {format:?} {}: {support}", handle_name(dma));
            for (i, timeline) in [false, true].into_iter().enumerate() {
                if only.is_some_and(|kind| (kind == "timeline") != timeline) {
                    continue;
                }
                let label = format!("{format:?}/{} / {}", handle_name(dma), mode(timeline));
                if support != "export=true import=true compatible=true" || sync[i] != "export=true import=true compatible=true" {
                    println!("SKIP {label}: image [{support}], semaphore [{}]", sync[i]);
                    continue;
                }
                let (a, b) = sockets()?;
                let mut child = spawn(
                    &[
                        "--case",
                        &gpu.device_uuid,
                        &format.as_raw().to_string(),
                        if dma { "dma" } else { "opaque" },
                        if timeline { "timeline" } else { "binary" },
                    ],
                    Some(&b),
                )?;
                drop(b);
                let result = (|| -> Result<()> {
                    // Case supervisor timeout also bounds Vulkan calls without a timeout API.
                    let report = recv_with_timeout(&a, Duration::from_secs(120))?;
                    require(report.1.is_empty(), "unexpected report descriptors")?;
                    require(report.0["ok"] == true, &format!("{}", report.0))?;
                    let samples = report.0["us"].as_array().ok_or("missing RTT samples")?;
                    require(samples.len() == FRAMES as usize, "incorrect completed frame count")?;
                    let mut values = Vec::new();
                    for sample in samples {
                        let value = sample.as_f64().ok_or("bad RTT sample")?;
                        require(value.is_finite() && value > 0.0, "invalid RTT sample")?;
                        values.push(value);
                    }
                    child.finish(Duration::from_secs(5))?;
                    timings[i].extend(values);
                    Ok(())
                })();
                match result {
                    Ok(()) => println!(
                        "PASS {label}: 300 frames, every pixel, 3 images; killed held consumer; held slot quarantined, 12 further GPU writes on other slots"
                    ),
                    Err(e) => {
                        failures += 1;
                        println!("FAIL {label}: {e}");
                    }
                }
            }
        }
    }
    for (i, timeline) in [false, true].into_iter().enumerate() {
        if timings[i].is_empty() {
            println!("SKIP RTT {}: no completed sharing cases", mode(timeline));
        } else {
            let (p50, p95) = percentiles(&mut timings[i]);
            println!(
                "PASS RTT {}: p50={p50:.1} us p95={p95:.1} us ({} round trips, CPU upload + GPU + IPC + every-pixel verification)",
                mode(timeline),
                timings[i].len()
            );
        }
    }
    require(failures == 0, &format!("{failures} sharing cases failed"))
}
fn mode(timeline: bool) -> &'static str {
    if timeline {
        "OPAQUE_FD timeline"
    } else {
        "SYNC_FD binary"
    }
}
fn handle_name(dma: bool) -> &'static str {
    if dma {
        "DMA_BUF"
    } else {
        "OPAQUE_FD"
    }
}
fn image_handle(dma: bool) -> vk::ExternalMemoryHandleTypeFlags {
    if dma {
        vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT
    } else {
        vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD
    }
}
fn semaphore_handle(timeline: bool) -> vk::ExternalSemaphoreHandleTypeFlags {
    if timeline {
        vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD
    } else {
        vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD
    }
}
fn percentiles(samples: &mut [f64]) -> (f64, f64) {
    quantiles(samples, 95)
}

/// The median and the `percent`th percentile of the samples, in the order they are given.
fn quantiles(samples: &mut [f64], percent: usize) -> (f64, f64) {
    samples.sort_by(f64::total_cmp);
    (samples[(samples.len() - 1) / 2], samples[(samples.len() * percent).div_ceil(100) - 1])
}

fn sockets() -> Result<(OwnedFd, OwnedFd)> {
    Ok(net::socketpair(net::AddressFamily::UNIX, net::SocketType::SEQPACKET, net::SocketFlags::CLOEXEC | net::SocketFlags::NONBLOCK, None)?)
}
fn ready(socket: &OwnedFd, events: PollFlags, timeout: Duration) -> Result<()> {
    let mut fds = [PollFd::new(socket, events)];
    let timeout = Timespec::try_from(timeout)?;
    require(poll(&mut fds, Some(&timeout))? > 0, "socket timeout")?;
    require(fds[0].revents().contains(events), "socket disconnected")
}
fn send(socket: &OwnedFd, value: Value, fds: &[OwnedFd]) -> Result<()> {
    let bytes = serde_json::to_vec(&value)?;
    let borrowed: Vec<_> = fds.iter().map(AsFd::as_fd).collect();
    let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(8))];
    let mut control = SendAncillaryBuffer::new(&mut space);
    require(fds.len() <= 8, "too many descriptors")?;
    if !fds.is_empty() {
        require(control.push(SendAncillaryMessage::ScmRights(&borrowed)), "ancillary capacity")?;
    }
    ready(socket, PollFlags::OUT, TIMEOUT)?;
    require(net::sendmsg(socket, &[IoSlice::new(&bytes)], &mut control, net::SendFlags::NOSIGNAL | net::SendFlags::DONTWAIT)? == bytes.len(), "short packet")
}
fn recv(socket: &OwnedFd) -> Result<(Value, Vec<OwnedFd>)> {
    recv_with_timeout(socket, TIMEOUT)
}
fn recv_with_timeout(socket: &OwnedFd, timeout: Duration) -> Result<(Value, Vec<OwnedFd>)> {
    ready(socket, PollFlags::IN, timeout)?;
    let mut bytes = [0u8; 16384];
    let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(8))];
    let mut control = RecvAncillaryBuffer::new(&mut space);
    let msg = net::recvmsg(socket, &mut [IoSliceMut::new(&mut bytes)], &mut control, net::RecvFlags::CMSG_CLOEXEC | net::RecvFlags::DONTWAIT)?;
    let mut fds = Vec::new();
    for ancillary in control.drain() {
        match ancillary {
            RecvAncillaryMessage::ScmRights(rights) => fds.extend(rights),
            _ => return Err("unexpected ancillary message".into()),
        }
    }
    require(!msg.flags.intersects(net::ReturnFlags::TRUNC | net::ReturnFlags::CTRUNC), "truncated packet/FDs")?;
    require(msg.bytes > 0, "peer closed")?;
    Ok((serde_json::from_slice(&bytes[..msg.bytes])?, fds))
}
struct Process(Child);
impl Process {
    fn finish(&mut self, timeout: Duration) -> Result<()> {
        let until = Instant::now() + timeout;
        loop {
            if let Some(status) = self.0.try_wait()? {
                return require(status.success(), &format!("child exited {status}"));
            }
            require(Instant::now() < until, "child exit timeout")?;
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    fn kill(&mut self) -> Result<()> {
        self.0.kill()?;
        let until = Instant::now() + TIMEOUT;
        while self.0.try_wait()?.is_none() {
            require(Instant::now() < until, "killed child reap timeout")?;
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok(())
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        if self.0.try_wait().ok().flatten().is_none() {
            let _ = self.0.kill();
            // No blocking Child::wait: even a killed driver task might be stuck.
            let until = Instant::now() + TIMEOUT;
            while self.0.try_wait().ok().flatten().is_none() && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}
fn spawn(args: &[&str], fd: Option<&OwnedFd>) -> Result<Process> {
    let mut command = Command::new(std::env::current_exe()?);
    command.arg("finished-frame-probe").args(args).env_remove("NEURAL_FORGE_ENABLE");
    if let Some(fd) = fd {
        let raw = fd.as_raw_fd();
        command.env("NEURAL_FORGE_PROBE_REPORT_FD", raw.to_string());
        // CLOEXEC is changed only in the forked child, never on the parent's descriptors.
        unsafe {
            command.pre_exec(move || {
                let borrowed = std::os::fd::BorrowedFd::borrow_raw(raw);
                rustix::io::fcntl_setfd(borrowed, rustix::io::FdFlags::empty())?;
                Ok(())
            });
        }
    }
    Ok(Process(command.spawn()?))
}

struct Gpu {
    _entry: Entry,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
    properties: vk::PhysicalDeviceProperties,
    memory: vk::PhysicalDeviceMemoryProperties,
    device_uuid: String,
    driver_uuid: String,
    driver: String,
    extensions: Vec<String>,
    timeline: bool,
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    fence: vk::Fence,
    images: Vec<vk::Image>,
    buffers: Vec<vk::Buffer>,
    allocations: Vec<vk::DeviceMemory>,
    semaphores: Vec<vk::Semaphore>,
    poisoned: bool,
}
impl Gpu {
    fn new(selector: &str) -> Result<Self> {
        unsafe {
            let entry = Entry::load()?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
            let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)?;
            let devices = instance.enumerate_physical_devices()?;
            let mut matches = Vec::new();
            for (index, physical) in devices.into_iter().enumerate() {
                let mut ids = vk::PhysicalDeviceIDProperties::default();
                let mut driver = vk::PhysicalDeviceDriverProperties::default();
                let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut ids).push_next(&mut driver);
                instance.get_physical_device_properties2(physical, &mut props);
                let properties = props.properties;
                let name = CStr::from_ptr(properties.device_name.as_ptr()).to_string_lossy();
                let selected = if let Ok(wanted) = selector.parse::<usize>() {
                    index == wanted
                } else {
                    uuid(&ids.device_uuid) == selector || name.to_lowercase().contains(&selector.to_lowercase())
                };
                if selected {
                    matches.push((
                        physical,
                        properties,
                        uuid(&ids.device_uuid),
                        uuid(&ids.driver_uuid),
                        format!(
                            "{} / {}",
                            CStr::from_ptr(driver.driver_name.as_ptr()).to_string_lossy(),
                            CStr::from_ptr(driver.driver_info.as_ptr()).to_string_lossy()
                        ),
                    ));
                }
            }
            require(matches.len() == 1, "--gpu must match exactly one device (index, name substring, or UUID)")?;
            let (physical, properties, device_uuid, driver_uuid, driver) = matches.remove(0);
            require(properties.api_version >= vk::API_VERSION_1_2, "Vulkan 1.2 required")?;
            let extensions: Vec<String> = instance
                .enumerate_device_extension_properties(physical)?
                .iter()
                .map(|p| CStr::from_ptr(p.extension_name.as_ptr()).to_string_lossy().into_owned())
                .collect();
            let names: Vec<CString> = [ash::khr::external_memory_fd::NAME, ash::ext::external_memory_dma_buf::NAME, ash::khr::external_semaphore_fd::NAME]
                .iter()
                .filter(|name| extensions.iter().any(|e| e.as_bytes() == name.to_bytes()))
                .map(|n| CString::from(*n))
                .collect();
            let name_ptrs: Vec<_> = names.iter().map(|n| n.as_ptr()).collect();
            let family = instance
                .get_physical_device_queue_family_properties(physical)
                .iter()
                .position(|q| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .ok_or("no graphics/transfer queue")? as u32;
            let mut timeline_features = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
            let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut timeline_features);
            instance.get_physical_device_features2(physical, &mut features);
            let timeline = timeline_features.timeline_semaphore != 0;
            let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&[1.0])];
            let device = instance.create_device(
                physical,
                &vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&name_ptrs).push_next(&mut timeline_features),
                None,
            )?;
            let queue = device.get_device_queue(family, 0);
            let pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let command = device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )?[0];
            let fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let memory = instance.get_physical_device_memory_properties(physical);
            Ok(Self {
                _entry: entry,
                instance,
                physical,
                device,
                queue,
                family,
                properties,
                memory,
                device_uuid,
                driver_uuid,
                driver,
                extensions,
                timeline,
                pool,
                command,
                fence,
                images: vec![],
                buffers: vec![],
                allocations: vec![],
                semaphores: vec![],
                poisoned: false,
            })
        }
    }
    fn describe(&self) {
        let name = unsafe { CStr::from_ptr(self.properties.device_name.as_ptr()) }.to_string_lossy();
        println!(
            "GPU {name}; driver {} (raw 0x{:08x}); deviceUUID={}; driverUUID={}",
            self.driver, self.properties.driver_version, self.device_uuid, self.driver_uuid
        );
    }
    fn has(&self, name: &CStr) -> bool {
        self.extensions.iter().any(|e| e.as_bytes() == name.to_bytes())
    }
    fn image_support(&self, format: vk::Format, dma: bool) -> Result<String> {
        if !self.has(ash::khr::external_memory_fd::NAME) {
            return Ok("missing VK_KHR_external_memory_fd".into());
        }
        if dma && !self.has(ash::ext::external_memory_dma_buf::NAME) {
            return Ok("missing VK_EXT_external_memory_dma_buf".into());
        }
        let handle = image_handle(dma);
        let mut external = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(handle);
        let query = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(format)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(image_usage())
            .push_next(&mut external);
        let mut external_properties = vk::ExternalImageFormatProperties::default();
        let mut properties = vk::ImageFormatProperties2::default().push_next(&mut external_properties);
        match unsafe { self.instance.get_physical_device_image_format_properties2(self.physical, &query, &mut properties) } {
            Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => Ok("format/handle tuple unsupported".into()),
            Err(e) => Err(e.into()),
            Ok(()) => {
                let p = properties.image_format_properties;
                if p.max_extent.width < WIDTH || p.max_extent.height < HEIGHT || !p.sample_counts.contains(vk::SampleCountFlags::TYPE_1) {
                    return Ok("extent/sample count unsupported".into());
                }
                let e = external_properties.external_memory_properties;
                Ok(format!(
                    "export={} import={} compatible={}",
                    e.external_memory_features.contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE),
                    e.external_memory_features.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE),
                    e.compatible_handle_types.contains(handle)
                ))
            }
        }
    }
    fn semaphore_support(&self, timeline: bool) -> String {
        if !self.has(ash::khr::external_semaphore_fd::NAME) {
            return "missing VK_KHR_external_semaphore_fd".into();
        }
        if timeline && !self.timeline {
            return "timelineSemaphore feature absent".into();
        }
        let handle = semaphore_handle(timeline);
        let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(if timeline { vk::SemaphoreType::TIMELINE } else { vk::SemaphoreType::BINARY });
        let query = vk::PhysicalDeviceExternalSemaphoreInfo::default().handle_type(handle).push_next(&mut kind);
        let mut properties = vk::ExternalSemaphoreProperties::default();
        unsafe {
            self.instance.get_physical_device_external_semaphore_properties(self.physical, &query, &mut properties);
        }
        format!(
            "export={} import={} compatible={}",
            properties.external_semaphore_features.contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE),
            properties.external_semaphore_features.contains(vk::ExternalSemaphoreFeatureFlags::IMPORTABLE),
            properties.compatible_handle_types.contains(handle)
        )
    }
    fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Result<u32> {
        (0..self.memory.memory_type_count)
            .find(|i| bits & (1 << i) != 0 && self.memory.memory_types[*i as usize].property_flags.contains(flags))
            .ok_or_else(|| format!("no memory type for {flags:?}").into())
    }
    fn image(&mut self, format: vk::Format, dma: bool, import: Option<(OwnedFd, u64, u32)>) -> Result<(vk::Image, vk::DeviceMemory, u64, u32)> {
        unsafe {
            let handle = image_handle(dma);
            let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(handle);
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width: WIDTH, height: HEIGHT, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(image_usage())
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .push_next(&mut external);
            let image = self.device.create_image(&info, None)?;
            self.images.push(image);
            let requirements = self.device.get_image_memory_requirements(image);
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
            let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(handle);
            let mut import_info = vk::ImportMemoryFdInfoKHR::default();
            let mut allocation = vk::MemoryAllocateInfo::default().push_next(&mut dedicated);
            let (size, memory_type) = if let Some((ref fd, size, index)) = import {
                require(index < self.memory.memory_type_count && requirements.memory_type_bits & (1 << index) != 0, "import memory type incompatible")?;
                require(size >= requirements.size, "import allocation too small")?;
                if dma {
                    let loader = ash::khr::external_memory_fd::Device::new(&self.instance, &self.device);
                    let mut props = vk::MemoryFdPropertiesKHR::default();
                    loader.get_memory_fd_properties(handle, fd.as_raw_fd(), &mut props)?;
                    require(props.memory_type_bits & (1 << index) != 0, "DMA_BUF memory type incompatible")?;
                }
                import_info = import_info.handle_type(handle).fd(fd.as_raw_fd());
                allocation = allocation.push_next(&mut import_info);
                (size, index)
            } else {
                allocation = allocation.push_next(&mut export);
                (requirements.size, self.memory_type(requirements.memory_type_bits, vk::MemoryPropertyFlags::empty())?)
            };
            allocation = allocation.allocation_size(size).memory_type_index(memory_type);
            let memory = self.device.allocate_memory(&allocation, None)?;
            if let Some((fd, _, _)) = import {
                let _ = fd.into_raw_fd();
            } // Vulkan owns the FD only after success.
            self.allocations.push(memory);
            self.device.bind_image_memory(image, memory, 0)?;
            Ok((image, memory, size, memory_type))
        }
    }
    fn buffer(&mut self, length: usize) -> Result<Buffer> {
        unsafe {
            let buffer = self.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(length as u64)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?;
            self.buffers.push(buffer);
            let requirements = self.device.get_buffer_memory_requirements(buffer);
            let index = self.memory_type(requirements.memory_type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
            let memory = self.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(requirements.size).memory_type_index(index), None)?;
            self.allocations.push(memory);
            self.device.bind_buffer_memory(buffer, memory, 0)?;
            Ok(Buffer { buffer, memory, length })
        }
    }
    fn write(&self, buffer: &Buffer, bytes: &[u8]) -> Result<()> {
        require(bytes.len() == buffer.length, "upload size mismatch")?;
        unsafe {
            let address = self.device.map_memory(buffer.memory, 0, buffer.length as u64, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), address.cast(), bytes.len());
            self.device.unmap_memory(buffer.memory);
        }
        Ok(())
    }
    fn verify(&self, buffer: &Buffer, expected: &[u8]) -> Result<()> {
        unsafe {
            let address = self.device.map_memory(buffer.memory, 0, buffer.length as u64, vk::MemoryMapFlags::empty())?;
            let actual = std::slice::from_raw_parts(address.cast::<u8>(), buffer.length);
            let mismatch = actual.iter().zip(expected).position(|(a, b)| a != b);
            self.device.unmap_memory(buffer.memory);
            if let Some(offset) = mismatch {
                return Err(format!("pixel data mismatch at byte {offset}").into());
            }
        }
        Ok(())
    }
    fn semaphore(&mut self, timeline: bool, export: bool) -> Result<vk::Semaphore> {
        let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(if timeline { vk::SemaphoreType::TIMELINE } else { vk::SemaphoreType::BINARY });
        let mut external = vk::ExportSemaphoreCreateInfo::default().handle_types(semaphore_handle(timeline));
        let mut info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        if export {
            info = info.push_next(&mut external);
        }
        let semaphore = unsafe { self.device.create_semaphore(&info, None)? };
        self.semaphores.push(semaphore);
        Ok(semaphore)
    }
    fn export_semaphore(&self, semaphore: vk::Semaphore, timeline: bool) -> Result<Option<OwnedFd>> {
        let loader = ash::khr::external_semaphore_fd::Device::new(&self.instance, &self.device);
        let raw = unsafe { loader.get_semaphore_fd(&vk::SemaphoreGetFdInfoKHR::default().semaphore(semaphore).handle_type(semaphore_handle(timeline)))? };
        if raw == -1 {
            require(!timeline, "invalid opaque semaphore FD")?;
            Ok(None)
        } else {
            require(raw >= 0, "invalid semaphore FD")?;
            Ok(Some(unsafe { OwnedFd::from_raw_fd(raw) }))
        }
    }
    fn import_semaphore(&self, semaphore: vk::Semaphore, timeline: bool, fd: Option<OwnedFd>) -> Result<()> {
        require(!timeline || fd.is_some(), "timeline requires an FD")?;
        let loader = ash::khr::external_semaphore_fd::Device::new(&self.instance, &self.device);
        let raw = fd.as_ref().map_or(-1, AsRawFd::as_raw_fd);
        unsafe {
            loader.import_semaphore_fd(
                &vk::ImportSemaphoreFdInfoKHR::default()
                    .semaphore(semaphore)
                    .handle_type(semaphore_handle(timeline))
                    .flags(if timeline { vk::SemaphoreImportFlags::empty() } else { vk::SemaphoreImportFlags::TEMPORARY })
                    .fd(raw),
            )?;
        }
        if let Some(fd) = fd {
            let _ = fd.into_raw_fd();
        }
        Ok(())
    }
    fn begin(&self) -> Result<()> {
        unsafe {
            self.device.reset_command_buffer(self.command, vk::CommandBufferResetFlags::empty())?;
            self.device.begin_command_buffer(self.command, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
        }
        Ok(())
    }
    fn barrier(&self, image: vk::Image, old: vk::ImageLayout, src: u32, dst: u32, src_access: vk::AccessFlags, dst_access: vk::AccessFlags) {
        let barrier = vk::ImageMemoryBarrier::default()
            .image(image)
            .old_layout(old)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(src)
            .dst_queue_family_index(dst)
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)
            .subresource_range(range());
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.command,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        }
    }
    fn acquire(&self, image: vk::Image, fresh: bool, write: bool) {
        self.barrier(
            image,
            if fresh { vk::ImageLayout::UNDEFINED } else { vk::ImageLayout::GENERAL },
            if fresh { vk::QUEUE_FAMILY_IGNORED } else { vk::QUEUE_FAMILY_EXTERNAL },
            if fresh { vk::QUEUE_FAMILY_IGNORED } else { self.family },
            vk::AccessFlags::empty(),
            if write { vk::AccessFlags::TRANSFER_WRITE } else { vk::AccessFlags::TRANSFER_READ },
        );
    }
    fn release(&self, image: vk::Image, write: bool) {
        self.barrier(
            image,
            vk::ImageLayout::GENERAL,
            self.family,
            vk::QUEUE_FAMILY_EXTERNAL,
            if write { vk::AccessFlags::TRANSFER_WRITE } else { vk::AccessFlags::TRANSFER_READ },
            vk::AccessFlags::empty(),
        );
    }
    fn copy(&self, image: vk::Image, buffer: &Buffer, upload: bool, extent: vk::Extent2D) {
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
            .image_extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 });
        unsafe {
            if upload {
                self.device.cmd_copy_buffer_to_image(self.command, buffer.buffer, image, vk::ImageLayout::GENERAL, &[region]);
            } else {
                self.device.cmd_copy_image_to_buffer(self.command, image, vk::ImageLayout::GENERAL, buffer.buffer, &[region]);
                let barrier = vk::BufferMemoryBarrier::default()
                    .buffer(buffer.buffer)
                    .size(vk::WHOLE_SIZE)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                self.device.cmd_pipeline_barrier(
                    self.command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[barrier],
                    &[],
                );
            }
        }
    }
    fn submit(&mut self, wait: Option<(vk::Semaphore, u64)>, signal: Option<(vk::Semaphore, u64)>, timeline: bool) -> Result<()> {
        unsafe {
            self.device.end_command_buffer(self.command)?;
            self.device.reset_fences(&[self.fence])?;
            let waits: Vec<_> = wait.iter().map(|s| s.0).collect();
            let signals: Vec<_> = signal.iter().map(|s| s.0).collect();
            let wait_values: Vec<_> = wait.iter().map(|s| s.1).collect();
            let signal_values: Vec<_> = signal.iter().map(|s| s.1).collect();
            let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let commands = [self.command];
            let mut values = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_values).signal_semaphore_values(&signal_values);
            let mut submit = vk::SubmitInfo::default()
                .command_buffers(&commands)
                .wait_semaphores(&waits)
                .wait_dst_stage_mask(&stages[..waits.len()])
                .signal_semaphores(&signals);
            if timeline {
                submit = submit.push_next(&mut values);
            }
            // If any operation fails after submission, do not destroy in-use objects.
            // The case process exits; its supervisor bounds any driver teardown stall.
            self.poisoned = true;
            self.device.queue_submit(self.queue, &[submit], self.fence)?;
        }
        Ok(())
    }
    fn finish(&mut self) -> Result<()> {
        unsafe {
            self.device.wait_for_fences(&[self.fence], true, TIMEOUT.as_nanos() as u64)?;
        }
        self.poisoned = false;
        Ok(())
    }
    /// Imports one of the producer's images exactly as CONFIG and IMAGE describe it. The descriptor
    /// passes to Vulkan only when the allocation succeeds; before that it is ours and closes on any
    /// failure.
    fn import_image(&self, image_packet: &Image, config: &Config, fd: OwnedFd) -> Result<(vk::Image, vk::DeviceMemory)> {
        unsafe {
            let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::from_raw(config.format))
                .extent(vk::Extent3D { width: config.width, height: config.height, depth: config.depth })
                .mip_levels(config.mip_levels)
                .array_layers(config.array_layers)
                .samples(vk::SampleCountFlags::from_raw(config.samples))
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::from_raw(config.usage))
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .flags(vk::ImageCreateFlags::from_raw(config.flags))
                .push_next(&mut external);
            let image = self.device.create_image(&info, None)?;
            let memory = match self.import_memory(image, image_packet, config, fd) {
                Ok(memory) => memory,
                Err(e) => {
                    self.device.destroy_image(image, None);
                    return Err(e);
                }
            };
            Ok((image, memory))
        }
    }

    fn import_memory(&self, image: vk::Image, image_packet: &Image, config: &Config, fd: OwnedFd) -> Result<vk::DeviceMemory> {
        unsafe {
            let requirements = self.device.get_image_memory_requirements(image);
            require(config.dedicated && config.bind_offset == 0, "CONFIG's images are not dedicated allocations bound at zero")?;
            let index = image_packet.memory_type_index;
            require(
                index < self.memory.memory_type_count && requirements.memory_type_bits & (1 << index) != 0,
                &format!("IMAGE's memory type {index} does not fit this device"),
            )?;
            require(
                image_packet.allocation_size >= requirements.size,
                &format!("IMAGE's allocation {} is below the {} the image needs", image_packet.allocation_size, requirements.size),
            )?;
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
            let mut import = vk::ImportMemoryFdInfoKHR::default().handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD).fd(fd.as_raw_fd());
            let allocation = vk::MemoryAllocateInfo::default()
                .allocation_size(image_packet.allocation_size)
                .memory_type_index(index)
                .push_next(&mut dedicated)
                .push_next(&mut import);
            let memory = self.device.allocate_memory(&allocation, None)?;
            let _ = fd.into_raw_fd(); // Vulkan owns the descriptor only from here on.
            if let Err(e) = self.device.bind_image_memory(image, memory, config.bind_offset) {
                self.device.free_memory(memory, None);
                return Err(e.into());
            }
            Ok(memory)
        }
    }

    /// Reads a host-visible buffer back, byte for byte.
    fn read(&self, buffer: &Buffer) -> Result<Vec<u8>> {
        unsafe {
            let address = self.device.map_memory(buffer.memory, 0, buffer.length as u64, vk::MemoryMapFlags::empty())?;
            let bytes = std::slice::from_raw_parts(address.cast::<u8>(), buffer.length).to_vec();
            self.device.unmap_memory(buffer.memory);
            Ok(bytes)
        }
    }

    fn wait_timeline(&self, semaphore: vk::Semaphore, value: u64) -> Result<()> {
        unsafe {
            self.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[semaphore]).values(&[value]), TIMEOUT.as_nanos() as u64)?;
        }
        Ok(())
    }
}
impl Drop for Gpu {
    fn drop(&mut self) {
        if self.poisoned {
            return;
        }
        unsafe {
            // All submits were fence-completed. No unbounded device_wait_idle.
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_fence(self.fence, None);
            for s in &self.semaphores {
                self.device.destroy_semaphore(*s, None);
            }
            for b in &self.buffers {
                self.device.destroy_buffer(*b, None);
            }
            for i in &self.images {
                self.device.destroy_image(*i, None);
            }
            for m in &self.allocations {
                self.device.free_memory(*m, None);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
struct Buffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    length: usize,
}
fn probe_extent() -> vk::Extent2D {
    vk::Extent2D { width: WIDTH, height: HEIGHT }
}
fn range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)
}
fn image_usage() -> vk::ImageUsageFlags {
    vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST
}
fn pattern(format: vk::Format, frame: u64) -> Vec<u8> {
    let mut bytes = Vec::new();
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let word = (frame as u32).wrapping_mul(0x9e3779b9) ^ x.wrapping_mul(0x01030507) ^ y.wrapping_mul(0x0b0d1113);
            if format == vk::Format::R16G16B16A16_SFLOAT {
                for shift in [0, 7, 14, 21] {
                    bytes.extend_from_slice(&(0x3800u16 | ((word >> shift) as u16 & 0x3ff)).to_le_bytes());
                }
            } else {
                bytes.extend_from_slice(&word.to_le_bytes());
            }
        }
    }
    bytes
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Slot {
    Free,
    Held,
    Quarantined,
}
struct Slots {
    states: [Slot; 3],
    writes: [u64; 3],
}
impl Slots {
    fn new() -> Self {
        Self { states: [Slot::Free; 3], writes: [0; 3] }
    }
    fn claim(&mut self, preferred: usize) -> Result<usize> {
        let slot = (0..3).map(|n| (preferred + n) % 3).find(|i| self.states[*i] == Slot::Free).ok_or("no free slot")?;
        self.states[slot] = Slot::Held;
        self.writes[slot] += 1;
        Ok(slot)
    }
    fn release(&mut self, slot: usize) -> Result<()> {
        require(self.states.get(slot) == Some(&Slot::Held), "release of non-held slot")?;
        self.states[slot] = Slot::Free;
        Ok(())
    }
    fn disconnect(&mut self) {
        for state in &mut self.states {
            if *state == Slot::Held {
                *state = Slot::Quarantined;
            }
        }
    }
}
fn producer(selector: &str, format: vk::Format, dma: bool, timeline: bool) -> Result<()> {
    let report_raw: i32 = std::env::var("NEURAL_FORGE_PROBE_REPORT_FD")?.parse()?;
    let report = unsafe { OwnedFd::from_raw_fd(report_raw) };
    rustix::io::fcntl_setfd(&report, rustix::io::FdFlags::CLOEXEC)?;
    let mut gpu = Gpu::new(selector)?;
    require(FORMATS.contains(&format), "unsupported probe format")?;
    require(gpu.image_support(format, dma)? == "export=true import=true compatible=true", "producer image capability changed")?;
    require(gpu.semaphore_support(timeline) == "export=true import=true compatible=true", "producer semaphore capability changed")?;
    let (socket, remote) = sockets()?;
    let mut child = spawn(&["--consumer", &remote.as_raw_fd().to_string()], Some(&remote))?;
    drop(remote);
    send(&socket, json!({"gpu":gpu.device_uuid,"driver":gpu.driver_uuid,"format":format.as_raw(),"dma":dma,"timeline":timeline}), &[])?;
    let mut images = Vec::new();
    let memory_fd = ash::khr::external_memory_fd::Device::new(&gpu.instance, &gpu.device);
    for _ in 0..3 {
        let (image, memory, size, index) = gpu.image(format, dma, None)?;
        let raw = unsafe { memory_fd.get_memory_fd(&vk::MemoryGetFdInfoKHR::default().memory(memory).handle_type(image_handle(dma)))? };
        require(raw >= 0, "invalid exported image FD")?;
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        send(&socket, json!({"size":size,"index":index}), &[fd])?;
        images.push(image);
    }
    let ready_sem = gpu.semaphore(timeline, true)?;
    let release_sem = gpu.semaphore(timeline, timeline)?;
    if timeline {
        send(
            &socket,
            json!({"timelines":true}),
            &[gpu.export_semaphore(ready_sem, true)?.ok_or("no ready FD")?, gpu.export_semaphore(release_sem, true)?.ok_or("no release FD")?],
        )?;
    }
    let (ack, fds) = recv(&socket)?;
    require(ack["imported"] == true && fds.is_empty(), "consumer did not import resources")?;
    let buffer = gpu.buffer(pattern(format, 0).len())?;
    let mut slots = Slots::new();
    let mut fresh = [true; 3];
    let mut samples = Vec::new();
    for frame in 0..=FRAMES {
        let start = Instant::now();
        let slot = slots.claim(frame as usize % 3)?;
        gpu.write(&buffer, &pattern(format, frame))?;
        gpu.begin()?;
        if fresh[slot] {
            gpu.acquire(images[slot], true, true);
            fresh[slot] = false;
        } else {
            gpu.barrier(
                images[slot],
                vk::ImageLayout::GENERAL,
                vk::QUEUE_FAMILY_IGNORED,
                vk::QUEUE_FAMILY_IGNORED,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                vk::AccessFlags::TRANSFER_WRITE,
            );
        }
        gpu.copy(images[slot], &buffer, true, probe_extent());
        gpu.release(images[slot], true);
        gpu.submit(None, Some((ready_sem, frame + 1)), timeline)?;
        let fds: Vec<_> = if timeline { vec![] } else { gpu.export_semaphore(ready_sem, false)?.into_iter().collect() };
        send(&socket, json!({"frame":frame,"slot":slot,"hold":frame == FRAMES,"sync_fd":!fds.is_empty()}), &fds)?;
        gpu.finish()?;
        let (response, mut fds) = recv(&socket)?;
        require(number(&response, "frame")? == frame && number(&response, "slot")? == slot as u64, "mismatched release frame/slot")?;
        if frame == FRAMES {
            require(response["held"] == true && fds.is_empty(), "consumer did not hold acquired image")?;
            child.kill()?;
            slots.disconnect();
            let count = slots.writes[slot];
            let kill_start = Instant::now();
            for step in 0..12 {
                let other = slots.claim(step % 3)?;
                require(other != slot, "reused killed consumer's image")?;
                let expected = pattern(format, FRAMES + 1 + step as u64);
                gpu.write(&buffer, &expected)?;
                gpu.begin()?;
                gpu.barrier(
                    images[other],
                    vk::ImageLayout::GENERAL,
                    vk::QUEUE_FAMILY_IGNORED,
                    vk::QUEUE_FAMILY_IGNORED,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::TRANSFER_WRITE,
                );
                gpu.copy(images[other], &buffer, true, probe_extent());
                gpu.barrier(
                    images[other],
                    vk::ImageLayout::GENERAL,
                    vk::QUEUE_FAMILY_IGNORED,
                    vk::QUEUE_FAMILY_IGNORED,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                );
                gpu.copy(images[other], &buffer, false, probe_extent());
                gpu.submit(None, None, false)?;
                gpu.finish()?;
                gpu.verify(&buffer, &expected)?;
                slots.release(other)?;
            }
            require(slots.writes[slot] == count && slots.states[slot] == Slot::Quarantined, "held image overwritten")?;
            println!(
                "PASS consumer-kill {format:?}/{} / {}: slot {slot} quarantined, writes unchanged ({count}), other slots completed in {:.2} ms",
                handle_name(dma),
                mode(timeline),
                kill_start.elapsed().as_secs_f64() * 1000.0
            );
        } else {
            require(response["released"] == true, "consumer did not release image")?;
            if timeline {
                require(fds.is_empty(), "timeline release carried unexpected FD")?;
                gpu.wait_timeline(release_sem, frame + 1)?;
            } else {
                let has_fd = response["sync_fd"].as_bool().ok_or("missing release FD marker")?;
                require(fds.len() == usize::from(has_fd), "release FD count mismatch")?;
                gpu.import_semaphore(release_sem, false, fds.pop())?;
            }
            // Acquire ownership and consume release synchronization before making slot free.
            gpu.begin()?;
            gpu.acquire(images[slot], false, true);
            gpu.submit(Some((release_sem, frame + 1)), None, timeline)?;
            gpu.finish()?;
            slots.release(slot)?;
            samples.push(start.elapsed().as_secs_f64() * 1e6);
        }
    }
    let (p50, p95) = percentiles(&mut samples);
    println!("PASS case RTT {format:?}/{} / {}: p50={p50:.1} us p95={p95:.1} us", handle_name(dma), mode(timeline));
    send(&report, json!({"ok":true,"us":samples}), &[])
}
fn consumer(socket: &OwnedFd) -> Result<()> {
    let (config, fds) = recv(socket)?;
    require(fds.is_empty(), "config has unexpected descriptors")?;
    let mut gpu = Gpu::new(&text(&config, "gpu")?)?;
    require(gpu.driver_uuid == text(&config, "driver")?, "driverUUID mismatch")?;
    let format = vk::Format::from_raw(config["format"].as_i64().ok_or("missing format")?.try_into()?);
    require(FORMATS.contains(&format), "unknown format")?;
    let dma = config["dma"].as_bool().ok_or("missing memory handle")?;
    let timeline = config["timeline"].as_bool().ok_or("missing semaphore mode")?;
    require(gpu.image_support(format, dma)? == "export=true import=true compatible=true", "consumer image capability absent")?;
    require(gpu.semaphore_support(timeline) == "export=true import=true compatible=true", "consumer semaphore capability absent")?;
    let mut images = Vec::new();
    for _ in 0..3 {
        let (metadata, mut fds) = recv(socket)?;
        require(fds.len() == 1, "image FD count mismatch")?;
        let (image, _, _, _) =
            gpu.image(format, dma, Some((fds.pop().ok_or("missing memory FD")?, number(&metadata, "size")?, number(&metadata, "index")?.try_into()?)))?;
        images.push(image);
    }
    let ready_sem = gpu.semaphore(timeline, false)?;
    let release_sem = gpu.semaphore(timeline, !timeline)?;
    if timeline {
        let (metadata, mut fds) = recv(socket)?;
        require(metadata["timelines"] == true && fds.len() == 2, "timeline FD count mismatch")?;
        let release_fd = fds.pop().ok_or("missing release FD")?;
        gpu.import_semaphore(ready_sem, true, fds.pop())?;
        gpu.import_semaphore(release_sem, true, Some(release_fd))?;
    }
    let buffer = gpu.buffer(pattern(format, 0).len())?;
    send(socket, json!({"imported":true}), &[])?;
    for expected_frame in 0..=FRAMES {
        let (message, mut fds) = recv(socket)?;
        let frame = number(&message, "frame")?;
        require(frame == expected_frame, "frame sequence mismatch")?;
        let slot: usize = number(&message, "slot")?.try_into()?;
        require(slot < 3, "invalid image slot")?;
        let hold = message["hold"].as_bool().ok_or("missing hold flag")?;
        require(hold == (frame == FRAMES), "invalid hold frame")?;
        if timeline {
            require(fds.is_empty(), "timeline frame carried FD")?;
            // Never queue an unbounded wait for an untrusted/failed producer.
            gpu.wait_timeline(ready_sem, frame + 1)?;
        } else {
            let has_fd = message["sync_fd"].as_bool().ok_or("missing acquire FD marker")?;
            require(fds.len() == usize::from(has_fd), "acquire FD count mismatch")?;
            gpu.import_semaphore(ready_sem, false, fds.pop())?;
        }
        gpu.begin()?;
        gpu.acquire(images[slot], false, false);
        gpu.copy(images[slot], &buffer, false, probe_extent());
        if !hold {
            gpu.release(images[slot], false);
        }
        gpu.submit(Some((ready_sem, frame + 1)), if hold { None } else { Some((release_sem, frame + 1)) }, timeline)?;
        let fds: Vec<_> = if timeline || hold { vec![] } else { gpu.export_semaphore(release_sem, false)?.into_iter().collect() };
        gpu.finish()?;
        gpu.verify(&buffer, &pattern(format, frame))?;
        send(socket, json!({"frame":frame,"slot":slot,"held":hold,"released":!hold,"sync_fd":!fds.is_empty()}), &fds)?;
        if hold {
            // Tell the producer only after GPU acquisition, readback and every-pixel check.
            // No release barrier or release signal exists for this image.
            let _ = recv(socket)?;
            return Err("held consumer was not killed".into());
        }
    }
    Err("consumer unexpectedly finished".into())
}
// ------------------------------ --sink: the headless consumer ------------------------------

/// v1's two image formats, as HELLO lists them (B8G8R8A8_UNORM and R8G8B8A8_UNORM); SRGB_NONLINEAR
/// is the only colour space v1 carries.
const SINK_FORMATS: [i32; 2] = [44, 37];
const FORMAT_BGRA: i32 = 44;
/// How long the consumer waits for one packet before it looks at the clock and prints its line.
const SINK_TICK: Duration = Duration::from_millis(100);

#[derive(Default)]
struct SinkOptions {
    /// `--gpu`: only this device may take the producer's frames.
    selector: Option<String>,
    /// `--frames`: END after this many frames (0 imposes no frame budget).
    frames: u64,
    /// `--once`: finish the run when this producer sends END, rather than accepting another.
    once: bool,
    delay: Duration,
    /// `--die-holding`: exit without cleanup while holding this frame's sequence.
    die_holding: u64,
    save: Option<std::path::PathBuf>,
    /// `--stall-ms`: a frame held this long once a second, as a viewer that does other work in between holds it.
    stall: Duration,
    /// `--pan`: the frames are the `pan` example's, so an edit can be told from its picture.
    pan: bool,
    /// `--expect-model`: no edited frame among `frames` is a failure.
    expect_model: bool,
    /// The self-test's consumer: no Vulkan at all, the descriptors are kept instead of imported.
    cpu: bool,
    metrics: Option<std::path::PathBuf>,
}

fn parse_sink_args(args: &[String]) -> Result<(String, SinkOptions)> {
    let mut opts = SinkOptions::default();
    let mut path = None;
    let mut i = 0;
    let value = |name: &str, i: &mut usize| -> Result<String> {
        let v = args.get(*i + 1).cloned().ok_or_else(|| Box::<dyn Error>::from(format!("{name} needs a value")))?;
        *i += 2;
        Ok(v)
    };
    while i < args.len() {
        match args[i].as_str() {
            "--sink" => path = Some(value("--sink", &mut i)?),
            "--gpu" => opts.selector = Some(value("--gpu", &mut i)?),
            "--metrics" => opts.metrics = Some(value("--metrics", &mut i)?.into()),
            "--frames" => opts.frames = value("--frames", &mut i)?.parse()?,
            "--delay-ms" => opts.delay = Duration::from_millis(value("--delay-ms", &mut i)?.parse()?),
            "--die-holding" => opts.die_holding = value("--die-holding", &mut i)?.parse()?,
            "--save" => opts.save = Some(std::path::PathBuf::from(value("--save", &mut i)?)),
            "--stall-ms" => opts.stall = Duration::from_millis(value("--stall-ms", &mut i)?.parse()?),
            "--once" => {
                opts.once = true;
                i += 1;
            }
            "--pan" => {
                opts.pan = true;
                i += 1;
            }
            "--expect-model" => {
                opts.expect_model = true;
                i += 1;
            }
            other => return Err(format!("unknown option {other} for --sink").into()),
        }
    }
    require(!opts.expect_model || (opts.pan && opts.frames != 0), "--expect-model needs --pan and --frames")?;
    Ok((
        path.ok_or(
            "usage: --sink SOCKET [--gpu N] [--frames N] [--once] [--delay-ms N] [--die-holding N] [--save DIR] [--stall-ms N] [--pan [--expect-model]]",
        )?,
        opts,
    ))
}

/// One second of frames, for the line and for the summary.
#[derive(Default)]
struct Sample {
    received: u64,
    skipped: u64,
    latencies: Vec<f64>,
}

struct Stats {
    metrics: Option<std::fs::File>,
    total: Sample,
    second: Sample,
    window: Instant,
    last_source: Option<u64>,
    saved: u64,
    last_save: Option<Instant>,
    last_stall: Option<Instant>,
    /// With `--pan`.
    edits: Option<Edits>,
}

/// `--pan`: the frames that carried the model's edit and those that were the picture pan drew, told by their pixels.
struct Edits {
    /// The picture's texture, and whether it is in BGRA order.
    texture: Option<(Vec<u32>, bool)>,
    drawn: Vec<u32>,
    edited: u64,
    unedited: u64,
    /// No readable frame number in the picture.
    unread: u64,
    /// The edited frames' mean difference from the picture, summed (of 255, over the colour channels).
    change: f64,
}

/// A frame whose colours differ from the picture by less than this on average counts as unedited. Without the model
/// it is the same to the bit.
const EDIT_MIN: f64 = 0.25;

impl Edits {
    fn new() -> Self {
        Self { texture: None, drawn: Vec::new(), edited: 0, unedited: 0, unread: 0, change: 0.0 }
    }

    fn note(&mut self, bytes: &[u8], width: u32, height: u32, bgra: bool) {
        let Some(frame) = stamped_frame(bytes, width, height) else {
            self.unread += 1;
            return;
        };
        if self.texture.as_ref().is_none_or(|(_, order)| *order != bgra) {
            self.texture = Some((picture::build_texture(1.0, bgra), bgra));
        }
        let (texture, _) = self.texture.as_ref().expect("just built");
        self.drawn.resize(width as usize * height as usize, 0);
        picture::render_frame(&mut self.drawn, texture, width as usize, height as usize, frame, picture::PX_PER_FRAME, 0.0);
        let off: u64 = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .zip(&self.drawn)
            .map(|(got, drew)| {
                let drew = drew.to_le_bytes();
                (0..3).map(|c| u64::from(got[c].abs_diff(drew[c]))).sum::<u64>()
            })
            .sum();
        let mean = off as f64 / (self.drawn.len() * 3) as f64;
        if mean < EDIT_MIN {
            self.unedited += 1;
        } else {
            self.edited += 1;
            self.change += mean;
        }
    }

    fn text(&self) -> String {
        let mean = if self.edited == 0 { String::new() } else { format!(" (by {:.1} of 255 on average)", self.change / self.edited as f64) };
        let unread = if self.unread == 0 { String::new() } else { format!(", {} without a readable number", self.unread) };
        format!("{} edited by the model{mean}, {} unedited{unread}", self.edited, self.unedited)
    }
}

/// The number pan stamped into its picture's top-left corner (`cargo xtask agreement` reads the same).
fn stamped_frame(bytes: &[u8], width: u32, height: u32) -> Option<u64> {
    if width < picture::STAMP_WIDTH || height < 2 * picture::BLOCK {
        return None;
    }
    let bit = |i: u32| {
        let at = ((picture::BLOCK / 2 * width + i * picture::BLOCK + picture::BLOCK / 2) * 4) as usize;
        bytes[at..at + 3].iter().map(|&b| u32::from(b)).sum::<u32>() > 382
    };
    let magic = picture::MAGIC.len() as u32;
    if (0..magic).any(|i| bit(i) != picture::MAGIC[i as usize]) {
        return None;
    }
    let number = (0..32).fold(0u32, |n, i| (n << 1) | u32::from(bit(magic + i)));
    (bit(magic + 32) == (number.count_ones() % 2 == 1)).then_some(u64::from(number))
}

impl Default for Stats {
    fn default() -> Self {
        Self {
            metrics: None,
            total: Sample::default(),
            second: Sample::default(),
            window: Instant::now(),
            last_source: None,
            saved: 0,
            last_save: None,
            last_stall: None,
            edits: None,
        }
    }
}

impl Stats {
    /// One copied frame: `source` is FRAME's `source_present` (a gap is a game present the producer
    /// skipped), `latency` is FRAME received to copy done, in milliseconds.
    fn note(&mut self, source: u64, latency: f64) {
        let gap = self.last_source.map_or(0, |previous| source.saturating_sub(previous + 1));
        self.last_source = Some(source);
        self.total.received += 1;
        self.total.skipped += gap;
        self.total.latencies.push(latency);
        self.second.received += 1;
        self.second.skipped += gap;
        self.second.latencies.push(latency);
    }

    /// The line for the second that just ended, or `None` before one has passed.
    fn line(&mut self) -> Option<String> {
        let elapsed = self.window.elapsed().as_secs_f64();
        if elapsed < 1.0 {
            return None;
        }
        let text = format!(
            "sink: {} frame(s) in {elapsed:.1} s ({:.1} fps), {} source number(s) skipped, copy done {}",
            self.second.received,
            self.second.received as f64 / elapsed,
            self.second.skipped,
            spread(&mut self.second.latencies.clone())
        ) + &self.edits.as_ref().map(|e| format!("; so far {}", e.text())).unwrap_or_default();
        self.second = Sample::default();
        self.window = Instant::now();
        Some(text)
    }

    fn summary(&self) -> String {
        let edits = self.edits.as_ref().map(|e| format!("; {}", e.text())).unwrap_or_default();
        format!(
            "sink summary: {} frame(s), {} source number(s) skipped, {} frame(s) saved, copy done {}{edits}",
            self.total.received,
            self.total.skipped,
            self.saved,
            spread(&mut self.total.latencies.clone())
        )
    }
}

fn spread(latencies: &mut [f64]) -> String {
    if latencies.is_empty() {
        return "no frame copied".to_string();
    }
    let (median, worst) = quantiles(latencies, 99);
    format!("p50 {median:.2} ms, p99 {worst:.2} ms")
}

/// The GPU the producer's HELLO names: this machine's devices are listed, and `--gpu` narrows the choice.
enum GpuSlot {
    Cpu,
    Real(Box<Gpu>),
}

impl GpuSlot {
    fn gpu(&mut self) -> Option<&mut Gpu> {
        match self {
            GpuSlot::Cpu => None,
            GpuSlot::Real(gpu) => Some(gpu),
        }
    }
}

fn run_sink(path: &str, opts: &SinkOptions) -> Result<()> {
    let listener = listen_consumer(path)?;
    let metrics = opts.metrics.as_ref().map(std::fs::File::create).transpose()?;
    let mut stats = Stats { metrics, edits: opts.pan.then(Edits::new), ..Stats::default() };
    let mut slot = GpuSlot::Cpu;
    loop {
        let socket = match accept_consumer(&listener) {
            Ok(socket) => socket,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(SINK_TICK);
                stats.window = Instant::now();
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        println!("sink: a producer connected at {path}");
        let end = serve(&socket, &mut slot, opts, &mut stats)?;
        drop(socket);
        if end {
            break;
        }
    }
    println!("{}", stats.summary());
    let edited = stats.edits.as_ref().map_or(0, |e| e.edited);
    require(!opts.expect_model || edited != 0, "no frame carried the model's edit")?;
    Ok(())
}

/// One producer connection: HELLO, then the generation's setup, its frames and its RETIRE. `true`
/// ends the run (the producer's END with --once, or our frame budget); `false` waits for the next producer.
fn serve(socket: &OwnedFd, slot: &mut GpuSlot, opts: &SinkOptions, stats: &mut Stats) -> Result<bool> {
    let mut hand = Handshake::new(Side::Consumer);
    // Our HELLO, first: the GPU we will take the frames on and the formats v1 carries. The producer
    // checks the pair against its own and refuses the session with an ERROR when they differ.
    let (device_uuid, driver_uuid) = choose(slot, opts)?;
    let ours = Packet::Hello(Hello { h: header("HELLO", 0, 0), device_uuid, driver_uuid, formats: SINK_FORMATS.to_vec(), color_spaces: vec![0] });
    hand.sent(&ours)?;
    wire_send(socket, &ours, &[])?;
    let mut config = None;
    let mut load: Option<Load> = None;
    let result = session(socket, slot, opts, stats, &mut hand, &mut config, &mut load);
    // However the session ended, what it imported goes with it.
    if let Some(mut l) = load.take() {
        finish(slot.gpu(), &mut l);
    }
    result
}

/// The packets of one session, in the v1 order the handshake enforces.
fn session(
    socket: &OwnedFd,
    slot: &mut GpuSlot,
    opts: &SinkOptions,
    stats: &mut Stats,
    hand: &mut Handshake,
    config: &mut Option<Config>,
    load: &mut Option<Load>,
) -> Result<bool> {
    loop {
        let Some((packet, mut fds)) = packet_in(socket, stats)? else {
            println!("sink: the producer closed the connection; waiting for the next one");
            if let Some(mut l) = load.take() {
                finish(slot.gpu(), &mut l);
            }
            return Ok(false);
        };
        hand.received(&packet)?;
        match packet {
            Packet::Config(c) => {
                // A CONFIG without the previous RETIRE leaves that generation to be destroyed here.
                if let Some(mut l) = load.take() {
                    finish(slot.gpu(), &mut l);
                }
                *config = Some(c);
            }
            Packet::Image(i) => {
                let c = config.as_ref().ok_or("IMAGE before CONFIG")?;
                let fd = fds.pop().ok_or("IMAGE carried no descriptor")?;
                let l = load.get_or_insert_with(|| Load::new(c, hand.ids()));
                match slot.gpu() {
                    Some(gpu) => {
                        let (image, memory) = gpu.import_image(&i, c, fd)?;
                        l.images.push(image);
                        l.memory.push(memory);
                    }
                    // The self-test's consumer keeps the descriptors instead of importing them.
                    None => l.held.push(fd),
                }
            }
            Packet::Sync(_) => {
                let c = config.as_ref().ok_or("SYNC before CONFIG")?;
                let l = load.get_or_insert_with(|| Load::new(c, hand.ids()));
                match slot.gpu() {
                    Some(gpu) => {
                        let (ready, released, buffer) = import_sync(gpu, &fds, c)?;
                        l.ready = Some(ready);
                        l.released = Some(released);
                        l.buffer = Some(buffer);
                    }
                    None => {
                        for fd in &fds {
                            l.held.push(fd.try_clone()?);
                        }
                    }
                }
                let ids = hand.ids();
                let ready = Packet::Ready(Ready { h: header("READY", ids.0, ids.1) });
                hand.sent(&ready)?;
                wire_send(socket, &ready, &[])?;
            }
            Packet::Frame(f) => {
                let l = load.as_mut().ok_or("FRAME before SYNC")?;
                if opts.die_holding != 0 && opts.die_holding == f.sequence {
                    println!("sink: holding frame sequence {} (source {}); exiting without cleanup", f.sequence, f.source_present);
                    std::process::exit(0);
                }
                let start = Instant::now();
                if opts.delay > Duration::ZERO {
                    std::thread::sleep(opts.delay);
                }
                if opts.stall > Duration::ZERO && stats.last_stall.is_none_or(|last| last.elapsed() >= Duration::from_secs(1)) {
                    std::thread::sleep(opts.stall);
                    stats.last_stall = Some(Instant::now());
                }
                let latency = match slot.gpu() {
                    Some(gpu) => {
                        copy_frame(gpu, l, &f)?;
                        gpu.finish()?;
                        let latency = start.elapsed().as_secs_f64() * 1e3;
                        save_frame(opts, stats, l, gpu)?;
                        if let Some(edits) = &mut stats.edits {
                            edits.note(&gpu.read(l.buffer.as_ref().ok_or("no host buffer")?)?, l.width, l.height, l.bgra);
                        }
                        latency
                    }
                    None => 0.0,
                };
                if let Some(file) = &mut stats.metrics {
                    use std::io::Write;
                    let ns = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
                    writeln!(file, "{},{ns},{latency}", f.source_present)?;
                }
                stats.note(f.source_present, latency);
                if opts.frames != 0 && stats.total.received >= opts.frames {
                    let ids = hand.ids();
                    let end = Packet::End(End { h: header("END", ids.0, ids.1), reason: format!("{} frame(s) received", stats.total.received) });
                    hand.sent(&end)?;
                    wire_send(socket, &end, &[])?;
                    return Ok(true);
                }
            }
            Packet::Retire(r) => {
                let mut l = load.take().ok_or("RETIRE before SYNC")?;
                println!("sink: generation {} retires after sequence {}", l.generation, r.last_sequence);
                // Every frame's copy was waited for when it came, so nothing of ours still uses the generation.
                finish(slot.gpu(), &mut l);
                let retired = Packet::Retired(Retired { h: header("RETIRED", r.h.ids().0, r.h.ids().1), last_sequence: r.last_sequence });
                hand.sent(&retired)?;
                wire_send(socket, &retired, &[])?;
            }
            Packet::End(e) => {
                println!("sink: the producer ended the session ({}); {}", e.reason, if opts.once { "ending this run" } else { "waiting for the next one" });
                if let Some(mut l) = load.take() {
                    finish(slot.gpu(), &mut l);
                }
                return Ok(opts.once);
            }
            Packet::Error(e) => {
                if let Some(mut l) = load.take() {
                    finish(slot.gpu(), &mut l);
                }
                return Err(format!("the producer refused the session (code {}, {})", e.code, e.reason).into());
            }
            other => return Err(format!("the producer sent {other:?} outside the setup").into()),
        }
    }
}

/// Destroys one generation's imports; the descriptors still ours close with `held`.
fn finish(gpu: Option<&mut Gpu>, load: &mut Load) {
    let Some(gpu) = gpu else {
        load.held.clear();
        return;
    };
    load.destroy(gpu);
}

/// The release rule: every offered frame's release is signalled once, and never a lower value.
fn next_release(signalled: u64, release_value: u64) -> Result<()> {
    require(release_value > signalled, &format!("release value {release_value} is not above the signalled {signalled}"))
}

/// Copies the frame's image to the host buffer and signals its release from the same submit, so the
/// producer gets the release only after this copy is done.
fn copy_frame(gpu: &mut Gpu, load: &mut Load, frame: &Frame) -> Result<()> {
    next_release(load.signalled, frame.release_value)?;
    let image = *load.images.get(frame.index as usize).ok_or("FRAME names an image that was not imported")?;
    let extent = vk::Extent2D { width: load.width, height: load.height };
    let buffer = load.buffer.as_ref().ok_or("no host buffer")?;
    gpu.begin()?;
    gpu.acquire(image, false, false);
    gpu.copy(image, buffer, false, extent);
    gpu.release(image, false);
    let ready = load.ready.ok_or("no ready timeline")?;
    let released = load.released.ok_or("no released timeline")?;
    gpu.submit(Some((ready, frame.ready_value)), Some((released, frame.release_value)), true)?;
    load.signalled = frame.release_value;
    Ok(())
}

/// Imports SYNC's two timelines (permanently, never TEMPORARY) and makes the host buffer every frame
/// is copied into. On any failure it destroys what it already imported; the descriptors are the
/// caller's and close when it drops them.
fn import_sync(gpu: &mut Gpu, fds: &[OwnedFd], config: &Config) -> Result<(vk::Semaphore, vk::Semaphore, Buffer)> {
    let ready = gpu.semaphore(true, false)?;
    let released = gpu.semaphore(true, false)?;
    let result = (|| -> Result<()> {
        gpu.import_semaphore(ready, true, Some(fds[0].try_clone()?))?;
        gpu.import_semaphore(released, true, Some(fds[1].try_clone()?))?;
        Ok(())
    })();
    if let Err(e) = result {
        unsafe {
            gpu.device.destroy_semaphore(ready, None);
            gpu.device.destroy_semaphore(released, None);
        }
        gpu.semaphores.retain(|s| *s != ready && *s != released);
        return Err(e);
    }
    let buffer = gpu.buffer((config.width as usize) * (config.height as usize) * 4)?;
    Ok((ready, released, buffer))
}

/// One generation on the consumer's side: its three images, its two timelines and the host buffer.
struct Load {
    generation: u64,
    width: u32,
    height: u32,
    bgra: bool,
    images: Vec<vk::Image>,
    memory: Vec<vk::DeviceMemory>,
    /// Descriptors still ours: not imported, so closing them is ours to do.
    held: Vec<OwnedFd>,
    ready: Option<vk::Semaphore>,
    released: Option<vk::Semaphore>,
    buffer: Option<Buffer>,
    /// The highest release value signalled for this generation.
    signalled: u64,
}

impl Load {
    fn new(config: &Config, ids: (u64, u64)) -> Self {
        Self {
            generation: ids.1,
            width: config.width,
            height: config.height,
            bgra: config.format == FORMAT_BGRA,
            images: Vec::new(),
            memory: Vec::new(),
            held: Vec::new(),
            ready: None,
            released: None,
            buffer: None,
            signalled: 0,
        }
    }

    /// Destroys the generation's Vulkan objects (its submits are the caller's to finish first).
    fn destroy(&mut self, gpu: &mut Gpu) {
        if let Some(buffer) = self.buffer.take() {
            unsafe {
                gpu.device.destroy_buffer(buffer.buffer, None);
                gpu.device.free_memory(buffer.memory, None);
            }
            gpu.buffers.retain(|b| *b != buffer.buffer);
            gpu.allocations.retain(|m| *m != buffer.memory);
        }
        for semaphore in self.ready.take().into_iter().chain(self.released.take()) {
            unsafe { gpu.device.destroy_semaphore(semaphore, None) };
            gpu.semaphores.retain(|s| *s != semaphore);
        }
        for image in self.images.drain(..) {
            unsafe { gpu.device.destroy_image(image, None) };
            gpu.images.retain(|i| *i != image);
        }
        for memory in self.memory.drain(..) {
            unsafe { gpu.device.free_memory(memory, None) };
            gpu.allocations.retain(|m| *m != memory);
        }
        self.held.clear();
    }
}

/// Writes one copied frame as PNG, normalized to RGBA: a BGRA image's bytes have R and B swapped
/// (PNG has no BGR order), and the alpha channel is forced opaque, which a finished frame's own alpha
/// is not (the same reason `crates/layer/src/dump.rs` does it).
fn save_png(file: std::fs::File, bytes: &[u8], width: u32, height: u32, bgra: bool) -> Result<()> {
    require(bytes.len() == width as usize * height as usize * 4, "the copied frame does not match CONFIG's size")?;
    let mut rgba = bytes.to_vec();
    for pixel in rgba.as_chunks_mut::<4>().0 {
        if bgra {
            pixel.swap(0, 2);
        }
        pixel[3] = 255;
    }
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&rgba)?;
    writer.finish()?;
    Ok(())
}

/// The first frame and then one a second, when `--save` is given.
fn save_frame(opts: &SinkOptions, stats: &mut Stats, load: &Load, gpu: &Gpu) -> Result<()> {
    let Some(dir) = &opts.save else { return Ok(()) };
    std::fs::create_dir_all(dir)?;
    let now = Instant::now();
    if stats.saved != 0 && stats.last_save.is_some_and(|last| now.duration_since(last) < Duration::from_secs(1)) {
        return Ok(());
    }
    stats.saved += 1;
    stats.last_save = Some(now);
    let bytes = gpu.read(load.buffer.as_ref().ok_or("no host buffer")?)?;
    let name = format!("frame-{:04}.png", stats.saved);
    save_png(std::fs::File::create(dir.join(&name))?, &bytes, load.width, load.height, load.bgra)?;
    println!("sink: saved {name} ({}x{}, {})", load.width, load.height, if load.bgra { "BGRA" } else { "RGBA" });
    Ok(())
}

/// One packet, or `None` when the producer closed; every SINK_TICK it prints a line when one is due.
fn packet_in(socket: &OwnedFd, stats: &mut Stats) -> Result<Option<(Packet, Vec<OwnedFd>)>> {
    loop {
        // Also while packets keep coming: a busy producer never leaves the poll idle.
        if let Some(line) = stats.line() {
            println!("{line}");
        }
        let mut fds = [PollFd::new(socket, PollFlags::IN)];
        if poll(&mut fds, Some(&Timespec::try_from(SINK_TICK)?))? > 0 && fds[0].revents().contains(PollFlags::IN) {
            return match wire_recv(socket) {
                Ok(pair) => Ok(Some(pair)),
                // A game that is killed resets the connection instead of closing it.
                Err(e) if matches!(e.kind(), std::io::ErrorKind::UnexpectedEof | std::io::ErrorKind::ConnectionReset) => Ok(None),
                Err(e) => Err(e.into()),
            };
        }
    }
}

/// Every device of this machine, by deviceUUID and driverUUID.
fn device_uuids() -> Result<Vec<(String, String)>> {
    unsafe {
        let entry = Entry::load()?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)?;
        let mut found = Vec::new();
        for physical in instance.enumerate_physical_devices()? {
            let mut id = vk::PhysicalDeviceIDProperties::default();
            let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
            instance.get_physical_device_properties2(physical, &mut props);
            found.push((uuid(&id.device_uuid), uuid(&id.driver_uuid)));
        }
        Ok(found)
    }
}

fn list_uuids(known: &[(String, String)]) -> String {
    known.iter().map(|(d, r)| format!("{d}/{r}")).collect::<Vec<_>>().join(", ")
}

/// Chooses the GPU the frames will be taken on: `--gpu` narrows it, otherwise the first one. The
/// producer checks this pair against its own and refuses the session when they differ.
fn choose(slot: &mut GpuSlot, opts: &SinkOptions) -> Result<(String, String)> {
    if let GpuSlot::Real(gpu) = slot {
        return Ok((gpu.device_uuid.clone(), gpu.driver_uuid.clone()));
    }
    if opts.cpu {
        // The self-test's consumer: no Vulkan, so the pair is only checked by the producer's own rule.
        return Ok(("0".repeat(32), "0".repeat(32)));
    }
    let known = device_uuids()?;
    require(!known.is_empty(), "this machine has no Vulkan device")?;
    let picked = match &opts.selector {
        Some(selector) => known
            .iter()
            .position(|(device, _)| *device == *selector || device.to_lowercase().contains(&selector.to_lowercase()))
            .or_else(|| selector.parse::<usize>().ok())
            .ok_or_else(|| format!("--gpu {selector} is not one of this machine's GPUs ({})", list_uuids(&known)))?,
        None => 0,
    };
    let (device_uuid, driver_uuid) = known[picked].clone();
    println!("sink: the frames come from GPU {picked}, deviceUUID {device_uuid} driverUUID {driver_uuid}");
    *slot = GpuSlot::Real(Box::new(Gpu::new(&device_uuid)?));
    Ok((device_uuid, driver_uuid))
}

/// The design's tuple usage, as CONFIG's `usage` field.
fn sink_usage() -> u32 {
    vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
        | vk::ImageUsageFlags::TRANSFER_DST.as_raw()
        | vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw()
        | vk::ImageUsageFlags::SAMPLED.as_raw()
}

/// A directory the consumer may listen in: private to this user, as the protocol requires.
fn private_dir(name: &str) -> Result<std::path::PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("nf-sink-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
    Ok(dir)
}

/// A blocking receive on the producer's nonblocking socket: `WouldBlock` means "not yet".
fn recv_blocking(socket: &OwnedFd) -> std::io::Result<(Packet, Vec<OwnedFd>)> {
    loop {
        match wire_recv(socket) {
            Ok(pair) => return Ok(pair),
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(5)),
            Err(e) => return Err(e),
        }
    }
}

/// The consumer against the production handshake and packets, in one process and without Vulkan: a
/// full session with a resize whose RETIRE is answered only after the newer generation is up, and a
/// source number the producer skipped.
fn sink_round_trip(once: bool) -> Result<()> {
    let dir = private_dir("round-trip")?;
    let path = dir.join("viewer.sock");
    let consumer_path = path.to_str().unwrap().to_string();
    let producer_path = consumer_path.clone();
    let producer = std::thread::spawn(move || -> (Vec<&'static str>, String) {
        let socket = loop {
            match connect_producer(&producer_path) {
                Ok(socket) => break socket,
                Err(_) => std::thread::sleep(Duration::from_millis(10)),
            }
        };
        macro_rules! step {
            ($e:expr) => {
                match $e {
                    Ok(v) => v,
                    Err(e) => return (Vec::new(), format!("line {}: {e}", line!())),
                }
            };
        }
        let fail = |e: String| (Vec::new(), e);
        let mut kinds: Vec<&'static str> = Vec::new();
        // The consumer greets first, naming the GPU it is on and the formats it takes.
        let hello = match step!(recv_blocking(&socket)) {
            (Packet::Hello(h), fds) if fds.is_empty() => h,
            other => return fail(format!("the consumer started with {other:?}")),
        };
        kinds.push("HELLO");
        if hello.formats != SINK_FORMATS || hello.color_spaces != vec![0] || hello.device_uuid.len() != 32 || hello.driver_uuid.len() != 32 {
            return fail(format!("the consumer greeted with {hello:?}"));
        }
        let ids = |t: &'static str, generation: u64| header(t, 7, generation);
        let config = |generation: u64, width: u32| {
            Packet::Config(Config::new(ids("CONFIG", generation), hello.device_uuid.clone(), hello.driver_uuid.clone(), width, 48, 44, sink_usage()))
        };
        let image =
            |generation: u64, index: u32, size: u64| Packet::Image(Image { h: ids("IMAGE", generation), index, allocation_size: size, memory_type_index: 0 });
        let sync = |generation: u64| Packet::Sync(WireSync { h: ids("SYNC", generation) });
        let frame = |generation: u64, sequence: u64, index: u32, source: u64| {
            Packet::Frame(Frame { h: ids("FRAME", generation), index, source_present: source, sequence, ready_value: sequence, release_value: sequence })
        };
        let null = || -> OwnedFd { std::fs::File::open("/dev/null").unwrap().into() };
        macro_rules! generation {
            ($generation:expr, $width:expr, $size:expr) => {{
                step!(wire_send(&socket, &config($generation, $width), &[]));
                kinds.push("CONFIG");
                for index in 0..3 {
                    step!(wire_send(&socket, &image($generation, index, $size), &[null()]));
                    kinds.push("IMAGE");
                }
                step!(wire_send(&socket, &sync($generation), &[null(), null()]));
                kinds.push("SYNC");
                // An answer to an older generation's RETIRE may arrive here, at any moment.
                loop {
                    match step!(recv_blocking(&socket)) {
                        (Packet::Ready(r), fds) if fds.is_empty() && r.h.ids() == (7, $generation) => {
                            kinds.push("READY");
                            break;
                        }
                        (Packet::Retired(_), fds) if fds.is_empty() => kinds.push("RETIRED"),
                        other => return fail(format!("the consumer answered {other:?}")),
                    }
                }
            }};
        }
        generation!(1, 64, 1 << 20);
        step!(wire_send(&socket, &frame(1, 1, 0, 1), &[]));
        kinds.push("FRAME");
        // The producer skipped game presents 2, 3 and 4.
        step!(wire_send(&socket, &frame(1, 2, 1, 5), &[]));
        kinds.push("FRAME");
        // The resize: generation 2's CONFIG goes out at once, before generation 1's RETIRED is read.
        step!(wire_send(&socket, &Packet::Retire(Retire { h: ids("RETIRE", 1), last_sequence: 2 }), &[]));
        kinds.push("RETIRE");
        generation!(2, 96, 1 << 20);
        step!(wire_send(&socket, &frame(2, 1, 2, 6), &[]));
        kinds.push("FRAME");
        step!(wire_send(&socket, &Packet::Retire(Retire { h: ids("RETIRE", 2), last_sequence: 1 }), &[]));
        kinds.push("RETIRE");
        match step!(recv_blocking(&socket)) {
            (Packet::Retired(r), fds) if fds.is_empty() && r.h.ids() == (7, 2) && r.last_sequence == 1 => kinds.push("RETIRED"),
            other => return fail(format!("the consumer answered the RETIRE of generation 2 with {other:?}")),
        }
        step!(wire_send(&socket, &Packet::End(End { h: ids("END", 2), reason: "the game ended".into() }), &[]));
        kinds.push("END");
        (kinds, String::new())
    });
    let listener = listen_consumer(path.to_str().unwrap())?;
    let socket = loop {
        match accept_consumer(&listener) {
            Ok(socket) => break socket,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(10)),
            Err(e) => return Err(e.into()),
        }
    };
    let mut stats = Stats::default();
    let mut slot = GpuSlot::Cpu;
    let opts = SinkOptions { cpu: true, once, ..Default::default() };
    let end = match serve(&socket, &mut slot, &opts, &mut stats) {
        Ok(end) => end,
        Err(e) => {
            let (kinds, said) = producer.join().expect("the producer thread panicked");
            return Err(format!("{e}; the producer stopped after {kinds:?}: {said}").into());
        }
    };
    require(end == once, "only --once ends the run at the producer's END")?;
    drop(socket);
    let (kinds, failure) = producer.join().expect("the producer thread panicked");
    require(failure.is_empty(), &format!("the producer stopped: {failure}"))?;
    let expected = [
        "HELLO", "CONFIG", "IMAGE", "IMAGE", "IMAGE", "SYNC", "READY", "FRAME", "FRAME", "RETIRE", "CONFIG", "IMAGE", "IMAGE", "IMAGE", "SYNC", "RETIRED",
        "READY", "FRAME", "RETIRE", "RETIRED", "END",
    ];
    require(
        kinds.len() == expected.len() && kinds.iter().zip(expected.iter()).all(|(a, b)| a == b),
        &format!("the session went {kinds:?}, expected {expected:?}"),
    )?;
    require((stats.total.received, stats.total.skipped) == (3, 3), &format!("received {}, skipped {}", stats.total.received, stats.total.skipped))?;
    std::fs::remove_dir_all(&dir).ok();
    Ok(())
}

/// A BGRA frame is written as RGBA with R and B swapped and an opaque alpha, and an RGBA frame's bytes
/// are left alone.
fn sink_png() -> Result<()> {
    let dir = private_dir("png")?;
    let bytes = [10u8, 20, 30, 0, 200, 100, 50, 0];
    save_png(std::fs::File::create(dir.join("bgra.png"))?, &bytes, 2, 1, true)?;
    save_png(std::fs::File::create(dir.join("rgba.png"))?, &bytes, 2, 1, false)?;
    let read = |name: &str| -> Result<Vec<u8>> {
        let mut decoder = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(dir.join(name))?));
        decoder.set_transformations(png::Transformations::EXPAND);
        let mut reader = decoder.read_info()?;
        let mut out = vec![0u8; reader.output_buffer_size().expect("a size")];
        let info = reader.next_frame(&mut out)?;
        out.truncate(info.buffer_size());
        Ok(out)
    };
    require(read("bgra.png")? == vec![30, 20, 10, 255, 50, 100, 200, 255], "BGRA was not written as RGBA")?;
    require(read("rgba.png")? == vec![10, 20, 30, 255, 200, 100, 50, 255], "RGBA was not written as it is")?;
    std::fs::remove_dir_all(&dir).ok();
    Ok(())
}

/// `--pan` tells a frame as pan drew it from an edited one, in both channel orders.
fn pan_edits() -> Result<()> {
    let (width, height) = (400u32, 64u32);
    for bgra in [false, true] {
        let mut drawn = vec![0u32; (width * height) as usize];
        picture::render_frame(&mut drawn, &picture::build_texture(1.0, bgra), width as usize, height as usize, 1234, picture::PX_PER_FRAME, 0.0);
        let plain: Vec<u8> = drawn.iter().flat_map(|p| p.to_le_bytes()).collect();
        require(stamped_frame(&plain, width, height) == Some(1234), "the frame number was not read")?;
        let mut edits = Edits::new();
        edits.note(&plain, width, height, bgra);
        require((edits.edited, edits.unedited, edits.unread) == (0, 1, 0), "pan's own picture counted as edited")?;
        let edited: Vec<u8> = plain.iter().enumerate().map(|(i, &b)| if i % 4 == 3 { b } else { b.saturating_add(3) }).collect();
        edits.note(&edited, width, height, bgra);
        require((edits.edited, edits.unedited, edits.unread) == (1, 1, 0), "an edited picture counted as pan's own")?;
        edits.note(&vec![0; plain.len()], width, height, bgra);
        require(edits.unread == 1, "a black frame has no number")?;
    }
    Ok(())
}

fn self_test() -> Result<()> {
    let (a, b) = sockets()?;
    let file: OwnedFd = std::fs::File::open("/dev/null")?.into();
    send(&a, json!({"id":42}), &[file])?;
    let (message, fds) = recv(&b)?;
    require(message["id"] == 42 && fds.len() == 1, "FD round trip failed")?;
    require(rustix::io::fcntl_getfd(&fds[0])?.contains(rustix::io::FdFlags::CLOEXEC), "received FD lacks CLOEXEC")?;
    send(&b, json!({"sync_fd":false}), &[])?;
    require(recv(&a)?.1.is_empty(), "signaled sentinel unexpectedly carried FD")?;
    require(recv_with_timeout(&a, Duration::from_millis(1)).is_err(), "missing socket timeout")?;
    let mut slots = Slots::new();
    let held = slots.claim(0)?;
    slots.disconnect();
    let count = slots.writes[held];
    for n in 0..300 {
        let slot = slots.claim(n % 3)?;
        require(slot != held, "quarantined slot reused")?;
        slots.release(slot)?;
    }
    require(slots.writes[held] == count, "held write count changed")?;
    require(slots.release(held).is_err(), "stale release accepted")?;
    for format in FORMATS {
        let mut previous = Vec::new();
        for frame in 0..=FRAMES {
            let bytes = pattern(format, frame);
            require(bytes.len() == (WIDTH * HEIGHT) as usize * if format == vk::Format::R16G16B16A16_SFLOAT { 8 } else { 4 }, "pattern size")?;
            require(bytes != previous, "frame ID not encoded")?;
            previous = bytes;
        }
    }
    let (p50, p95) = percentiles(&mut [5.0, 1.0, 3.0, 4.0, 2.0]);
    require(p50 == 3.0 && p95 == 5.0, "percentile calculation")?;
    let mut stats = Stats::default();
    stats.note(1, 1.0);
    stats.note(5, 2.0);
    stats.note(6, 3.0);
    require((stats.total.received, stats.total.skipped) == (3, 3), "the skipped source numbers were not counted")?;
    require(spread(&mut [1.0, 2.0, 3.0, 4.0]).contains("p50 2.00 ms, p99 4.00 ms"), "the copy-done spread is wrong")?;
    next_release(0, 1)?;
    next_release(1, 2)?;
    require(next_release(2, 2).is_err() && next_release(2, 1).is_err(), "a release value must rise")?;
    pan_edits()?;
    sink_png()?;
    let (_, opts) = parse_sink_args(&["--sink".into(), "socket".into(), "--once".into()])?;
    require(opts.once, "--once was not parsed")?;
    sink_round_trip(false)?;
    sink_round_trip(true)?;
    bridge_bench::self_test()?;
    println!("PASS finished-frame-probe self-test: SCM_RIGHTS/CLOEXEC, no-FD sentinel, bounded receive, quarantine/stale release, all format patterns, RTT percentiles, skipped source numbers, PNG channel order, pan's picture with and without an edit, a full v1 session with a resize against the production handshake");
    Ok(())
}
#[cfg(test)]
/// How many of this process's descriptors still point at `marker`: the leak checks compare it
/// before the session and after the cleanup, and nothing else in the process opens that file.
fn open_fd_count(marker: &std::path::Path) -> usize {
    std::fs::read_dir("/proc/self/fd")
        .expect("/proc/self/fd")
        .filter_map(|e| e.ok())
        .filter(|e| std::fs::read_link(e.path()).map(|t| t == marker).unwrap_or(false))
        .count()
}

#[cfg(test)]
/// A file whose descriptors are the ones the test sends, so the count above is exact.
fn marker(dir: &std::path::Path) -> std::path::PathBuf {
    let path = dir.join("frame.fg");
    std::fs::write(&path, b"frame").unwrap();
    path
}

/// A producer that sets up half a generation and then closes: the descriptors it already sent are
/// ours to close, and the session ends cleanly for the next producer.
#[test]
fn a_producer_that_closes_mid_setup_leaves_no_descriptor() {
    let dir = private_dir("closed").unwrap();
    let marker = marker(&dir);
    let counted = std::fs::canonicalize(&marker).unwrap();
    let path = dir.join("viewer.sock");
    let producer_path = path.to_str().unwrap().to_string();
    let producer = std::thread::spawn(move || {
        let socket = loop {
            match connect_producer(&producer_path) {
                Ok(socket) => break socket,
                Err(_) => std::thread::sleep(Duration::from_millis(10)),
            }
        };
        let hello = loop {
            match wire_recv(&socket) {
                Ok((Packet::Hello(h), _)) => break h,
                Ok(other) => panic!("the consumer started with {other:?}"),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(5)),
                Err(e) => panic!("{e}"),
            }
        };
        // Two of the three images, then the connection goes away.
        let config = Packet::Config(Config::new(header("CONFIG", 7, 1), hello.device_uuid, hello.driver_uuid, 64, 48, 44, sink_usage()));
        wire_send(&socket, &config, &[]).unwrap();
        for index in 0..2 {
            let fd: OwnedFd = std::fs::File::open(&marker).unwrap().into();
            wire_send(&socket, &Packet::Image(Image { h: header("IMAGE", 7, 1), index, allocation_size: 1 << 20, memory_type_index: 0 }), &[fd]).unwrap();
        }
        drop(socket);
        std::thread::sleep(Duration::from_millis(200));
    });
    let listener = listen_consumer(path.to_str().unwrap()).unwrap();
    let socket = loop {
        match accept_consumer(&listener) {
            Ok(socket) => break socket,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(10)),
            Err(e) => panic!("{e}"),
        }
    };
    let before = open_fd_count(&counted);
    let mut stats = Stats::default();
    let mut slot = GpuSlot::Cpu;
    let end = serve(&socket, &mut slot, &SinkOptions { cpu: true, ..Default::default() }, &mut stats).unwrap();
    drop(socket);
    producer.join().unwrap();
    assert!(!end, "a closed connection waits for the next producer instead of ending the run");
    let after = open_fd_count(&counted);
    assert_eq!(before, after, "the half-sent generation left {} descriptor(s) open", after as isize - before as isize);
    std::fs::remove_dir_all(&dir).ok();
}

/// The same session on a real device, where the first IMAGE's import fails half way: the image that
/// was created is destroyed, the descriptors are closed, and the count is back where it started.
#[test]
fn an_import_that_fails_half_way_leaves_no_descriptor() {
    let uuids = match device_uuids() {
        Ok(uuids) if !uuids.is_empty() => uuids,
        Ok(_) => {
            eprintln!("SKIP the half-way import test: this machine has no Vulkan device");
            return;
        }
        Err(e) => {
            eprintln!("SKIP the half-way import test: no Vulkan loader ({e})");
            return;
        }
    };
    let dir = private_dir("import").unwrap();
    let marker = marker(&dir);
    let counted = std::fs::canonicalize(&marker).unwrap();
    let path = dir.join("viewer.sock");
    let producer_path = path.to_str().unwrap().to_string();
    let producer = std::thread::spawn(move || {
        let socket = loop {
            match connect_producer(&producer_path) {
                Ok(socket) => break socket,
                Err(_) => std::thread::sleep(Duration::from_millis(10)),
            }
        };
        let hello = loop {
            match wire_recv(&socket) {
                Ok((Packet::Hello(h), _)) => break h,
                Ok(other) => panic!("the consumer started with {other:?}"),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(5)),
                Err(e) => panic!("{e}"),
            }
        };
        // A CONFIG on the GPU the consumer named, then one image whose descriptor is no opaque
        // allocation at all: the import fails where Vulkan takes the descriptor.
        let config = Packet::Config(Config::new(header("CONFIG", 7, 1), hello.device_uuid, hello.driver_uuid, 64, 48, 44, sink_usage()));
        wire_send(&socket, &config, &[]).unwrap();
        let fd: OwnedFd = std::fs::File::open(&marker).unwrap().into();
        wire_send(&socket, &Packet::Image(Image { h: header("IMAGE", 7, 1), index: 0, allocation_size: 1 << 20, memory_type_index: 0 }), &[fd]).unwrap();
        while wire_recv(&socket).is_ok() {
            std::thread::sleep(Duration::from_millis(5));
        }
    });
    let listener = listen_consumer(path.to_str().unwrap()).unwrap();
    let socket = loop {
        match accept_consumer(&listener) {
            Ok(socket) => break socket,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(10)),
            Err(e) => panic!("{e}"),
        }
    };
    let before = open_fd_count(&counted);
    let mut stats = Stats::default();
    let mut slot = GpuSlot::Cpu;
    let outcome = serve(&socket, &mut slot, &SinkOptions::default(), &mut stats);
    drop(socket);
    let _ = producer.join();
    let after = open_fd_count(&counted);
    assert_eq!(before, after, "the failed import left {} descriptor(s) open", after as isize - before as isize);
    // The refusal names the generation it gave up on.
    assert!(outcome.is_err(), "an image that cannot be imported ends the session");
    let _ = uuids;
    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(test)]
mod tests {
    #[test]
    fn socket_patterns_and_quarantine() {
        super::self_test().unwrap();
    }
}
