//! Standalone, process-isolated sharing experiment; no layer or viewer code is used.
//! Uses ash (MIT/Apache-2.0), rustix (MIT/Apache-2.0) and serde_json (MIT/Apache-2.0).
//! The manager's viewer capability report is input evidence, not source reuse. Its
//! PolyForm Noncommercial source was not opened. This is not the slice-4 wire ABI.
use ash::{vk, Entry};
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
    println!("cargo xtask finished-frame-probe [--gpu INDEX|NAME [--sync timeline|binary]]\n  --self-test: CPU-only socket/FD, pattern and slot tests\nEach supported format/handle/sync tuple: 300 frames, 3 images, consumer-kill test.\nImages: optimal tiling, exclusive, TRANSFER_SRC|TRANSFER_DST, 64x48, dedicated allocations.\nDMA_BUF results concern this exact Vulkan tuple, not DRM-modifier/EGL interoperability.");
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
    samples.sort_by(f64::total_cmp);
    (samples[(samples.len() - 1) / 2], samples[(samples.len() * 95).div_ceil(100) - 1])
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
    fn copy(&self, image: vk::Image, buffer: &Buffer, upload: bool) {
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
            .image_extent(vk::Extent3D { width: WIDTH, height: HEIGHT, depth: 1 });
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
        gpu.copy(images[slot], &buffer, true);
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
                gpu.copy(images[other], &buffer, true);
                gpu.barrier(
                    images[other],
                    vk::ImageLayout::GENERAL,
                    vk::QUEUE_FAMILY_IGNORED,
                    vk::QUEUE_FAMILY_IGNORED,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                );
                gpu.copy(images[other], &buffer, false);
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
        gpu.copy(images[slot], &buffer, false);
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
    println!("PASS finished-frame-probe self-test: SCM_RIGHTS/CLOEXEC, no-FD sentinel, bounded receive, quarantine/stale release, all format patterns, RTT percentiles");
    Ok(())
}
#[cfg(test)]
mod tests {
    #[test]
    fn socket_patterns_and_quarantine() {
        super::self_test().unwrap();
    }
}
