//! Test-only card driver: shared fixtures/transfer/timing for Rust and ORIGINAL
//! C++ Runtime. No layer, display, game, installation or real XDG directory.
use ash::vk::{self, Handle};
use neural_forge_amd_network::{
    device::{Context, Features, Open, Support, REQUIRED_EXTENSIONS},
    frame_image::Region,
    frame_owner::{Depth, Frame, History, Motion, Temporal},
    graph::Controls,
    memory::{heap_budgets, HeapBudget, Image, MemoryKind, Sampling},
    runtime::{Build, Runtime},
    sampled_image::SampledView,
    Model,
};
use sha2::{Digest, Sha256};
use std::{
    ffi::{c_char, c_void, CStr, CString},
    fs::File,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
    time::Instant,
};

struct Device {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: Option<ash::Device>,
    physical: vk::PhysicalDevice,
    queue: vk::Queue,
    family: u32,
    before_device: Vec<HeapBudget>,
}
impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: test resources/contexts have dropped; teardown is the last
        // owner of all driver resources, including stalled-retained handles.
        unsafe {
            if let Some(d) = &self.device {
                let _ = d.device_wait_idle();
                d.destroy_device(None);
            }
            self.instance.destroy_instance(None);
        }
    }
}
impl Device {
    fn open(limit: Option<u64>) -> Result<Self, String> {
        // SAFETY: explicit system loader, admission below runs no shaders.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| e.to_string())?;
        let app = vk::ApplicationInfo::default().application_name(c"Neural Forge AMD card comparison").api_version(vk::API_VERSION_1_3);
        // SAFETY: local valid instance input; no surface extensions.
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }.map_err(|e| e.to_string())?;
        let mut owner = Self {
            _entry: entry,
            instance,
            device: None,
            physical: vk::PhysicalDevice::null(),
            queue: vk::Queue::null(),
            family: 0,
            before_device: Vec::new(),
        };
        // SAFETY: live instance, local query/creation storage. Only admitted
        // RDNA4/RADV devices reach vkCreateDevice, including --probe.
        unsafe {
            let mut found = Vec::new();
            for p in owner.instance.enumerate_physical_devices().map_err(|e| e.to_string())? {
                if let Ok(s) = Support::query(&owner._entry, &owner.instance, p) {
                    found.push((p, s));
                }
            }
            if found.len() != 1 {
                return Err(format!("expected one supported RDNA 4 RADV GPU; found {}", found.len()));
            }
            let (physical, support) = found.pop().unwrap();
            owner.before_device = heap_budgets(&owner.instance, physical);
            if let Some(limit) = limit {
                check_free(&owner.before_device, limit)?;
            }
            let family = support
                .queues
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS))
                .ok_or("card driver needs a graphics+compute queue")? as u32;
            if support.queues[family as usize].timestamp_valid_bits == 0 {
                return Err("card queue has no GPU timestamps".into());
            }
            let priorities = [1.];
            let qi = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities)];
            let extensions: Vec<_> = REQUIRED_EXTENSIONS.iter().map(|n| n.as_ptr()).collect();
            let mut f = Features::required();
            let device = f
                .with_chain(|root| {
                    let ci = vk::DeviceCreateInfo::default().queue_create_infos(&qi).enabled_extension_names(&extensions).push_next(root);
                    owner.instance.create_device(physical, &ci, None)
                })
                .map_err(|e| e.to_string())?;
            owner.queue = device.get_device_queue(family, 0);
            owner.device = Some(device);
            owner.physical = physical;
            owner.family = family;
        }
        Ok(owner)
    }
    fn context(&self, limit: u64) -> Result<Arc<Context>, String> {
        // SAFETY: this struct outlives every context, resources, submits and
        // original-host adapter. Queue use is strictly serial in this driver.
        unsafe {
            Context::borrow(Open {
                entry: &self._entry,
                instance: self.instance.clone(),
                physical: self.physical,
                device: self.device.as_ref().unwrap().clone(),
                queue: self.queue,
                family: self.family,
                enabled: &Features::required(),
                extensions: REQUIRED_EXTENSIONS,
                queue_lock: None,
                queue_user: std::ptr::null_mut(),
                init_dispatchable: None,
                init_user: std::ptr::null_mut(),
                timeout_ns: 30_000_000_000,
                memory_limit: limit,
            })
        }
    }
}
#[repr(C)]
struct CardConfig {
    instance: u64,
    physical: u64,
    device: u64,
    queue: u64,
    family: u32,
    width: u32,
    height: u32,
    network: u32,
    colour_format: u32,
    sampled_motion: u32,
    motion_point: u32,
    memory_limit: u64,
    root: *const c_char,
}
type OpenFn = unsafe extern "C" fn(*const CardConfig) -> *mut c_void;
#[repr(C)]
struct CardFrame {
    command: u64,
    colour: u64,
    target: u64,
    motion: u64,
    depth: u64,
    width: u32,
    height: u32,
    frame: u32,
}
type RecordFn = unsafe extern "C" fn(*mut c_void, *const CardFrame) -> i32;
type CloseFn = unsafe extern "C" fn(*mut c_void);
type ErrorFn = unsafe extern "C" fn() -> *const c_char;
type StatsFn = unsafe extern "C" fn(*mut u64);
struct Original {
    library: Option<libloading::Library>,
    ctx: Arc<Context>,
    ptr: *mut c_void,
    record: RecordFn,
    close: CloseFn,
    error: ErrorFn,
    stats: StatsFn,
    _root: tempfile::TempDir,
}
// Size alone cannot catch semantic additions that occupy former ABI padding.
unsafe fn check_abi(library: &libloading::Library) -> Result<(), String> {
    // SAFETY: caller loads the explicitly selected test adapter; retained here.
    let version: libloading::Symbol<'_, unsafe extern "C" fn() -> u32> = unsafe { library.get(b"nfamd_abi_version\0") }.map_err(|e| e.to_string())?;
    // SAFETY: the retained adapter exports the agreed zero-argument ABI query.
    if unsafe { version() } != 8 {
        return Err("original host ABI version mismatch; copy the entire round-8 bundle".into());
    }
    Ok(())
}
impl Original {
    fn new(device: &Device, ctx: &Arc<Context>, folder: &Path, model: Model, size: [u32; 2], limit: u64, options: CaseOptions) -> Result<Self, String> {
        // The original reads precision when constructing its images. Give each
        // child a private root instead of changing the shared bundle's ini or
        // switching precision after construction (which parks old allocations).
        let scratch = reference_root(folder, model, options.precision, options.engine)?;
        let root = CString::new(scratch.path().as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
        // SAFETY: explicitly selected test-only library with the pinned adapter
        // ABI; it is retained until after close and all recorded work completes.
        unsafe {
            let library = libloading::Library::new(folder.join("original-host.so")).map_err(|e| e.to_string())?;
            check_abi(&library)?;
            let abi_size: libloading::Symbol<'_, unsafe extern "C" fn() -> u32> = library.get(b"nfamd_config_size\0").map_err(|e| e.to_string())?;
            if abi_size() as usize != std::mem::size_of::<CardConfig>() {
                return Err("original host ABI size mismatch".into());
            }
            let frame_size: libloading::Symbol<'_, unsafe extern "C" fn() -> u32> = library.get(b"nfamd_frame_size\0").map_err(|e| e.to_string())?;
            if frame_size() as usize != std::mem::size_of::<CardFrame>() {
                return Err("original frame ABI size mismatch".into());
            }
            let open: OpenFn = *library.get(b"nfamd_open\0").map_err(|e| e.to_string())?;
            let record = *library.get(b"nfamd_record\0").map_err(|e| e.to_string())?;
            let close = *library.get(b"nfamd_close\0").map_err(|e| e.to_string())?;
            let error: ErrorFn = *library.get(b"nfamd_error\0").map_err(|e| e.to_string())?;
            let stats = *library.get(b"nfamd_stats\0").map_err(|e| e.to_string())?;
            let cfg = CardConfig {
                instance: device.instance.handle().as_raw(),
                physical: device.physical.as_raw(),
                device: device.device.as_ref().unwrap().handle().as_raw(),
                queue: device.queue.as_raw(),
                family: device.family,
                width: size[0],
                height: size[1],
                colour_format: options.format.vk().as_raw() as u32,
                sampled_motion: u32::from(options.sampled),
                motion_point: u32::from(options.point),
                memory_limit: limit,
                root: root.as_ptr(),
                network: match model {
                    Model::Full => 0,
                    Model::Small => 1,
                    Model::FullOptimized => 3,
                    Model::SmallOptimized => 2,
                },
            };
            let ptr = open(&cfg);
            if ptr.is_null() {
                return Err(CStr::from_ptr(error()).to_string_lossy().into_owned());
            }
            Ok(Self { library: Some(library), ctx: ctx.clone(), ptr, record, close, error, stats, _root: scratch })
        }
    }
    fn close(&mut self) {
        if self.ctx.stalled() {
            return;
        }
        if !self.ptr.is_null() {
            // SAFETY: all recordings and submits destroyed by Context::submit.
            unsafe {
                (self.close)(self.ptr);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
    fn stats(&self) -> [u64; 2] {
        let mut stats = [0; 2];
        // SAFETY: library retained; fixed two-word output storage.
        unsafe {
            (self.stats)(stats.as_mut_ptr());
        }
        stats
    }
}
// The original canonicalizes its shader paths and refuses symlinks outside
// its root. Hard-link only immutable data on the same filesystem, with a fresh
// pipeline.cache path. No weights are duplicated and no shared ini is changed.
fn reference_root(folder: &Path, model: Model, precision: History, depth: bool) -> Result<tempfile::TempDir, String> {
    fn link_tree(source: &Path, target: &Path) -> Result<(), String> {
        std::fs::create_dir(target).map_err(|e| e.to_string())?;
        for item in std::fs::read_dir(source).map_err(|e| e.to_string())? {
            let item = item.map_err(|e| e.to_string())?;
            let kind = item.file_type().map_err(|e| e.to_string())?;
            if kind.is_dir() {
                link_tree(&item.path(), &target.join(item.file_name()))?;
            } else if kind.is_file() {
                std::fs::hard_link(item.path(), target.join(item.file_name())).map_err(|e| e.to_string())?;
            } else {
                return Err("reference shader tree must contain only regular files/directories".into());
            }
        }
        Ok(())
    }
    let root = tempfile::Builder::new().prefix("reference-root-").tempdir_in(folder).map_err(|e| e.to_string())?;
    let data = root.path().join("dlssnr-amd");
    std::fs::create_dir(&data).map_err(|e| e.to_string())?;
    std::fs::create_dir(data.join("model")).map_err(|e| e.to_string())?;
    link_tree(&folder.join("dlssnr-amd/shaders"), &data.join("shaders"))?;
    if model.is_optimized() {
        let target = data.join(model.name());
        std::fs::create_dir(&target).map_err(|e| e.to_string())?;
        link_tree(&folder.join("dlssnr-amd").join(model.name()).join("shaders"), &target.join("shaders"))?;
    }
    let weights = format!("{}.bin", model.name());
    std::fs::hard_link(folder.join("dlssnr-amd").join(&weights), data.join(weights)).map_err(|e| format!("prepared user model is missing/unlinkable: {e}"))?;
    std::fs::write(
        root.path().join("dlssnr-amd.ini"),
        format!("[Network]\nHistory Precision={}\nMotion Without Depth={}\n", precision_name(precision), u8::from(!depth)),
    )
    .map_err(|e| e.to_string())?;
    Ok(root)
}
impl Drop for Original {
    fn drop(&mut self) {
        self.close();
        if self.ctx.stalled() {
            // The original resources can still be in flight. Retain its code
            // and objects until this process tears down the entire device.
            if let Some(library) = self.library.take() {
                std::mem::forget(library);
            }
        }
    }
}

fn range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)
}
fn layers() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1)
}
unsafe fn barrier(d: &ash::Device, cmd: vk::CommandBuffer, image: vk::Image, first: bool) {
    let b = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(if first { vk::AccessFlags2::empty() } else { vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE })
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(if first { vk::ImageLayout::UNDEFINED } else { vk::ImageLayout::GENERAL })
        .new_layout(vk::ImageLayout::GENERAL)
        .image(image)
        .subresource_range(range())
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
    // SAFETY: serialized test-only image and live command buffer.
    unsafe {
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
    }
}
// Exact fixed input words: dyadic float32, varying alpha, integer frame shift.
// The same Rust driver supplies both hosts; no image decoder/conversion differs.
fn pixel(x: u32, y: u32, frame: u32) -> [f32; 4] {
    let x = x.wrapping_add(if frame < 3 { 0 } else { frame - 2 });
    let a = ((x.wrapping_mul(13) ^ y.wrapping_mul(29) ^ (x / 23).wrapping_mul(71)) & 1023) as f32 / 1024.;
    [a, ((y.wrapping_mul(7) ^ x.wrapping_mul(19)) & 1023) as f32 / 1024., ((x + y) & 1023) as f32 / 1024., ((x ^ y) & 255) as f32 / 256.]
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FixtureFormat {
    Float32,
    Rgba8,
    Bgra8,
    Packed8,
    SrgbRgba8,
    SrgbBgra8,
    SrgbPacked8,
}
impl FixtureFormat {
    const ALL: [Self; 7] = [Self::Float32, Self::Rgba8, Self::Bgra8, Self::Packed8, Self::SrgbRgba8, Self::SrgbBgra8, Self::SrgbPacked8];
    fn name(self) -> &'static str {
        match self {
            Self::Float32 => "rgba32f",
            Self::Rgba8 => "rgba8",
            Self::Bgra8 => "bgra8",
            Self::Packed8 => "packed8",
            Self::SrgbRgba8 => "srgba8",
            Self::SrgbBgra8 => "sbgra8",
            Self::SrgbPacked8 => "spacked8",
        }
    }
    fn vk(self) -> vk::Format {
        match self {
            Self::Float32 => vk::Format::R32G32B32A32_SFLOAT,
            Self::Rgba8 => vk::Format::R8G8B8A8_UNORM,
            Self::Bgra8 => vk::Format::B8G8R8A8_UNORM,
            Self::Packed8 => vk::Format::A8B8G8R8_UNORM_PACK32,
            Self::SrgbRgba8 => vk::Format::R8G8B8A8_SRGB,
            Self::SrgbBgra8 => vk::Format::B8G8R8A8_SRGB,
            Self::SrgbPacked8 => vk::Format::A8B8G8R8_SRGB_PACK32,
        }
    }
    fn bytes(self) -> usize {
        if self == Self::Float32 {
            16
        } else {
            4
        }
    }
    fn parse(s: &str) -> Result<Self, String> {
        Self::ALL.into_iter().find(|f| f.name() == s).ok_or("unknown fixture format".into())
    }
    fn encode(self, p: [f32; 4], bytes: &mut [u8]) {
        if self == Self::Float32 {
            for (c, v) in p.into_iter().enumerate() {
                bytes[c * 4..c * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        } else {
            for (c, v) in p.into_iter().enumerate() {
                let stored = if matches!(self, Self::Bgra8 | Self::SrgbBgra8) && c < 3 { 2 - c } else { c };
                bytes[stored] = (v * 255.).round() as u8;
            }
        }
    }
}
#[derive(Clone, Copy)]
struct CaseOptions {
    precision: History,
    format: FixtureFormat,
    engine: bool,
    sampled: bool,
    point: bool,
    regions: bool,
}
struct CropFixtures {
    input: Image,
    output: Image,
}
fn fixture_region(image: &Image, size: [u32; 2], origin: [u32; 2]) -> Region {
    Region { origin, size, ..Region::whole(image.raw(), image.format(), image.extent()) }
}
/// Test-only equivalent of giving ORIGINAL's whole-frame API a colour crop.
/// It sees precisely the same pixels as Rust's native Region interface. These
/// two staging images/copies are part of the reference harness, not ORIGINAL.
unsafe fn copy_region(ctx: &Context, cmd: vk::CommandBuffer, source: Region, target: Region) {
    // SAFETY: caller supplies prevalidated, retained equal-size/format fixture
    // regions with transfer usage on this queue, both in GENERAL.
    unsafe {
        barrier(ctx.device(), cmd, source.image, false);
        barrier(ctx.device(), cmd, target.image, false);
        let offset = |p: [u32; 2]| vk::Offset3D { x: p[0] as i32, y: p[1] as i32, z: 0 };
        let copy = vk::ImageCopy::default()
            .src_subresource(layers())
            .dst_subresource(layers())
            .src_offset(offset(source.origin))
            .dst_offset(offset(target.origin))
            .extent(vk::Extent3D { width: source.size[0], height: source.size[1], depth: 1 });
        ctx.device().cmd_copy_image(cmd, source.image, vk::ImageLayout::GENERAL, target.image, vk::ImageLayout::GENERAL, &[copy]);
        barrier(ctx.device(), cmd, source.image, false);
        barrier(ctx.device(), cmd, target.image, false);
    }
}
fn check_zero_border(path: &Path, region: Region, stride: usize) -> Result<(), String> {
    let mut input = std::io::BufReader::new(File::open(path).map_err(|e| e.to_string())?);
    let mut row = vec![0u8; region.extent[0] as usize * stride];
    for y in 0..region.extent[1] {
        input.read_exact(&mut row).map_err(|e| e.to_string())?;
        for x in 0..region.extent[0] {
            if (region.origin[0]..region.origin[0] + region.size[0]).contains(&x) && (region.origin[1]..region.origin[1] + region.size[1]).contains(&y) {
                continue;
            }
            if row[x as usize * stride..(x as usize + 1) * stride].iter().any(|&byte| byte != 0) {
                return Err(format!("neural target border changed at {x},{y}"));
            }
        }
    }
    Ok(())
}
struct EngineFixtures {
    target: Image,
    motion: Image,
    depth: Image,
}
impl EngineFixtures {
    fn new(ctx: &Arc<Context>, size: [u32; 2], format: vk::Format, regions: bool) -> Result<Self, String> {
        Ok(Self {
            target: ctx.image(if regions { [size[0] + 10, size[1] + 8] } else { size }, format, false, false)?,
            motion: ctx.image([size[0] / 2 + 8, size[1] / 2 + 6], vk::Format::R32G32_SFLOAT, true, false)?,
            depth: ctx.image([size[0] + 8, size[1] + 6], vk::Format::R32_SFLOAT, false, false)?,
        })
    }
    fn motion_region(&self, size: [u32; 2]) -> Region {
        Region { origin: [3, 2], size: [size[0] / 2, size[1] / 2], ..Region::whole(self.motion.raw(), self.motion.format(), self.motion.extent()) }
    }
    fn depth_region(&self, size: [u32; 2]) -> Region {
        Region { origin: [2, 3], size, ..Region::whole(self.depth.raw(), self.depth.format(), self.depth.extent()) }
    }
}
fn fixture_stride(format: vk::Format) -> Result<usize, String> {
    if format == vk::Format::R32G32_SFLOAT {
        return Ok(8);
    }
    if format == vk::Format::R32_SFLOAT {
        return Ok(4);
    }
    FixtureFormat::ALL.into_iter().find(|f| f.vk() == format).map(FixtureFormat::bytes).ok_or("unsupported fixture format".into())
}
fn encode_fixture(format: vk::Format, x: u32, y: u32, frame: u32, bytes: &mut [u8]) -> Result<(), String> {
    if format == vk::Format::R32G32_SFLOAT {
        // Backward pixel-space vectors, with a silhouette and nonzero border
        // values so using the whole allocation fails the comparison.
        let dx = if frame < 3 {
            0.
        } else if (x / 19 + y / 13).is_multiple_of(2) {
            -1.
        } else {
            2.
        };
        bytes[..4].copy_from_slice(&f32::to_le_bytes(dx));
        bytes[4..8].copy_from_slice(&f32::to_le_bytes(if y.is_multiple_of(7) { 1. } else { 0. }));
    } else if format == vk::Format::R32_SFLOAT {
        bytes[..4].copy_from_slice(&(((x / 17 + y / 11) % 31) as f32 / 32.).to_le_bytes());
    } else {
        FixtureFormat::ALL.into_iter().find(|f| f.vk() == format).ok_or("unsupported fixture format")?.encode(pixel(x, y, frame), bytes);
    }
    Ok(())
}
fn transfer(
    ctx: &Arc<Context>,
    image: &Image,
    stage: &mut neural_forge_amd_network::memory::Buffer,
    frame: u32,
    output: Option<&Path>,
) -> Result<String, String> {
    let [w, h] = image.extent();
    let stride = fixture_stride(image.format())?;
    let row = w as usize * stride;
    let rows = (stage.bytes() as usize / row).max(1);
    let mut file = output.map(File::create).transpose().map_err(|e| e.to_string())?;
    let mut hash = Sha256::new();
    for y in (0..h as usize).step_by(rows) {
        let n = rows.min(h as usize - y);
        let len = row * n;
        if output.is_none() {
            // SAFETY: no pending use; the previous chunk was fully completed.
            let bytes = unsafe { stage.mapped_mut() }?;
            for yy in 0..n {
                for x in 0..w as usize {
                    let at = yy * row + x * stride;
                    encode_fixture(image.format(), x as u32, (y + yy) as u32, frame, &mut bytes[at..at + stride])?;
                }
            }
            hash.update(&bytes[..len]);
        }
        // SAFETY: both resources are live/exclusive and each private command
        // buffer is completed and destroyed before staging is reused.
        unsafe {
            ctx.submit(|cmd| {
                barrier(ctx.device(), cmd, image.raw(), false);
                let region = vk::BufferImageCopy::default()
                    .image_subresource(layers())
                    .image_offset(vk::Offset3D { x: 0, y: y as i32, z: 0 })
                    .image_extent(vk::Extent3D { width: w, height: n as u32, depth: 1 });
                if output.is_none() {
                    ctx.device().cmd_copy_buffer_to_image(cmd, stage.raw(), image.raw(), vk::ImageLayout::GENERAL, &[region]);
                } else {
                    ctx.device().cmd_copy_image_to_buffer(cmd, image.raw(), vk::ImageLayout::GENERAL, stage.raw(), &[region]);
                }
                let b = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_READ)];
                ctx.device().cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
                Ok(())
            })
        }?;
        if let Some(file) = &mut file {
            // SAFETY: completed coherent readback; staging is exclusively held.
            let bytes = &unsafe { stage.mapped_mut() }?[..len];
            file.write_all(bytes).map_err(|e| e.to_string())?;
            hash.update(bytes);
        }
    }
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}
struct Queries {
    ctx: Arc<Context>,
    raw: vk::QueryPool,
}
impl Drop for Queries {
    fn drop(&mut self) {
        if !self.ctx.stalled() {
            // SAFETY: every test submit completed and its recording was freed.
            unsafe {
                self.ctx.device().destroy_query_pool(self.raw, None);
            }
        }
    }
}
fn check_free(budgets: &[HeapBudget], limit: u64) -> Result<(), String> {
    let free = budgets.iter().filter(|b| b.device_local).map(|b| b.free()).max().unwrap_or(0);
    const HEADROOM: u64 = 256 << 20;
    if limit == 0 || free < limit.checked_add(HEADROOM).ok_or("memory limit overflow")? {
        return Err(format!("free VRAM {free} is below limit {limit} plus driver headroom {HEADROOM}"));
    }
    Ok(())
}
/// Observed local heap increase, including whatever driver/pipeline memory the
/// budget reports. Sampling misses transients; it is separate from exact
/// explicit peak accounting and must not be labelled the true driver peak.
fn sampled_increase(baseline: &[HeapBudget], current: &[HeapBudget]) -> u64 {
    current.iter().zip(baseline).filter(|(b, _)| b.device_local).map(|(b, a)| b.usage.saturating_sub(a.usage)).sum()
}
fn case(host: &str, folder: &Path, model: Model, size: [u32; 2], limit: u64, output: &Path, options: CaseOptions) -> Result<(), String> {
    let CaseOptions { precision, format, engine: engine_mode, sampled, point, regions } = options;
    if ((sampled || regions) && !engine_mode) || (point && !sampled) {
        return Err("sampled/region fixtures require engine inputs; point requires sampled motion".into());
    }
    if engine_mode && size.iter().any(|&v| v < 2) {
        return Err("engine fixtures require an extent of at least 2x2".into());
    }
    std::fs::create_dir_all(output).map_err(|e| e.to_string())?;
    let dev = Device::open(Some(limit))?;
    let ctx = dev.context(limit)?;
    let initial = ctx.heap_budgets();
    check_free(&initial, limit)?;
    let mut sampled_peak = sampled_increase(&dev.before_device, &initial);
    let image = ctx.image(if regions { [size[0] + 8, size[1] + 6] } else { size }, format.vk(), false, false)?;
    let engine = if engine_mode { Some(EngineFixtures::new(&ctx, size, format.vk(), regions)?) } else { None };
    let colour_region = fixture_region(&image, size, if regions { [3, 2] } else { [0; 2] });
    let target_region = engine.as_ref().map(|e| fixture_region(&e.target, size, if regions { [5, 4] } else { [0; 2] }));
    colour_region.validate()?;
    if let Some(target) = target_region {
        target.validate()?;
    }
    let crop = if regions && host == "original" {
        Some(CropFixtures { input: ctx.image(size, format.vk(), false, false)?, output: ctx.image(size, format.vk(), false, false)? })
    } else {
        None
    };
    let mut stage = ctx.buffer(16 << 20, MemoryKind::Staging)?;
    let fixture_live = ctx.allocation_stats().live_bytes;
    sampled_peak = sampled_peak.max(sampled_increase(&dev.before_device, &ctx.heap_budgets()));
    // SAFETY: fresh test image; the setup submit destroys its recording.
    unsafe {
        ctx.submit(|cmd| {
            barrier(ctx.device(), cmd, image.raw(), true);
            if let Some(e) = &engine {
                for image in [&e.target, &e.motion, &e.depth] {
                    barrier(ctx.device(), cmd, image.raw(), true);
                }
                ctx.device().cmd_clear_color_image(cmd, e.target.raw(), vk::ImageLayout::GENERAL, &vk::ClearColorValue { uint32: [0; 4] }, &[range()]);
            }
            if let Some(c) = &crop {
                barrier(ctx.device(), cmd, c.input.raw(), true);
                barrier(ctx.device(), cmd, c.output.raw(), true);
            }
            Ok(())
        })
    }?;
    let start = Instant::now();
    let mut rust = None;
    let mut original = None;
    if host == "rust" {
        // SAFETY: this case retains the device; each submit completes and
        // destroys its command pool, before owner replacement/destruction.
        let mut runtime = unsafe {
            Runtime::open(
                &ctx,
                model,
                &folder.join("dlssnr-amd").join(format!("{}.bin", model.name())),
                &folder.join("neural-forge-amd-pipelines.cache"),
                512 << 20,
            )
        }?;
        if let Some(notice) = runtime.cache_notice() {
            eprintln!("AMD shader cache: {notice}");
        }
        unsafe {
            runtime.build_size(
                Build { size, history: precision, depth: engine_mode, colour_format: format.vk(), max_weight_bytes: 512 << 20 },
                &|done, total| {
                    eprintln!("Preparing AMD shaders: {done} of {total}");
                },
            )
        }?;
        if sampled {
            let e = engine.as_ref().ok_or("sampled motion requires engine fixtures")?;
            // SAFETY: immutable test image survives runtime and all completed,
            // freed submit command pools; setup runs before frame recording.
            unsafe {
                let sampling = if point { Sampling::Point } else { Sampling::Temporal };
                let view = SampledView::new(&ctx, e.motion_region(size), vk::ImageUsageFlags::SAMPLED, sampling)?;
                runtime.owner_mut().ok_or("AMD runtime has no built frame")?.set_sampled_motion(Some(view))?;
            }
        }
        if let Some(notice) = runtime.cache_notice() {
            eprintln!("AMD shader cache: {notice}");
        }
        rust = Some(runtime);
    } else {
        original = Some(Original::new(
            &dev,
            &ctx,
            folder,
            model,
            size,
            limit.checked_sub(ctx.allocation_stats().live_bytes).ok_or("fixtures exceed memory limit")?,
            options,
        )?);
    }
    println!(
        "build host={host} model={} size={}x{} history={} format={} engine={engine_mode} sampled={sampled} point={point} regions={regions} wall_ms={:.3}",
        model.name(),
        size[0],
        size[1],
        precision_name(precision),
        format.name(),
        start.elapsed().as_secs_f64() * 1000.
    );
    sampled_peak = sampled_peak.max(sampled_increase(&dev.before_device, &ctx.heap_budgets()));
    // SAFETY: queue advertises timestamps, private two-query pool.
    let queries = Queries {
        ctx: ctx.clone(),
        raw: unsafe { ctx.device().create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None) }
            .map_err(|e| e.to_string())?,
    };
    for frame in 0..6 {
        let source_hash = transfer(&ctx, &image, &mut stage, frame, None)?;
        let have_depth = frame % 3 != 0;
        if let Some(e) = &engine {
            transfer(&ctx, &e.motion, &mut stage, frame, None)?;
            transfer(&ctx, &e.depth, &mut stage, frame, None)?;
        }
        let before = Instant::now();
        // SAFETY: private serialized frame, all referenced resources survive
        // submit and its command pool is destroyed before the next frame.
        unsafe {
            ctx.submit(|cmd| {
                ctx.device().cmd_reset_query_pool(cmd, queries.raw, 0, 2);
                ctx.device().cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, queries.raw, 0);
                if let Some(runtime) = &mut rust {
                    let owner = runtime.owner_mut().ok_or("AMD runtime has no built frame")?;
                    let c = Controls { style: frame % 3, intensity: if frame == 4 { 1.3 } else { 1. }, ..Controls::default() };
                    // Domain changes close history/restart the seed without
                    // applying a colour transform inside either network host.
                    let motion = engine.as_ref().map_or(Motion::Estimate, |e| Motion::EngineRegion {
                        source: e.motion_region(size),
                        scale: [1. / size[0] as f32, 1. / size[1] as f32],
                    });
                    let depth = engine.as_ref().filter(|_| have_depth).map(|e| Depth { source: e.depth_region(size), inverted: frame % 2 != 0 });
                    owner.begin_frame(
                        cmd,
                        Frame { colour: colour_region, target: target_region },
                        &c,
                        &Temporal { motion, depth, reset: frame == 0 || frame == 3, reversible: if frame < 4 { 0 } else { 2 }, ..Temporal::default() },
                    )?;
                    owner.record_graph(cmd)?;
                    owner.end(cmd)?;
                } else if let Some(o) = &original {
                    if let Some(c) = &crop {
                        copy_region(&ctx, cmd, colour_region, Region::whole(c.input.raw(), format.vk(), size));
                    }
                    let f = CardFrame {
                        command: cmd.as_raw(),
                        colour: crop.as_ref().map_or(image.raw(), |c| c.input.raw()).as_raw(),
                        target: crop.as_ref().map_or_else(|| engine.as_ref().map_or(0, |e| e.target.raw().as_raw()), |c| c.output.raw().as_raw()),
                        motion: engine.as_ref().map_or(0, |e| e.motion.raw().as_raw()),
                        depth: engine.as_ref().filter(|_| have_depth).map_or(0, |e| e.depth.raw().as_raw()),
                        width: size[0],
                        height: size[1],
                        frame,
                    };
                    if (o.record)(o.ptr, &f) != 0 {
                        return Err(CStr::from_ptr((o.error)()).to_string_lossy().into_owned());
                    }
                    if let Some(c) = &crop {
                        copy_region(&ctx, cmd, Region::whole(c.output.raw(), format.vk(), size), target_region.ok_or("region fixtures need a target")?);
                    }
                }
                ctx.device().cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, queries.raw, 1);
                Ok(())
            })
        }?;
        let wall = before.elapsed().as_secs_f64() * 1000.;
        let mut stamps = [0u64; 2];
        // SAFETY: preceding submission completed both queries; output has 16 bytes.
        unsafe { ctx.device().get_query_pool_results(queries.raw, 0, &mut stamps, vk::QueryResultFlags::TYPE_64) }.map_err(|e| e.to_string())?;
        let bits = ctx.support.queues[dev.family as usize].timestamp_valid_bits;
        let mask = u64::MAX >> (64 - bits);
        let gpu = (stamps[1].wrapping_sub(stamps[0]) & mask) as f64 * f64::from(ctx.support.properties.limits.timestamp_period) / 1e6;
        let answer = engine.as_ref().map_or(&image, |e| &e.target);
        let sha = transfer(&ctx, answer, &mut stage, frame, Some(&output.join(format!("frame-{frame}.raw"))))?;
        if regions {
            check_zero_border(&output.join(format!("frame-{frame}.raw")), target_region.ok_or("region fixtures need a target")?, format.bytes())?;
        }
        if engine_mode {
            let path = output.join("source-preservation.raw");
            let after = transfer(&ctx, &image, &mut stage, frame, Some(&path))?;
            if after != source_hash {
                return Err(format!("{host} modified separate-target source on frame {frame}"));
            }
            std::fs::remove_file(path).map_err(|e| e.to_string())?;
        }
        let budget = ctx.heap_budgets();
        sampled_peak = sampled_peak.max(sampled_increase(&dev.before_device, &budget));
        if let Some(runtime) = &rust {
            // SAFETY: the frame submit and readback have fully completed;
            // Context destroyed both recordings before this diagnostic submit.
            unsafe { runtime.owner().ok_or("AMD runtime has no built frame")?.graph().check_completed(frame + 1) }?;
        }
        println!("frame={frame} sha256={sha} gpu_ms={gpu:.6} submit_wall_ms={wall:.3} heap={budget:?}");
    }
    drop(rust);
    let (cpp_live, cpp_peak) = if let Some(o) = &mut original {
        o.close();
        let s = o.stats();
        (s[0], s[1])
    } else {
        (0, 0)
    };
    drop(stage);
    drop(image);
    drop(engine);
    drop(crop);
    drop(queries);
    let stats = ctx.allocation_stats();
    let peak = if host == "original" { fixture_live + cpp_peak } else { stats.peak_bytes };
    let after_close = ctx.heap_budgets();
    sampled_peak = sampled_peak.max(sampled_increase(&dev.before_device, &after_close));
    println!("memory combined_explicit_peak={peak} explicit_peak={} explicit_after_close={} original_peak={cpp_peak} original_after_close={cpp_live} sampled_local_heap_increase_peak={sampled_peak} heap_before_device={:?} heap_before={initial:?} heap_after_close={after_close:?}",stats.peak_bytes,stats.live_bytes,dev.before_device);
    if stats.live_bytes != 0 || cpp_live != 0 {
        return Err("explicit memory remains after closing the frame owner".into());
    }
    Ok(())
}
fn equal(a: &Path, b: &Path) -> Result<bool, String> {
    let mut a = File::open(a).map_err(|e| e.to_string())?;
    let mut b = File::open(b).map_err(|e| e.to_string())?;
    let mut remaining = a.metadata().map_err(|e| e.to_string())?.len();
    if remaining != b.metadata().map_err(|e| e.to_string())?.len() {
        return Ok(false);
    }
    let mut x = [0; 65536];
    let mut y = [0; 65536];
    while remaining != 0 {
        let n = remaining.min(x.len() as u64) as usize;
        a.read_exact(&mut x[..n]).map_err(|e| e.to_string())?;
        b.read_exact(&mut y[..n]).map_err(|e| e.to_string())?;
        if x[..n] != y[..n] {
            return Ok(false);
        }
        remaining -= n as u64;
    }
    Ok(true)
}
fn model(s: &str) -> Result<Model, String> {
    Model::ALL.into_iter().find(|m| m.name() == s).ok_or("unknown model; use its CC_* name".into())
}
fn precision(s: &str) -> Result<History, String> {
    match s {
        "16" => Ok(History::Float16),
        "32" => Ok(History::Float32),
        _ => Err("history precision must be 16 or 32".into()),
    }
}
fn precision_name(precision: History) -> &'static str {
    match precision {
        History::Float16 => "16",
        History::Float32 => "32",
    }
}
fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if std::env::vars_os().any(|(key, _)| key.to_str().is_some_and(|s| s.starts_with("NR_") || s.starts_with("DLSSNR_"))) {
        return Err("clear upstream NR_* / DLSSNR_* overrides before the controlled card comparison".into());
    }
    let scratch = tempfile::Builder::new().prefix("neural-forge-amd-card-").tempdir().map_err(|e| e.to_string())?;
    // SAFETY: before threads or loader initialization in this process. Children
    // also make private XDG roots; no installer/CLI or user directories are read.
    for (name, dir) in
        [("XDG_CONFIG_HOME", "config"), ("XDG_CACHE_HOME", "cache"), ("XDG_DATA_HOME", "data"), ("XDG_STATE_HOME", "state"), ("XDG_RUNTIME_DIR", "runtime")]
    {
        let path = scratch.path().join(dir);
        std::fs::create_dir_all(&path).map_err(|e| e.to_string())?;
        unsafe {
            std::env::set_var(name, path);
        }
    }
    if args == ["--probe"] {
        let _ = Device::open(None)?;
        println!("RDNA 4 RADV admission passed; no shader executed");
        return Ok(());
    }
    if args.len() == 2 && args[0] == "--check-bundle" {
        // SAFETY: test-only library loading/ABI query creates no Vulkan object.
        unsafe {
            let library = libloading::Library::new(Path::new(&args[1]).join("original-host.so")).map_err(|e| e.to_string())?;
            check_abi(&library)?;
            let size: libloading::Symbol<'_, unsafe extern "C" fn() -> u32> = library.get(b"nfamd_config_size\0").map_err(|e| e.to_string())?;
            if size() as usize != std::mem::size_of::<CardConfig>() {
                return Err("original host ABI size mismatch".into());
            }
            let size: libloading::Symbol<'_, unsafe extern "C" fn() -> u32> = library.get(b"nfamd_frame_size\0").map_err(|e| e.to_string())?;
            if size() as usize != std::mem::size_of::<CardFrame>() {
                return Err("original frame ABI size mismatch".into());
            }
            for name in [b"nfamd_open\0".as_slice(), b"nfamd_record\0", b"nfamd_close\0", b"nfamd_error\0", b"nfamd_stats\0"] {
                let _: libloading::Symbol<'_, unsafe extern "C" fn()> = library.get(name).map_err(|e| e.to_string())?;
            }
        }
        println!("Original host library/ABI loaded; no Vulkan object or shader");
        return Ok(());
    }
    if matches!(args.len(), 3 | 4)
        && matches!(args[0].as_str(), "compare" | "compare-formats" | "compare-engine" | "compare-sampled" | "compare-point" | "compare-regions")
    {
        let folder = std::fs::canonicalize(&args[1]).map_err(|e| e.to_string())?;
        let report_path = folder.join(match args[0].as_str() {
            "compare-formats" => "comparison-formats.txt",
            "compare-engine" => "comparison-engine.txt",
            "compare-sampled" => "comparison-sampled.txt",
            "compare-point" => "comparison-point.txt",
            "compare-regions" => "comparison-regions.txt",
            _ => "comparison.txt",
        });
        let mut report = File::create(&report_path).map_err(|e| e.to_string())?;
        let precisions = if args.len() == 4 { vec![precision(&args[3])?] } else { vec![History::Float16, History::Float32] };
        let formats = if args[0] == "compare-formats" { FixtureFormat::ALL.as_slice() } else { &FixtureFormat::ALL[..1] };
        for precision in &precisions {
            for format in formats {
                for model in Model::ALL {
                    for [w, h] in [[1920, 1080], [2560, 1440], [1921, 1081], [2561, 1441]] {
                        let temp = tempfile::Builder::new().prefix("outputs-").tempdir_in(&folder).map_err(|e| e.to_string())?;
                        for host in ["rust", "original"] {
                            writeln!(
                                report,
                                "CASE host={host} model={} {w}x{h} history={} format={} suite={}",
                                model.name(),
                                precision_name(*precision),
                                format.name(),
                                args[0]
                            )
                            .map_err(|e| e.to_string())?;
                            report.flush().map_err(|e| e.to_string())?;
                            let output = Command::new(std::env::current_exe().map_err(|e| e.to_string())?)
                                .arg(host)
                                .arg(&folder)
                                .arg(model.name())
                                .arg(w.to_string())
                                .arg(h.to_string())
                                .arg(&args[2])
                                .arg(temp.path().join(host))
                                .arg(precision_name(*precision))
                                .arg(format.name())
                                .arg(match args[0].as_str() {
                                    "compare-engine" => "engine",
                                    "compare-sampled" => "sampled",
                                    "compare-point" => "point",
                                    "compare-regions" => "regions",
                                    _ => "estimate",
                                })
                                .output()
                                .map_err(|e| e.to_string())?;
                            report.write_all(&output.stdout).map_err(|e| e.to_string())?;
                            report.write_all(&output.stderr).map_err(|e| e.to_string())?;
                            report.flush().map_err(|e| e.to_string())?;
                            std::io::stderr().write_all(&output.stderr).map_err(|e| e.to_string())?;
                            if !output.status.success() {
                                writeln!(report, "FAILED {host}: {}", output.status).map_err(|e| e.to_string())?;
                                let kept = temp.keep();
                                return Err(format!("{host} failed; outputs kept at {}", kept.display()));
                            }
                        }
                        for f in 0..6 {
                            let name = format!("frame-{f}.raw");
                            let compared = equal(&temp.path().join("rust").join(&name), &temp.path().join("original").join(&name));
                            if compared != Ok(true) {
                                let kept = temp.keep();
                                writeln!(report, "FAILED frame {f}: {compared:?}; retained {}", kept.display()).map_err(|e| e.to_string())?;
                                return Err(format!(
                                    "{} {w}x{h} history={} frame {f} differs; kept at {}",
                                    model.name(),
                                    precision_name(*precision),
                                    kept.display()
                                ));
                            }
                        }
                        writeln!(
                            report,
                            "MATCH {} {w}x{h} history={} format={} all 6 frames (byte comparison)",
                            model.name(),
                            precision_name(*precision),
                            format.name()
                        )
                        .map_err(|e| e.to_string())?;
                    }
                }
            }
        }
        println!("{} frame pairs matched byte for byte; {}", 96 * precisions.len() * formats.len(), report_path.display());
        return Ok(());
    }
    if !matches!(args.len(), 7..=10) || !matches!(args[0].as_str(), "rust" | "original") {
        return Err(
            "usage: card --probe | --check-bundle FOLDER | compare|compare-formats|compare-engine|compare-sampled|compare-point|compare-regions FOLDER LIMIT_MIB [16|32] | rust|original FOLDER CC_MODEL WIDTH HEIGHT LIMIT_MIB OUTPUT_DIR [16|32 [FORMAT [engine|sampled|point|regions|estimate]]]".into()
        );
    }
    let number = |i: usize| args[i].parse::<u32>().map_err(|e| e.to_string());
    let size = [number(3)?, number(4)?];
    let limit = u64::from(number(5)?) * 1024 * 1024;
    if size.contains(&0) || size.iter().any(|&n| n > 16384) || limit == 0 {
        return Err("invalid extent or memory limit".into());
    }
    case(
        &args[0],
        &std::fs::canonicalize(&args[1]).map_err(|e| e.to_string())?,
        model(&args[2])?,
        size,
        limit,
        &PathBuf::from(&args[6]),
        CaseOptions {
            precision: if args.len() >= 8 { precision(&args[7])? } else { History::Float16 },
            format: if args.len() >= 9 { FixtureFormat::parse(&args[8])? } else { FixtureFormat::Float32 },
            engine: if args.len() == 10 {
                match args[9].as_str() {
                    "engine" | "sampled" | "point" | "regions" => true,
                    "estimate" => false,
                    _ => return Err("motion fixture must be engine, sampled, point, regions or estimate".into()),
                }
            } else {
                false
            },
            sampled: args.len() == 10 && matches!(args[9].as_str(), "sampled" | "point"),
            point: args.len() == 10 && args[9] == "point",
            regions: args.len() == 10 && args[9] == "regions",
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn neural_region_border_check_detects_writes_outside_crop_and_truncated_output() {
        let root = tempfile::tempdir_in(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.tracker")).unwrap();
        let path = root.path().join("pixels.raw");
        let region = Region { origin: [1, 1], size: [2, 2], ..Region::whole(vk::Image::from_raw(1), vk::Format::R8G8B8A8_UNORM, [6, 5]) };
        let mut bytes = vec![0u8; 6 * 5 * 4];
        for y in 1..3 {
            for x in 1..3 {
                bytes[(y * 6 + x) * 4..(y * 6 + x + 1) * 4].fill(137);
            }
        }
        std::fs::write(&path, &bytes).unwrap();
        check_zero_border(&path, region, 4).unwrap();
        bytes[0] = 1;
        std::fs::write(&path, &bytes).unwrap();
        assert!(check_zero_border(&path, region, 4).unwrap_err().contains("0,0"));
        std::fs::write(&path, &bytes[..3]).unwrap();
        assert!(check_zero_border(&path, region, 4).is_err());
    }
    #[test]
    fn fixture_formats_preserve_alpha_channel_order_and_raw_srgb_bytes() {
        let p = [0., 0.5, 1., 0.25];
        for f in FixtureFormat::ALL {
            assert_eq!(FixtureFormat::parse(f.name()).unwrap(), f);
            assert_eq!(fixture_stride(f.vk()).unwrap(), f.bytes());
            let mut bytes = vec![0; f.bytes()];
            f.encode(p, &mut bytes);
            let expected = if f == FixtureFormat::Float32 {
                p.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>()
            } else if matches!(f, FixtureFormat::Bgra8 | FixtureFormat::SrgbBgra8) {
                vec![255, 128, 0, 64]
            } else {
                vec![0, 128, 255, 64]
            };
            assert_eq!(bytes, expected, "{f:?}");
        }
        assert!(FixtureFormat::parse("srgb-decoded").is_err());
        assert!(fixture_stride(vk::Format::D32_SFLOAT).is_err());
        let mut mv = [0; 8];
        encode_fixture(vk::Format::R32G32_SFLOAT, 3, 2, 0, &mut mv).unwrap();
        assert_eq!(mv, [0; 8]);
        encode_fixture(vk::Format::R32G32_SFLOAT, 3, 2, 4, &mut mv).unwrap();
        assert_eq!(f32::from_le_bytes(mv[..4].try_into().unwrap()), -1.);
        let mut depth = [0; 4];
        encode_fixture(vk::Format::R32_SFLOAT, 17, 11, 0, &mut depth).unwrap();
        assert_eq!(f32::from_le_bytes(depth), 2. / 32.);
    }
    #[test]
    fn budget_admission_needs_local_free_space_and_headroom_before_device_creation() {
        let limit = 4096 << 20;
        let enough = HeapBudget { budget: limit + (256 << 20), usage: 0, device_local: true };
        assert!(check_free(&[enough], limit).is_ok());
        assert!(check_free(&[HeapBudget { usage: 1, ..enough }], limit).is_err());
        assert!(check_free(&[HeapBudget { device_local: false, ..enough }], limit).is_err());
        assert!(check_free(&[enough], 0).is_err());
        assert!(check_free(&[enough], u64::MAX).is_err());
        let before = [HeapBudget { usage: 100, device_local: true, ..enough }, HeapBudget { usage: 10, device_local: false, ..enough }];
        let after = [HeapBudget { usage: 150, ..before[0] }, HeapBudget { usage: 999, ..before[1] }];
        assert_eq!(sampled_increase(&before, &after), 50, "system staging is not local VRAM");
        assert_eq!(sampled_increase(&after, &before), 0, "another process releasing memory must not underflow");
    }
    #[test]
    #[ignore = "explicit lavapipe ICD only; admission must reject before device creation"]
    fn admission_rejects_lavapipe() {
        assert!(std::env::var("VK_DRIVER_FILES").is_ok_and(|p| p.ends_with("/lvp_icd.json")));
        let error = Device::open(None).err().expect("lavapipe must not be admitted");
        assert!(error.contains("supported RDNA 4 RADV GPU; found 0"), "{error}");
        println!("{error}; no device or shader created");
    }
    #[test]
    fn reference_precision_is_private_and_canonical_shader_paths_stay_inside_root() {
        use std::os::unix::fs::MetadataExt;
        let folder = tempfile::tempdir().unwrap();
        let data = folder.path().join("dlssnr-amd");
        std::fs::create_dir_all(data.join("shaders/temporal")).unwrap();
        std::fs::write(data.join("shaders/temporal/pre.spv"), b"synthetic shader path fixture").unwrap();
        std::fs::write(data.join("pipeline.cache"), b"shared cache must not be linked").unwrap();
        std::fs::write(folder.path().join("dlssnr-amd.ini"), b"shared ini must stay unchanged").unwrap();
        for model in Model::ALL {
            let weights = data.join(format!("{}.bin", model.name()));
            std::fs::write(&weights, b"synthetic model path fixture, no NVIDIA material").unwrap();
            if model.is_optimized() {
                let shaders = data.join(model.name()).join("shaders/temporal");
                std::fs::create_dir_all(&shaders).unwrap();
                std::fs::write(shaders.join("pre.spv"), b"synthetic optimized shader path fixture").unwrap();
            }
            for history in [History::Float16, History::Float32] {
                let root = reference_root(folder.path(), model, history, false).unwrap();
                let path = root.path().to_owned();
                let linked = root.path().join("dlssnr-amd");
                let shader = std::fs::canonicalize(linked.join("shaders/temporal/pre.spv")).unwrap();
                assert!(shader.starts_with(std::fs::canonicalize(root.path()).unwrap()), "original Runtime rejects shaders outside its root");
                assert_eq!(std::fs::metadata(&weights).unwrap().ino(), std::fs::metadata(linked.join(format!("{}.bin", model.name()))).unwrap().ino());
                assert!(!linked.join("pipeline.cache").exists());
                assert!(std::fs::read_to_string(root.path().join("dlssnr-amd.ini"))
                    .unwrap()
                    .contains(&format!("History Precision={}\n", precision_name(history))));
                assert_eq!(precision(precision_name(history)).unwrap(), history);
                drop(root);
                assert!(!path.exists());
                assert!(weights.is_file());
            }
        }
        assert_eq!(std::fs::read(folder.path().join("dlssnr-amd.ini")).unwrap(), b"shared ini must stay unchanged");
        assert!(precision("all").is_err());
    }
    #[test]
    fn fixture_static_prefix_translation_and_alpha_are_identical_for_both_hosts() {
        for (x, y) in [(0, 0), (1919, 1079), (2560, 1440)] {
            assert_eq!(pixel(x, y, 0), pixel(x, y, 1));
            assert_eq!(pixel(x, y, 0), pixel(x, y, 2));
            assert_eq!(pixel(x, y, 3), pixel(x + 1, y, 0));
            assert_eq!(pixel(x, y, 5), pixel(x + 3, y, 0));
        }
        assert_eq!(std::mem::size_of::<CardConfig>(), 80);
        assert_eq!(std::mem::size_of::<CardFrame>(), 56);
    }
    #[test]
    fn byte_comparison_detects_changes_and_length_across_readback_chunks() {
        let temp = tempfile::tempdir().unwrap();
        let a = temp.path().join("a");
        let b = temp.path().join("b");
        let original = vec![71; 65536 + 17];
        std::fs::write(&a, &original).unwrap();
        std::fs::write(&b, &original).unwrap();
        assert!(equal(&a, &b).unwrap());
        for at in [0, 65535, 65536, 65552] {
            let mut changed = original.clone();
            changed[at] ^= 1;
            std::fs::write(&b, &changed).unwrap();
            assert!(!equal(&a, &b).unwrap());
        }
        std::fs::write(&b, &original[..original.len() - 1]).unwrap();
        assert!(!equal(&a, &b).unwrap());
    }
}
