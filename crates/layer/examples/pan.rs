//! A deterministic panning picture that presents through a real X11 (xcb) swapchain, so the
//! Neural Forge layer engages on it the way it does on a game -- the moving counterpart to
//! `vkcube`, whose background never moves and so can never show an edit landing on the wrong
//! frame.
//!
//! The picture is a large procedural texture (multi-scale value noise, text-like glyph rows,
//! hard-edged shapes, fine stripes, smooth gradients and flat fills) that translates by
//! `--px-per-frame` in x and half that in y every frame, wrapping, bilinear-sampled so
//! fractional speeds are real sub-pixel motion. Everything is a function of the frame counter
//! alone: frame N is the same picture in every run, whatever the timing. The counter is also
//! stamped into the top-left corner (37 black/white 8x8 blocks: the magic bits 1011, the 32-bit
//! frame number most significant bit first, an even-parity bit), which `cargo xtask agreement`
//! decodes from captured originals.
//!
//! ```text
//! cargo run --release -p neural-forge-layer --example pan -- \
//!     [--width 1280] [--height 720] [--px-per-frame 2.0] [--grain 0.0] [--contrast 1.0]
//!     [--frames 0] [--present-mode fifo|immediate|mailbox] [--save DIR]
//!     [--capture-at FRAME [--capture-frames 120]]
//! ```
//!
//! `--capture-at FRAME` asks the Neural Forge layer in this process for a frame series
//! (a capture request for `--capture-frames` frames, see `crates/layer/src/series.rs`) right before frame
//! FRAME is presented, through the same shared memory the layer opens (`NEURAL_FORGE_SHM`, else
//! the default path). The layer takes the request on that very present when it is engaged by
//! then, so every run captures the same frames; pan prints the frame the series really started
//! on. Compare the runs with `cargo xtask agreement`.
//!
//! `--frames 0` runs until the window is closed (or Esc). The achieved frame rate goes to
//! stderr once a second. The picture is generated on the CPU into a host-visible staging
//! buffer (all cores) and copied into the swapchain image, which is created with
//! `TRANSFER_DST` (plus `COLOR_ATTACHMENT` when the surface allows, as a game's would).
//! Needs an X server (XWayland is fine); libxcb is loaded at run time, so nothing extra is
//! linked.

use ash::khr;
use ash::vk;
use std::ffi::{c_char, c_int, c_void, CStr};

// ---------------------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Args {
    width: u32,
    height: u32,
    px_per_frame: f32,
    grain: f32,
    contrast: f32,
    frames: u64,
    present_mode: vk::PresentModeKHR,
    /// Also write every presented frame as `DIR/<frame:06>.png` (slow; for checking the
    /// picture and building reference originals without the layer).
    save: Option<std::path::PathBuf>,
    /// Request a layer frame series of `capture_frames` frames right before presenting this frame.
    capture_at: Option<u64>,
    capture_frames: u32,
    present_times: Option<std::path::PathBuf>,
    frame_ms: u64,
    repeat_frame: bool,
    seconds: u64,
}

fn usage() -> ! {
    eprintln!(
        "usage: pan [--width W] [--height H] [--px-per-frame F] [--grain 0..1] [--contrast C] \
         [--frames N (0 = forever)] [--present-mode fifo|immediate|mailbox] [--save DIR] \
         [--capture-at FRAME [--capture-frames N (> 1, default 120)]] [--present-times CSV] [--frame-ms N] [--repeat-frame 0|1] [--seconds N]"
    );
    std::process::exit(2);
}

fn parse_args() -> Args {
    let mut a = Args {
        width: 1280,
        height: 720,
        px_per_frame: picture::PX_PER_FRAME,
        grain: 0.0,
        contrast: 1.0,
        frames: 0,
        present_mode: vk::PresentModeKHR::FIFO,
        save: None,
        capture_at: None,
        capture_frames: 120,
        present_times: None,
        frame_ms: 0,
        repeat_frame: false,
        seconds: 0,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        if flag == "-h" || flag == "--help" {
            usage();
        }
        let Some(value) = it.next() else { usage() };
        let bad = || -> ! {
            eprintln!("pan: bad value {value:?} for {flag}");
            usage()
        };
        match flag.as_str() {
            "--repeat-frame" => {
                a.repeat_frame = match value.as_str() {
                    "0" => false,
                    "1" => true,
                    _ => bad(),
                }
            }
            "--seconds" => a.seconds = value.parse().unwrap_or_else(|_| bad()),
            "--present-times" => a.present_times = Some(value.into()),
            "--frame-ms" => a.frame_ms = value.parse().unwrap_or_else(|_| bad()),
            "--width" => a.width = value.parse().unwrap_or_else(|_| bad()),
            "--height" => a.height = value.parse().unwrap_or_else(|_| bad()),
            "--px-per-frame" => a.px_per_frame = value.parse().unwrap_or_else(|_| bad()),
            "--grain" => a.grain = value.parse::<f32>().unwrap_or_else(|_| bad()).clamp(0.0, 1.0),
            "--contrast" => a.contrast = value.parse().unwrap_or_else(|_| bad()),
            "--frames" => a.frames = value.parse().unwrap_or_else(|_| bad()),
            "--save" => a.save = Some(value.into()),
            "--capture-at" => a.capture_at = Some(value.parse().unwrap_or_else(|_| bad())),
            "--capture-frames" => {
                a.capture_frames = value.parse::<u32>().ok().filter(|&n| n > 1 && n <= neural_forge_protocol::capture::MAX_FRAMES).unwrap_or_else(|| bad())
            }
            "--present-mode" => {
                a.present_mode = match value.as_str() {
                    "fifo" => vk::PresentModeKHR::FIFO,
                    "immediate" => vk::PresentModeKHR::IMMEDIATE,
                    "mailbox" => vk::PresentModeKHR::MAILBOX,
                    _ => bad(),
                }
            }
            _ => {
                eprintln!("pan: unknown flag {flag}");
                usage()
            }
        }
    }
    if a.width < STAMP_WIDTH || a.height < 2 * BLOCK {
        eprintln!("pan: the window must be at least {STAMP_WIDTH}x{} for the frame stamp", 2 * BLOCK);
        std::process::exit(2);
    }
    a
}

// ---------------------------------------------------------------------------------------
// The picture
// ---------------------------------------------------------------------------------------

#[path = "pan/picture.rs"]
mod picture;
use picture::{build_texture, render_frame, BLOCK, STAMP_WIDTH, TH, TW};

fn save_png(path: &std::path::Path, pixels: &[u32], width: usize, height: usize, bgr: bool) {
    let mut rgba = Vec::with_capacity(pixels.len() * 4);
    for &p in pixels {
        let b = p.to_le_bytes();
        rgba.extend_from_slice(&if bgr { [b[2], b[1], b[0], 255] } else { [b[0], b[1], b[2], 255] });
    }
    let result = std::fs::create_dir_all(path.parent().unwrap_or(std::path::Path::new("."))).map_err(|e| e.to_string()).and_then(|()| {
        let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
        let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), width as u32, height as u32);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        encoder.write_header().and_then(|mut w| w.write_image_data(&rgba)).map_err(|e| e.to_string())
    });
    if let Err(e) = result {
        eprintln!("pan: could not save {}: {e}", path.display());
    }
}

// ---------------------------------------------------------------------------------------
// xcb, loaded at run time
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct XcbScreen {
    root: u32,
    default_colormap: u32,
    white_pixel: u32,
    black_pixel: u32,
    current_input_masks: u32,
    width_in_pixels: u16,
    height_in_pixels: u16,
    width_in_mm: u16,
    height_in_mm: u16,
    min_installed_maps: u16,
    max_installed_maps: u16,
    root_visual: u32,
    backing_stores: u8,
    save_unders: u8,
    root_depth: u8,
    allowed_depths_len: u8,
}

#[repr(C)]
struct XcbScreenIterator {
    data: *mut XcbScreen,
    rem: c_int,
    index: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct XcbCookie {
    sequence: u32,
}

#[repr(C)]
struct XcbInternAtomReply {
    response_type: u8,
    pad0: u8,
    sequence: u16,
    length: u32,
    atom: u32,
}

#[repr(C)]
struct XcbGenericEvent {
    response_type: u8,
    detail: u8,
    sequence: u16,
    // ClientMessage: window, type, data[0..5]; KeyPress: time, root, event, ...
    words: [u32; 7],
    full_sequence: u32,
}

struct Xcb {
    conn: *mut c_void,
    window: u32,
    delete_atom: u32,
    poll_for_event: unsafe extern "C" fn(*mut c_void) -> *mut XcbGenericEvent,
    disconnect: unsafe extern "C" fn(*mut c_void),
}

impl Xcb {
    fn open(width: u32, height: u32, title: &str) -> Result<Xcb, String> {
        // SAFETY: dlopen/dlsym with valid NUL-terminated names; each symbol is transmuted to
        // its documented libxcb signature.
        unsafe {
            let lib = libc::dlopen(c"libxcb.so.1".as_ptr(), libc::RTLD_NOW);
            if lib.is_null() {
                return Err("libxcb.so.1 not found".into());
            }
            let sym = |name: &CStr| -> Result<*mut c_void, String> {
                let p = libc::dlsym(lib, name.as_ptr());
                if p.is_null() {
                    Err(format!("libxcb has no {name:?}"))
                } else {
                    Ok(p)
                }
            };
            let connect: unsafe extern "C" fn(*const c_char, *mut c_int) -> *mut c_void = std::mem::transmute(sym(c"xcb_connect")?);
            let has_error: unsafe extern "C" fn(*mut c_void) -> c_int = std::mem::transmute(sym(c"xcb_connection_has_error")?);
            let get_setup: unsafe extern "C" fn(*mut c_void) -> *const c_void = std::mem::transmute(sym(c"xcb_get_setup")?);
            let roots: unsafe extern "C" fn(*const c_void) -> XcbScreenIterator = std::mem::transmute(sym(c"xcb_setup_roots_iterator")?);
            let screen_next: unsafe extern "C" fn(*mut XcbScreenIterator) = std::mem::transmute(sym(c"xcb_screen_next")?);
            let generate_id: unsafe extern "C" fn(*mut c_void) -> u32 = std::mem::transmute(sym(c"xcb_generate_id")?);
            let create_window: unsafe extern "C" fn(*mut c_void, u8, u32, u32, i16, i16, u16, u16, u16, u16, u32, u32, *const u32) -> XcbCookie =
                std::mem::transmute(sym(c"xcb_create_window")?);
            let intern_atom: unsafe extern "C" fn(*mut c_void, u8, u16, *const c_char) -> XcbCookie = std::mem::transmute(sym(c"xcb_intern_atom")?);
            let intern_atom_reply: unsafe extern "C" fn(*mut c_void, XcbCookie, *mut *mut c_void) -> *mut XcbInternAtomReply =
                std::mem::transmute(sym(c"xcb_intern_atom_reply")?);
            let change_property: unsafe extern "C" fn(*mut c_void, u8, u32, u32, u32, u8, u32, *const c_void) -> XcbCookie =
                std::mem::transmute(sym(c"xcb_change_property")?);
            let map_window: unsafe extern "C" fn(*mut c_void, u32) -> XcbCookie = std::mem::transmute(sym(c"xcb_map_window")?);
            let flush: unsafe extern "C" fn(*mut c_void) -> c_int = std::mem::transmute(sym(c"xcb_flush")?);
            let poll_for_event = std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void) -> *mut XcbGenericEvent>(sym(c"xcb_poll_for_event")?);
            let disconnect = std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void)>(sym(c"xcb_disconnect")?);

            let mut screen_index: c_int = 0;
            let conn = connect(std::ptr::null(), &mut screen_index);
            if conn.is_null() || has_error(conn) != 0 {
                return Err("cannot connect to the X server (is DISPLAY set?)".into());
            }
            let mut it = roots(get_setup(conn));
            for _ in 0..screen_index {
                screen_next(&mut it);
            }
            let screen = &*it.data;
            let window = generate_id(conn);
            const CW_BACK_PIXEL: u32 = 0x2;
            const CW_EVENT_MASK: u32 = 0x800;
            const EVENT_MASK_KEY_PRESS: u32 = 0x1;
            const EVENT_MASK_STRUCTURE_NOTIFY: u32 = 0x20000;
            let values = [screen.black_pixel, EVENT_MASK_KEY_PRESS | EVENT_MASK_STRUCTURE_NOTIFY];
            create_window(
                conn,
                0,
                window,
                screen.root,
                0,
                0,
                width as u16,
                height as u16,
                0,
                1,
                screen.root_visual,
                CW_BACK_PIXEL | CW_EVENT_MASK,
                values.as_ptr(),
            );
            let atom = |name: &str, only_if_exists: u8| {
                let cookie = intern_atom(conn, only_if_exists, name.len() as u16, name.as_ptr().cast());
                let reply = intern_atom_reply(conn, cookie, std::ptr::null_mut());
                if reply.is_null() {
                    return 0;
                }
                let atom = (*reply).atom;
                libc::free(reply.cast());
                atom
            };
            let protocols = atom("WM_PROTOCOLS", 1);
            let delete_atom = atom("WM_DELETE_WINDOW", 0);
            const PROP_MODE_REPLACE: u8 = 0;
            const ATOM_ATOM: u32 = 4;
            const ATOM_STRING: u32 = 31;
            const ATOM_WM_NAME: u32 = 39;
            if protocols != 0 && delete_atom != 0 {
                change_property(conn, PROP_MODE_REPLACE, window, protocols, ATOM_ATOM, 32, 1, (&delete_atom as *const u32).cast());
            }
            change_property(conn, PROP_MODE_REPLACE, window, ATOM_WM_NAME, ATOM_STRING, 8, title.len() as u32, title.as_ptr().cast());
            map_window(conn, window);
            flush(conn);
            Ok(Xcb { conn, window, delete_atom, poll_for_event, disconnect })
        }
    }

    /// Drains pending events; `true` when the window was closed or Esc pressed.
    fn quit_requested(&self) -> bool {
        let mut quit = false;
        loop {
            // SAFETY: `conn` is live; each returned event is malloc'd by libxcb and freed here.
            let event = unsafe { (self.poll_for_event)(self.conn) };
            if event.is_null() {
                return quit;
            }
            let e = unsafe { &*event };
            match e.response_type & 0x7f {
                // KeyPress: keycode 9 is Escape on every X server's evdev keymap.
                2 if e.detail == 9 => quit = true,
                // ClientMessage: words[2] is data32[0].
                33 if e.words[2] == self.delete_atom => quit = true,
                _ => {}
            }
            unsafe { libc::free(event.cast()) };
        }
    }
}

impl Drop for Xcb {
    fn drop(&mut self) {
        // SAFETY: the surface and everything presenting to it are gone before this drops.
        unsafe { (self.disconnect)(self.conn) };
    }
}

// ---------------------------------------------------------------------------------------
// Vulkan
// ---------------------------------------------------------------------------------------

const FRAMES_IN_FLIGHT: usize = 2;

struct Staging {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u32,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    acquired: vk::Semaphore,
}

struct Swapchain {
    handle: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    extent: vk::Extent2D,
    /// One per image: signalled by the copy into it, waited on by its present.
    copied: Vec<vk::Semaphore>,
}

struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    surface_fn: khr::surface::Instance,
    surface: vk::SurfaceKHR,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    swapchain_fn: khr::swapchain::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    format: vk::SurfaceFormatKHR,
    present_mode: vk::PresentModeKHR,
    mem_props: vk::PhysicalDeviceMemoryProperties,
}

fn check<T>(r: Result<T, vk::Result>, what: &str) -> T {
    r.unwrap_or_else(|e| {
        eprintln!("pan: {what} failed: {e:?}");
        std::process::exit(1);
    })
}

impl Gpu {
    fn new(xcb: &Xcb, requested_mode: vk::PresentModeKHR) -> Gpu {
        // SAFETY: loads the system Vulkan loader, the same as every other example here.
        let entry = unsafe { ash::Entry::load() }.unwrap_or_else(|e| {
            eprintln!("pan: no Vulkan loader: {e}");
            std::process::exit(1)
        });
        let app_name = c"neural-forge-pan";
        let app_info = vk::ApplicationInfo::default().application_name(app_name).api_version(vk::API_VERSION_1_3);
        let extensions = [khr::surface::NAME.as_ptr(), khr::xcb_surface::NAME.as_ptr()];
        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info).enabled_extension_names(&extensions);
        let instance = check(unsafe { entry.create_instance(&create_info, None) }, "vkCreateInstance");
        let surface_fn = khr::surface::Instance::new(&entry, &instance);
        let xcb_fn = khr::xcb_surface::Instance::new(&entry, &instance);
        let surface_info = vk::XcbSurfaceCreateInfoKHR::default().connection(xcb.conn).window(xcb.window);
        let surface = check(unsafe { xcb_fn.create_xcb_surface(&surface_info, None) }, "vkCreateXcbSurfaceKHR");

        // Prefer a discrete GPU, then integrated, then anything (lavapipe), that can present here.
        let devices = check(unsafe { instance.enumerate_physical_devices() }, "vkEnumeratePhysicalDevices");
        let rank = |t: vk::PhysicalDeviceType| match t {
            vk::PhysicalDeviceType::DISCRETE_GPU => 0,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
            _ => 2,
        };
        let mut candidates: Vec<(u32, vk::PhysicalDevice, u32)> = Vec::new();
        for &pd in &devices {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            for (i, f) in families.iter().enumerate() {
                let present = unsafe { surface_fn.get_physical_device_surface_support(pd, i as u32, surface) }.unwrap_or(false);
                if present && f.queue_flags.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE) {
                    candidates.push((rank(props.device_type), pd, i as u32));
                    break;
                }
            }
        }
        candidates.sort_by_key(|c| c.0);
        let Some(&(_, physical_device, family)) = candidates.first() else {
            eprintln!("pan: no Vulkan device can present to this window");
            std::process::exit(1)
        };
        let props = unsafe { instance.get_physical_device_properties(physical_device) };
        eprintln!("pan: device {:?}", unsafe { CStr::from_ptr(props.device_name.as_ptr()) });

        let queue_info = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&[1.0])];
        let device_extensions = [khr::swapchain::NAME.as_ptr()];
        let device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info).enabled_extension_names(&device_extensions);
        let device = check(unsafe { instance.create_device(physical_device, &device_info, None) }, "vkCreateDevice");
        let queue = unsafe { device.get_device_queue(family, 0) };
        // Through vkGetDeviceProcAddr: ash 0.38's device table holds only the device-level
        // functions (ash 0.37's also asked for an instance-level one, which the validation layer
        // reported), and the pointers start at the top of the device chain, this layer included.
        let swapchain_fn = khr::swapchain::Device::new(&instance, &device);
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = check(unsafe { device.create_command_pool(&pool_info, None) }, "vkCreateCommandPool");

        let formats = check(unsafe { surface_fn.get_physical_device_surface_formats(physical_device, surface) }, "surface formats");
        let format = [vk::Format::B8G8R8A8_UNORM, vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_SRGB, vk::Format::R8G8B8A8_SRGB]
            .into_iter()
            .find_map(|want| formats.iter().find(|f| f.format == want).copied())
            .unwrap_or_else(|| {
                eprintln!("pan: the surface offers no 8-bit RGBA/BGRA format ({formats:?})");
                std::process::exit(1)
            });
        let modes = check(unsafe { surface_fn.get_physical_device_surface_present_modes(physical_device, surface) }, "present modes");
        let present_mode = if modes.contains(&requested_mode) {
            requested_mode
        } else {
            eprintln!("pan: present mode {requested_mode:?} not supported here ({modes:?}); using FIFO");
            vk::PresentModeKHR::FIFO
        };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        Gpu { _entry: entry, instance, surface_fn, surface, physical_device, device, swapchain_fn, queue, pool, format, present_mode, mem_props }
    }

    fn bgr(&self) -> bool {
        matches!(self.format.format, vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB)
    }

    /// The extent a swapchain for this surface gets now: the window's own size when the platform
    /// says it (0x0 while the window is minimised: no swapchain can be made then), else the
    /// requested size within the surface's limits.
    fn surface_extent(&self, width: u32, height: u32) -> vk::Extent2D {
        let caps = check(unsafe { self.surface_fn.get_physical_device_surface_capabilities(self.physical_device, self.surface) }, "surface caps");
        Self::extent_of(&caps, width, height)
    }

    fn extent_of(caps: &vk::SurfaceCapabilitiesKHR, width: u32, height: u32) -> vk::Extent2D {
        if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        }
    }

    /// Waits (bounded only by the window being closed) until the window has a size a swapchain can
    /// be made at: a minimised window's extent is 0x0.
    fn wait_for_extent(&self, width: u32, height: u32, xcb: &Xcb) -> bool {
        loop {
            let e = self.surface_extent(width, height);
            if e.width > 0 && e.height > 0 {
                return true;
            }
            if xcb.quit_requested() {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }

    fn create_swapchain(&self, width: u32, height: u32, old: vk::SwapchainKHR) -> Swapchain {
        let caps = check(unsafe { self.surface_fn.get_physical_device_surface_capabilities(self.physical_device, self.surface) }, "surface caps");
        let extent = Self::extent_of(&caps, width, height);
        if !caps.supported_usage_flags.contains(vk::ImageUsageFlags::TRANSFER_DST) {
            eprintln!("pan: the surface does not allow TRANSFER_DST swapchain images");
            std::process::exit(1);
        }
        let mut usage = vk::ImageUsageFlags::TRANSFER_DST;
        if caps.supported_usage_flags.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        let mut count = (caps.min_image_count + 1).max(3);
        if caps.max_image_count != 0 {
            count = count.min(caps.max_image_count);
        }
        let alpha = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::INHERIT,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        ]
        .into_iter()
        .find(|a| caps.supported_composite_alpha.contains(*a))
        .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(count)
            .image_format(self.format.format)
            .image_color_space(self.format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(alpha)
            .present_mode(self.present_mode)
            .clipped(true)
            .old_swapchain(old);
        let handle = check(unsafe { self.swapchain_fn.create_swapchain(&info, None) }, "vkCreateSwapchainKHR");
        let images = check(unsafe { self.swapchain_fn.get_swapchain_images(handle) }, "vkGetSwapchainImagesKHR");
        let copied =
            images.iter().map(|_| check(unsafe { self.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }, "vkCreateSemaphore")).collect();
        Swapchain { handle, images, extent, copied }
    }

    unsafe fn destroy_swapchain(&self, sc: Swapchain) {
        unsafe {
            for s in sc.copied {
                self.device.destroy_semaphore(s, None);
            }
            self.swapchain_fn.destroy_swapchain(sc.handle, None);
        }
    }

    fn create_staging(&self, bytes: u64) -> Staging {
        let d = &self.device;
        let info = vk::BufferCreateInfo::default().size(bytes).usage(vk::BufferUsageFlags::TRANSFER_SRC).sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = check(unsafe { d.create_buffer(&info, None) }, "vkCreateBuffer");
        let reqs = unsafe { d.get_buffer_memory_requirements(buffer) };
        let wanted = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let type_index = (0..self.mem_props.memory_type_count)
            .find(|&i| reqs.memory_type_bits & (1 << i) != 0 && self.mem_props.memory_types[i as usize].property_flags.contains(wanted))
            .expect("no host-visible coherent memory");
        let memory = check(
            unsafe { d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(type_index), None) },
            "vkAllocateMemory",
        );
        check(unsafe { d.bind_buffer_memory(buffer, memory, 0) }, "vkBindBufferMemory");
        let ptr = check(unsafe { d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }, "vkMapMemory").cast();
        let alloc = vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        let cmd = check(unsafe { d.allocate_command_buffers(&alloc) }, "vkAllocateCommandBuffers")[0];
        let fence = check(unsafe { d.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None) }, "vkCreateFence");
        let acquired = check(unsafe { d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }, "vkCreateSemaphore");
        Staging { buffer, memory, ptr, cmd, fence, acquired }
    }

    unsafe fn destroy_staging(&self, s: Staging) {
        unsafe {
            self.device.destroy_semaphore(s.acquired, None);
            self.device.destroy_fence(s.fence, None);
            self.device.free_command_buffers(self.pool, &[s.cmd]);
            self.device.destroy_buffer(s.buffer, None);
            self.device.free_memory(s.memory, None);
        }
    }

    /// Records "staging buffer -> `image`, then ready to present".
    fn record_copy(&self, s: &Staging, image: vk::Image, extent: vk::Extent2D) {
        let d = &self.device;
        let range =
            vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let to_dst = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range);
        let to_present = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::empty())
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range);
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
            .image_extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 });
        // SAFETY: `s.cmd` is not in use (its fence was waited on); all handles are live.
        unsafe {
            check(d.reset_command_buffer(s.cmd, vk::CommandBufferResetFlags::empty()), "vkResetCommandBuffer");
            check(
                d.begin_command_buffer(s.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)),
                "vkBeginCommandBuffer",
            );
            // The acquire semaphore is waited on at TRANSFER; this barrier's first scope chains to it.
            d.cmd_pipeline_barrier(
                s.cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_dst],
            );
            d.cmd_copy_buffer_to_image(s.cmd, s.buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
            d.cmd_pipeline_barrier(
                s.cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_present],
            );
            check(d.end_command_buffer(s.cmd), "vkEndCommandBuffer");
        }
    }
}

fn main() {
    use std::io::Write;
    let args = parse_args();
    let mut present_times = args.present_times.as_ref().map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("present-times file")));
    let xcb = Xcb::open(args.width, args.height, "Neural Forge pan").unwrap_or_else(|e| {
        eprintln!("pan: {e}");
        std::process::exit(1)
    });
    let gpu = Gpu::new(&xcb, args.present_mode);
    eprintln!(
        "pan: {}x{} {:?} {:?}, {} px/frame (x) {} px/frame (y), grain {}, contrast {}",
        args.width,
        args.height,
        gpu.format.format,
        gpu.present_mode,
        args.px_per_frame,
        args.px_per_frame / 2.0,
        args.grain,
        args.contrast
    );
    let t = std::time::Instant::now();
    let tex = build_texture(args.contrast, gpu.bgr());
    eprintln!("pan: texture {TW}x{TH} built in {:.0?}", t.elapsed());

    if !gpu.wait_for_extent(args.width, args.height, &xcb) {
        return;
    }
    let mut swapchain = gpu.create_swapchain(args.width, args.height, vk::SwapchainKHR::null());
    let mut staging_bytes = u64::from(swapchain.extent.width) * u64::from(swapchain.extent.height) * 4;
    let mut staging: Vec<Staging> = (0..FRAMES_IN_FLIGHT).map(|_| gpu.create_staging(staging_bytes)).collect();
    let d = &gpu.device;

    let mut frame: u64 = 0;
    let mut slot = 0usize;
    let mut window_start = std::time::Instant::now();
    let mut window_frames = 0u32;
    let mut recreate = false;
    // The layer's shared memory, opened only for `--capture-at`; `Some` while the request
    // is outstanding.
    let mut capture: Option<(neural_forge_protocol::mapping::Mapping, u32)> = None;
    let began = std::time::Instant::now();
    let mut drawn = [false; FRAMES_IN_FLIGHT];
    while (args.frames == 0 || frame < args.frames) && (args.seconds == 0 || began.elapsed().as_secs() < args.seconds) {
        if xcb.quit_requested() {
            break;
        }
        if recreate {
            if !gpu.wait_for_extent(args.width, args.height, &xcb) {
                break;
            }
            check(unsafe { d.device_wait_idle() }, "vkDeviceWaitIdle");
            let old = swapchain;
            swapchain = gpu.create_swapchain(args.width, args.height, old.handle);
            unsafe { gpu.destroy_swapchain(old) };
            let bytes = u64::from(swapchain.extent.width) * u64::from(swapchain.extent.height) * 4;
            if bytes != staging_bytes {
                for s in staging.drain(..) {
                    unsafe { gpu.destroy_staging(s) };
                }
                staging_bytes = bytes;
                staging = (0..FRAMES_IN_FLIGHT).map(|_| gpu.create_staging(staging_bytes)).collect();
            }
            drawn.fill(false);
            recreate = false;
        }
        let s = &staging[slot];
        check(unsafe { d.wait_for_fences(&[s.fence], true, u64::MAX) }, "vkWaitForFences");
        let image_index = match unsafe { gpu.swapchain_fn.acquire_next_image(swapchain.handle, u64::MAX, s.acquired, vk::Fence::null()) } {
            Ok((index, _suboptimal)) => index,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                recreate = true;
                continue;
            }
            Err(e) => {
                eprintln!("pan: vkAcquireNextImageKHR failed: {e:?}");
                std::process::exit(1);
            }
        };
        let (w, h) = (swapchain.extent.width as usize, swapchain.extent.height as usize);
        // SAFETY: the staging memory is mapped, `w*h*4` bytes, and not read by the GPU (fence).
        let pixels = unsafe { std::slice::from_raw_parts_mut(s.ptr, w * h) };
        if !args.repeat_frame || !drawn[slot] {
            render_frame(pixels, &tex, w, h, if args.repeat_frame { 0 } else { frame }, args.px_per_frame, args.grain);
            drawn[slot] = true;
        }
        if let Some(dir) = &args.save {
            save_png(&dir.join(format!("{frame:06}.png")), pixels, w, h, gpu.bgr());
        }
        let image = swapchain.images[image_index as usize];
        gpu.record_copy(s, image, swapchain.extent);
        let copied = swapchain.copied[image_index as usize];
        let stage = [vk::PipelineStageFlags::TRANSFER];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(std::slice::from_ref(&s.acquired))
            .wait_dst_stage_mask(&stage)
            .command_buffers(std::slice::from_ref(&s.cmd))
            .signal_semaphores(std::slice::from_ref(&copied));
        check(unsafe { d.reset_fences(&[s.fence]) }, "vkResetFences");
        check(unsafe { d.queue_submit(gpu.queue, &[submit], s.fence) }, "vkQueueSubmit");
        if args.capture_at == Some(frame) {
            match neural_forge_protocol::mapping::open() {
                Ok(mapping) => match neural_forge_protocol::capture::request(mapping.header(), args.capture_frames) {
                    Ok(id) => {
                        eprintln!("pan: requested a {}-frame capture (id {id}) at frame {frame}", args.capture_frames);
                        capture = Some((mapping, id));
                    }
                    Err(e) => eprintln!("pan: the capture request was refused: {e}"),
                },
                Err(e) => eprintln!("pan: cannot open the layer's shared memory for --capture-at: {e}"),
            }
        }
        let present = vk::PresentInfoKHR::default()
            .wait_semaphores(std::slice::from_ref(&copied))
            .swapchains(std::slice::from_ref(&swapchain.handle))
            .image_indices(std::slice::from_ref(&image_index));
        if args.frame_ms != 0 {
            let deadline = began + std::time::Duration::from_millis(frame * args.frame_ms);
            std::thread::sleep(deadline.saturating_duration_since(std::time::Instant::now()));
        }
        if let Some(times) = &mut present_times {
            let ns = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            writeln!(times, "{},{ns}", frame + 1).unwrap();
            times.flush().unwrap();
        }
        let presented = unsafe { gpu.swapchain_fn.queue_present(gpu.queue, &present) };
        if capture.as_ref().is_some_and(|(m, id)| neural_forge_protocol::capture::pending(m.header()).is_none_or(|r| r.id != *id)) {
            eprintln!("pan: the layer took the capture request on frame {frame}: the series is frames {frame}..{}", frame + u64::from(args.capture_frames) - 1);
            capture = None;
        }
        match presented {
            Ok(false) => {}
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => recreate = true,
            Err(e) => {
                eprintln!("pan: vkQueuePresentKHR failed: {e:?}");
                std::process::exit(1);
            }
        }
        frame += 1;
        slot = (slot + 1) % FRAMES_IN_FLIGHT;
        window_frames += 1;
        let elapsed = window_start.elapsed();
        if elapsed >= std::time::Duration::from_secs(1) {
            eprintln!("pan: frame {frame}: {:.1} fps", f64::from(window_frames) / elapsed.as_secs_f64());
            window_start = std::time::Instant::now();
            window_frames = 0;
        }
    }
    eprintln!("pan: presented {frame} frames");

    // SAFETY: everything is idle after the wait; destroyed in reverse creation order.
    unsafe {
        check(d.device_wait_idle(), "vkDeviceWaitIdle");
        for s in staging {
            gpu.destroy_staging(s);
        }
        gpu.destroy_swapchain(swapchain);
        d.destroy_command_pool(gpu.pool, None);
        d.destroy_device(None);
        gpu.surface_fn.destroy_surface(gpu.surface, None);
        gpu.instance.destroy_instance(None);
    }
    drop(xcb);
}
