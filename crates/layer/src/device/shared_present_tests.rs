//! One-queue WSI with the real PostServer start/request path. Only the graph's
//! numerical head is a fixture. Application work waits for a timeline value that
//! is signalled after present returns. No completion wait is safe inside present.
use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

thread_local! {
    static PRESENT_WAITS: std::cell::RefCell<Vec<vk::Semaphore>> = const { std::cell::RefCell::new(Vec::new()) };
}

unsafe extern "system" fn inspect_before_present(queue: vk::Queue, info: *const vk::PresentInfoKHR<'_>) -> vk::Result {
    let _ = queue;
    PRESENT_WAITS.with(|waits| {
        // SAFETY: called by the hook with a valid present info. The test consumes
        // these waits only AFTER returning and signalling the application's work.
        unsafe {
            let info = &*info;
            let semaphores =
                if info.wait_semaphore_count == 0 { &[] } else { std::slice::from_raw_parts(info.p_wait_semaphores, info.wait_semaphore_count as usize) };
            *waits.borrow_mut() = semaphores.to_vec();
        }
        vk::Result::SUCCESS
    })
}

#[test]
fn one_presenting_queue_edits_resizes_and_closes() {
    const TEST: &str = "device::shared_present_tests::one_presenting_queue_edits_resizes_and_closes";
    // This process alone opts into the layer: the rest of the suite asserts it is off.
    if std::env::var_os("NEURAL_FORGE_SHARED_PRESENT_CHILD").is_none() {
        if std::env::var_os("NEURAL_FORGE_TEST_DISPLAY").is_none() {
            eprintln!("one-queue WSI: needs NEURAL_FORGE_TEST_DISPLAY (private Xvfb)");
            return;
        }
        let root = std::env::temp_dir().join(format!("neural-forge-shared-present-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
        let real_models = std::env::var_os("NEURAL_FORGE_TEST_MODEL_ROOT").map(std::path::PathBuf::from);
        if let Some(models) = &real_models {
            let local = root.join("model");
            std::fs::create_dir(&local).unwrap();
            for model in ["full", "small"] {
                std::os::unix::fs::symlink(models.join(model), local.join(model)).unwrap();
            }
            // Exact production setup: pinned compiler/receipt, source-keyed
            // kernels, private scratch only. No compiler runs during frames.
            neural_forge_supervisor::nvk::prepare_if_needed(&local).unwrap();
            let production = root.join("data/neural-forge/model");
            std::fs::create_dir_all(&production).unwrap();
            for model in ["full", "small"] {
                std::os::unix::fs::symlink(models.join(model), production.join(model)).unwrap();
            }
            if root.join("tools").is_dir() {
                std::os::unix::fs::symlink(root.join("tools"), root.join("data/neural-forge/tools")).unwrap();
            }
        }
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", TEST, "--nocapture", "--test-threads=1"])
            .env("NEURAL_FORGE_SHARED_PRESENT_CHILD", "1")
            .env("NEURAL_FORGE_ENABLE", "1")
            .env("NEURAL_FORGE_WARMUP_SECS", "0")
            .env("NEURAL_FORGE_HOTKEY_BACKEND", "x11")
            .env("NEURAL_FORGE_POST_MOTION", "none")
            .env("HOME", &root)
            .env("XDG_DATA_HOME", root.join("data"))
            .env("XDG_CONFIG_HOME", root.join("config"))
            .env("XDG_STATE_HOME", root.join("state"))
            .env("XDG_CACHE_HOME", root.join("cache"))
            .env("XDG_RUNTIME_DIR", &root)
            .env("NEURAL_FORGE_SHM", root.join("shm.bin"))
            .env("NEURAL_FORGE_TEST_PREPARED_MODELS", if real_models.is_some() { root.join("model") } else { std::path::PathBuf::new() })
            .output()
            .unwrap();
        std::fs::remove_dir_all(root).unwrap();
        let output = format!("{}{}", String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr));
        eprintln!("{output}");
        assert!(result.status.success(), "one-queue child failed");
        assert!(!output.contains("Validation Error") && !output.contains("Validation Warning") && !output.contains("VUID-"), "validation must be silent");
        return;
    }
    let x11 = crate::present_sync::X11Window::open().expect("private X server");
    // SAFETY: all objects are created from this live instance/device, used under the
    // shared queue lock and destroyed after the workers and GPU have completed.
    unsafe {
        let entry = ash::Entry::load().unwrap();
        let names = [c"VK_KHR_surface".as_ptr(), c"VK_KHR_xlib_surface".as_ptr()];
        let instance = Arc::new(
            entry
                .create_instance(
                    &vk::InstanceCreateInfo::default()
                        .application_info(&vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3))
                        .enabled_extension_names(&names),
                    None,
                )
                .unwrap(),
        );
        let physical = instance.enumerate_physical_devices().unwrap()[0];
        let surface_fns = ash::khr::surface::Instance::new(&entry, &instance);
        let surface = ash::khr::xlib_surface::Instance::new(&entry, &instance)
            .create_xlib_surface(&vk::XlibSurfaceCreateInfoKHR::default().dpy(x11.display.cast()).window(x11.window), None)
            .unwrap();
        let surface_supported = surface_fns.get_physical_device_surface_support(physical, 0, surface).unwrap();
        let priorities = [1.0];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&priorities)];
        let extensions = [c"VK_KHR_swapchain".as_ptr()];
        let mut timeline_feature = vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);
        let input = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&extensions).push_next(&mut timeline_feature);
        let models = std::env::var_os("NEURAL_FORGE_TEST_PREPARED_MODELS").filter(|s| !s.is_empty()).map(std::path::PathBuf::from);
        let extended = models.as_ref().map(|_| {
            neural_forge_native::device_extend(entry.static_fn().get_instance_proc_addr, instance.handle(), vk::API_VERSION_1_3, physical, &input).unwrap()
        });
        let device = Arc::new(instance.create_device(physical, extended.as_ref().map_or(&input, |e| &e.info), None).unwrap());
        let queue = device.get_device_queue(0, 0);
        let shared = crate::shared_queue::SharedQueue::new(0, 0);
        let mut info = NeuralForgeDeviceInfo::make(
            Some(instance.clone()),
            SurfaceQueries::default(),
            physical,
            device.clone(),
            instance.fp_v1_0().get_device_proc_addr,
            None,
            false,
        );
        // A graph fixture replaces only the model. Admission, ensure_post_server,
        // PostServer::start, request processing and GPU composition run unchanged.
        info.nvidia = true;
        info.queue_families.write().unwrap().insert(queue, 0);
        let real_present = info.next_queue_present_khr.unwrap();
        info.next_queue_present_khr = Some(inspect_before_present);
        let hdr_ptr = {
            let mut state = info.state.lock().unwrap();
            assert!(state.shm.test_open_at(std::env::var("NEURAL_FORGE_SHM").unwrap().as_str()));
            state.shm.test_header_ptr()
        };
        let hdr = &*(hdr_ptr as *const neural_forge_protocol::ShmHeader);
        hdr.white_point_source.store(neural_forge_protocol::enums::white_point_source::MANUAL, Ordering::Relaxed);
        hdr.working_scale_bits.store(1.0f32.to_bits(), Ordering::Relaxed);
        let pool = device
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(0).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
            .unwrap();
        let mut buffers = Vec::new();
        let mut builds = Vec::new();
        for size in [64, 96] {
            let features =
                crate::preupscale::own_host_buffer_with(&device, &instance, physical, u64::from(size * size) * 64, vk::BufferUsageFlags::STORAGE_BUFFER)
                    .unwrap();
            let head = crate::preupscale::own_host_buffer_with(&device, &instance, physical, u64::from(size * size) * 16, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap();
            std::slice::from_raw_parts_mut(head.ptr.cast::<f32>(), (size * size * 4) as usize).fill(0.25);
            let graph = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::SECONDARY).command_buffer_count(1),
                )
                .unwrap()[0];
            device
                .begin_command_buffer(
                    graph,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)
                        .inheritance_info(&vk::CommandBufferInheritanceInfo::default()),
                )
                .unwrap();
            device.end_command_buffer(graph).unwrap();
            builds.push(crate::preupscale::native::Built {
                width: size,
                height: size,
                frame: neural_forge_native::Frame {
                    field_width: size,
                    field_height: size,
                    features: features.buffer,
                    features_bytes: u64::from(size * size) * 64,
                    head: head.buffer,
                    head_bytes: u64::from(size * size) * 16,
                    blend_scale: 0.5,
                    chained: 0,
                },
                graph,
                graph_own: graph,
                generation: 1,
                network: neural_forge_protocol::enums::network::FULL,
            });
            buffers.extend([features, head]);
        }
        let mut setup = crate::preupscale::native::Setup::for_test(&entry, &instance, physical, 0);
        setup.shared = Some(shared);
        setup.index = 0;
        setup.post_index = 0;
        let mut timeline_kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let timeline = device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut timeline_kind), None).unwrap();
        let mut timeline_value = 0;
        if let Some(models) = &models {
            card::offscreen_models(&entry, &instance, physical, &device, models, setup, pool);
            destroy_private_resources(device.handle());
            device.destroy_semaphore(timeline, None);
            device.destroy_command_pool(pool, None);
            for buffer in buffers {
                buffer.destroy(&device);
            }
            drop(info);
            device.destroy_device(None);
            surface_fns.destroy_surface(surface, None);
            instance.destroy_instance(None);
            return;
        }
        assert!(surface_supported, "lavapipe WSI surface support");
        let mem = instance.get_physical_device_memory_properties(physical);
        let caps = surface_fns.get_physical_device_surface_capabilities(physical, surface).unwrap();
        let format = surface_fns
            .get_physical_device_surface_formats(physical, surface)
            .unwrap()
            .into_iter()
            .find(|f| f.format == vk::Format::B8G8R8A8_UNORM)
            .expect("8-bit surface");
        let create: vk::PFN_vkCreateSwapchainKHR =
            std::mem::transmute((instance.fp_v1_0().get_device_proc_addr)(device.handle(), c"vkCreateSwapchainKHR".as_ptr()).unwrap());
        let acquire: vk::PFN_vkAcquireNextImageKHR =
            std::mem::transmute((instance.fp_v1_0().get_device_proc_addr)(device.handle(), c"vkAcquireNextImageKHR".as_ptr()).unwrap());
        let mut results = Vec::new();
        // Recreate at a different extent, then repeat without sharing. Exact pixels
        // must agree; the same capture/compose functions serve both queue routes.
        for (size, sharing, amd, scale) in
            [(64, true, false, 1.0f32), (96, true, true, 1.0), (96, false, true, 1.0), (96, false, false, 1.0), (128, true, true, 0.5), (128, true, false, 0.5)]
        {
            let model_size = (size as f32 * scale) as u32;
            hdr.working_scale_bits.store(scale.to_bits(), Ordering::Relaxed);
            let built = *builds.iter().find(|b| b.width == model_size).unwrap();
            let loader = Arc::new(crate::preupscale::native::Loader::for_test(setup, vec![built], Default::default(), Box::new(|_, _| {})));
            info.hold.lock().unwrap().preupscale.native = Some(loader);
            crate::resident_frame::enable(device.handle(), vec![0]);
            if sharing {
                crate::resident_frame::enable_shared(device.handle(), queue, false);
            }
            info.amd = amd;
            info.nvidia = !amd;
            x11.resize(size, size);
            let resized = surface_fns.get_physical_device_surface_capabilities(physical, surface).unwrap();
            assert_eq!(resized.current_extent.width, size);
            // Lavapipe has only one real queue. Keep external synchronization
            // even for the nonresident reference transport.
            info.shared_queue = Some((queue, shared));
            let extent = vk::Extent2D { width: size, height: size };
            let mut sc = vk::SwapchainKHR::null();
            assert_eq!(
                create(
                    device.handle(),
                    &vk::SwapchainCreateInfoKHR::default()
                        .surface(surface)
                        .min_image_count(caps.min_image_count.max(2))
                        .image_format(format.format)
                        .image_color_space(format.color_space)
                        .image_extent(extent)
                        .image_array_layers(1)
                        .image_usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
                        .pre_transform(caps.current_transform)
                        .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                        .present_mode(vk::PresentModeKHR::FIFO),
                    std::ptr::null(),
                    &mut sc
                ),
                vk::Result::SUCCESS
            );
            let images = info.fetch_swapchain_images(sc);
            info.state.lock().unwrap().swapchains.insert(
                sc,
                SwapchainState {
                    format: format.format,
                    color_space: format.color_space,
                    width: size,
                    height: size,
                    hdr_kind: 0,
                    pass_through: false,
                    image_usage: vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
                    images: images.clone(),
                    hdr: crate::hdr_verdict::Facts::new(format.format, format.color_space, crate::hdr_verdict::Surface::Unknown),
                    hdr_text: String::new(),
                },
            );
            let acquired = device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            let app = device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).unwrap();
            let input: Vec<u8> = (0..size * size).flat_map(|_| [40, 80, 120, 255]).collect();
            let before = hdr.layer_frames_lo.load(Ordering::Relaxed);
            let mut edited = None;
            let mut capture_request = None;
            let capture_frames = if size == 64 { 3 } else { 1 };
            let capture_done = |id: Option<u32>| id.is_some_and(|id| neural_forge_protocol::capture::result(hdr).is_some_and(|o| o.id == id && o.finished()));
            let mut skipped_busy = false;
            let application_done = AtomicBool::new(false);
            std::thread::scope(|scope| {
                let application = sharing.then(|| {
                    scope.spawn(|| {
                        let mut count = 0;
                        while !application_done.load(Ordering::Acquire) {
                            assert!(matches!(info.queue_submit(queue, &[], vk::Fence::null()), LayerResult::Handled(Ok(()))));
                            count += 1;
                            std::thread::sleep(std::time::Duration::from_micros(100));
                        }
                        count
                    })
                });
                struct Stop<'a>(&'a AtomicBool);
                impl Drop for Stop<'_> {
                    fn drop(&mut self) {
                        self.0.store(true, Ordering::Release);
                    }
                }
                let stop_application = Stop(&application_done);
                let until = std::time::Instant::now() + std::time::Duration::from_secs(15);
                while std::time::Instant::now() < until && (edited.is_none() || (sharing && !capture_done(capture_request))) {
                    let mut index = 0;
                    assert_eq!(acquire(device.handle(), sc, u64::MAX, vk::Semaphore::null(), acquired, &mut index), vk::Result::SUCCESS);
                    device.wait_for_fences(&[acquired], true, 5_000_000_000).unwrap();
                    device.reset_fences(&[acquired]).unwrap();
                    {
                        let _guard = shared.guard();
                        crate::capture::upload_present_src(&device, &mem, queue, pool, images[index as usize], size, size, &input);
                    }
                    {
                        let _guard = shared.guard();
                        timeline_value += 1;
                        let values = [timeline_value];
                        let mut timeline_submit = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&values);
                        device.queue_submit(queue, &[vk::SubmitInfo::default().signal_semaphores(&[app])], vk::Fence::null()).unwrap();
                        let submit = vk::SubmitInfo::default()
                            .wait_semaphores(std::slice::from_ref(&timeline))
                            .wait_dst_stage_mask(&[vk::PipelineStageFlags::ALL_COMMANDS])
                            .push_next(&mut timeline_submit);
                        if sharing {
                            device.queue_submit(queue, &[submit], vk::Fence::null()).unwrap();
                        }
                    }
                    if sharing && edited.is_some() && capture_request.is_none() {
                        capture_request = Some(neural_forge_protocol::capture::request(hdr, capture_frames).unwrap());
                    }
                    let present = vk::PresentInfoKHR::default()
                        .swapchains(std::slice::from_ref(&sc))
                        .image_indices(std::slice::from_ref(&index))
                        .wait_semaphores(std::slice::from_ref(&app));
                    assert!(matches!(info.queue_present_khr(queue, &present), LayerResult::Handled(Ok(()))));
                    let waits = PRESENT_WAITS.take();
                    if sharing && crate::resident_frame::busy(device.handle()) {
                        let seq = hdr.seq_req.load(Ordering::Acquire);
                        let again = vk::PresentInfoKHR::default().swapchains(std::slice::from_ref(&sc)).image_indices(std::slice::from_ref(&index));
                        assert!(matches!(info.queue_present_khr(queue, &again), LayerResult::Handled(Ok(()))));
                        assert_eq!(hdr.seq_req.load(Ordering::Acquire), seq, "busy frames never reuse the worker's recordings");
                        assert!(PRESENT_WAITS.take().is_empty(), "busy frames are presented untouched");
                        skipped_busy = true;
                    }
                    // No fence can complete before this signal. A completion
                    // wait restored in capture/server/compose loses every edit.
                    device.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(timeline).value(timeline_value)).unwrap();
                    let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
                    let consumed = device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
                    {
                        let _guard = shared.guard();
                        device.queue_submit(queue, &[vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages)], consumed).unwrap();
                    }
                    device.wait_for_fences(&[consumed], true, 5_000_000_000).unwrap();
                    device.destroy_fence(consumed, None);
                    let pixels = {
                        let _guard = shared.guard();
                        crate::capture::read_back_present_src(&device, &mem, queue, pool, images[index as usize], size, size)
                    };
                    if pixels != input {
                        edited = Some(pixels);
                    }
                    let actual = vk::PresentInfoKHR::default().swapchains(std::slice::from_ref(&sc)).image_indices(std::slice::from_ref(&index));
                    {
                        let _guard = shared.guard();
                        assert_eq!(real_present(queue, &actual), vk::Result::SUCCESS);
                        device.queue_wait_idle(queue).unwrap();
                    }
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                drop(stop_application);
                if let Some(application) = application {
                    assert!(application.join().unwrap() > 0, "the application's submits also progressed");
                }
            });
            assert!(hdr.layer_frames_lo.load(Ordering::Relaxed) > before, "shared presents must edit frames");
            let edited = edited.expect("the network's edit reaches the swapchain");
            if sharing {
                let outcome = neural_forge_protocol::capture::result(hdr).unwrap();
                assert_eq!(Some(outcome.id), capture_request);
                assert_eq!(outcome.state, neural_forge_protocol::capture::state::WRITTEN, "{outcome:?}");
                assert_eq!(outcome.done, capture_frames);
                assert!(outcome.composed > 0, "{outcome:?}");
                let read_png = |path: &std::path::Path| {
                    let mut reader = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path).unwrap())).read_info().unwrap();
                    let mut pixels = vec![0; reader.output_buffer_size().unwrap()];
                    reader.next_frame(&mut pixels).unwrap();
                    pixels
                };
                let rgba = |bytes: &[u8]| bytes.as_chunks::<4>().0.iter().flat_map(|p| [p[2], p[1], p[0], 255]).collect::<Vec<_>>();
                let mut changed = false;
                for seq in 0..capture_frames {
                    let paths: Vec<_> = outcome.paths.lines().collect();
                    let (a, b) = if capture_frames == 1 {
                        (std::path::PathBuf::from(paths[0]), std::path::PathBuf::from(paths[1]))
                    } else {
                        let (a, b) = crate::series::pair_names(seq);
                        (std::path::Path::new(paths[0]).join(a), std::path::Path::new(paths[0]).join(b))
                    };
                    let original = read_png(&a);
                    let composed = read_png(&b);
                    assert_eq!(original, rgba(&input), "original capture pixels and BGR normalization");
                    if composed != original {
                        assert_eq!(composed, rgba(&edited), "composited capture pixels and BGR normalization");
                        changed = true;
                    }
                }
                assert!(changed, "the captured pair contains the model's edit");
            }
            results.push(edited);
            if sharing {
                assert!(skipped_busy, "a pending network slot was skipped without waiting");
            }
            assert!(matches!(info.destroy_swapchain_khr(sc, None), LayerResult::Handled(())));
            info.hold.lock().unwrap().preupscale.stop_native();
            info.hold.lock().unwrap().preupscale.close_native();
            crate::resident_frame::forget(device.handle());
            device.destroy_fence(acquired, None);
            device.destroy_semaphore(app, None);
        }
        assert_eq!(results[1], results[2], "sharing changes no pixels");
        assert_eq!(results[2], results[3], "both admitted backends use the same present path");
        assert_eq!(results[4], results[5], "scaled resident answers use the model raster on both admitted backends");
        destroy_private_resources(device.handle());
        device.destroy_command_pool(pool, None);
        for buffer in buffers {
            buffer.destroy(&device);
        }
        device.destroy_semaphore(timeline, None);
        let state = info.state.lock().unwrap();
        assert!(
            state.swapchains.is_empty() && state.capture_pipeline.is_none() && state.gpu_compose.is_none() && state.direct_capture.iter().all(Option::is_none)
        );
        assert!(!CLEANUP.lock().unwrap().contains_key(&device.handle()), "all device resource owners retired");
        drop(state);
        drop(info);
        device.destroy_device(None);
        surface_fns.destroy_surface(surface, None);
        instance.destroy_instance(None);
        eprintln!("one-queue WSI PASS: edited pixels, resize, identical unshared output, empty owners at close");
    }
}

#[path = "shared_card_tests.rs"]
mod card;

/// Test-only readback after the worker and all submitted work have retired.
unsafe fn read_buffer(
    device: &ash::Device,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    queue: vk::Queue,
    pool: vk::CommandPool,
    source: vk::Buffer,
    bytes: u64,
) -> Vec<u8> {
    unsafe {
        let staging = crate::preupscale::own_host_buffer_with(device, instance, physical, bytes, vk::BufferUsageFlags::TRANSFER_DST).unwrap();
        let cmd = device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
        device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
            &[],
            &[],
        );
        device.cmd_copy_buffer(cmd, source, staging.buffer, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }]);
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)],
            &[],
            &[],
        );
        device.end_command_buffer(cmd).unwrap();
        let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence).unwrap();
        device.wait_for_fences(&[fence], true, 60_000_000_000).unwrap();
        let result = std::slice::from_raw_parts(staging.ptr, bytes as usize).to_vec();
        device.free_command_buffers(pool, &[cmd]);
        device.destroy_fence(fence, None);
        staging.destroy(device);
        result
    }
}
