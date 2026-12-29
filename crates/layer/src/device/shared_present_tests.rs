//! Real one-queue WSI regression. Only the model is a stand-in: it submits on the
//! presenting queue before answering, so holding the queue across the answer wait
//! deadlocks. The last present wait is consumed before inspection, then the real
//! WSI present is issued on the same queue. No mock image or Vulkan handle.
use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

thread_local! {
    static PRESENT_DEVICE: std::cell::RefCell<Option<ash::Device>> = const { std::cell::RefCell::new(None) };
}

unsafe extern "system" fn inspect_before_present(queue: vk::Queue, info: *const vk::PresentInfoKHR<'_>) -> vk::Result {
    PRESENT_DEVICE.with(|device| {
        let device = device.borrow();
        let device = device.as_ref().unwrap();
        // SAFETY: called by the hook with a valid present info; the queue's lock is held.
        unsafe {
            let info = &*info;
            let waits =
                if info.wait_semaphore_count == 0 { &[] } else { std::slice::from_raw_parts(info.p_wait_semaphores, info.wait_semaphore_count as usize) };
            let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
            let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            device.queue_submit(queue, &[vk::SubmitInfo::default().wait_semaphores(waits).wait_dst_stage_mask(&stages)], fence).unwrap();
            device.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
            device.destroy_fence(fence, None);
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
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", TEST, "--nocapture", "--test-threads=1"])
            .env("NEURAL_FORGE_SHARED_PRESENT_CHILD", "1")
            .env("NEURAL_FORGE_ENABLE", "1")
            .env("NEURAL_FORGE_WARMUP_SECS", "0")
            .env("NEURAL_FORGE_HOTKEY_BACKEND", "x11")
            .env("HOME", &root)
            .env("XDG_DATA_HOME", root.join("data"))
            .env("XDG_CONFIG_HOME", root.join("config"))
            .env("XDG_STATE_HOME", root.join("state"))
            .env("XDG_CACHE_HOME", root.join("cache"))
            .env("XDG_RUNTIME_DIR", &root)
            .env("NEURAL_FORGE_SHM", root.join("shm.bin"))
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
        assert!(surface_fns.get_physical_device_surface_support(physical, 0, surface).unwrap());
        let priorities = [1.0];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&priorities)];
        let extensions = [c"VK_KHR_swapchain".as_ptr()];
        let device = Arc::new(
            instance.create_device(physical, &vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&extensions), None).unwrap(),
        );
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
        // Stand in only for network admission and the model. The production present hook,
        // capture, relay, composition, resize retirement and teardown run unchanged.
        info.nvidia = true;
        info.queue_families.write().unwrap().insert(queue, 0);
        let real_present = info.next_queue_present_khr.unwrap();
        info.next_queue_present_khr = Some(inspect_before_present);
        PRESENT_DEVICE.set(Some((*device).clone()));
        let (hdr_ptr, proxy, answer) = {
            let mut state = info.state.lock().unwrap();
            assert!(state.shm.test_open_at(std::env::var("NEURAL_FORGE_SHM").unwrap().as_str()));
            (state.shm.test_header_ptr(), state.shm.proxy_region(Slot::Primary).unwrap().0 as usize, state.shm.answer_region(Slot::Primary).unwrap().0 as usize)
        };
        let hdr = &*(hdr_ptr as *const neural_forge_protocol::ShmHeader);
        hdr.server_state.store(neural_forge_protocol::enums::server_state::RUNNING, Ordering::Relaxed);
        hdr.white_point_source.store(neural_forge_protocol::enums::white_point_source::MANUAL, Ordering::Relaxed);
        hdr.working_scale_bits.store(1.0f32.to_bits(), Ordering::Relaxed);
        let stop = Arc::new(AtomicBool::new(false));
        let first_seen = hdr.seq_req.load(Ordering::Acquire);
        let worker = {
            let (device, stop) = (device.clone(), stop.clone());
            std::thread::spawn(move || {
                let hdr = &*(hdr_ptr as *const neural_forge_protocol::ShmHeader);
                let mut last = first_seen;
                let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
                while !stop.load(Ordering::Acquire) {
                    hdr.server_heartbeat.fetch_add(1, Ordering::Relaxed);
                    let req = hdr.seq_req.load(Ordering::Acquire);
                    if req != last {
                        last = req;
                        {
                            let _guard = shared.guard();
                            device.queue_submit(queue, &[], fence).unwrap();
                        }
                        device.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
                        device.reset_fences(&[fence]).unwrap();
                        let (w, h) = (hdr.width.load(Ordering::Relaxed), hdr.height.load(Ordering::Relaxed));
                        let n = (w * h * 4) as usize;
                        let src = std::slice::from_raw_parts(proxy as *const u8, n);
                        let dst = std::slice::from_raw_parts_mut(answer as *mut u8, n);
                        dst.copy_from_slice(src);
                        for pixel in dst.as_chunks_mut::<4>().0 {
                            for c in &mut pixel[..3] {
                                *c = c.saturating_add(20);
                            }
                        }
                        hdr.answered_w.store(w, Ordering::Relaxed);
                        hdr.answered_h.store(h, Ordering::Relaxed);
                        hdr.seq_eval.store(req, Ordering::Relaxed);
                        hdr.seq_resp.store(req, Ordering::Release);
                    }
                    std::thread::yield_now();
                }
                device.destroy_fence(fence, None);
            })
        };
        let pool = device
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(0).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
            .unwrap();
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
        for (size, sharing, amd) in [(64, true, false), (96, true, true), (96, false, true), (96, false, false)] {
            info.amd = amd;
            info.nvidia = !amd;
            x11.resize(size, size);
            let resized = surface_fns.get_physical_device_surface_capabilities(physical, surface).unwrap();
            assert_eq!(resized.current_extent.width, size);
            info.shared_queue = sharing.then_some((queue, shared));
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
            let input: Vec<u8> = (0..size * size).flat_map(|_| [80, 80, 80, 255]).collect();
            let before = hdr.layer_frames_lo.load(Ordering::Relaxed);
            let mut edited = None;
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
                for _ in 0..8 {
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
                        device.queue_submit(queue, &[vk::SubmitInfo::default().signal_semaphores(&[app])], vk::Fence::null()).unwrap();
                    }
                    let present = vk::PresentInfoKHR::default()
                        .swapchains(std::slice::from_ref(&sc))
                        .image_indices(std::slice::from_ref(&index))
                        .wait_semaphores(std::slice::from_ref(&app));
                    assert!(matches!(info.queue_present_khr(queue, &present), LayerResult::Handled(Ok(()))));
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
                }
                application_done.store(true, Ordering::Release);
                if let Some(application) = application {
                    assert!(application.join().unwrap() > 0, "the application's submits also progressed");
                }
            });
            assert!(hdr.layer_frames_lo.load(Ordering::Relaxed) > before, "shared presents must edit frames");
            results.push(edited.expect("the network's edit reaches the swapchain"));
            assert!(matches!(info.destroy_swapchain_khr(sc, None), LayerResult::Handled(())));
            device.destroy_fence(acquired, None);
            device.destroy_semaphore(app, None);
        }
        assert_eq!(results[1], results[2], "AMD sharing changes no pixels");
        assert_eq!(results[2], results[3], "both admitted backends use the same present path");
        stop.store(true, Ordering::Release);
        worker.join().unwrap();
        device.destroy_command_pool(pool, None);
        destroy_private_resources(device.handle());
        let state = info.state.lock().unwrap();
        assert!(
            state.swapchains.is_empty() && state.capture_pipeline.is_none() && state.gpu_compose.is_none() && state.direct_capture.iter().all(Option::is_none)
        );
        assert!(!CLEANUP.lock().unwrap().contains_key(&device.handle()), "all device resource owners retired");
        drop(state);
        PRESENT_DEVICE.set(None);
        drop(info);
        device.destroy_device(None);
        surface_fns.destroy_surface(surface, None);
        instance.destroy_instance(None);
        eprintln!("one-queue WSI PASS: edited pixels, resize, identical unshared output, empty owners at close");
    }
}
