// Real-network offscreen counterpart to the one-queue WSI test. NVK requires
// DRI3 for X11 presentation, which a private Xvfb deliberately does not provide.
// The production ensure_post_server -> PostServer::start -> capture::run path
// is identical; only image acquisition/presentation is replaced by readback.
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn offscreen_models(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    device: &ash::Device,
    models: &std::path::Path,
    setup: crate::preupscale::native::Setup,
    pool: vk::CommandPool,
) {
    unsafe {
        let queue = device.get_device_queue(0, 0);
        let shared = setup.shared.unwrap();
        let props = instance.get_physical_device_memory_properties(physical);
        // Exercise the actual asynchronous Loader::open too: the production
        // model root has weights but no driver kernels. Setup's compiler is
        // reused from private scratch; first start prepares the kernels itself.
        for choice in [0, 1] {
            let loader = crate::preupscale::native::Loader::start(device.handle(), setup, Default::default(), true);
            let until = std::time::Instant::now() + std::time::Duration::from_secs(180);
            let mut preparing = false;
            loop {
                if loader.ready(64, 64, choice).is_some() {
                    break;
                }
                preparing |= loader.waiting_reason().contains("Preparing");
                assert!(loader.failed().is_none(), "{}", loader.waiting_reason());
                assert!(std::time::Instant::now() < until, "{}", loader.waiting_reason());
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let probe = loader.test_memory_probe();
            assert!(preparing, "first start reports preparation while frames can pass through");
            loader.stop_worker();
            drop(loader);
            assert_eq!(probe.live_bytes(), 0, "first-start owner closes with no tracked bytes");
            eprintln!("first-start driver preparation PASS model={choice}, zero bytes at close");
        }
        for choice in [0, 1] {
            let mut results = Vec::new();
            let mut heads = Vec::new();
            let mut answers = Vec::new();
            for (size, sharing) in [(64u32, true), (96, true), (96, false), (64, false)] {
                let model = models.join(neural_forge_protocol::enums::network::name(choice));
                let cache = std::path::PathBuf::from(std::env::var_os("HOME").unwrap()).join("transformed");
                let mut network = neural_forge_native::Network::open(&neural_forge_native::OpenInfo {
                    gipa: entry.static_fn().get_instance_proc_addr,
                    instance: instance.handle(),
                    physical,
                    device: device.handle(),
                    queue_family: 0,
                    queue_index: 0,
                    frame_family: 0,
                    model_dir: &model,
                    cache_dir: &cache,
                    chain: true,
                    fence_timeout_ms: 60_000,
                    init_dispatchable: None,
                    queue_lock: Some(crate::shared_queue::c_lock),
                    queue_user: shared.as_user(),
                    buffer_device_address_ext: false,
                })
                .unwrap();
                let probe = network.memory_probe();
                let frame = network.build(size, size).unwrap();
                let built = crate::preupscale::native::Built {
                    width: size,
                    height: size,
                    frame,
                    graph: network.graph_commands(),
                    graph_own: network.graph_commands_own(),
                    generation: 1,
                    network: choice,
                };
                let loader = Arc::new(crate::preupscale::native::Loader::for_card_nvidia(setup, built, network));
                let mut session = crate::preupscale::Session::default();
                session.native = Some(loader);
                let mut state = State::default();
                assert!(state.shm.test_open_at(std::env::var("NEURAL_FORGE_SHM").unwrap().as_str()));
                let hdr = &*(state.shm.test_header_ptr() as *const neural_forge_protocol::ShmHeader);
                hdr.network.store(choice, Ordering::Relaxed);
                hdr.white_point_source.store(neural_forge_protocol::enums::white_point_source::MANUAL, Ordering::Relaxed);
                hdr.working_scale_bits.store(1.0f32.to_bits(), Ordering::Relaxed);
                if sharing {
                    crate::resident_frame::enable(device.handle(), vec![0]);
                    crate::resident_frame::enable_shared(device.handle(), queue, true);
                }
                let image = device
                    .create_image(
                        &vk::ImageCreateInfo::default()
                            .image_type(vk::ImageType::TYPE_2D)
                            .format(vk::Format::R8G8B8A8_UNORM)
                            .extent(vk::Extent3D { width: size, height: size, depth: 1 })
                            .mip_levels(1)
                            .array_layers(1)
                            .samples(vk::SampleCountFlags::TYPE_1)
                            .tiling(vk::ImageTiling::OPTIMAL)
                            .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST),
                        None,
                    )
                    .unwrap();
                let req = device.get_image_memory_requirements(image);
                let ty = (0..props.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0).unwrap();
                let memory = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None).unwrap();
                device.bind_image_memory(image, memory, 0).unwrap();
                let input: Vec<u8> = (0..size * size).flat_map(|p| [((p * 13) % 256) as u8, ((p * 7) % 256) as u8, ((p * 3) % 256) as u8, 255]).collect();
                let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
                let timeline = device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None).unwrap();
                let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
                let mut value = 0;
                let mut edited = None;
                while edited.is_none() && std::time::Instant::now() < until {
                    {
                        let _guard = shared.guard();
                        crate::capture::upload_present_src(device, &props, queue, pool, image, size, size, &input);
                    }
                    value += 1;
                    if sharing {
                        let values = [value];
                        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&values);
                        let submit = vk::SubmitInfo::default()
                            .wait_semaphores(std::slice::from_ref(&timeline))
                            .wait_dst_stage_mask(&[vk::PipelineStageFlags::ALL_COMMANDS])
                            .push_next(&mut timeline_info);
                        let _guard = shared.guard();
                        device.queue_submit(queue, &[submit], vk::Fence::null()).unwrap();
                    }
                    let done = {
                        let _scope = crate::shared_queue::PresentScope::enter(Some((queue, shared)));
                        session.ensure_post_server(device, instance, physical, false, &state.shm);
                        let State {
                            shm,
                            capture_pipeline,
                            direct_capture,
                            external_memory_host,
                            gpu_compose,
                            original_scratch,
                            model_scratch,
                            inflight,
                            bootstrap_complete,
                            answer_scratch,
                            raw_answer_base,
                            raw_answer_generation,
                            last_answer,
                            last_answer_dims,
                            last_answer_encoded,
                            ..
                        } = &mut state;
                        crate::capture::run(
                            device,
                            instance,
                            physical,
                            queue,
                            0,
                            image,
                            vk::ImageLayout::PRESENT_SRC_KHR,
                            image,
                            size,
                            size,
                            neural_forge_protocol::enums::proxy_format::RGBA8,
                            false,
                            crate::capture::ScratchSource { srgb: false, extended_usage: false },
                            capture_pipeline,
                            direct_capture,
                            external_memory_host,
                            gpu_compose,
                            shm,
                            original_scratch,
                            model_scratch,
                            inflight,
                            bootstrap_complete,
                            answer_scratch,
                            raw_answer_base,
                            raw_answer_generation,
                            last_answer,
                            last_answer_dims,
                            last_answer_encoded,
                        )
                    };
                    device.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(timeline).value(value)).unwrap();
                    if let Some(done) = done {
                        let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
                        {
                            let _guard = shared.guard();
                            device
                                .queue_submit(
                                    queue,
                                    &[vk::SubmitInfo::default().wait_semaphores(&[done]).wait_dst_stage_mask(&[vk::PipelineStageFlags::ALL_COMMANDS])],
                                    fence,
                                )
                                .unwrap();
                        }
                        device.wait_for_fences(&[fence], true, 60_000_000_000).unwrap();
                        device.destroy_fence(fence, None);
                        let pixels = {
                            let _guard = shared.guard();
                            crate::capture::read_back_present_src(device, &props, queue, pool, image, size, size)
                        };
                        if pixels != input {
                            edited = Some(pixels);
                        }
                    }
                    {
                        let _guard = shared.guard();
                        device.queue_wait_idle(queue).unwrap();
                    }
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                results.push(edited.expect("real PostServer must edit offscreen frames"));
                drop(session.post_server.take());
                assert_ne!(hdr.seq_eval.load(Ordering::Relaxed), 0);
                heads.push(read_buffer(device, instance, physical, queue, pool, frame.head, frame.head_bytes));
                let answer = if sharing {
                    let ptr = state.shm.answer_region(Slot::Primary).unwrap().0;
                    let buffer = crate::resident_frame::acquire(device, instance, physical, ptr, u64::from(size * size * 4)).unwrap().unwrap();
                    read_buffer(device, instance, physical, queue, pool, buffer.raw, u64::from(size * size * 4))
                } else {
                    let mut answer = vec![0; (size * size * 4) as usize];
                    state.shm.read_answer(Slot::Primary, &mut answer);
                    answer
                };
                answers.push(answer);
                session.stop_native();
                session.close_native();
                crate::capture::destroy_pipeline(state.capture_pipeline.take(), device);
                for direct in &mut state.direct_capture {
                    crate::capture::destroy_direct_capture(direct.take(), device);
                }
                if let Some(compose) = state.gpu_compose.take() {
                    compose.destroy(device);
                }
                crate::resident_frame::forget(device.handle());
                device.destroy_semaphore(timeline, None);
                device.destroy_image(image, None);
                device.free_memory(memory, None);
                assert_eq!(probe.live_bytes(), 0, "network close leaves zero tracked bytes");
                eprintln!("real PostServer model={choice} {size}x{size} shared={sharing}: edited; tracked=0");
            }
            assert!(heads[0] == heads[3], "64x64 raw heads differ against present reference");
            assert!(heads[1] == heads[2], "96x96 raw heads differ against present reference");
            assert!(answers[0] == answers[3], "64x64 native answers differ against present reference");
            assert!(answers[1] == answers[2], "96x96 native answers differ against present reference");
            for (a, b) in [(0, 3), (1, 2)] {
                let differences: Vec<_> =
                    results[a].iter().zip(&results[b]).enumerate().filter(|(_, (a, b))| a != b).map(|(at, (&a, &b))| (at, a, b)).collect();
                if !differences.is_empty() {
                    eprintln!("composition model={choice} case={a} differences={} first={:?}", differences.len(), &differences[..differences.len().min(12)]);
                }
            }
            assert!(results[0] == results[3], "64x64 composed pixels differ against present reference");
            assert!(results[1] == results[2], "96x96 composed pixels differ against present reference");
            eprintln!("real PostServer model={choice}: both raw heads and compositions byte-equal");
        }
    }
}
