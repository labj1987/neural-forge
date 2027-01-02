// Included only in backend's test module. The manager runs this offscreen on
// RDNA 4/RADV with private HOME/XDG, prepared packs in that data home's model/amd.
use super::*;

struct Card {
    entry: ash::Entry,
    instance: ash::Instance,
    device: Option<ash::Device>,
    debug: ash::ext::debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
    _messages: Arc<std::sync::atomic::AtomicUsize>,
}
impl Drop for Card {
    fn drop(&mut self) {
        unsafe {
            if let Some(d) = &self.device {
                let _ = d.device_wait_idle();
                d.destroy_device(None);
            }
            if self.messenger != vk::DebugUtilsMessengerEXT::null() {
                self.debug.destroy_debug_utils_messenger(self.messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

unsafe extern "system" fn validation_message(
    _: vk::DebugUtilsMessageSeverityFlagsEXT,
    _: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user: *mut std::ffi::c_void,
) -> vk::Bool32 {
    // SAFETY: the messenger retains its Arc counter through device teardown.
    unsafe {
        let count = &*user.cast::<std::sync::atomic::AtomicUsize>();
        count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        eprintln!("AMD validation: {}", std::ffi::CStr::from_ptr((*data).p_message).to_string_lossy());
    }
    vk::FALSE
}

#[test]
#[ignore = "manager proof on RDNA 4/RADV; private HOME/XDG and explicitly prepared model packs required"]
fn amd_finished_card_proof() -> Result<(), String> {
    unsafe {
        let entry = ash::Entry::load().map_err(|e| e.to_string())?;
        let app = vk::ApplicationInfo::default().application_name(c"Neural Forge AMD finished-frame proof").api_version(vk::API_VERSION_1_3);
        if !std::env::var("VK_INSTANCE_LAYERS").is_ok_and(|v| v.split(':').any(|l| l == "VK_LAYER_KHRONOS_validation")) {
            return Err("AMD proof requires unfiltered Khronos validation".into());
        }
        let extensions = [ash::ext::debug_utils::NAME.as_ptr()];
        let messages = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let instance = entry
            .create_instance(&vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&extensions), None)
            .map_err(|e| e.to_string())?;
        let debug = ash::ext::debug_utils::Instance::new(&entry, &instance);
        let mut card = Card { entry, instance, device: None, debug, messenger: vk::DebugUtilsMessengerEXT::null(), _messages: messages.clone() };
        let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(validation_message))
            .user_data(Arc::as_ptr(&messages).cast_mut().cast());
        card.messenger = card.debug.create_debug_utils_messenger(&info, None).map_err(|e| e.to_string())?;
        let physical = card
            .instance
            .enumerate_physical_devices()
            .map_err(|e| e.to_string())?
            .into_iter()
            .find(|&p| amd::device::Support::query(&card.entry, &card.instance, p).is_ok())
            .ok_or("no admitted RDNA 4/RADV GPU")?;
        let support = amd::device::Support::query(&card.entry, &card.instance, physical)?;
        let family = support
            .queues
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS) && q.queue_count >= 2)
            .ok_or("two compute-only queues required")? as u32;
        let priorities = [1., 1.];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities)];
        let input = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
        // Exercise the production extension copier, rather than enabling a
        // separate hand-maintained collection of features in the card proof.
        let request = amd::device_contract::extend(&card.entry, &card.instance, physical, &input)?;
        let device = card.instance.create_device(physical, &request.extension.info, None).map_err(|e| e.to_string())?;
        drop(request);
        card.device = Some(device);
        let device = card.device.as_ref().unwrap();
        let setup = Setup {
            gipa: card.entry.static_fn().get_instance_proc_addr,
            instance: card.instance.handle(),
            physical,
            frame_family: family,
            family,
            index: 0,
            post_index: 1,
            properties2: crate::vram::Properties2::Core,
            flow: None,
            shared: None,
            post_lock: None,
            bda_ext: false,
            amd: true,
        };
        for choice in [neural_forge_protocol::enums::network::FULL, neural_forge_protocol::enums::network::SMALL] {
            let before = amd::memory::heap_budgets(&card.instance, physical);
            let Network::Amd(mut network) = Amd::open(device.handle(), setup, choice).map_err(|e| e.message)? else { unreachable!() };
            let ctx = network.ctx.clone();
            for size in [[64, 64], [320, 180], [848, 480], [1696, 960]] {
                // Independent crate owner on the same encoded float input. It
                // is closed before the production owner is resized/built.
                let frames: Vec<Vec<u8>> = (0..2u32)
                    .map(|k| {
                        (0..size[0] * size[1])
                            .flat_map(|p| [((p * 13 + k * 31) % 256) as u8, ((p * 7 + k * 59) % 256) as u8, ((p * 3 + k * 17) % 256) as u8, 255])
                            .collect()
                    })
                    .collect();
                let reference = reference_frames(&ctx, choice, size, &frames)?;
                if reference[0] == reference[1] {
                    return Err("AMD moving input fixtures did not produce distinct reference frames".into());
                }
                let frame = network.build(size)?;
                for (k, bytes) in frames.iter().enumerate() {
                    let input = ctx.buffer(bytes.len() as u64, amd::memory::MemoryKind::Device)?;
                    ctx.upload(&input, 0, bytes)?;
                    // Exactly the method called by native_post::evaluate via
                    // Loader::record_amd_post; no composition/readback rounding.
                    ctx.submit(|cmd| network.record(cmd, input.raw(), false, &Conditioning::default()))?;
                    let images = network.images.as_ref().unwrap();
                    let mut actual = vec![0; frame.head_bytes as usize];
                    ctx.download(&images.head, 0, &mut actual)?;
                    if actual.as_chunks::<4>().0.iter().any(|v| !f32::from_ne_bytes(*v).is_finite()) {
                        return Err("AMD head contains a nonfinite value".into());
                    }
                    if actual != reference[k] {
                        let at = actual.iter().zip(&reference[k]).position(|(a, b)| a != b).unwrap();
                        return Err(format!("AMD layer/crate mismatch model={choice} size={size:?} moving_frame={k} byte={at}"));
                    }
                    eprintln!("AMD layer/crate exact model={choice} size={size:?} moving_frame={k}");
                }
            }
            let size = [64, 64];
            let inputs: Vec<Vec<u8>> = (0..2u32)
                .map(|k| {
                    (0..size[0] * size[1])
                        .flat_map(|p| [((p * 13 + k * 31) % 256) as u8, ((p * 7 + k * 59) % 256) as u8, ((p * 3 + k * 17) % 256) as u8, 255])
                        .collect()
                })
                .collect();
            let reference = reference_frames(&ctx, choice, size, &inputs)?;
            let frame = network.build(size)?;
            let network =
                super::super::native_post::card_process(device, &card.instance, setup, Network::Amd(network), frame, choice, size, &inputs, &reference)?;
            drop(network);
            assert_eq!(ctx.allocation_stats().live_bytes, 0, "AMD owner resize/close leaks no tracked Vulkan bytes");
            drop(ctx);
            let after = amd::memory::heap_budgets(&card.instance, physical);
            let added: u64 = after.iter().zip(&before).filter(|(a, _)| a.device_local).map(|(a, b)| a.usage.saturating_sub(b.usage)).sum();
            assert_eq!(added, 0, "AMD close leaves zero added driver-reported device-local heap bytes");
            eprintln!("AMD model={choice} close: tracked=0 added_driver_heap=0");
        }
        drop(card);
        assert_eq!(messages.load(std::sync::atomic::Ordering::Relaxed), 0, "no validation warning/error, including device teardown");
        Ok(())
    }
}

unsafe fn reference_frames(ctx: &Arc<amd::device::Context>, choice: u32, size: [u32; 2], frames: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
    unsafe {
        let model = if choice == neural_forge_protocol::enums::network::SMALL { amd::Model::Small } else { amd::Model::Full };
        let pack = super::super::native::model_dir().join("amd").join(format!("{}.bin", model.name()));
        let cache = crate::dump::captures_dir().with_file_name("cache").join("amd-proof").join(format!("{}.bin", model.name()));
        let mut runtime = amd::runtime::Runtime::open(ctx, model, &pack, &cache, 512 << 20)?;
        runtime.build_size(
            amd::runtime::Build {
                size,
                history: amd::frame_owner::History::Float16,
                depth: false,
                colour_format: vk::Format::R32G32B32A32_SFLOAT,
                max_weight_bytes: 512 << 20,
            },
            &|_, _| {},
        )?;
        let image = ctx.image(size, vk::Format::R32G32B32A32_SFLOAT, false, true)?;
        let bytes = u64::from(size[0]) * u64::from(size[1]) * 16;
        let buffer = ctx.buffer(bytes, amd::memory::MemoryKind::Device)?;
        ctx.submit(|cmd| {
            amd::frame_image::barrier(ctx.device(), cmd, image.raw(), vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
            Ok(())
        })?;
        let copy = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
            .image_extent(vk::Extent3D { width: size[0], height: size[1], depth: 1 });
        let mut results = Vec::new();
        for frame in frames {
            let encoded: Vec<u8> = frame.iter().flat_map(|&v| (f32::from(v) / 255.).to_ne_bytes()).collect();
            ctx.upload(&buffer, 0, &encoded)?;
            let owner = runtime.owner_mut().unwrap();
            ctx.submit(|cmd| {
                let d = ctx.device();
                amd::frame_image::barrier(d, cmd, image.raw(), vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
                d.cmd_copy_buffer_to_image(cmd, buffer.raw(), image.raw(), vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[copy]);
                amd::frame_image::barrier(d, cmd, image.raw(), vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL);
                owner.begin_frame(
                    cmd,
                    amd::frame_owner::Frame { colour: amd::frame_image::Region::whole(image.raw(), vk::Format::R32G32B32A32_SFLOAT, size), target: None },
                    &amd::graph::Controls::default(),
                    &finished_temporal(),
                )?;
                owner.record_graph(cmd)?;
                owner.end(cmd)?;
                amd::frame_image::barrier(d, cmd, image.raw(), vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                d.cmd_copy_image_to_buffer(cmd, image.raw(), vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer.raw(), &[copy]);
                amd::frame_image::barrier(d, cmd, image.raw(), vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
                Ok(())
            })?;
            let mut answer = vec![0; bytes as usize];
            ctx.download(&buffer, 0, &mut answer)?;
            results.push(answer);
        }
        Ok(results)
    }
}
