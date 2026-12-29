//! Setup-time pipeline warming on an admitted RDNA 4/RADV device. Uses the
//! production Runtime and its driver/device-keyed Vulkan cache; no frame runs.
use ash::vk;
use neural_forge_amd_network::{
    self as amd,
    device::{Context, Features, Open, Support, REQUIRED_EXTENSIONS},
};
use std::path::Path;

/// Prepare the same caches the finished-frame owner opens. Runs only on the
/// Setup/CLI background executor. Unsupported adapters cause no writes.
pub fn prepare(model_root: &Path) -> Result<(), String> {
    // SAFETY: local offscreen instance/device, owned until all runtimes drop.
    unsafe {
        let entry = ash::Entry::load().map_err(|e| e.to_string())?;
        let app = vk::ApplicationInfo::default().application_name(c"Neural Forge Setup").api_version(vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).map_err(|e| e.to_string())?;
        let result = prepare_instance(&entry, &instance, model_root);
        instance.destroy_instance(None);
        result
    }
}

unsafe fn prepare_instance(entry: &ash::Entry, instance: &ash::Instance, root: &Path) -> Result<(), String> {
    // SAFETY: the caller owns the live instance; no resource survives this call.
    unsafe {
        for physical in instance.enumerate_physical_devices().map_err(|e| e.to_string())? {
            let Ok(support) = Support::query(entry, instance, physical) else { continue };
            let family = support.queues.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).ok_or("AMD Setup: no compute queue")? as u32;
            let priorities = [1.0];
            let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities)];
            let extensions: Vec<_> = REQUIRED_EXTENSIONS.iter().map(|s| s.as_ptr()).collect();
            let mut features = Features::required();
            let device = features
                .with_chain(|f| {
                    instance.create_device(
                        physical,
                        &vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&extensions).push_next(f),
                        None,
                    )
                })
                .map_err(|e| e.to_string())?;
            let result = (|| {
                let ctx = Context::borrow(Open {
                    entry,
                    instance: instance.clone(),
                    physical,
                    device: device.clone(),
                    queue: device.get_device_queue(family, 0),
                    family,
                    enabled: &features,
                    extensions: REQUIRED_EXTENSIONS,
                    queue_lock: None,
                    queue_user: std::ptr::null_mut(),
                    init_dispatchable: None,
                    init_user: std::ptr::null_mut(),
                    timeout_ns: 30_000_000_000,
                    memory_limit: 32 << 30,
                })?;
                let cache_root = root.parent().ok_or("model root has no parent")?.join("cache/amd");
                for model in [amd::Model::Full, amd::Model::Small] {
                    let pack = root.join("amd").join(format!("{}.bin", model.name()));
                    if !pack.is_file() {
                        continue;
                    }
                    let mut runtime = amd::runtime::Runtime::open(&ctx, model, &pack, &cache_root.join(format!("{}.bin", model.name())), 512 << 20)?;
                    for size in [[256, 256], [1024, 768]] {
                        runtime.build_size(
                            amd::runtime::Build {
                                size,
                                history: amd::frame_owner::History::Float16,
                                depth: false,
                                colour_format: vk::Format::R32G32B32A32_SFLOAT,
                                max_weight_bytes: 512 << 20,
                            },
                            &|done, total| {
                                eprintln!("Preparing AMD {} shaders: {done} of {total}", model.name());
                            },
                        )?;
                    }
                    drop(amd::kernel::Pipeline::compute_blit(&ctx)?);
                    ctx.save_pipeline_cache(&cache_root.join(format!("{}.bin", model.name())))?;
                    if let Some(why) = runtime.cache_notice() {
                        return Err(format!("AMD pipeline cache: {why}"));
                    }
                }
                Ok(())
            })();
            // Runtime uploads are completed by the production owner before return.
            let idle = device.device_wait_idle().map_err(|e| e.to_string());
            device.destroy_device(None);
            result?;
            idle?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn unsupported_device_creates_no_cache() {
        let root = std::env::temp_dir().join(format!("neural-forge-amd-setup-{}", std::process::id()));
        assert!(!root.exists());
        if crate::driver::probe().unwrap().iter().any(|a| a.amd.is_ok()) {
            return;
        }
        super::prepare(&root.join("model")).unwrap();
        assert!(!root.exists());
    }
}
