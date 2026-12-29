//! Read-only Vulkan admission diagnostics shared by doctor and the window.
//! The successful game vkCreateDevice inputs remain the runtime authority.
use ash::vk;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Adapter {
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub amd: Result<(), String>,
    pub nvidia: Result<neural_forge_network::launch::Kind, String>,
}

/// Query the installed loader and driver. Never creates a logical device,
/// submits work, installs anything or changes a process environment variable.
/// The front end calls this only on its existing diagnosis background executor.
pub fn probe() -> Result<Vec<Adapter>, String> {
    // SAFETY: load the system Vulkan loader, retaining it through instance destruction.
    let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("Vulkan loader: {e}"))?;
    let application = vk::ApplicationInfo::default().application_name(c"Neural Forge").api_version(vk::API_VERSION_1_3);
    // SAFETY: local create-info storage outlives the call; no layers/extensions requested.
    let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&application), None) }
        .map_err(|e| format!("Vulkan 1.3 instance: {e}"))?;
    let result = (|| {
        // SAFETY: live instance, driver owns physical handles until instance destruction.
        let physical = unsafe { instance.enumerate_physical_devices() }.map_err(|e| e.to_string())?;
        physical
            .into_iter()
            .map(|physical| {
                // SAFETY: physical belongs to the live instance.
                let properties = unsafe { instance.get_physical_device_properties(physical) };
                let name = properties.device_name_as_c_str().map_err(|e| e.to_string())?.to_string_lossy().into_owned();
                let amd = if properties.vendor_id == 0x1002 {
                    // SAFETY: support query uses only this live entry/instance/physical tuple.
                    unsafe { neural_forge_amd_network::device::Support::query(&entry, &instance, physical) }.map(|_| ())
                } else {
                    Err("AMD network requires an AMD RDNA 4 discrete GPU with Mesa RADV".into())
                };
                let nvidia = if properties.vendor_id == 0x10de {
                    unsafe {
                        neural_forge_network::device_contract::device_launch(
                            entry.static_fn().get_instance_proc_addr,
                            instance.handle(),
                            vk::API_VERSION_1_3,
                            physical,
                        )
                    }
                } else {
                    Err("NVIDIA network requires a supported NVIDIA device".into())
                };
                Ok(Adapter { name, vendor: properties.vendor_id, device: properties.device_id, amd, nvidia })
            })
            .collect()
    })();
    // SAFETY: no logical device or work created; all queries have returned.
    unsafe { instance.destroy_instance(None) };
    result
}
