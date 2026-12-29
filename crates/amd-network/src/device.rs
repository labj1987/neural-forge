//! Vulkan admission and feature negotiation for the RDNA 4 host.
//!
//! Requirements follow DLSSNR-AMD's Linux nrvk.hpp and PengVIn's neural device
//! negotiation. Borrowed handles use the next loader, like crates/network.
use crate::features::PhysicalDeviceShaderFloat8FeaturesEXT;
use ash::vk;
use std::{
    ffi::{c_void, CStr},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, RwLock,
    },
};

pub const REQUIRED_EXTENSIONS: &[&CStr] =
    &[c"VK_KHR_cooperative_matrix", c"VK_EXT_shader_float8", c"VK_KHR_workgroup_memory_explicit_layout", c"VK_EXT_memory_budget"];

/// Owned feature storage, usable for both queries and device creation. Links
/// are rebuilt by with_chain, so moving this value never leaves dangling pNexts.
#[derive(Default)]
pub struct Features {
    pub core: vk::PhysicalDeviceFeatures,
    pub v11: vk::PhysicalDeviceVulkan11Features<'static>,
    pub v12: vk::PhysicalDeviceVulkan12Features<'static>,
    pub v13: vk::PhysicalDeviceVulkan13Features<'static>,
    pub matrix: vk::PhysicalDeviceCooperativeMatrixFeaturesKHR<'static>,
    pub float8: PhysicalDeviceShaderFloat8FeaturesEXT,
    pub workgroup: vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR<'static>,
    pub robustness: vk::PhysicalDevicePipelineRobustnessFeaturesEXT<'static>,
}
impl Features {
    /// Precisely the features used by the committed RDNA 4 shader sets.
    pub fn required() -> Self {
        Self {
            core: vk::PhysicalDeviceFeatures::default()
                .shader_int16(true)
                .shader_storage_image_extended_formats(true)
                .shader_storage_image_write_without_format(true),
            v11: vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true).variable_pointers(true).variable_pointers_storage_buffer(true),
            v12: vk::PhysicalDeviceVulkan12Features::default()
                .storage_buffer8_bit_access(true)
                .shader_float16(true)
                .shader_int8(true)
                .vulkan_memory_model(true)
                .vulkan_memory_model_device_scope(true),
            v13: vk::PhysicalDeviceVulkan13Features::default().subgroup_size_control(true).synchronization2(true),
            matrix: vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true),
            float8: PhysicalDeviceShaderFloat8FeaturesEXT { shader_float8: vk::TRUE, shader_float8_cooperative_matrix: vk::TRUE, ..Default::default() },
            workgroup: vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR::default()
                .workgroup_memory_explicit_layout(true)
                .workgroup_memory_explicit_layout8_bit_access(true)
                .workgroup_memory_explicit_layout16_bit_access(true),
            ..Default::default()
        }
    }
    /// The callback may query this chain or pass it to vkCreateDevice. It must
    /// not retain its pointers. Every pointer is cleared before returning.
    pub fn with_chain<R>(&mut self, f: impl FnOnce(&mut vk::PhysicalDeviceFeatures2<'_>) -> R) -> R {
        // Link local copies: an unwinding callback must not leave self pointing
        // into its old address if the caller catches the panic and moves it.
        let (mut v11, mut v12, mut v13) = (self.v11, self.v12, self.v13);
        let (mut matrix, mut float8, mut workgroup, mut robustness) = (self.matrix, self.float8, self.workgroup, self.robustness);
        v11.p_next = std::ptr::null_mut();
        v12.p_next = std::ptr::null_mut();
        v13.p_next = std::ptr::null_mut();
        matrix.p_next = std::ptr::null_mut();
        float8.p_next = std::ptr::null_mut();
        workgroup.p_next = std::ptr::null_mut();
        robustness.p_next = std::ptr::null_mut();
        let mut root = vk::PhysicalDeviceFeatures2::default()
            .features(self.core)
            .push_next(&mut v11)
            .push_next(&mut v12)
            .push_next(&mut v13)
            .push_next(&mut matrix)
            .push_next(&mut float8)
            .push_next(&mut workgroup)
            .push_next(&mut robustness);
        let result = f(&mut root);
        self.core = root.features;
        self.v11 = v11;
        self.v12 = v12;
        self.v13 = v13;
        self.matrix = matrix;
        self.float8 = float8;
        self.workgroup = workgroup;
        self.robustness = robustness;
        self.v11.p_next = std::ptr::null_mut();
        self.v12.p_next = std::ptr::null_mut();
        self.v13.p_next = std::ptr::null_mut();
        self.matrix.p_next = std::ptr::null_mut();
        self.float8.p_next = std::ptr::null_mut();
        self.workgroup.p_next = std::ptr::null_mut();
        self.robustness.p_next = std::ptr::null_mut();
        result
    }
    pub fn validate(&self) -> Result<(), String> {
        let required = [
            (self.core.shader_int16, "shaderInt16"),
            (self.core.shader_storage_image_extended_formats, "shaderStorageImageExtendedFormats"),
            (self.core.shader_storage_image_write_without_format, "shaderStorageImageWriteWithoutFormat"),
            (self.v11.storage_buffer16_bit_access, "storageBuffer16BitAccess"),
            (self.v11.variable_pointers, "variablePointers"),
            (self.v11.variable_pointers_storage_buffer, "variablePointersStorageBuffer"),
            (self.v12.storage_buffer8_bit_access, "storageBuffer8BitAccess"),
            (self.v12.shader_float16, "shaderFloat16"),
            (self.v12.shader_int8, "shaderInt8"),
            (self.v12.vulkan_memory_model, "vulkanMemoryModel"),
            (self.v12.vulkan_memory_model_device_scope, "vulkanMemoryModelDeviceScope"),
            (self.v13.subgroup_size_control, "subgroupSizeControl"),
            (self.v13.synchronization2, "synchronization2"),
            (self.matrix.cooperative_matrix, "cooperativeMatrix"),
            (self.float8.shader_float8, "shaderFloat8"),
            (self.float8.shader_float8_cooperative_matrix, "shaderFloat8CooperativeMatrix"),
            (self.workgroup.workgroup_memory_explicit_layout, "workgroupMemoryExplicitLayout"),
            (self.workgroup.workgroup_memory_explicit_layout8_bit_access, "workgroupMemoryExplicitLayout8BitAccess"),
            (self.workgroup.workgroup_memory_explicit_layout16_bit_access, "workgroupMemoryExplicitLayout16BitAccess"),
        ];
        match required.iter().find(|(v, _)| *v != vk::TRUE) {
            Some((_, name)) => Err(format!("AMD network requires {name}")),
            None => Ok(()),
        }
    }
}

/// Physical support is separate from the enabled snapshot supplied to borrow.
pub struct Support {
    pub properties: vk::PhysicalDeviceProperties,
    pub driver: String,
    pub features: Features,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub queues: Vec<vk::QueueFamilyProperties>,
}
fn identity(p: &vk::PhysicalDeviceProperties, driver: vk::DriverId) -> Result<(), String> {
    if p.vendor_id != 0x1002 || !(0x7550..=0x75ff).contains(&p.device_id) || p.device_type != vk::PhysicalDeviceType::DISCRETE_GPU {
        return Err("AMD network requires an AMD RDNA 4 discrete GPU".into());
    }
    if driver != vk::DriverId::MESA_RADV {
        return Err("AMD network requires Mesa RADV".into());
    }
    if p.api_version < vk::API_VERSION_1_3 {
        return Err("AMD network requires Vulkan 1.3".into());
    }
    Ok(())
}
fn matrix_matches(p: &vk::CooperativeMatrixPropertiesKHR<'_>) -> bool {
    let e4m3 = vk::ComponentTypeKHR::from_raw(1_000_491_002);
    p.m_size == 16
        && p.n_size == 16
        && p.k_size == 16
        && p.scope == vk::ScopeKHR::SUBGROUP
        && p.a_type == e4m3
        && p.b_type == e4m3
        && p.c_type == vk::ComponentTypeKHR::FLOAT32
        && p.result_type == vk::ComponentTypeKHR::FLOAT32
        && p.saturating_accumulation == vk::FALSE
}
impl Support {
    /// # Safety
    /// physical is live on instance; entry dispatches that same instance. For a
    /// Vulkan layer these must be the next dispatch and inner physical handle.
    pub unsafe fn query(entry: &ash::Entry, instance: &ash::Instance, physical: vk::PhysicalDevice) -> Result<Self, String> {
        // A Vulkan 1.0 application may reach this hook even when the GPU itself
        // supports 1.3. Never call ash's unloaded core-query panic stubs.
        let basic = unsafe { instance.get_physical_device_properties(physical) };
        if basic.api_version < vk::API_VERSION_1_3 {
            return Err("AMD network requires Vulkan 1.3".into());
        }
        for name in [c"vkGetPhysicalDeviceProperties2", c"vkGetPhysicalDeviceFeatures2", c"vkGetPhysicalDeviceMemoryProperties2"] {
            if unsafe { entry.get_instance_proc_addr(instance.handle(), name.as_ptr()) }.is_none() {
                return Err(format!("AMD network requires {} on the application's instance", name.to_string_lossy()));
            }
        }
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut subgroup = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut operations = vk::PhysicalDeviceSubgroupProperties::default();
        let mut floats = vk::PhysicalDeviceFloatControlsProperties::default();
        let mut props =
            vk::PhysicalDeviceProperties2::default().push_next(&mut driver).push_next(&mut subgroup).push_next(&mut operations).push_next(&mut floats);
        // SAFETY: caller provides this live instance/physical pair and writable query storage.
        unsafe { instance.get_physical_device_properties2(physical, &mut props) };
        let properties = props.properties;
        identity(&properties, driver.driver_id)?;
        if floats.shader_rounding_mode_rte_float16 != vk::TRUE {
            return Err("AMD network requires float16 round-to-nearest-even".into());
        }
        let required_ops = vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::BALLOT | vk::SubgroupFeatureFlags::SHUFFLE;
        if !operations.supported_stages.contains(vk::ShaderStageFlags::COMPUTE) || !operations.supported_operations.contains(required_ops) {
            return Err("AMD network requires compute subgroup basic, ballot and shuffle operations".into());
        }
        if subgroup.min_subgroup_size > 32 || subgroup.max_subgroup_size < 32 || !subgroup.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE)
        {
            return Err("AMD network requires 32-lane compute subgroups".into());
        }
        // SAFETY: read-only query on the live physical device.
        let extensions = unsafe { instance.enumerate_device_extension_properties(physical) }.map_err(|e| e.to_string())?;
        for name in REQUIRED_EXTENSIONS {
            if !extensions.iter().any(|e| e.extension_name_as_c_str().ok() == Some(*name)) {
                return Err(format!("AMD network requires {}", name.to_string_lossy()));
            }
        }
        let mut features = Features::default();
        features.with_chain(|root| {
            // SAFETY: live physical device; with_chain keeps all storage alive for the query.
            unsafe { instance.get_physical_device_features2(physical, root) };
        });
        features.validate()?;
        let matrix = ash::khr::cooperative_matrix::Instance::new(entry, instance);
        // SAFETY: the extension is advertised; the query wrapper owns writable output storage.
        let matrices = unsafe { matrix.get_physical_device_cooperative_matrix_properties(physical) }.map_err(|e| e.to_string())?;
        if !matrices.iter().any(matrix_matches) {
            return Err("AMD network requires e4m3 x e4m3 -> fp32 16x16x16 subgroup matrices".into());
        }
        Ok(Self {
            properties,
            driver: format!(
                "{} / {}",
                driver.driver_name_as_c_str().map_err(|e| e.to_string())?.to_string_lossy(),
                driver.driver_info_as_c_str().map_err(|e| e.to_string())?.to_string_lossy()
            ),
            features,
            // SAFETY: both queries use the caller's live physical device.
            memory: unsafe { instance.get_physical_device_memory_properties(physical) },
            queues: unsafe { instance.get_physical_device_queue_family_properties(physical) },
        })
    }
}

pub type QueueLock = unsafe extern "C" fn(*mut c_void, bool);
pub type InitDispatchable = unsafe extern "C" fn(*mut c_void, vk::Device, *mut c_void);
/// Handle and feature snapshot from successful device creation. The enabled
/// snapshot must describe what was actually enabled, not physical support.
pub struct Open<'a> {
    pub entry: &'a ash::Entry,
    pub instance: ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub family: u32,
    pub enabled: &'a Features,
    pub extensions: &'a [&'a CStr],
    pub queue_lock: Option<QueueLock>,
    pub queue_user: *mut c_void,
    /// The layer's loader-data initializer for newly allocated command buffers.
    pub init_dispatchable: Option<InitDispatchable>,
    pub init_user: *mut c_void,
    pub timeout_ns: u64,
    /// Total explicit allocation ceiling, including staging and images.
    pub memory_limit: u64,
}
/// Borrowed device, retained by every resource. No Drop destroys host handles.
pub struct Context {
    pub(crate) instance: ash::Instance,
    pub(crate) physical: vk::PhysicalDevice,
    pub(crate) device: ash::Device,
    pub support: Support,
    pub(crate) queue: vk::Queue,
    pub(crate) family: u32,
    pub(crate) queue_mutex: Mutex<()>,
    pub(crate) queue_lock: Option<QueueLock>,
    pub(crate) queue_user: *mut c_void,
    pub(crate) init_dispatchable: Option<InitDispatchable>,
    pub(crate) init_user: *mut c_void,
    pub(crate) timeout_ns: u64,
    pub(crate) stalled: AtomicBool,
    pub(crate) allocations: Mutex<crate::memory::Ledger>,
    pub(crate) pipeline_robustness: bool,
    pub(crate) pipeline_cache: RwLock<vk::PipelineCache>,
}
// SAFETY: borrow requires callbacks valid on any thread; queue operations are
// serialized; feature query storage is never linked again after construction.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}
impl Context {
    /// # Safety
    /// Handles/dispatch belong together and outlive this context and all its
    /// resources. enabled/extensions are the successful vkCreateDevice inputs.
    /// queue is family index 0, and all other queue users take queue_lock (or
    /// never use the queue). The callbacks and user pointer live on every thread.
    /// The caller drains all GPU work before releasing resources or this device.
    pub unsafe fn borrow(info: Open<'_>) -> Result<Arc<Self>, String> {
        info.enabled.validate().map_err(|e| format!("device did not enable required features: {e}"))?;
        for name in REQUIRED_EXTENSIONS {
            if !info.extensions.contains(name) {
                return Err(format!("device did not enable {}", name.to_string_lossy()));
            }
        }
        if info.timeout_ns == 0 || info.memory_limit == 0 {
            return Err("AMD network needs a nonzero timeout and memory limit".into());
        }
        // SAFETY: matching live handles and next dispatch guaranteed by caller.
        let support = unsafe { Support::query(info.entry, &info.instance, info.physical) }?;
        if support.queues.get(info.family as usize).is_none_or(|q| q.queue_count == 0 || !q.queue_flags.contains(vk::QueueFlags::COMPUTE)) {
            return Err("AMD network queue family has no compute queue".into());
        }
        let pipeline_robustness = info.enabled.robustness.pipeline_robustness == vk::TRUE;
        if pipeline_robustness && !info.extensions.contains(&c"VK_EXT_pipeline_robustness") {
            return Err("pipelineRobustness enabled without its extension".into());
        }
        Ok(Arc::new(Self {
            instance: info.instance,
            physical: info.physical,
            device: info.device,
            support,
            queue: info.queue,
            family: info.family,
            queue_mutex: Mutex::new(()),
            queue_lock: info.queue_lock,
            queue_user: info.queue_user,
            init_dispatchable: info.init_dispatchable,
            init_user: info.init_user,
            timeout_ns: info.timeout_ns,
            stalled: AtomicBool::new(false),
            allocations: Mutex::new(crate::memory::Ledger::new(info.memory_limit)),
            pipeline_robustness,
            pipeline_cache: RwLock::new(vk::PipelineCache::null()),
        }))
    }
    pub fn stalled(&self) -> bool {
        self.stalled.load(Ordering::Acquire)
    }
    pub fn device(&self) -> &ash::Device {
        &self.device
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_vulkan10_instance_refuses_before_any_unloaded_query() {
        unsafe extern "system" fn properties(_: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceProperties) {
            unsafe { (*out).api_version = vk::API_VERSION_1_3 };
        }
        unsafe extern "system" fn gipa(_: vk::Instance, _: *const std::ffi::c_char) -> vk::PFN_vkVoidFunction {
            None
        }
        // Only the 1.0 query is loaded. Calling either core 1.1 stub aborts,
        // making this a regression for the actual Support::query entry point.
        let entry = unsafe { ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: gipa }) };
        let instance = unsafe {
            ash::Instance::load_with(
                |n| if n == c"vkGetPhysicalDeviceProperties" { properties as *const () as *const _ } else { std::ptr::null() },
                vk::Instance::null(),
            )
        };
        let error = unsafe { Support::query(&entry, &instance, vk::PhysicalDevice::null()) }.err().unwrap();
        assert!(error.contains("vkGetPhysicalDeviceProperties2"), "{error}");
    }
    #[test]
    fn refuses_unsupported_or_disabled_features() {
        assert!(Features::required().validate().is_ok());
        assert!(Features::default().validate().is_err());
        let mut f = Features::required();
        f.v13.synchronization2 = vk::FALSE;
        assert!(f.validate().unwrap_err().contains("synchronization2"));
        f = Features::required();
        f.float8.shader_float8_cooperative_matrix = vk::FALSE;
        assert!(f.validate().unwrap_err().contains("shaderFloat8CooperativeMatrix"));
    }
    #[test]
    fn device_admission_and_matrix_shape() {
        let mut p = vk::PhysicalDeviceProperties {
            vendor_id: 0x1002,
            device_id: 0x7550,
            device_type: vk::PhysicalDeviceType::DISCRETE_GPU,
            api_version: vk::API_VERSION_1_3,
            ..Default::default()
        };
        assert!(identity(&p, vk::DriverId::MESA_RADV).is_ok());
        assert!(identity(&p, vk::DriverId::AMD_PROPRIETARY).is_err());
        p.device_id = 0x744c;
        assert!(identity(&p, vk::DriverId::MESA_RADV).is_err());
        let mut m = vk::CooperativeMatrixPropertiesKHR::default();
        m.m_size = 16;
        m.n_size = 16;
        m.k_size = 16;
        m.scope = vk::ScopeKHR::SUBGROUP;
        m.a_type = vk::ComponentTypeKHR::from_raw(1_000_491_002);
        m.b_type = m.a_type;
        m.c_type = vk::ComponentTypeKHR::FLOAT32;
        m.result_type = m.c_type;
        assert!(matrix_matches(&m));
        m.saturating_accumulation = vk::TRUE;
        assert!(!matrix_matches(&m));
    }
    #[test]
    fn chains_do_not_retain_links_after_callback() {
        let mut f = Features::required();
        for _ in 0..2 {
            f.with_chain(|root| {
                assert!(!root.p_next.is_null());
                root.features.shader_int16 = vk::FALSE;
            });
            assert!(f.v11.p_next.is_null() && f.float8.p_next.is_null() && f.workgroup.p_next.is_null());
        }
        assert_eq!(f.core.shader_int16, vk::FALSE);
    }
    #[test]
    fn a_panicking_feature_callback_cannot_leave_a_self_referential_value() {
        let mut f = Features::required();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            f.with_chain(|_| panic!("query callback failed"));
        }));
        assert!(result.is_err());
        assert!(f.v11.p_next.is_null() && f.float8.p_next.is_null() && f.workgroup.p_next.is_null());
        let mut moved = Box::new(f);
        moved.with_chain(|root| assert!(!root.p_next.is_null()));
        moved.validate().unwrap();
    }
}
