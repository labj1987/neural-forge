// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Modified for Neural Forge (2026): generated for ash 0.38 and Vulkan 1.3.281 (UPSTREAM.md).

#![allow(missing_docs)]
use super::*;
use ash::vk::*;
#[cfg(unix)]
mod unix;
#[cfg(windows)]
mod windows;
#[cfg(unix)]
pub use unix::*;
#[cfg(windows)]
pub use windows::*;
// Frozen loader ABI from rust-bindgen 0.73.2, retained as Rust source.
// Modified for Neural Forge (2026): retired header regeneration; definitions and layout assertions unchanged.

pub type PFN_GetPhysicalDeviceProcAddr = ::std::option::Option<
    unsafe extern "C" fn(
        instance: VkInstance,
        pName: *const ::std::os::raw::c_char,
    ) -> PFN_vkVoidFunction,
>;
#[repr(C)]
pub struct VkNegotiateLayerInterface {
    pub sType: VkNegotiateLayerStructType,
    pub pNext: *mut ::std::os::raw::c_void,
    pub loaderLayerInterfaceVersion: u32,
    pub pfnGetInstanceProcAddr: PFN_vkGetInstanceProcAddr,
    pub pfnGetDeviceProcAddr: PFN_vkGetDeviceProcAddr,
    pub pfnGetPhysicalDeviceProcAddr: PFN_GetPhysicalDeviceProcAddr,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of VkNegotiateLayerInterface"]
        [::std::mem::size_of::<VkNegotiateLayerInterface>() - 48usize];
    ["Alignment of VkNegotiateLayerInterface"]
        [::std::mem::align_of::<VkNegotiateLayerInterface>() - 8usize];
    ["Offset of field: VkNegotiateLayerInterface::sType"]
        [::std::mem::offset_of!(VkNegotiateLayerInterface, sType) - 0usize];
    ["Offset of field: VkNegotiateLayerInterface::pNext"]
        [::std::mem::offset_of!(VkNegotiateLayerInterface, pNext) - 8usize];
    ["Offset of field: VkNegotiateLayerInterface::loaderLayerInterfaceVersion"]
        [::std::mem::offset_of!(VkNegotiateLayerInterface, loaderLayerInterfaceVersion) - 16usize];
    ["Offset of field: VkNegotiateLayerInterface::pfnGetInstanceProcAddr"]
        [::std::mem::offset_of!(VkNegotiateLayerInterface, pfnGetInstanceProcAddr) - 24usize];
    ["Offset of field: VkNegotiateLayerInterface::pfnGetDeviceProcAddr"]
        [::std::mem::offset_of!(VkNegotiateLayerInterface, pfnGetDeviceProcAddr) - 32usize];
    ["Offset of field: VkNegotiateLayerInterface::pfnGetPhysicalDeviceProcAddr"]
        [::std::mem::offset_of!(VkNegotiateLayerInterface, pfnGetPhysicalDeviceProcAddr) - 40usize];
};
impl Default for VkNegotiateLayerInterface {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
pub struct VkLayerInstanceLink_ {
    pub pNext: *mut VkLayerInstanceLink_,
    pub pfnNextGetInstanceProcAddr: PFN_vkGetInstanceProcAddr,
    pub pfnNextGetPhysicalDeviceProcAddr: PFN_GetPhysicalDeviceProcAddr,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of VkLayerInstanceLink_"][::std::mem::size_of::<VkLayerInstanceLink_>() - 24usize];
    ["Alignment of VkLayerInstanceLink_"][::std::mem::align_of::<VkLayerInstanceLink_>() - 8usize];
    ["Offset of field: VkLayerInstanceLink_::pNext"]
        [::std::mem::offset_of!(VkLayerInstanceLink_, pNext) - 0usize];
    ["Offset of field: VkLayerInstanceLink_::pfnNextGetInstanceProcAddr"]
        [::std::mem::offset_of!(VkLayerInstanceLink_, pfnNextGetInstanceProcAddr) - 8usize];
    ["Offset of field: VkLayerInstanceLink_::pfnNextGetPhysicalDeviceProcAddr"]
        [::std::mem::offset_of!(VkLayerInstanceLink_, pfnNextGetPhysicalDeviceProcAddr) - 16usize];
};
impl Default for VkLayerInstanceLink_ {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub type VkLayerInstanceLink = VkLayerInstanceLink_;
pub type PFN_vkSetInstanceLoaderData = ::std::option::Option<
    unsafe extern "C" fn(instance: VkInstance, object: *mut ::std::os::raw::c_void) -> VkResult,
>;
pub type PFN_vkSetDeviceLoaderData = ::std::option::Option<
    unsafe extern "C" fn(device: VkDevice, object: *mut ::std::os::raw::c_void) -> VkResult,
>;
pub type PFN_vkLayerCreateDevice = ::std::option::Option<
    unsafe extern "C" fn(
        instance: VkInstance,
        physicalDevice: VkPhysicalDevice,
        pCreateInfo: *const VkDeviceCreateInfo,
        pAllocator: *const VkAllocationCallbacks,
        pDevice: *mut VkDevice,
        layerGIPA: PFN_vkGetInstanceProcAddr,
        nextGDPA: *mut PFN_vkGetDeviceProcAddr,
    ) -> VkResult,
>;
pub type PFN_vkLayerDestroyDevice = ::std::option::Option<
    unsafe extern "C" fn(
        physicalDevice: VkDevice,
        pAllocator: *const VkAllocationCallbacks,
        destroyFunction: PFN_vkDestroyDevice,
    ),
>;
#[repr(C)]
pub struct VkLayerDeviceLink_ {
    pub pNext: *mut VkLayerDeviceLink_,
    pub pfnNextGetInstanceProcAddr: PFN_vkGetInstanceProcAddr,
    pub pfnNextGetDeviceProcAddr: PFN_vkGetDeviceProcAddr,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of VkLayerDeviceLink_"][::std::mem::size_of::<VkLayerDeviceLink_>() - 24usize];
    ["Alignment of VkLayerDeviceLink_"][::std::mem::align_of::<VkLayerDeviceLink_>() - 8usize];
    ["Offset of field: VkLayerDeviceLink_::pNext"]
        [::std::mem::offset_of!(VkLayerDeviceLink_, pNext) - 0usize];
    ["Offset of field: VkLayerDeviceLink_::pfnNextGetInstanceProcAddr"]
        [::std::mem::offset_of!(VkLayerDeviceLink_, pfnNextGetInstanceProcAddr) - 8usize];
    ["Offset of field: VkLayerDeviceLink_::pfnNextGetDeviceProcAddr"]
        [::std::mem::offset_of!(VkLayerDeviceLink_, pfnNextGetDeviceProcAddr) - 16usize];
};
impl Default for VkLayerDeviceLink_ {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub type VkLayerDeviceLink = VkLayerDeviceLink_;
#[repr(C)]
pub struct VkLayerDeviceCreateInfo {
    pub sType: VkStructureType,
    pub pNext: *const ::std::os::raw::c_void,
    pub function: VkLayerFunction,
    pub u: VkLayerDeviceCreateInfo__bindgen_ty_1,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union VkLayerDeviceCreateInfo__bindgen_ty_1 {
    pub pLayerInfo: *mut VkLayerDeviceLink,
    pub pfnSetDeviceLoaderData: PFN_vkSetDeviceLoaderData,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of VkLayerDeviceCreateInfo__bindgen_ty_1"]
        [::std::mem::size_of::<VkLayerDeviceCreateInfo__bindgen_ty_1>() - 8usize];
    ["Alignment of VkLayerDeviceCreateInfo__bindgen_ty_1"]
        [::std::mem::align_of::<VkLayerDeviceCreateInfo__bindgen_ty_1>() - 8usize];
    ["Offset of field: VkLayerDeviceCreateInfo__bindgen_ty_1::pLayerInfo"]
        [::std::mem::offset_of!(VkLayerDeviceCreateInfo__bindgen_ty_1, pLayerInfo) - 0usize];
    ["Offset of field: VkLayerDeviceCreateInfo__bindgen_ty_1::pfnSetDeviceLoaderData"][::std::mem::offset_of!(
        VkLayerDeviceCreateInfo__bindgen_ty_1,
        pfnSetDeviceLoaderData
    ) - 0usize];
};
impl Default for VkLayerDeviceCreateInfo__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of VkLayerDeviceCreateInfo"][::std::mem::size_of::<VkLayerDeviceCreateInfo>() - 32usize];
    ["Alignment of VkLayerDeviceCreateInfo"]
        [::std::mem::align_of::<VkLayerDeviceCreateInfo>() - 8usize];
    ["Offset of field: VkLayerDeviceCreateInfo::sType"]
        [::std::mem::offset_of!(VkLayerDeviceCreateInfo, sType) - 0usize];
    ["Offset of field: VkLayerDeviceCreateInfo::pNext"]
        [::std::mem::offset_of!(VkLayerDeviceCreateInfo, pNext) - 8usize];
    ["Offset of field: VkLayerDeviceCreateInfo::function"]
        [::std::mem::offset_of!(VkLayerDeviceCreateInfo, function) - 16usize];
    ["Offset of field: VkLayerDeviceCreateInfo::u"]
        [::std::mem::offset_of!(VkLayerDeviceCreateInfo, u) - 24usize];
};
impl Default for VkLayerDeviceCreateInfo {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
