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

// Frozen loader ABI from rust-bindgen 0.73.2, retained as Rust source.
// Modified for Neural Forge (2026): retired header regeneration; definitions and layout assertions unchanged.

impl VkNegotiateLayerStructType {
    pub const LAYER_NEGOTIATE_UNINTIALIZED: VkNegotiateLayerStructType =
        VkNegotiateLayerStructType(0);
    pub const LAYER_NEGOTIATE_INTERFACE_STRUCT: VkNegotiateLayerStructType =
        VkNegotiateLayerStructType(1);
}
#[repr(transparent)]
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
pub struct VkNegotiateLayerStructType(pub ::std::os::raw::c_uint);
impl VkLayerFunction_ {
    pub const VK_LAYER_LINK_INFO: VkLayerFunction_ = VkLayerFunction_(0);
    pub const VK_LOADER_DATA_CALLBACK: VkLayerFunction_ = VkLayerFunction_(1);
    pub const VK_LOADER_LAYER_CREATE_DEVICE_CALLBACK: VkLayerFunction_ = VkLayerFunction_(2);
    pub const VK_LOADER_FEATURES: VkLayerFunction_ = VkLayerFunction_(3);
}
#[repr(transparent)]
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
pub struct VkLayerFunction_(pub ::std::os::raw::c_uint);
pub use self::VkLayerFunction_ as VkLayerFunction;
