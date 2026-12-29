//! Explicit setup-time disk cache, following nrvk.hpp (mochizuki0323, MIT;
//! LICENSE-MIT). Paths belong to the caller; no XDG lookup or frame-time I/O.
use crate::device::Context;
use ash::vk;
use std::{io::Read, path::Path};

const MAX_BYTES: u64 = 64 << 20;

fn compatible(data: &[u8], properties: &vk::PhysicalDeviceProperties) -> bool {
    if data.len() < 32 {
        return false;
    }
    let word = |at| u32::from_le_bytes(data[at..at + 4].try_into().expect("header word"));
    word(0) == 32
        && word(4) == vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32
        && word(8) == properties.vendor_id
        && word(12) == properties.device_id
        && data[16..32] == properties.pipeline_cache_uuid
}

impl Context {
    /// Call before building graphs/owners, on a background thread. A missing,
    /// truncated, oversized or incompatible file starts an empty cache. A
    /// driver error creating the cache is returned; the caller can still build
    /// uncached. Existing cache contents are replaced only on success.
    pub fn load_pipeline_cache(&self, path: &Path) -> Result<bool, String> {
        if self.stalled() {
            return Err("AMD queue stalled; pipeline cache load stopped".into());
        }
        let data = std::fs::File::open(path).ok().and_then(|file| {
            if file.metadata().ok()?.len() > MAX_BYTES {
                return None;
            }
            let mut bytes = Vec::new();
            file.take(MAX_BYTES + 1).read_to_end(&mut bytes).ok()?;
            (bytes.len() as u64 <= MAX_BYTES && compatible(&bytes, &self.support.properties)).then_some(bytes)
        });
        let mut cache = self.pipeline_cache.write().map_err(|_| "AMD pipeline cache lock poisoned")?;
        // SAFETY: matching device, validated cache header, retained local data.
        // flags=0 asks Vulkan to synchronize concurrent pipeline compilations.
        // The write lock excludes those calls while replacing the handle.
        let made =
            unsafe { self.device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(data.as_deref().unwrap_or_default()), None) };
        let (made, accepted) = match made {
            Ok(handle) => (handle, data.is_some()),
            Err(_) if data.is_some() => {
                // A driver may also reject a matching but damaged payload.
                (unsafe { self.device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }.map_err(|e| e.to_string())?, false)
            }
            Err(e) => return Err(e.to_string()),
        };
        // SAFETY: old cache has no concurrent host accesses under this lock.
        unsafe { self.device.destroy_pipeline_cache(*cache, None) };
        *cache = made;
        Ok(accepted)
    }

    /// Save after building pipelines, off the render/UI threads. Uses the
    /// shared private-file/fsync/atomic-rename publisher. Zero means no active
    /// cache. This is an optimization; write failure must not disable rendering.
    pub fn save_pipeline_cache(&self, path: &Path) -> Result<usize, String> {
        if self.stalled() {
            return Err("AMD queue stalled; pipeline cache save stopped".into());
        }
        let cache = self.pipeline_cache.write().map_err(|_| "AMD pipeline cache lock poisoned")?;
        if *cache == vk::PipelineCache::null() {
            return Ok(0);
        }
        // SAFETY: the write lock excludes compilation/cache replacement. There
        // is no pending host access; GPU use of completed pipelines is unrelated.
        let bytes = unsafe { self.device.get_pipeline_cache_data(*cache) }.map_err(|e| e.to_string())?;
        if bytes.len() as u64 > MAX_BYTES {
            return Err("AMD pipeline cache exceeds 64 MiB; not saved".into());
        }
        neural_forge_model::write_atomic(path, &bytes, 0o600).map_err(|e| e.to_string())?;
        Ok(bytes.len())
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        if !self.stalled() {
            // SAFETY: every resource/compilation retains this context; the last
            // Arc is gone, and borrow's caller still retains the live device.
            let cache = self.pipeline_cache.get_mut().unwrap_or_else(|e| e.into_inner());
            unsafe { self.device.destroy_pipeline_cache(*cache, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cache_header_rejects_other_devices_drivers_and_short_files() {
        let p = vk::PhysicalDeviceProperties { vendor_id: 0x1002, device_id: 0x7550, pipeline_cache_uuid: [7; 16], ..Default::default() };
        let mut data = Vec::new();
        for word in [32u32, 1, p.vendor_id, p.device_id] {
            data.extend_from_slice(&word.to_le_bytes());
        }
        data.extend_from_slice(&p.pipeline_cache_uuid);
        assert!(compatible(&data, &p));
        for n in 0..32 {
            assert!(!compatible(&data[..n], &p));
        }
        for n in [0, 4, 8, 12, 16, 31] {
            let mut wrong = data.clone();
            wrong[n] ^= 1;
            assert!(!compatible(&wrong, &p));
        }
    }
}
