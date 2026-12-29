//! Persist CPU weight layouts, keyed by the verified model manifest and layout ABI.
//! SHA-256 detects incomplete/corrupt entries; the reference atomic publisher prevents
//! readers from observing a partially written entry.
use super::ModelFile;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

pub struct Cache {
    root: PathBuf,
    model: std::sync::Arc<ModelFile>,
    errors: Vec<String>,
    held: Vec<u8>,
    hits: u64,
    misses: u64,
}
impl Cache {
    pub fn new(model: &Path, source: std::sync::Arc<ModelFile>) -> Result<Self, String> {
        Self::new_at(model, source, model)
    }

    /// Select storage separately from read-only model inputs (tests use scratch
    /// storage; the layer supplies its Neural Forge-owned cache directory).
    pub fn new_at(model: &Path, source: std::sync::Arc<ModelFile>, storage: &Path) -> Result<Self, String> {
        let manifest = std::fs::read(model.join("manifest.json")).map_err(|e| e.to_string())?;
        let root = storage.join("transformed-v1").join(crate::kernels::hex(&Sha256::digest(&manifest)));
        Ok(Self { root, model: source, errors: Vec::new(), held: Vec::new(), hits: 0, misses: 0 })
    }
    pub fn check_transforms(&self) -> Result<(), String> {
        if self.errors.is_empty() {
            Ok(())
        } else {
            Err(self.errors.join("\n"))
        }
    }
    fn store(&self, key: &str, bytes: &[u8]) {
        let mut data = Sha256::digest(bytes).to_vec();
        data.extend_from_slice(bytes);
        let path = self.path(key);
        if let Err(why) = std::fs::create_dir_all(&self.root).and_then(|_| neural_forge_model::write_atomic(&path, &data, 0o600)) {
            tracing::warn!(%why,"Neural rendering transformed weight cache write failed");
        }
    }
    #[cfg(test)]
    pub fn counts(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }
    fn path(&self, key: &str) -> PathBuf {
        self.root.join(format!("{}.bin", crate::kernels::hex(&Sha256::digest(key.as_bytes()))))
    }
}
impl Cache {
    pub fn lookup(&mut self, key: &str, size: usize) -> Option<&[u8]> {
        let path = self.path(key);
        let bytes = std::fs::read(&path).ok().filter(|b| b.len() == size + 32 && Sha256::digest(&b[32..]).as_slice() == &b[..32]);
        if let Some(bytes) = bytes {
            self.held = bytes;
            self.hits += 1;
            Some(&self.held[32..])
        } else {
            self.misses += 1;
            let result = super::weight_transform::from_key(&self.model, key).and_then(|bytes| {
                if bytes.len() == size {
                    Ok(bytes)
                } else {
                    Err(format!("weight layout length {} differs from requested {size}", bytes.len()))
                }
            });
            match result {
                Ok(bytes) => {
                    self.store(key, &bytes);
                    self.held = bytes;
                    Some(self.held.as_slice())
                }
                Err(why) => {
                    // Report before accepting the graph build.
                    self.errors.push(why);
                    None
                }
            }
        }
    }
}

impl Drop for Cache {
    fn drop(&mut self) {
        tracing::info!(hits = self.hits, misses = self.misses, "Neural rendering transformed weight cache");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn corrupted_entry_is_rebuilt_and_models_have_distinct_namespaces() {
        let root = std::env::temp_dir().join(format!("neural-weights-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("manifest.json"), br#"{"totals":{"blockCount":31},"stages":[],"tensors":[]}"#).unwrap();
        let model = std::sync::Arc::new(ModelFile::load(&root).unwrap());
        let mut cache = Cache { root: root.clone(), model: model.clone(), errors: Vec::new(), held: Vec::new(), hits: 0, misses: 0 };
        let key = "block0/fp8/layout-v1";
        let bytes = [7u8; 64];
        assert!(cache.lookup(key, bytes.len()).is_none());
        cache.store(key, &bytes);
        assert_eq!(cache.lookup(key, bytes.len()).unwrap(), bytes);
        let path = cache.path(key);
        let mut bad = std::fs::read(&path).unwrap();
        bad[35] ^= 1;
        std::fs::write(&path, bad).unwrap();
        assert!(cache.lookup(key, bytes.len()).is_none());
        cache.store(key, &bytes);
        assert!(cache.lookup(key, bytes.len()).is_some());
        assert!(cache.lookup(key, bytes.len() + 1).is_none());
        std::fs::write(root.join("manifest.json"), b"model A").unwrap();
        let a = Cache::new(&root, model.clone()).unwrap().root.clone();
        std::fs::write(root.join("manifest.json"), b"model B").unwrap();
        let b = Cache::new(&root, model.clone()).unwrap().root.clone();
        assert_ne!(a, b);
        std::fs::remove_dir_all(root).unwrap();
    }
}
