// Copied from Neural Forge supervisor paths.rs; only atomic publication is used here.
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::Path;
pub fn write_atomic(path: &Path, content: &[u8], mode: u32) -> std::io::Result<()> {
    let resolved;
    let path = if path.is_symlink() {
        resolved = std::fs::canonicalize(path)?;
        resolved.as_path()
    } else {
        path
    };
    let parent = path.parent().ok_or_else(|| std::io::Error::other(format!("{} has no parent directory", path.display())))?;
    std::fs::create_dir_all(parent)?;
    let mut attempt = 0u32;
    let (staged, mut file) = loop {
        let candidate = parent.join(format!(".neural-forge-{}-{attempt}.tmp", std::process::id()));
        match std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&candidate) {
            Ok(file) => break (candidate, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < 1000 => attempt += 1,
            Err(e) => return Err(e),
        }
    };
    // Every step after the staged file exists removes it again on failure.
    let result = file
        .write_all(content)
        .and_then(|()| file.sync_all())
        .and_then(|()| std::fs::set_permissions(&staged, std::fs::Permissions::from_mode(mode)))
        .and_then(|()| std::fs::rename(&staged, path));
    if result.is_err() {
        let _ = std::fs::remove_file(&staged);
    }
    result?;
    std::fs::File::open(parent)?.sync_all()
}

#[cfg(test)]
pub(crate) mod tests {
    /// A fresh directory under the system temp dir, removed when dropped: also when the test using
    /// it fails, which a `remove_dir_all` at the end of the test never reaches.
    pub(crate) struct ScratchDir(std::path::PathBuf);

    impl ScratchDir {
        pub(crate) fn new(tag: &str) -> Self {
            static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("neural-forge-{tag}-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl std::ops::Deref for ScratchDir {
        type Target = std::path::Path;
        fn deref(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl AsRef<std::path::Path> for ScratchDir {
        fn as_ref(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_scratch_dir_is_removed_when_its_test_fails() {
        let path = std::sync::Mutex::new(std::path::PathBuf::new());
        let failed = std::panic::catch_unwind(|| {
            let dir = ScratchDir::new("scratch-guard");
            std::fs::write(dir.join("f"), "x").unwrap();
            *path.lock().unwrap() = dir.to_path_buf();
            panic!("the test fails");
        });
        assert!(failed.is_err());
        let path = path.into_inner().unwrap();
        assert!(!path.as_os_str().is_empty() && !path.exists(), "{} was left behind", path.display());
    }

    #[test]
    fn write_atomic_leaves_no_staging_file_when_the_rename_fails() {
        let dir = std::env::temp_dir().join(format!("neural-forge-write-atomic-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // A non-empty directory where the file goes: staging succeeds, the rename fails.
        std::fs::create_dir_all(dir.join("target/inside")).unwrap();
        assert!(super::write_atomic(&dir.join("target"), b"content", 0o644).is_err());
        let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name()).collect();
        names.sort();
        assert_eq!(names, ["target"], "the staging file must be removed");

        super::write_atomic(&dir.join("file"), b"content", 0o644).unwrap();
        assert_eq!(std::fs::read(dir.join("file")).unwrap(), b"content");
        // A symlink is written through: it stays a link, and its target changes.
        std::os::unix::fs::symlink(dir.join("file"), dir.join("link")).unwrap();
        super::write_atomic(&dir.join("link"), b"new", 0o644).unwrap();
        assert!(dir.join("link").is_symlink());
        assert_eq!(std::fs::read(dir.join("file")).unwrap(), b"new");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
