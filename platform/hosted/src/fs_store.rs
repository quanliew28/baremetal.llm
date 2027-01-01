//! `std::fs` implementation of the frozen [`storage_api::FileStore`] contract
//! for host CLI inspection and tests. Paths are validated before any filesystem
//! access, so components cannot escape the configured root.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::disk_io::bypass_cache;
use storage_api::{validate_path, DirEntry, FileStore, StorageError, StoreInfo};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Directory-backed [`FileStore`]. `write_atomic` writes a unique temporary
/// file in the destination directory, flushes it, renames it over the target
/// and flushes the parent directory.
#[derive(Clone, Debug)]
pub struct FsFileStore {
    root: PathBuf,
    uncached: bool,
}

impl FsFileStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            uncached: false,
        }
    }

    /// Asks the system to keep these files out of its file cache, so reads come
    /// from the disk. macOS only; elsewhere reads and writes fail.
    #[must_use]
    pub fn uncached(mut self) -> Self {
        self.uncached = true;
        self
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn resolve(&self, path: &str) -> Result<PathBuf, StorageError> {
        validate_path(path)?;
        Ok(self.root.join(path))
    }
}

fn map_io(error: std::io::Error) -> StorageError {
    match error.kind() {
        std::io::ErrorKind::NotFound => StorageError::NotFound,
        std::io::ErrorKind::PermissionDenied => StorageError::ReadOnly,
        std::io::ErrorKind::InvalidInput => StorageError::BadPath,
        _ => match error.raw_os_error() {
            // ENOSPC (Linux/macOS), EDQUOT (Linux/macOS).
            Some(28) | Some(69) => StorageError::QuotaExceeded,
            _ => StorageError::Device("host filesystem error"),
        },
    }
}

impl FileStore for FsFileStore {
    fn info(&mut self) -> StoreInfo {
        let read_only = fs::metadata(&self.root)
            .map(|meta| meta.permissions().readonly())
            .unwrap_or(false);
        StoreInfo {
            total_bytes: None,
            free_bytes: None,
            read_only,
        }
    }

    fn list(&mut self, dir: &str) -> Result<Vec<DirEntry>, StorageError> {
        let path = if dir.is_empty() {
            self.root.clone()
        } else {
            self.resolve(dir)?
        };
        let listing = fs::read_dir(&path).map_err(map_io)?;
        let mut entries = Vec::new();
        for entry in listing {
            let entry = entry.map_err(map_io)?;
            let meta = entry.metadata().map_err(map_io)?;
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| StorageError::BadPath)?;
            entries.push(DirEntry {
                name,
                size: if meta.is_dir() { 0 } else { meta.len() },
                is_dir: meta.is_dir(),
            });
        }
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(entries)
    }

    fn size(&mut self, path: &str) -> Result<u64, StorageError> {
        let path = self.resolve(path)?;
        let meta = fs::metadata(&path).map_err(map_io)?;
        if meta.is_dir() {
            return Err(StorageError::BadPath);
        }
        Ok(meta.len())
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        let path = self.resolve(path)?;
        let mut file = File::open(&path).map_err(map_io)?;
        if self.uncached {
            bypass_cache(&file).map_err(map_io)?;
        }
        file.seek(SeekFrom::Start(offset)).map_err(map_io)?;
        file.read(buf).map_err(map_io)
    }

    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), StorageError> {
        let dest = self.resolve(path)?;
        let parent = dest.parent().ok_or(StorageError::BadPath)?.to_path_buf();
        fs::create_dir_all(&parent).map_err(map_io)?;
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(".tmp-{}-{seq}", std::process::id()));
        let uncached = self.uncached;
        let write_result = (|| -> std::io::Result<()> {
            let mut file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
            if uncached {
                bypass_cache(&file)?;
            }
            file.write_all(data)?;
            file.sync_all()?;
            drop(file);
            fs::rename(&tmp, &dest)?;
            if let Ok(dir) = File::open(&parent) {
                let _ = dir.sync_all();
            }
            Ok(())
        })();
        if let Err(error) = write_result {
            let _ = fs::remove_file(&tmp);
            return Err(map_io(error));
        }
        Ok(())
    }

    fn remove(&mut self, path: &str) -> Result<(), StorageError> {
        let path = self.resolve(path)?;
        fs::remove_file(&path).map_err(map_io)
    }

    fn create_dir_all(&mut self, dir: &str) -> Result<(), StorageError> {
        let path = self.resolve(dir)?;
        fs::create_dir_all(&path).map_err(map_io)
    }
}
