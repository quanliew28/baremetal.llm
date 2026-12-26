//! The apps' files: all in memory, and written through to the platform's
//! storage where it has some. Without storage they last until a restart.

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use storage_api::{validate_path, DirEntry, FileStore, StorageError, StoreInfo};

use crate::storage::StoreHost;

/// Bytes of all files together.
pub const MOST_BYTES: usize = 16 << 20;
const MOST_FILES: usize = 4096;
/// What belongs to the apps; nothing else of the medium is read or written.
/// The launcher's own directory, beside [`app_host::DIRS`].
const OWN: &str = "desk";
const DEPTH: usize = 4;

/// See the module's text. Reads the medium at its first use.
pub struct Kept {
    host: Option<Box<dyn StoreHost>>,
    /// An error stands for a file the medium could not give.
    files: BTreeMap<String, Result<Vec<u8>, StorageError>>,
    dirs: BTreeSet<String>,
    bytes: usize,
    read: bool,
}

impl core::fmt::Debug for Kept {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Kept")
            .field("files", &self.files.len())
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

fn parent(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(dir, _)| dir)
}

fn ours(path: &str) -> Result<(), StorageError> {
    validate_path(path)?;
    let top = path.split('/').next().unwrap_or("");
    match top == OWN || app_host::DIRS.contains(&top) {
        true => Ok(()),
        false => Err(StorageError::BadPath),
    }
}

impl Kept {
    /// `None`: no storage, memory only. The host gives the medium as it is: the
    /// apps' own records are kept twice already.
    pub fn new(host: Option<Box<dyn StoreHost>>) -> Self {
        Self {
            host,
            files: BTreeMap::new(),
            dirs: BTreeSet::new(),
            bytes: 0,
            read: false,
        }
    }

    /// Whether what is written outlives a restart.
    pub fn lasts(&mut self) -> bool {
        self.start();
        self.host.as_ref().is_some_and(|h| !h.is_volatile())
    }

    fn start(&mut self) {
        if core::mem::replace(&mut self.read, true) {
            return;
        }
        let Some(mut host) = self.host.take() else {
            return;
        };
        let mut found: Vec<(String, Result<Vec<u8>, StorageError>)> = Vec::new();
        let there = host.with_store_persist(&mut |store| {
            found.clear();
            let mut todo: Vec<String> = app_host::DIRS
                .iter()
                .chain([&OWN])
                .map(|d| d.to_string())
                .collect();
            let mut bytes = 0;
            while let Some(dir) = todo.pop() {
                let Ok(entries) = store.list(&dir) else {
                    continue;
                };
                self.dirs.insert(dir.clone());
                for entry in entries {
                    let path = format!("{dir}/{}", entry.name);
                    if entry.is_dir {
                        if path.matches('/').count() < DEPTH {
                            todo.push(path);
                        }
                    } else if found.len() < MOST_FILES {
                        let fits = entry.size <= (MOST_BYTES - bytes) as u64;
                        let data = match fits {
                            true => store.read_all(&path),
                            false => Err(StorageError::QuotaExceeded),
                        };
                        bytes = (bytes + data.as_ref().map_or(0, Vec::len)).min(MOST_BYTES);
                        found.push((path, data));
                    }
                }
            }
        });
        for (path, data) in found {
            self.bytes += data.as_ref().map_or(0, Vec::len);
            self.files.insert(path, data);
        }
        if there {
            self.host = Some(host);
        }
    }

    /// Does `f` on the medium, if there is one.
    fn behind(
        &mut self,
        f: &mut dyn FnMut(&mut dyn FileStore) -> Result<(), StorageError>,
    ) -> Result<(), StorageError> {
        let Some(host) = &mut self.host else {
            return Ok(());
        };
        let mut done = Err(StorageError::Device("the storage is gone"));
        host.with_store_persist(&mut |store| done = f(store));
        done
    }

    fn file(&mut self, path: &str) -> Result<&Vec<u8>, StorageError> {
        ours(path)?;
        self.start();
        match self.files.get(path) {
            Some(Ok(data)) => Ok(data),
            Some(Err(why)) => Err(why.clone()),
            None => Err(StorageError::NotFound),
        }
    }
}

impl FileStore for Kept {
    fn info(&mut self) -> StoreInfo {
        self.start();
        StoreInfo {
            total_bytes: Some(MOST_BYTES as u64),
            free_bytes: Some(MOST_BYTES.saturating_sub(self.bytes) as u64),
            read_only: false,
        }
    }

    fn list(&mut self, dir: &str) -> Result<Vec<DirEntry>, StorageError> {
        self.start();
        if !dir.is_empty() {
            ours(dir)?;
            if !self.dirs.contains(dir) {
                return Err(StorageError::NotFound);
            }
        }
        let name = |path: &str| path.rsplit('/').next().unwrap_or(path).to_string();
        let files = self.files.iter().filter(|(path, _)| parent(path) == dir);
        let mut out: Vec<DirEntry> = files
            .map(|(path, data)| DirEntry {
                name: name(path),
                size: data.as_ref().map_or(0, Vec::len) as u64,
                is_dir: false,
            })
            .collect();
        let dirs = self.dirs.iter().filter(|d| parent(d) == dir);
        out.extend(dirs.map(|path| DirEntry {
            name: name(path),
            size: 0,
            is_dir: true,
        }));
        Ok(out)
    }

    fn size(&mut self, path: &str) -> Result<u64, StorageError> {
        self.file(path).map(|data| data.len() as u64)
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        let data = self.file(path)?;
        let from = usize::try_from(offset).unwrap_or(usize::MAX);
        let left = data.get(from..).unwrap_or(&[]);
        let n = left.len().min(buf.len());
        if let (Some(to), Some(from)) = (buf.get_mut(..n), left.get(..n)) {
            to.copy_from_slice(from);
        }
        Ok(n)
    }

    /// The medium first: what it refused is not in memory either.
    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), StorageError> {
        ours(path)?;
        self.start();
        if !self.dirs.contains(parent(path)) {
            return Err(StorageError::NotFound);
        }
        let old = self.files.get(path).map(|f| f.as_ref().map_or(0, Vec::len));
        let bytes = self.bytes - old.unwrap_or(0) + data.len();
        if bytes > MOST_BYTES || (old.is_none() && self.files.len() >= MOST_FILES) {
            return Err(StorageError::QuotaExceeded);
        }
        let mut copy = Vec::new();
        copy.try_reserve_exact(data.len())
            .map_err(|_| StorageError::QuotaExceeded)?;
        copy.extend_from_slice(data);
        self.behind(&mut |store| store.write_atomic(path, data))?;
        self.files.insert(path.to_string(), Ok(copy));
        self.bytes = bytes;
        Ok(())
    }

    fn remove(&mut self, path: &str) -> Result<(), StorageError> {
        ours(path)?;
        self.start();
        if !self.files.contains_key(path) {
            return Err(StorageError::NotFound);
        }
        match self.behind(&mut |store| store.remove(path)) {
            Ok(()) | Err(StorageError::NotFound) => {}
            Err(why) => return Err(why),
        }
        if let Some(Ok(data)) = self.files.remove(path) {
            self.bytes -= data.len();
        }
        Ok(())
    }

    fn create_dir_all(&mut self, dir: &str) -> Result<(), StorageError> {
        ours(dir)?;
        self.start();
        if self.dirs.contains(dir) {
            return Ok(());
        }
        self.behind(&mut |store| store.create_dir_all(dir))?;
        for (end, _) in dir.match_indices('/') {
            self.dirs.insert(dir.get(..end).unwrap_or(dir).to_string());
        }
        self.dirs.insert(dir.to_string());
        Ok(())
    }
}
