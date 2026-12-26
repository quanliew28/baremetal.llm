//! Saves that survive a cut without trusting the medium's atomicity.
//!
//! [`SlotStore`] keeps each file as two copies, `name.g0` and `name.g1`, each
//! with a generation number and a checksum. A save overwrites the older copy,
//! so the last good one is never touched; a load takes the newest copy whose
//! checksum holds. A file saved before this existed is read as it is, and
//! becomes a pair at its next save.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use storage_api::{validate_path, DirEntry, FileStore, IoStats, StorageError, StoreInfo};

use crate::codec::{crc32, MAX_FILE_BYTES};

const MAGIC: [u8; 4] = *b"BMLS";
/// Magic, generation (u64), length (u32), CRC-32 of all of it but itself.
const HEADER: usize = 20;
const SUFFIXES: [&str; 2] = [".g0", ".g1"];

struct Copy {
    slot: usize,
    generation: u64,
    data: Vec<u8>,
}

struct Found {
    newest: Option<Copy>,
    present: [bool; 2],
    /// The file under its own name, from before.
    plain: bool,
}

/// A [`FileStore`] whose `write_atomic` keeps the previous generation until
/// the new one is complete. For records of at most 1 MiB, as persisted here.
pub struct SlotStore<'a> {
    inner: &'a mut dyn FileStore,
    /// The last file read, so that reading it in pieces checks it once.
    held: Option<(String, Vec<u8>)>,
}

impl core::fmt::Debug for SlotStore<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("SlotStore")
    }
}

fn checksum(generation: u64, data: &[u8]) -> Result<u32, StorageError> {
    let mut all = Vec::new();
    all.try_reserve_exact(12 + data.len())
        .map_err(|_| StorageError::QuotaExceeded)?;
    all.extend_from_slice(&generation.to_le_bytes());
    all.extend_from_slice(&(data.len() as u32).to_le_bytes());
    all.extend_from_slice(data);
    Ok(crc32(&all))
}

fn check_name(path: &str) -> Result<(), StorageError> {
    validate_path(path)?;
    if SUFFIXES.iter().any(|s| path.ends_with(s)) {
        return Err(StorageError::BadPath);
    }
    Ok(())
}

fn missing<T>(result: Result<T, StorageError>) -> Result<Option<T>, StorageError> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(StorageError::NotFound) => Ok(None),
        Err(error) => Err(error),
    }
}

impl<'a> SlotStore<'a> {
    pub fn new(inner: &'a mut dyn FileStore) -> Self {
        Self { inner, held: None }
    }

    /// The copy at `path`, or `None` if it is not whole.
    fn copy(&mut self, path: &str, size: u64) -> Result<Option<(u64, Vec<u8>)>, StorageError> {
        if size < HEADER as u64 || size > (HEADER + MAX_FILE_BYTES) as u64 {
            return Ok(None);
        }
        let mut all = self.inner.read_all(path)?;
        if all.len() < HEADER || all[..4] != MAGIC {
            return Ok(None);
        }
        let mut word = [0; 8];
        word.copy_from_slice(&all[4..12]);
        let generation = u64::from_le_bytes(word);
        let length = u32::from_le_bytes([all[12], all[13], all[14], all[15]]) as usize;
        let stored = u32::from_le_bytes([all[16], all[17], all[18], all[19]]);
        if length != all.len() - HEADER || checksum(generation, &all[HEADER..])? != stored {
            return Ok(None);
        }
        all.drain(..HEADER);
        Ok(Some((generation, all)))
    }

    fn find(&mut self, path: &str) -> Result<Found, StorageError> {
        check_name(path)?;
        let mut found = Found {
            newest: None,
            present: [false; 2],
            plain: false,
        };
        for (slot, suffix) in SUFFIXES.iter().enumerate() {
            let name = format!("{path}{suffix}");
            let Some(size) = missing(self.inner.size(&name))? else {
                continue;
            };
            found.present[slot] = true;
            if let Some((generation, data)) = self.copy(&name, size)? {
                if found
                    .newest
                    .as_ref()
                    .is_none_or(|n| generation > n.generation)
                {
                    found.newest = Some(Copy {
                        slot,
                        generation,
                        data,
                    });
                }
            }
        }
        found.plain = missing(self.inner.size(path))?.is_some();
        Ok(found)
    }

    /// None delegates plain files to the bounded reader.
    fn resolve(&mut self, path: &str) -> Result<Option<&[u8]>, StorageError> {
        // Unframed files can be models. Never cache the entire file for a range read.
        if self.held.as_ref().is_none_or(|(p, _)| p != path) {
            let found = self.find(path)?;
            match found.newest {
                Some(copy) => self.held = Some((path.to_string(), copy.data)),
                None if found.plain => return Ok(None),
                None if found.present != [true, true] => return Err(StorageError::NotFound),
                None => return Err(StorageError::Corrupt("both copies are damaged")),
            }
        }
        Ok(self.held.as_ref().map(|(_, data)| data.as_slice()))
    }
}

impl FileStore for SlotStore<'_> {
    fn info(&mut self) -> StoreInfo {
        self.inner.info()
    }

    fn list(&mut self, dir: &str) -> Result<Vec<DirEntry>, StorageError> {
        self.held = None;
        let mut names = BTreeMap::new();
        for entry in self.inner.list(dir)? {
            let base = SUFFIXES
                .iter()
                .find_map(|s| entry.name.strip_suffix(s))
                .filter(|_| !entry.is_dir)
                .map(ToString::to_string);
            names.insert(
                base.unwrap_or_else(|| entry.name.clone()),
                (entry.is_dir, entry.size),
            );
        }
        let mut out = Vec::new();
        for (name, (is_dir, physical)) in names {
            let size = if is_dir {
                0
            } else {
                let path = if dir.is_empty() {
                    name.clone()
                } else {
                    format!("{dir}/{name}")
                };
                match self.size(&path) {
                    Ok(size) => size,
                    // Nothing was ever committed under this name.
                    Err(StorageError::NotFound) => continue,
                    // Listed, so that whoever reads it learns of the damage.
                    Err(StorageError::Corrupt(_) | StorageError::BadPath) => physical,
                    Err(error) => return Err(error),
                }
            };
            out.push(DirEntry { name, size, is_dir });
        }
        Ok(out)
    }

    fn size(&mut self, path: &str) -> Result<u64, StorageError> {
        // Always a fresh look: a reader asks for the size first.
        self.held = None;
        match self.resolve(path)? {
            Some(data) => Ok(data.len() as u64),
            None => self.inner.size(path),
        }
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        let Some(data) = self.resolve(path)? else {
            return self.inner.read_at(path, offset, buf);
        };
        let start = offset.min(data.len() as u64) as usize;
        let n = buf.len().min(data.len() - start);
        buf[..n].copy_from_slice(&data[start..start + n]);
        Ok(n)
    }

    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), StorageError> {
        if data.len() > MAX_FILE_BYTES {
            return Err(StorageError::QuotaExceeded);
        }
        self.held = None;
        let found = self.find(path)?;
        let (slot, generation) = match &found.newest {
            Some(copy) => (
                1 - copy.slot,
                copy.generation
                    .checked_add(1)
                    .ok_or(StorageError::Corrupt("generation overflow"))?,
            ),
            None => (0, 1),
        };
        let mut framed = Vec::new();
        framed
            .try_reserve_exact(HEADER + data.len())
            .map_err(|_| StorageError::QuotaExceeded)?;
        framed.extend_from_slice(&MAGIC);
        framed.extend_from_slice(&generation.to_le_bytes());
        framed.extend_from_slice(&(data.len() as u32).to_le_bytes());
        framed.extend_from_slice(&checksum(generation, data)?.to_le_bytes());
        framed.extend_from_slice(data);
        self.inner
            .write_atomic(&format!("{path}{}", SUFFIXES[slot]), &framed)?;
        if found.plain {
            self.inner.remove(path)?;
        }
        Ok(())
    }

    fn remove(&mut self, path: &str) -> Result<(), StorageError> {
        self.held = None;
        let found = self.find(path)?;
        if !found.plain && found.present == [false, false] {
            return Err(StorageError::NotFound);
        }
        // Oldest first, so that a cut never brings an older version back.
        if found.plain {
            self.inner.remove(path)?;
        }
        let current = found.newest.map_or(0, |copy| copy.slot);
        for slot in [1 - current, current] {
            if found.present[slot] {
                self.inner.remove(&format!("{path}{}", SUFFIXES[slot]))?;
            }
        }
        Ok(())
    }

    fn create_dir_all(&mut self, dir: &str) -> Result<(), StorageError> {
        self.inner.create_dir_all(dir)
    }

    fn io_stats(&self) -> Option<IoStats> {
        self.inner.io_stats()
    }

    fn refresh(&mut self) -> Result<(), StorageError> {
        self.held = None;
        self.inner.refresh()
    }
}
