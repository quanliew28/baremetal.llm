//! The files being written, for both kinds of volume.

use crate::sha256::Sha256;
use crate::{FileError, Progress, WriteId};
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, Ordering};

/// One counter for every volume and every mount: a client that goes on with a
/// write from before the USB disk was away must not find another's under its
/// number.
static LAST: AtomicU32 = AtomicU32::new(0);

/// Starts the count elsewhere; see [`crate::start_versions_at`].
pub(crate) fn start_at(seed: u32) {
    LAST.store(seed, Ordering::Relaxed);
}

pub(crate) struct Open<T> {
    pub id: WriteId,
    pub path: String,
    pub size: Option<u64>,
    pub written: u64,
    pub hash: Sha256,
    /// Whose it is, once somebody said so, and how often they have since.
    holder: Option<u64>,
    holds: u64,
    /// What [`Table::expired`] saw last: the length and the holds then, and
    /// when either changed.
    seen: Option<(u64, u64, u64)>,
    pub data: T,
}

pub(crate) struct Table<T> {
    pub list: Vec<Open<T>>,
}

impl<T> Table<T> {
    pub fn new() -> Self {
        Self { list: Vec::new() }
    }

    pub fn add(&mut self, path: &str, size: Option<u64>, data: T) -> Result<WriteId, FileError> {
        let path = crate::ram::try_string(path)?;
        self.list.try_reserve(1).map_err(|_| FileError::Full)?;
        // An id in use is skipped, should the counter ever go round.
        let id = loop {
            // The highest bit tells the USB disk's from the memory's.
            let next = LAST.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
            let id = WriteId(next & (u32::MAX >> 1));
            if self.index(id).is_none() {
                break id;
            }
        };
        self.list.push(Open {
            id,
            path,
            size,
            written: 0,
            hash: Sha256::new(),
            holder: None,
            holds: 0,
            seen: None,
            data,
        });
        Ok(id)
    }

    pub fn index(&self, id: WriteId) -> Option<usize> {
        self.list.iter().position(|w| w.id == id)
    }

    pub fn get(&self, id: WriteId) -> Result<usize, FileError> {
        self.index(id).ok_or(FileError::NotFound)
    }

    /// [`crate::Volume::hold`].
    pub fn hold(&mut self, id: WriteId, holder: u64) -> Result<(), FileError> {
        let at = self.get(id)?;
        let write = &mut self.list[at];
        if write.holder.is_some_and(|h| h != holder) {
            return Err(FileError::Busy);
        }
        write.holder = Some(holder);
        write.holds = write.holds.wrapping_add(1);
        Ok(())
    }

    /// The write, if `holder` holds it.
    pub fn held(&self, id: WriteId, holder: u64) -> Result<&Open<T>, FileError> {
        let write = &self.list[self.get(id)?];
        if write.holder != Some(holder) {
            return Err(FileError::Busy);
        }
        Ok(write)
    }

    /// Whether `data` of length `len` at `offset` is the next piece.
    pub fn check_piece(&self, at: usize, offset: u64, len: usize) -> Result<(), FileError> {
        let write = &self.list[at];
        let end = offset.checked_add(len as u64);
        if offset != write.written || end.is_none_or(|end| write.size.is_some_and(|s| end > s)) {
            return Err(FileError::BadOffset);
        }
        Ok(())
    }

    /// Whether the write may be committed: it is whole, and it is what the
    /// sender hashed. `Err(Digest)` means the caller drops it.
    pub fn check_commit(&self, at: usize, sha256: Option<&[u8; 32]>) -> Result<(), FileError> {
        let write = &self.list[at];
        if write.size.is_some_and(|size| size != write.written) {
            return Err(FileError::BadOffset);
        }
        if sha256.is_some_and(|want| write.hash.clone().finish() != *want) {
            return Err(FileError::Digest);
        }
        Ok(())
    }

    pub fn progress(&self, id: WriteId) -> Result<Progress, FileError> {
        let write = &self.list[self.get(id)?];
        Ok(progress_of(write))
    }

    pub fn all(&self) -> Vec<Progress> {
        self.list.iter().map(progress_of).collect()
    }

    /// Takes out the writes that for `idle_ms` neither grew nor were held
    /// again. A write counts
    /// from the first call that sees it, so calls should be much more frequent
    /// than `idle_ms`.
    pub fn expired(&mut self, now_ms: u64, idle_ms: u64) -> Vec<Open<T>> {
        let mut gone = Vec::new();
        let mut at = 0;
        while at < self.list.len() {
            let write = &mut self.list[at];
            match write.seen {
                Some((written, holds, since))
                    if written == write.written && holds == write.holds =>
                {
                    if now_ms.saturating_sub(since) >= idle_ms {
                        gone.push(self.list.remove(at));
                        continue;
                    }
                }
                _ => write.seen = Some((write.written, write.holds, now_ms)),
            }
            at += 1;
        }
        gone
    }

    /// Whether a write is at `path` or below it, by the volume's idea of when
    /// two names are one.
    pub fn under(&self, path: &str, same: impl Fn(&str, &str) -> bool) -> bool {
        self.list.iter().any(|w| {
            let mut parts = w.path.split('/');
            path.is_empty()
                || path
                    .split('/')
                    .all(|name| parts.next().is_some_and(|part| same(part, name)))
        })
    }
}

fn progress_of<T>(write: &Open<T>) -> Progress {
    Progress {
        id: write.id,
        path: write.path.clone(),
        written: write.written,
        size: write.size,
    }
}
