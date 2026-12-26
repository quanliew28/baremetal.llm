//! A model's bytes taken into memory and hashed a piece at a time, so that the
//! caller's loop goes on between pieces and may give the load up. Dropping
//! [`Copying`] or [`Hashing`] releases everything it took.

use alloc::string::String;
use alloc::vec::Vec;

use model_format::Limits;
use storage_api::FileStore;

use crate::identity::{split_fingerprint, ModelIdentity};
use crate::integrity::Integrity;
use crate::load::{LoadedModel, LoadedShards, MemoryBudget};
use crate::shared::sidecar;
use crate::{InspectLimits, ModelError, ALIGN};
use benchmark::sha256::{hex, Sha256};

/// The most read or hashed between two looks at whether to go on.
pub const PIECE: usize = 64 * 1024;

fn integrity(expected: Option<String>, hash: Sha256) -> Result<Integrity, ModelError> {
    let actual = hex(&hash.finalize());
    match expected {
        None => Ok(Integrity::Unverified { sha256: actual }),
        Some(e) if e == actual => Ok(Integrity::Verified { sha256: actual }),
        Some(expected) => Err(ModelError::ChecksumMismatch { expected, actual }),
    }
}

/// The identity of files of these sizes and checks, and the weakest check.
pub fn identity(
    sizes: &[u64],
    all: &[Integrity],
) -> Result<(ModelIdentity, Integrity), ModelError> {
    let weakest = all
        .iter()
        .find(|i| matches!(i, Integrity::Mismatch { .. }))
        .or_else(|| {
            all.iter()
                .find(|i| matches!(i, Integrity::Unverified { .. }))
        })
        .or(all.first())
        .ok_or(ModelError::Split("no_shards"))?;
    let identity = match all {
        [one] => ModelIdentity::Single {
            sha256: one.sha256().into(),
        },
        _ => {
            let triples: Vec<(u32, u64, &str)> = sizes
                .iter()
                .zip(all)
                .zip(1..)
                .map(|((&size, i), n)| (n, size, i.sha256()))
                .collect();
            ModelIdentity::Split {
                fingerprint: split_fingerprint(&triples)?,
                shards: all.len(),
            }
        }
    };
    Ok((identity, weakest.clone()))
}

/// What [`Copying`] ends with.
#[derive(Debug)]
pub struct Copied {
    pub shards: LoadedShards,
    pub identity: ModelIdentity,
    pub integrity: Integrity,
}

struct Part {
    path: String,
    size: u64,
    expected: Option<String>,
    /// Room for the whole file is reserved at the start and filled as read.
    buf: Vec<u8>,
    off: usize,
}

/// The files of a model on their way into memory.
pub struct Copying {
    parts: Vec<Part>,
    done: Vec<Integrity>,
    hash: Sha256,
    at: u64,
}

impl core::fmt::Debug for Copying {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (done, total) = self.progress();
        write!(f, "Copying({done}/{total})")
    }
}

impl Copying {
    /// Checks the sidecars, the split headers and the budget, and reserves the
    /// room for every file. No file content is read yet.
    pub fn new(
        store: &mut dyn FileStore,
        paths: &[String],
        budget: MemoryBudget,
    ) -> Result<Self, ModelError> {
        if paths.is_empty() {
            return Err(ModelError::Split("no_shards"));
        }
        if paths.len() > 1 {
            crate::split::validate_split_headers(store, paths, &InspectLimits::default())?;
        }
        let mut parts = Vec::new();
        parts
            .try_reserve_exact(paths.len())
            .map_err(|_| crate::alloc_failed::<Part>(paths.len()))?;
        let mut needed = 0u64;
        for path in paths {
            let size = store.size(path)?;
            needed = needed.saturating_add(size).saturating_add(ALIGN as u64 - 1);
            parts.push(Part {
                path: path.clone(),
                size,
                expected: sidecar(store, path)?,
                buf: Vec::new(),
                off: 0,
            });
        }
        if needed > budget.usable() {
            return Err(ModelError::OutOfBudget {
                needed,
                available: budget.available,
                reserve: budget.reserve,
            });
        }
        for part in &mut parts {
            let needed = part.size.saturating_add(ALIGN as u64 - 1);
            let total = usize::try_from(needed).map_err(|_| ModelError::AllocFailed { needed })?;
            part.buf
                .try_reserve_exact(total)
                .map_err(|_| ModelError::AllocFailed { needed })?;
            // The buffer never grows past the reservation, so it stays put.
            part.off = part.buf.as_ptr().align_offset(ALIGN);
            part.buf.resize(part.off, 0);
        }
        Ok(Self {
            parts,
            done: Vec::new(),
            hash: Sha256::new(),
            at: 0,
        })
    }

    /// Bytes read, and all there are.
    pub fn progress(&self) -> (u64, u64) {
        let total = self.parts.iter().map(|p| p.size).sum();
        let before = self.parts.iter().take(self.done.len());
        (before.map(|p| p.size).sum::<u64>() + self.at, total)
    }

    /// Reads at most [`PIECE`] bytes. True when all is in memory and checked.
    pub fn step(&mut self, store: &mut dyn FileStore) -> Result<bool, ModelError> {
        let Some(part) = self.parts.get_mut(self.done.len()) else {
            return Ok(true);
        };
        let n = (part.size - self.at).min(PIECE as u64) as usize;
        if n > 0 {
            let old = part.buf.len();
            part.buf.resize(old + n, 0);
            let mut source = crate::reader::FileRead {
                store,
                path: &part.path,
            };
            crate::reader::read_exact_at(&mut source, self.at, &mut part.buf[old..])?;
            self.hash.update(&part.buf[old..]);
            self.at += n as u64;
        }
        if self.at == part.size {
            let hash = core::mem::replace(&mut self.hash, Sha256::new());
            self.done.push(integrity(part.expected.take(), hash)?);
            self.at = 0;
        }
        Ok(self.done.len() == self.parts.len())
    }

    /// The loaded files, once [`Self::step`] has said all is in.
    pub fn finish(self) -> Result<Copied, ModelError> {
        if self.done.len() != self.parts.len() {
            return Err(ModelError::Truncated);
        }
        let sizes: Vec<u64> = self.parts.iter().map(|p| p.size).collect();
        let (identity, integrity) = identity(&sizes, &self.done)?;
        let mut shards = Vec::new();
        shards
            .try_reserve_exact(self.parts.len())
            .map_err(|_| crate::alloc_failed::<LoadedModel>(self.parts.len()))?;
        for part in self.parts {
            shards.push(LoadedModel::from_parts(
                part.buf,
                part.off,
                part.size as usize,
            ));
        }
        let shards = LoadedShards::from_models(shards);
        if shards.len() > 1 {
            shards.parse_gguf(&Limits::default())?;
        }
        Ok(Copied {
            shards,
            identity,
            integrity,
        })
    }
}

/// The hashing alone, for files that are used where they lie.
pub struct Hashing {
    expected: Vec<Option<String>>,
    done: Vec<Integrity>,
    hash: Sha256,
    at: usize,
}

impl core::fmt::Debug for Hashing {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Hashing({}/{})", self.done.len(), self.expected.len())
    }
}

impl Hashing {
    pub fn new(store: &mut dyn FileStore, paths: &[String]) -> Result<Self, ModelError> {
        let mut expected = Vec::new();
        expected
            .try_reserve_exact(paths.len())
            .map_err(|_| crate::alloc_failed::<Option<String>>(paths.len()))?;
        for path in paths {
            expected.push(sidecar(store, path)?);
        }
        Ok(Self {
            expected,
            done: Vec::new(),
            hash: Sha256::new(),
            at: 0,
        })
    }

    pub fn done_bytes(&self, files: &[&[u8]]) -> u64 {
        let before = files.iter().take(self.done.len());
        before.map(|f| f.len() as u64).sum::<u64>() + self.at as u64
    }

    /// Hashes at most [`PIECE`] bytes of `files`, the same ones every call.
    /// The result when there is nothing left.
    pub fn step(
        &mut self,
        files: &[&[u8]],
    ) -> Result<Option<(ModelIdentity, Integrity)>, ModelError> {
        if files.len() != self.expected.len() {
            return Err(ModelError::Split("no_shards"));
        }
        if let Some(file) = files.get(self.done.len()) {
            let n = (file.len() - self.at).min(PIECE);
            self.hash.update(&file[self.at..self.at + n]);
            self.at += n;
            if self.at == file.len() {
                let hash = core::mem::replace(&mut self.hash, Sha256::new());
                let expected = self.expected[self.done.len()].take();
                self.done.push(integrity(expected, hash)?);
                self.at = 0;
            }
        }
        if self.done.len() < files.len() {
            return Ok(None);
        }
        let sizes: Vec<u64> = files.iter().map(|f| f.len() as u64).collect();
        identity(&sizes, &self.done).map(Some)
    }
}
