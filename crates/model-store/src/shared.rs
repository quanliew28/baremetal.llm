//! Models among the files a computer shared: what is there, whether it can
//! run, and how to load it. See `docs/usb-files/MODELS.md`.
//!
//! The disk's catalogue takes only the names a `FileStore` path may have;
//! these are whatever a person dragged over, so they are found and read
//! through [`Volume`], which checks them itself.

use crate::identity::ModelIdentity;
use crate::inspect::{inspect_file, InspectLimits, ModelInfo};
use crate::integrity::{verify_bytes, Integrity};
use crate::load::{load_file, load_split_file, LoadedShards, MemoryBudget, ALIGN};
use crate::split::{inspect_split_file, validate_split_headers};
use crate::{alloc_failed, ModelError};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use benchmark::sha256::{hex, Sha256};
use file_share::{FileError, Volume};
use model_format::parse_shard_file_name;
use storage_api::{DirEntry, FileStore, StorageError, StoreInfo};

/// The most directories below the root that are looked into.
pub const SCAN_DEPTH: usize = 8;
/// The most models listed.
pub const SCAN_MODELS: usize = 64;
/// The most entries looked at, so that a full disk cannot stall the screen.
pub const SCAN_ENTRIES: usize = 2048;
const PAGE: usize = 512;

/// A [`Volume`] as the read-only [`FileStore`] the loader takes.
pub struct VolumeStore<'a>(pub &'a mut dyn Volume);

impl core::fmt::Debug for VolumeStore<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("VolumeStore")
    }
}

fn storage_error(error: FileError) -> StorageError {
    match error {
        FileError::NotFound | FileError::NoParent => StorageError::NotFound,
        FileError::BadPath | FileError::WrongKind => StorageError::BadPath,
        FileError::Busy => StorageError::Device("the files are in use"),
        FileError::Corrupt => StorageError::Corrupt("the filesystem is damaged"),
        _ => StorageError::Device("the file could not be read"),
    }
}

impl FileStore for VolumeStore<'_> {
    fn info(&mut self) -> StoreInfo {
        StoreInfo {
            total_bytes: None,
            free_bytes: None,
            read_only: true,
        }
    }

    fn list(&mut self, dir: &str) -> Result<Vec<DirEntry>, StorageError> {
        let mut out: Vec<DirEntry> = Vec::new();
        let mut after: Option<String> = None;
        while out.len() < SCAN_ENTRIES {
            let page = self
                .0
                .list(dir, after.as_deref(), PAGE)
                .map_err(storage_error)?;
            after = page.last().map(|e| e.name.clone());
            let full = page.len() == PAGE;
            out.try_reserve(page.len())
                .map_err(|_| StorageError::QuotaExceeded)?;
            out.extend(page.into_iter().map(|e| DirEntry {
                name: e.name,
                size: e.size,
                is_dir: e.directory,
            }));
            if !full {
                break;
            }
        }
        Ok(out)
    }

    fn size(&mut self, path: &str) -> Result<u64, StorageError> {
        let entry = self.0.stat(path).map_err(storage_error)?;
        match entry.directory {
            true => Err(StorageError::NotFound),
            false => Ok(entry.size),
        }
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        self.0.read_at(path, offset, buf).map_err(storage_error)
    }

    fn write_atomic(&mut self, _: &str, _: &[u8]) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }

    fn remove(&mut self, _: &str) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }

    fn create_dir_all(&mut self, _: &str) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }
}

/// One file of a model, and which content of it was seen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedFile {
    pub path: String,
    pub size: u64,
    pub version: u64,
}

/// A model in the files: one file, or the shards of a split one in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedModel {
    /// The path, without the shard numbers of a split model.
    pub name: String,
    pub files: Vec<SharedFile>,
    /// What the file names say there should be.
    pub shard_count: u16,
    pub split_error: Option<&'static str>,
}

impl SharedModel {
    pub fn path(&self) -> &str {
        self.files.first().map_or("", |f| f.path.as_str())
    }

    pub fn size(&self) -> u64 {
        self.files
            .iter()
            .fold(0, |sum, f| sum.saturating_add(f.size))
    }

    pub fn paths(&self) -> Vec<String> {
        self.files.iter().map(|f| f.path.clone()).collect()
    }

    fn split(&self) -> bool {
        self.shard_count > 1 || parse_shard_file_name(self.path()).is_some()
    }

    /// Whether every file still has the content that was listed.
    pub fn unchanged(&self, volume: &dyn Volume) -> bool {
        self.files.iter().all(|f| {
            volume
                .stat(&f.path)
                .is_ok_and(|e| !e.directory && e.version == f.version && e.size == f.size)
        })
    }
}

fn is_model(name: &str) -> bool {
    // `._x.gguf` is what macOS leaves beside `x.gguf` on a FAT disk.
    !name.starts_with("._")
        && name
            .rsplit_once('.')
            .is_some_and(|(stem, ext)| !stem.is_empty() && ext.eq_ignore_ascii_case("gguf"))
}

fn join(dir: &str, name: &str) -> String {
    match dir {
        "" => name.into(),
        _ => format!("{dir}/{name}"),
    }
}

/// Every `*.gguf` of `volume`, in the order of the names. Files still being
/// written are not listed by the volume itself; a directory that cannot be
/// read now (the USB disk while the computer has it) is left out.
pub fn scan(volume: &dyn Volume) -> Vec<SharedModel> {
    let mut models: Vec<SharedModel> = Vec::new();
    // (directory, shard number, the shard's model) until the groups are whole.
    let mut shards: Vec<(u16, SharedModel)> = Vec::new();
    let mut dirs: Vec<(String, usize)> = Vec::new();
    dirs.push((String::new(), 0));
    let mut seen = 0;
    while let Some((dir, depth)) = dirs.pop() {
        let mut after: Option<String> = None;
        while let Ok(page) = volume.list(&dir, after.as_deref(), PAGE) {
            after = page.last().map(|e| e.name.clone());
            let full = page.len() == PAGE;
            for entry in page {
                if seen >= SCAN_ENTRIES {
                    break;
                }
                seen += 1;
                let path = join(&dir, &entry.name);
                if entry.directory {
                    if depth < SCAN_DEPTH {
                        dirs.push((path, depth + 1));
                    }
                    continue;
                }
                if !is_model(&entry.name) || models.len() + shards.len() >= SCAN_MODELS * 4 {
                    continue;
                }
                let file = SharedFile {
                    path: path.clone(),
                    size: entry.size,
                    version: entry.version,
                };
                match parse_shard_file_name(&entry.name) {
                    Some(shard) => shards.push((
                        shard.index,
                        SharedModel {
                            name: join(&dir, shard.base),
                            files: alloc::vec![file],
                            shard_count: shard.count,
                            split_error: None,
                        },
                    )),
                    None => models.push(SharedModel {
                        name: path,
                        files: alloc::vec![file],
                        shard_count: 1,
                        split_error: None,
                    }),
                }
            }
            if !full || seen >= SCAN_ENTRIES {
                break;
            }
        }
    }
    shards.sort_by(|a, b| (&a.1.name, a.0).cmp(&(&b.1.name, b.0)));
    let mut rest = shards.into_iter().peekable();
    while let Some((first, mut model)) = rest.next() {
        let mut numbers = alloc::vec![first];
        while let Some((number, mut next)) = rest.next_if(|(_, m)| m.name == model.name) {
            if next.shard_count != model.shard_count {
                model.split_error = Some("inconsistent_shard_count");
            }
            numbers.push(number);
            model.files.append(&mut next.files);
        }
        if model.split_error.is_none()
            && (numbers.len() != usize::from(model.shard_count)
                || numbers
                    .iter()
                    .enumerate()
                    .any(|(i, &n)| usize::from(n) != i + 1))
        {
            model.split_error = Some("missing_shard");
        }
        models.push(model);
    }
    models.sort_by(|a, b| a.path().cmp(b.path()));
    models.truncate(SCAN_MODELS);
    models
}

/// What the header says, after checking every tensor against the file's size.
/// Reads headers only.
pub fn inspect(store: &mut dyn FileStore, model: &SharedModel) -> Result<ModelInfo, ModelError> {
    if let Some(reason) = model.split_error {
        return Err(ModelError::Split(reason));
    }
    let limits = InspectLimits::default();
    if !model.split() {
        return inspect_file(store, model.path(), &limits);
    }
    let paths = model.paths();
    let info = inspect_split_file(store, &paths, &limits)?;
    // The first shard's tensors were checked; the others' are here.
    for path in paths.iter().skip(1) {
        inspect_file(store, path, &limits)?;
    }
    Ok(info)
}

/// Why this engine cannot run the model, in one sentence; before any memory is
/// taken for it.
pub fn refusal(info: &ModelInfo) -> Option<String> {
    let arch = info.arch.as_deref().unwrap_or("unknown");
    if !info.supported {
        let why = info.unsupported_reason.unwrap_or("not supported");
        return Some(format!(
            "This phone cannot run a {arch} model in {}: {why}.",
            info.quant
        ));
    }
    match info.tokenizer.as_deref() {
        Some("llama" | "gpt2") => None,
        Some(other) => Some(format!("This phone cannot read a {other} tokenizer.")),
        None => Some("The file has no tokenizer.".into()),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadMode {
    /// The weights are used where the file lies.
    InPlace,
    /// A copy of the file, repacked for the CPU.
    Copy,
}

impl LoadMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InPlace => "in-place",
            Self::Copy => "copy",
        }
    }
}

/// What the choice between the two ways goes by.
#[derive(Clone, Copy, Debug)]
pub struct Facts {
    /// [`crate::MemoryEstimate::total`]: a copy, the session and the reserve.
    pub total: u64,
    pub file_bytes: u64,
    pub largest_file: u64,
    /// The heap's free bytes and its largest block, now.
    pub free: u64,
    pub largest_block: u64,
    /// The files are in memory, not on the USB disk, so they can be pinned.
    pub in_memory: bool,
    /// Loading a copy would rewrite its weights for faster kernels.
    pub repacks: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choice {
    pub mode: LoadMode,
    pub why: &'static str,
}

impl Facts {
    pub fn copy_fits(&self) -> bool {
        self.total <= self.free
            && self.largest_file.saturating_add(ALIGN as u64 - 1) <= self.largest_block
    }

    pub fn in_place_fits(&self) -> bool {
        self.in_memory && self.total.saturating_sub(self.file_bytes) <= self.free
    }

    /// The other way, to try once when `failed` ran out of memory after all:
    /// the estimate is not the allocator.
    pub fn other(&self, failed: LoadMode) -> Option<Choice> {
        let (mode, why) = match failed {
            LoadMode::Copy if self.in_place_fits() => {
                (LoadMode::InPlace, "the copy did not fit after all")
            }
            LoadMode::InPlace if self.copy_fits() => {
                (LoadMode::Copy, "the file could not be used where it lies")
            }
            _ => return None,
        };
        Some(Choice { mode, why })
    }
}

/// A repacked copy if it fits, else the file where it lies, else a refusal
/// with the numbers.
pub fn choose(facts: &Facts) -> Result<Choice, String> {
    let choice = |mode, why| Ok(Choice { mode, why });
    if facts.repacks && facts.copy_fits() {
        return choice(LoadMode::Copy, "a repacked copy is faster and fits");
    }
    if facts.in_place_fits() {
        return match facts.repacks {
            true => choice(LoadMode::InPlace, "no room for a copy"),
            false => choice(LoadMode::InPlace, "a copy would not be faster"),
        };
    }
    if !facts.in_memory && facts.copy_fits() {
        return choice(LoadMode::Copy, "a file on the USB disk is read into memory");
    }
    let in_place = match facts.in_memory {
        true => format!(
            ", or {} where it lies",
            facts.total.saturating_sub(facts.file_bytes)
        ),
        false => String::new(),
    };
    Err(format!(
        "A copy needs {} bytes with a block of {}{in_place}; {} are free and the largest block is {}.",
        facts.total, facts.largest_file, facts.free, facts.largest_block
    ))
}

/// The digest `<path>.sha256` gives, if there is one.
pub(crate) fn sidecar(store: &mut dyn FileStore, path: &str) -> Result<Option<String>, ModelError> {
    let side = format!("{path}.sha256");
    let size = match store.size(&side) {
        Ok(size) if size <= 4096 => size as usize,
        Ok(_) => return Err(ModelError::BadSidecar),
        // Also a name too long to have a sidecar.
        Err(StorageError::NotFound | StorageError::BadPath) => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let mut text = crate::reader::zeroed(size)?;
    let mut file = crate::reader::FileRead { store, path: &side };
    crate::reader::read_exact_at(&mut file, 0, &mut text)?;
    crate::integrity::parse_sidecar(&text).map(Some)
}

/// The model's identity and its weakest file's integrity, from the loaded
/// bytes. A file that differs from its sidecar is refused.
pub fn identify(
    store: &mut dyn FileStore,
    model: &SharedModel,
    bytes: &[&[u8]],
) -> Result<(ModelIdentity, Integrity), ModelError> {
    let mut all = Vec::new();
    all.try_reserve_exact(model.files.len())
        .map_err(|_| alloc_failed::<Integrity>(model.files.len()))?;
    for (file, bytes) in model.files.iter().zip(bytes) {
        let expected = sidecar(store, &file.path)?;
        match verify_bytes(bytes, expected.as_deref())? {
            Integrity::Mismatch { expected, actual } => {
                return Err(ModelError::ChecksumMismatch { expected, actual })
            }
            ok => all.push(ok),
        }
    }
    identity_of(model, &all)
}

/// As [`identify`], reading the files in pieces and keeping a mismatch.
pub fn verify(
    store: &mut dyn FileStore,
    model: &SharedModel,
) -> Result<(ModelIdentity, Integrity), ModelError> {
    let mut work = Verifying::new(model.clone())?;
    loop {
        if let Some(done) = work.step(store, u64::MAX)? {
            return Ok(done);
        }
    }
}

/// The bytes read at a time.
const HASH_PIECE: usize = 64 * 1024;

/// [`verify`] a bounded piece at a time, so that the caller's loop goes on and
/// may give it up: it is dropped, and nothing is left. The caller checks
/// [`SharedModel::unchanged`] before each step.
pub struct Verifying {
    model: SharedModel,
    /// What the files before this one came to.
    all: Vec<Integrity>,
    /// The sidecar of the file under way, and its digest so far.
    current: Option<(Option<String>, Sha256)>,
    at: u64,
    piece: Vec<u8>,
}

impl core::fmt::Debug for Verifying {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (done, total) = self.progress();
        write!(f, "Verifying({done}/{total})")
    }
}

impl Verifying {
    pub fn new(model: SharedModel) -> Result<Self, ModelError> {
        if let Some(reason) = model.split_error {
            return Err(ModelError::Split(reason));
        }
        Ok(Self {
            model,
            all: Vec::new(),
            current: None,
            at: 0,
            piece: crate::reader::zeroed(HASH_PIECE)?,
        })
    }

    pub fn model(&self) -> &SharedModel {
        &self.model
    }

    /// Bytes hashed, and all there are.
    pub fn progress(&self) -> (u64, u64) {
        let before = self.model.files.iter().take(self.all.len());
        let done = before.fold(self.at, |sum, f| sum.saturating_add(f.size));
        (done, self.model.size())
    }

    /// Hash about `budget` bytes more, at least one piece. The result when
    /// there is nothing left.
    pub fn step(
        &mut self,
        store: &mut dyn FileStore,
        budget: u64,
    ) -> Result<Option<(ModelIdentity, Integrity)>, ModelError> {
        let mut left = budget.max(1);
        while left > 0 {
            let Some(file) = self.model.files.get(self.all.len()) else {
                break;
            };
            if self.current.is_none() {
                // Not `verify_file`: it takes only a `FileStore` path.
                let expected = sidecar(store, &file.path)?;
                self.current = Some((expected, Sha256::new()));
            }
            let Some((_, hash)) = &mut self.current else {
                break;
            };
            let n = (file.size - self.at).min(HASH_PIECE as u64) as usize;
            if n > 0 {
                let mut source = crate::reader::FileRead {
                    store: &mut *store,
                    path: &file.path,
                };
                crate::reader::read_exact_at(&mut source, self.at, &mut self.piece[..n])?;
                hash.update(&self.piece[..n]);
                self.at += n as u64;
                left = left.saturating_sub(n as u64);
            }
            if self.at == file.size {
                let Some((expected, hash)) = self.current.take() else {
                    break;
                };
                let actual = hex(&hash.finalize());
                self.all.push(match expected {
                    None => Integrity::Unverified { sha256: actual },
                    Some(e) if e == actual => Integrity::Verified { sha256: actual },
                    Some(expected) => Integrity::Mismatch { expected, actual },
                });
                self.at = 0;
            }
        }
        match self.all.len() == self.model.files.len() {
            true => identity_of(&self.model, &self.all).map(Some),
            false => Ok(None),
        }
    }
}

fn identity_of(
    model: &SharedModel,
    all: &[Integrity],
) -> Result<(ModelIdentity, Integrity), ModelError> {
    let sizes: Vec<u64> = model.files.iter().map(|f| f.size).collect();
    crate::staged::identity(&sizes, all)
}

/// The files read into buffers of their own, which may then be repacked.
pub fn load_copy(
    store: &mut dyn FileStore,
    model: &SharedModel,
    budget: MemoryBudget,
) -> Result<LoadedShards, ModelError> {
    if let Some(reason) = model.split_error {
        return Err(ModelError::Split(reason));
    }
    if !model.split() {
        return Ok(LoadedShards::from_single(load_file(
            store,
            model.path(),
            budget,
        )?));
    }
    let paths = model.paths();
    validate_split_headers(store, &paths, &InspectLimits::default())?;
    load_split_file(store, &paths, budget)
}
