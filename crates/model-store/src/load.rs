//! Memory-budgeted loading of a whole GGUF into an aligned heap buffer.

use crate::reader::{read_exact_at, zeroed, FileRead, ReadAt, SliceRead};
use crate::ModelError;
use alloc::string::String;
use alloc::vec::Vec;
use model_format::{Gguf, GgufError, Limits};
use storage_api::{FileStore, StorageError};

/// Alignment of the usable slice (matches the embedded blob).
pub const ALIGN: usize = 32;
/// Default sequential read-ahead chunk size.
pub const DEFAULT_CHUNK: usize = 256 * 1024;

/// Loader read-ahead configuration: each bounded `read_at` request is at most
/// `chunk_size` bytes, and the chunk is read straight into the final aligned
/// buffer (no extra copy). Zero selects [`DEFAULT_CHUNK`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadConfig {
    pub chunk_size: usize,
}

impl Default for LoadConfig {
    fn default() -> Self {
        Self {
            chunk_size: DEFAULT_CHUNK,
        }
    }
}

impl LoadConfig {
    pub const fn new(chunk_size: usize) -> Self {
        Self { chunk_size }
    }
    pub const fn chunk(&self) -> usize {
        if self.chunk_size == 0 {
            DEFAULT_CHUNK
        } else {
            self.chunk_size
        }
    }
}

/// How much heap the loader may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryBudget {
    /// Heap bytes currently available (platform heap statistics).
    pub available: u64,
    /// Bytes that must remain for inference (KV cache, activations, stack).
    pub reserve: u64,
}

impl MemoryBudget {
    pub const fn new(available: u64, reserve: u64) -> Self {
        Self { available, reserve }
    }
    /// Bytes a model (including alignment slack) may occupy.
    pub const fn usable(&self) -> u64 {
        self.available.saturating_sub(self.reserve)
    }
}

/// An owned, never-resized model buffer; `bytes()` starts 32-byte aligned.
#[derive(Debug)]
pub struct LoadedModel {
    buf: Vec<u8>,
    off: usize,
    len: usize,
}

impl LoadedModel {
    /// Zeros to be filled through [`Self::bytes_mut`], for a model that does
    /// not come from a file. `None` without the memory.
    pub fn blank(len: usize, budget: MemoryBudget) -> Option<Self> {
        let total = len.checked_add(ALIGN - 1)?;
        if total as u64 > budget.usable() {
            return None;
        }
        let buf = zeroed(total).ok()?;
        let off = buf.as_ptr().align_offset(ALIGN);
        Some(Self { buf, off, len })
    }

    pub(crate) fn from_parts(buf: Vec<u8>, off: usize, len: usize) -> Self {
        Self { buf, off, len }
    }
    pub fn bytes(&self) -> &[u8] {
        &self.buf[self.off..self.off + self.len]
    }
    /// Mutable view for in-place weight layout changes (Phase 20 B2 Q4_0x4
    /// repack). The buffer is never resized; hash before mutating.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.buf[self.off..self.off + self.len]
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Leak the buffer for the rest of the boot (TUI mode needs `'static`).
    pub fn leak(self) -> &'static [u8] {
        let Self { buf, off, len } = self;
        let s: &'static mut [u8] = alloc::vec::Vec::leak(buf);
        &s[off..off + len]
    }
}

impl AsMut<[u8]> for LoadedModel {
    fn as_mut(&mut self) -> &mut [u8] {
        self.bytes_mut()
    }
}

fn allocate_model(
    src: &mut dyn ReadAt,
    size: u64,
    config: &LoadConfig,
) -> Result<LoadedModel, ModelError> {
    let needed = size
        .checked_add(ALIGN as u64 - 1)
        .ok_or(ModelError::AllocFailed { needed: u64::MAX })?;
    let total = usize::try_from(needed).map_err(|_| ModelError::AllocFailed { needed })?;
    let len = usize::try_from(size).map_err(|_| ModelError::AllocFailed { needed })?;
    let mut buf = zeroed(total)?;
    let off = buf.as_ptr().align_offset(ALIGN);
    let chunk = config.chunk();
    let mut done = 0usize;
    while done < len {
        let n = (len - done).min(chunk);
        read_exact_at(src, done as u64, &mut buf[off + done..off + done + n])?;
        done += n;
    }
    Ok(LoadedModel { buf, off, len })
}

fn load_from(
    src: &mut dyn ReadAt,
    budget: MemoryBudget,
    config: &LoadConfig,
) -> Result<LoadedModel, ModelError> {
    let size = src.size()?;
    let needed = size
        .checked_add(ALIGN as u64 - 1)
        .ok_or(ModelError::AllocFailed { needed: u64::MAX })?;
    if needed > budget.usable() {
        return Err(ModelError::OutOfBudget {
            needed,
            available: budget.available,
            reserve: budget.reserve,
        });
    }
    allocate_model(src, size, config)
}

/// Load `path` fully into memory, refusing when it does not fit `budget`.
pub fn load_file(
    store: &mut dyn FileStore,
    path: &str,
    budget: MemoryBudget,
) -> Result<LoadedModel, ModelError> {
    load_file_with_config(store, path, budget, &LoadConfig::default())
}

/// As [`load_file`], with a configurable read-ahead chunk size.
pub fn load_file_with_config(
    store: &mut dyn FileStore,
    path: &str,
    budget: MemoryBudget,
    config: &LoadConfig,
) -> Result<LoadedModel, ModelError> {
    load_from(&mut FileRead { store, path }, budget, config)
}

/// Copy an in-memory blob into an aligned owned buffer (tests/parity).
pub fn load_bytes(bytes: &[u8], budget: MemoryBudget) -> Result<LoadedModel, ModelError> {
    load_from(&mut SliceRead(bytes), budget, &LoadConfig::default())
}

/// As [`load_bytes`], with a configurable read-ahead chunk size.
pub fn load_bytes_with_config(
    bytes: &[u8],
    budget: MemoryBudget,
    config: &LoadConfig,
) -> Result<LoadedModel, ModelError> {
    load_from(&mut SliceRead(bytes), budget, config)
}

/// Loaded split model: one 32-byte-aligned owned buffer per shard.
#[derive(Debug)]
pub struct LoadedShards {
    shards: Vec<LoadedModel>,
}

impl LoadedShards {
    pub(crate) fn from_models(shards: Vec<LoadedModel>) -> Self {
        Self { shards }
    }
    /// 1-shard view of an already loaded single-file model.
    pub fn from_single(model: LoadedModel) -> Self {
        Self {
            shards: alloc::vec![model],
        }
    }
    pub fn len(&self) -> usize {
        self.shards.len()
    }
    pub fn is_empty(&self) -> bool {
        self.shards.is_empty()
    }
    pub fn shards(&self) -> &[LoadedModel] {
        &self.shards
    }
    /// Mutable shard buffers, in order (see [`LoadedModel::bytes_mut`]).
    pub fn shards_mut(&mut self) -> &mut [LoadedModel] {
        &mut self.shards
    }
    pub fn shard(&self, index: usize) -> Option<&LoadedModel> {
        self.shards.get(index)
    }
    pub fn total_len(&self) -> u64 {
        self.shards.iter().map(|s| s.len() as u64).sum()
    }
    /// Multi-shard GGUF view; a single-file model is the 1-shard case.
    pub fn parse_gguf<'a>(&'a self, limits: &Limits) -> Result<Gguf<'a>, GgufError> {
        let mut views: Vec<&'a [u8]> = Vec::new();
        views
            .try_reserve_exact(self.shards.len())
            .map_err(|_| GgufError::AllocFailed)?;
        for shard in &self.shards {
            views.push(shard.bytes());
        }
        Gguf::parse_shards(&views, limits)
    }
    /// Leak all shard buffers for the rest of the boot.
    pub fn leak(self) -> &'static [LoadedModel] {
        Vec::leak(self.shards)
    }
}

impl From<GgufError> for ModelError {
    fn from(e: GgufError) -> Self {
        match e {
            GgufError::BadMagic => Self::BadMagic,
            GgufError::UnsupportedVersion(v) => Self::UnsupportedVersion(v),
            GgufError::Truncated => Self::Truncated,
            GgufError::LimitExceeded(w) => Self::Limit(w),
            GgufError::InvalidUtf8 => Self::InvalidUtf8,
            GgufError::BadValueType(t) => Self::BadValueType(t),
            GgufError::UnsupportedTensorType { .. } => Self::BadTensor("unsupported tensor type"),
            GgufError::BadTensorShape => Self::BadTensor("shape"),
            GgufError::TensorOutOfBounds => Self::BadTensor("tensor out of bounds"),
            GgufError::MisalignedTensor => Self::BadTensor("misaligned tensor"),
            GgufError::DuplicateKey | GgufError::MissingKey(_) | GgufError::WrongKeyType(_) => {
                Self::BadTensor("metadata")
            }
            GgufError::UnsupportedArchitecture => Self::BadTensor("architecture"),
            GgufError::MissingTensor => Self::BadTensor("missing tensor"),
            GgufError::InvalidConfig(k) | GgufError::OutOfRange { key: k, .. } => {
                Self::BadTensor(k)
            }
            GgufError::InvalidSplit(r) => Self::Split(r),
            GgufError::AllocFailed => Self::AllocFailed { needed: 0 },
        }
    }
}

/// Load every shard of a split model into its own aligned buffer. The sum of
/// shard sizes plus per-shard alignment slack must fit `budget`. Headers are
/// validated before any shard bytes are read, and the loaded shards are
/// re-parsed as a multi-shard GGUF view to reject corrupt tables.
pub fn load_split_file_with_config(
    store: &mut dyn FileStore,
    paths: &[String],
    budget: MemoryBudget,
    config: &LoadConfig,
) -> Result<LoadedShards, ModelError> {
    if paths.is_empty() {
        return Err(ModelError::Split("no_shards"));
    }
    let inspect_limits = crate::InspectLimits {
        chunk: config.chunk(),
        ..crate::InspectLimits::default()
    };
    crate::split::validate_split_headers(store, paths, &inspect_limits)?;
    let mut sizes = Vec::new();
    sizes
        .try_reserve_exact(paths.len())
        .map_err(|_| crate::alloc_failed::<u64>(paths.len()))?;
    let mut needed = 0u64;
    let mut overflow = false;
    for path in paths {
        let size = match store.size(path) {
            Ok(size) => size,
            Err(StorageError::NotFound) => return Err(ModelError::Split("missing_shard")),
            Err(e) => return Err(e.into()),
        };
        let n = size
            .checked_add(ALIGN as u64 - 1)
            .ok_or(ModelError::AllocFailed { needed: u64::MAX })?;
        match needed.checked_add(n) {
            Some(v) => needed = v,
            None => overflow = true,
        }
        sizes.push(size);
    }
    if overflow || needed > budget.usable() {
        return Err(ModelError::OutOfBudget {
            needed: if overflow { u64::MAX } else { needed },
            available: budget.available,
            reserve: budget.reserve,
        });
    }
    let mut shards = Vec::new();
    shards
        .try_reserve_exact(paths.len())
        .map_err(|_| crate::alloc_failed::<LoadedModel>(paths.len()))?;
    for (path, size) in paths.iter().zip(sizes) {
        let mut src = FileRead { store, path };
        shards.push(allocate_model(&mut src, size, config)?);
    }
    let loaded = LoadedShards { shards };
    loaded.parse_gguf(&Limits::default())?;
    Ok(loaded)
}

/// Load a split model with the default read-ahead chunk size.
pub fn load_split_file(
    store: &mut dyn FileStore,
    paths: &[String],
    budget: MemoryBudget,
) -> Result<LoadedShards, ModelError> {
    load_split_file_with_config(store, paths, budget, &LoadConfig::default())
}

/// Load and verify every shard against its own `<shard>.sha256` sidecar.
pub fn load_split_verified_file_with_policy(
    store: &mut dyn FileStore,
    paths: &[String],
    budget: MemoryBudget,
    policy: IntegrityPolicy,
) -> Result<(LoadedShards, Vec<crate::Integrity>), ModelError> {
    let mut expected = Vec::new();
    expected
        .try_reserve_exact(paths.len())
        .map_err(|_| crate::alloc_failed::<Option<String>>(paths.len()))?;
    for path in paths {
        let sidecar = crate::integrity::read_sidecar(store, path)?;
        if sidecar.is_none() && policy == IntegrityPolicy::RequireSidecar {
            return Err(ModelError::Unverified);
        }
        expected.push(sidecar);
    }
    let loaded = load_split_file(store, paths, budget)?;
    let mut integrities = Vec::new();
    integrities
        .try_reserve_exact(loaded.len())
        .map_err(|_| crate::alloc_failed::<crate::Integrity>(loaded.len()))?;
    for (shard, expected) in loaded.shards().iter().zip(expected) {
        let integrity = crate::integrity::verify_loaded(shard.bytes(), expected);
        if let crate::Integrity::Mismatch { expected, actual } = integrity {
            return Err(ModelError::ChecksumMismatch { expected, actual });
        }
        integrities.push(integrity);
    }
    Ok((loaded, integrities))
}

/// As [`load_split_verified_file_with_policy`], allowing absent sidecars.
pub fn load_split_verified_file(
    store: &mut dyn FileStore,
    paths: &[String],
    budget: MemoryBudget,
) -> Result<(LoadedShards, Vec<crate::Integrity>), ModelError> {
    load_split_verified_file_with_policy(store, paths, budget, IntegrityPolicy::AllowUnverified)
}

/// Policy for a file without a `.sha256` sidecar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntegrityPolicy {
    /// A missing sidecar is refused with `ModelError::Unverified`.
    RequireSidecar,
    /// A missing sidecar is allowed and reported as `Integrity::Unverified`.
    AllowUnverified,
}

/// Load and verify the same bytes under an explicit sidecar policy. A changed
/// or replaced file cannot bypass verification by changing between the hash
/// pass and the load pass.
pub fn load_verified_file_with_policy(
    store: &mut dyn FileStore,
    path: &str,
    budget: MemoryBudget,
    policy: IntegrityPolicy,
) -> Result<(LoadedModel, crate::Integrity), ModelError> {
    let expected = crate::integrity::read_sidecar(store, path)?;
    if expected.is_none() && policy == IntegrityPolicy::RequireSidecar {
        return Err(ModelError::Unverified);
    }
    let model = load_file(store, path, budget)?;
    let integrity = crate::integrity::verify_loaded(model.bytes(), expected);
    if let crate::Integrity::Mismatch { expected, actual } = integrity {
        return Err(ModelError::ChecksumMismatch { expected, actual });
    }
    Ok((model, integrity))
}

/// Load and verify the same bytes, allowing an absent sidecar to load and
/// report `Integrity::Unverified` (host tools/catalogue callers).
pub fn load_verified_file(
    store: &mut dyn FileStore,
    path: &str,
    budget: MemoryBudget,
) -> Result<(LoadedModel, crate::Integrity), ModelError> {
    load_verified_file_with_policy(store, path, budget, IntegrityPolicy::AllowUnverified)
}

fn estimate_error(e: crate::EstimateError) -> ModelError {
    match e {
        crate::EstimateError::Missing(k) | crate::EstimateError::InvalidConfig(k) => {
            ModelError::BadTensor(k)
        }
        crate::EstimateError::Overflow => ModelError::BadTensor("estimate overflow"),
    }
}

/// Inspect `path` (header only), estimate runtime memory for `runtime`, and
/// refuse with [`ModelError::OutOfBudgetEstimate`] before reading any weights
/// when the estimate exceeds `budget.available`.
pub fn check_estimated_budget(
    store: &mut dyn FileStore,
    path: &str,
    budget: MemoryBudget,
    runtime: &crate::RuntimeConfig,
) -> Result<crate::MemoryEstimate, ModelError> {
    let info = crate::inspect::inspect_file(store, path, &crate::InspectLimits::default())?;
    let est = crate::estimate::estimate(&info, runtime).map_err(estimate_error)?;
    if est.total > budget.available {
        return Err(ModelError::OutOfBudgetEstimate {
            estimate: est,
            available: budget.available,
        });
    }
    Ok(est)
}

/// Estimate-and-load for a single file: header inspection + estimator gate
/// first (with `context_len` capped to `context_len_cap` and the model's own
/// context length), then the normal verified load within `budget`.
pub fn load_verified_file_with_policy_estimated(
    store: &mut dyn FileStore,
    path: &str,
    budget: MemoryBudget,
    context_len_cap: usize,
    policy: IntegrityPolicy,
) -> Result<(LoadedModel, crate::Integrity, crate::MemoryEstimate), ModelError> {
    let info = crate::inspect::inspect_file(store, path, &crate::InspectLimits::default())?;
    let context_len = match info.context_len {
        Some(max) => max.min(context_len_cap as u64) as usize,
        None => context_len_cap,
    };
    let runtime = crate::RuntimeConfig::new(context_len, budget.reserve);
    let est = crate::estimate::estimate(&info, &runtime).map_err(estimate_error)?;
    if est.total > budget.available {
        return Err(ModelError::OutOfBudgetEstimate {
            estimate: est,
            available: budget.available,
        });
    }
    let (model, integrity) = load_verified_file_with_policy(store, path, budget, policy)?;
    Ok((model, integrity, est))
}

/// As [`load_verified_file_with_policy_estimated`], allowing an absent
/// `.sha256` sidecar (host tools/catalogue callers).
pub fn load_verified_file_estimated(
    store: &mut dyn FileStore,
    path: &str,
    budget: MemoryBudget,
    context_len_cap: usize,
) -> Result<(LoadedModel, crate::Integrity, crate::MemoryEstimate), ModelError> {
    load_verified_file_with_policy_estimated(
        store,
        path,
        budget,
        context_len_cap,
        IntegrityPolicy::AllowUnverified,
    )
}
