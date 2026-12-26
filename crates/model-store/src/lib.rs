//! Model catalogue, header-only inspection, streaming SHA-256 verification
//! and memory-budgeted loading over [`storage_api::FileStore`] (Phase 17 C).
//!
//! `no_std + alloc`, no `unsafe`, no panics on bad input: every failure is a
//! [`ModelError`]. Inference code is untouched — a loaded model is just a
//! 32-byte-aligned byte slice handed to `Gguf::parse` exactly like the
//! embedded blob, so the same bytes give the same tokens.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod cache;
pub mod catalog;
pub mod early;
pub mod estimate;
#[cfg(feature = "std")]
pub mod host;
pub mod identity;
pub mod inspect;
pub mod integrity;
pub mod load;
pub mod provider;
pub mod reader;
pub mod shared;
pub mod split;
pub mod staged;

use alloc::string::String;
use core::fmt;
use storage_api::StorageError;

pub use cache::{BlockCache, CacheStats};
pub use catalog::{CatalogEntry, ModelCatalog, ModelSource};
pub use estimate::{
    estimate, estimate_paged, estimate_within_budget, paged_frame_budget, paged_min_cache_bytes,
    prefill_batch_for, EstimateError, KvPrecision, MemoryEstimate, RuntimeConfig,
};
pub use identity::{split_fingerprint, ModelIdentity};
pub use inspect::{
    inspect_bytes, inspect_file, read_shard_header_file, InspectLimits, ModelInfo, SplitHeader,
};
pub use integrity::{verify_bytes, verify_file, Integrity};
pub use load::{
    check_estimated_budget, load_bytes, load_bytes_with_config, load_file, load_file_with_config,
    load_split_file, load_split_file_with_config, load_split_verified_file,
    load_split_verified_file_with_policy, load_verified_file, load_verified_file_estimated,
    load_verified_file_with_policy, load_verified_file_with_policy_estimated, IntegrityPolicy,
    LoadConfig, LoadedModel, LoadedShards, MemoryBudget, ALIGN, DEFAULT_CHUNK,
};
pub use provider::{
    PagedWeightProvider, ResidentWeights, TensorDescriptor, WeightError, WeightProvider,
};
pub use split::{inspect_split_file, validate_split_headers, SplitGguf, SplitSummary};

/// Directory scanned for `*.gguf` files.
pub const MODELS_DIR: &str = "models";

/// All failures of this crate. Never a panic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelError {
    Storage(StorageError),
    BadMagic,
    UnsupportedVersion(u32),
    /// Header/tensor table ends past the end of the file.
    Truncated,
    Limit(&'static str),
    InvalidUtf8,
    BadValueType(u32),
    BadTensor(&'static str),
    /// Refused: the model plus reserve does not fit the memory budget.
    OutOfBudget {
        needed: u64,
        available: u64,
        reserve: u64,
    },
    /// The allocator could not provide `needed` bytes.
    AllocFailed {
        needed: u64,
    },
    /// Sidecar digest differs from the file's digest.
    ChecksumMismatch {
        expected: String,
        actual: String,
    },
    /// `<file>.sha256` exists but is not a valid digest line.
    BadSidecar,
    /// No such catalogue id.
    NoSuchModel(usize),
    /// A file model was requested but the platform has no file store.
    NoFileStore,
    /// No `<file>.sha256` sidecar exists and the caller requires integrity.
    Unverified,
    /// Split-GGUF discovery/validation/loading failed for this reason.
    Split(&'static str),
    /// Refused before loading: the estimated runtime memory exceeds the
    /// available heap. Carries the full breakdown for diagnostics.
    OutOfBudgetEstimate {
        estimate: MemoryEstimate,
        available: u64,
    },
}

impl From<StorageError> for ModelError {
    fn from(e: StorageError) -> Self {
        Self::Storage(e)
    }
}

pub(crate) fn alloc_failed<T>(count: usize) -> ModelError {
    ModelError::AllocFailed {
        needed: (count as u64).saturating_mul(core::mem::size_of::<T>() as u64),
    }
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(e) => write!(f, "storage: {e}"),
            Self::BadMagic => f.write_str("not a GGUF file (bad magic)"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported GGUF version {v}"),
            Self::Truncated => f.write_str("model file ended early"),
            Self::Limit(w) => write!(f, "limit exceeded: {w}"),
            Self::InvalidUtf8 => f.write_str("invalid UTF-8 in GGUF header"),
            Self::BadValueType(t) => write!(f, "bad GGUF value type {t}"),
            Self::BadTensor(w) => write!(f, "bad tensor info: {w}"),
            Self::OutOfBudget {
                needed,
                available,
                reserve,
            } => write!(
                f,
                "refused: model needs {needed} bytes but only {available} available with {reserve} reserved for inference"
            ),
            Self::AllocFailed { needed } => write!(f, "allocation of {needed} bytes failed"),
            Self::ChecksumMismatch { expected, actual } => {
                write!(f, "sha256 mismatch: expected {expected}, got {actual}")
            }
            Self::BadSidecar => f.write_str("malformed .sha256 sidecar"),
            Self::NoSuchModel(i) => write!(f, "no model with id {i}"),
            Self::NoFileStore => f.write_str("no file store available"),
            Self::Unverified => f.write_str(
                "missing .sha256 sidecar (integrity required; set bmllm.model_integrity=allow-unverified to override)",
            ),
            Self::Split(reason) => write!(f, "invalid split GGUF: {reason}"),
            Self::OutOfBudgetEstimate { estimate, available } => write!(
                f,
                "refused: estimated memory {} bytes (weights {}, kv {}, runtime {}, tokenizer {}, temporary {}, reserve {}) exceeds {} available",
                estimate.total,
                estimate.weights,
                estimate.kv_cache,
                estimate.runtime_buffers,
                estimate.tokenizer,
                estimate.temporary,
                estimate.platform_reserve,
                available
            ),
        }
    }
}
