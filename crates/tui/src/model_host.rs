//! Model catalogue service boundary consumed by the TUI Models screen.
//!
//! The TUI never references kernel or filesystem types here: the kernel
//! implements [`ModelHost`] over `model_store::ModelCatalog` + the mounted
//! virtio-blk FAT32 `FileStore`, while host tests provide a scripted fake.

use crate::engine::{BenchRunner, Engine, MediaFile};
use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use inference_core::sampler::SamplerConfig;
use telemetry::ProfileSnapshot;

/// Filesystem kind of the mounted model store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilesystemKind {
    Fat32,
    ExFat,
}

impl FilesystemKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fat32 => "fat32",
            Self::ExFat => "exfat",
        }
    }
}

/// Where a model's bytes live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelSourceKind {
    Disk,
    Embedded,
    /// A file a computer shared, in memory.
    Memory,
    /// A file on the USB disk.
    UsbDisk,
}

impl ModelSourceKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disk => "disk",
            Self::Embedded => "embedded",
            Self::Memory => "memory",
            Self::UsbDisk => "usb disk",
        }
    }
}

/// Integrity state shown for a catalogue entry. Verification is explicit:
/// entries start `Unchecked` until the user taps Verify.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IntegrityState {
    Unchecked,
    Verified { sha256: String },
    Unverified { sha256: String },
    Mismatch { expected: String, actual: String },
    BadSidecar,
}

impl IntegrityState {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Unchecked => "unchecked",
            Self::Verified { .. } => "verified",
            Self::Unverified { .. } => "unverified",
            Self::Mismatch { .. } => "MISMATCH",
            Self::BadSidecar => "bad sidecar",
        }
    }

    pub fn sha256(&self) -> Option<&str> {
        match self {
            Self::Verified { sha256 } | Self::Unverified { sha256 } => Some(sha256),
            Self::Mismatch { actual, .. } => Some(actual),
            Self::Unchecked | Self::BadSidecar => None,
        }
    }
}

/// Coarse failure class so screens can render clear, stable wording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelErrorKind {
    NoDisk,
    UnknownFilesystem,
    Device,
    Corrupt,
    OutOfBudget,
    ChecksumMismatch,
    Unsupported,
    Other,
}

impl ModelErrorKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoDisk => "no_storage",
            Self::UnknownFilesystem => "unknown_filesystem",
            Self::Device => "device",
            Self::Corrupt => "corrupt",
            Self::OutOfBudget => "out_of_budget",
            Self::ChecksumMismatch => "checksum_mismatch",
            Self::Unsupported => "unsupported",
            Self::Other => "error",
        }
    }
}

/// Host error with both a machine-friendly kind and display-ready sentence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelHostError {
    pub kind: ModelErrorKind,
    pub message: String,
}

impl ModelHostError {
    pub fn new(kind: ModelErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    pub fn ui_message(&self) -> String {
        match self.kind {
            ModelErrorKind::NoDisk => format!("no storage: {}", self.message),
            ModelErrorKind::UnknownFilesystem => {
                format!("unknown filesystem: {}", self.message)
            }
            ModelErrorKind::Device => format!("device error: {}", self.message),
            ModelErrorKind::Corrupt => format!("corrupt model: {}", self.message),
            ModelErrorKind::OutOfBudget => format!("over memory budget: {}", self.message),
            ModelErrorKind::ChecksumMismatch => format!("checksum mismatch: {}", self.message),
            ModelErrorKind::Unsupported => format!("unsupported model: {}", self.message),
            ModelErrorKind::Other => self.message.clone(),
        }
    }
}

/// One row of the Models list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelEntry {
    pub id: usize,
    /// Stable identifier persisted with the selection: store path for disk
    /// files (e.g. `models/qwen.gguf`) or embedded name.
    pub model_id: String,
    pub name: String,
    /// Store-relative path for disk files; `None` for embedded models.
    pub path: Option<String>,
    pub arch: Option<String>,
    pub quant: String,
    pub size: u64,
    /// Filesystem the model was discovered on (`None` for embedded models).
    pub fs: Option<FilesystemKind>,
    /// Number of GGUF shards (1 for single-file/embedded models).
    pub shard_count: u16,
    pub source: ModelSourceKind,
    pub integrity: IntegrityState,
    pub supported: bool,
    /// Inspect failure or unsupported reason shown in the list/detail.
    pub note: Option<String>,
}

/// Result of listing the catalogue. `disk_available=false` is shown honestly
/// (alioth / QEMU without a virtio-blk disk) rather than as an error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelListing {
    pub entries: Vec<ModelEntry>,
    pub disk_available: bool,
    /// Filesystem detected on the model disk, when mounted.
    pub filesystem: Option<FilesystemKind>,
    pub note: Option<String>,
}

/// Header-computed runtime memory estimate breakdown for the detail view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryEstimateView {
    pub weights: u64,
    pub kv_cache: u64,
    pub runtime_buffers: u64,
    pub tokenizer: u64,
    pub temporary: u64,
    pub platform_reserve: u64,
    pub total: u64,
    pub storage: u64,
    /// KV context used for the estimate.
    pub context_len: usize,
    /// Heap bytes available when the estimate was computed.
    pub available: u64,
    /// True when `total <= available`.
    pub fits: bool,
}

/// Header-only inspect detail view for one entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelDetails {
    pub id: usize,
    pub model_id: String,
    pub name: String,
    pub path: Option<String>,
    pub source: ModelSourceKind,
    pub fs: Option<FilesystemKind>,
    pub shard_count: u16,
    pub size: u64,
    pub gguf_version: u32,
    pub arch: Option<String>,
    pub quant: String,
    pub file_type: Option<u32>,
    pub params: u64,
    pub context_len: Option<u64>,
    pub embedding: Option<u64>,
    pub layers: Option<u64>,
    pub vocab: Option<u64>,
    pub tokenizer: Option<String>,
    pub tensor_count: u64,
    pub kv_count: u64,
    pub data_offset: u64,
    pub supported: bool,
    pub unsupported_reason: Option<String>,
    pub integrity: Option<IntegrityState>,
    /// Estimated runtime memory breakdown (header-only), when computable.
    pub estimate: Option<MemoryEstimateView>,
    /// Why the estimate could not be computed, if it failed.
    pub estimate_error: Option<String>,
}

/// Settings snapshot used when rebuilding the inference engine for a new model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelectConfig {
    pub context_len: usize,
    pub max_new_tokens: usize,
    pub workers: usize,
    pub backend: usize,
    pub sampler: SamplerConfig,
}

/// Engine and optional benchmark runner kept together with the opaque owner
/// of the model data they may borrow from.
///
/// The fields are private and no accessor returns or moves out a `Box`, so
/// an engine/benchmark runner cannot be detached from its owner: the whole
/// slot is replaced and dropped as a unit. Field order is significant —
/// Rust drops struct fields in declaration order, so `engine` and then
/// `bench` are dropped before `owner`.
pub struct ModelSlot {
    engine: Box<dyn Engine>,
    bench: Option<Box<dyn BenchRunner>>,
    owner: Option<Box<dyn core::any::Any>>,
}

impl ModelSlot {
    /// Slot for an engine/benchmark runner that borrows nothing (tests,
    /// fakes, embedded `'static` models). `owner` is `None`.
    pub fn unowned(engine: Box<dyn Engine>, bench: Option<Box<dyn BenchRunner>>) -> Self {
        Self {
            engine,
            bench,
            owner: None,
        }
    }

    /// Slot for an engine/benchmark runner that borrows model data kept
    /// alive by `owner`.
    ///
    /// # Safety
    ///
    /// Every reference held by `engine` or `bench` into model data must
    /// point into data owned by `owner`, and that data must be heap-pinned:
    /// it must never be moved or reallocated while this slot lives. The slot
    /// keeps `owner` alive and drops `engine` and `bench` before `owner`.
    #[allow(unsafe_code)]
    pub unsafe fn with_owner(
        engine: Box<dyn Engine>,
        bench: Option<Box<dyn BenchRunner>>,
        owner: Box<dyn core::any::Any>,
    ) -> Self {
        Self {
            engine,
            bench,
            owner: Some(owner),
        }
    }

    /// Shared access to the active engine.
    pub fn engine(&self) -> &dyn Engine {
        &*self.engine
    }

    /// Mutable access to the active engine.
    pub fn engine_mut(&mut self) -> &mut dyn Engine {
        &mut *self.engine
    }

    /// Mutable access to the active benchmark runner, when present.
    pub fn bench_mut(&mut self) -> Option<&mut dyn BenchRunner> {
        match self.bench.as_mut() {
            Some(bench) => Some(&mut **bench),
            None => None,
        }
    }

    /// Replaces a missing benchmark runner with `fallback` (used when a host
    /// returns a selected model without a rebuilt runner).
    pub(crate) fn fill_missing_bench(&mut self, fallback: Box<dyn BenchRunner>) {
        if self.bench.is_none() {
            self.bench = Some(fallback);
        }
    }
}

impl core::fmt::Debug for ModelSlot {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ModelSlot")
            .field("has_bench", &self.bench.is_some())
            .field("has_owner", &self.owner.is_some())
            .finish_non_exhaustive()
    }
}

/// Explicit lifecycle state of the active model.
///
/// Switching a model follows
/// `Ready(old) -> Unloading (drop old slot) -> Loading -> Ready(new) | Failed`.
/// No engine or benchmark calls are made outside `Ready`.
pub enum ModelState {
    Unloaded,
    Loading,
    Ready(ModelSlot),
    Failed { reason: String },
    Unloading,
}

impl ModelState {
    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready(_))
    }

    pub fn failed_reason(&self) -> Option<&str> {
        match self {
            Self::Failed { reason } => Some(reason),
            _ => None,
        }
    }
}

impl core::fmt::Debug for ModelState {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Unloaded => f.write_str("Unloaded"),
            Self::Loading => f.write_str("Loading"),
            Self::Ready(slot) => f.debug_tuple("Ready").field(slot).finish(),
            Self::Failed { reason } => f.debug_struct("Failed").field("reason", reason).finish(),
            Self::Unloading => f.write_str("Unloading"),
        }
    }
}

/// A ready-to-use model selected by the host. The old slot is released before
/// the host loads the next model; a failed load leaves the app in `Failed`.
pub struct SelectedModel {
    pub model_id: String,
    pub name: String,
    pub quant: String,
    pub sha256: String,
    pub source: ModelSourceKind,
    pub integrity: Option<IntegrityState>,
    /// How it was loaded and why, for the models screen.
    pub note: Option<String>,
    /// Engine, optional benchmark runner and opaque owner kept together as
    /// one indivisible slot; crate-private so a host cannot separate them.
    pub(crate) slot: ModelSlot,
}

impl SelectedModel {
    /// Builds a selected model around `slot`. The slot is installed via
    /// [`crate::app::AppConfig::install_selected`], preserving the
    /// engine -> bench -> owner drop order.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_id: String,
        name: String,
        quant: String,
        sha256: String,
        source: ModelSourceKind,
        integrity: Option<IntegrityState>,
        slot: ModelSlot,
    ) -> Self {
        Self {
            model_id,
            name,
            quant,
            sha256,
            source,
            integrity,
            note: None,
            slot,
        }
    }

    pub fn with_note(mut self, note: String) -> Self {
        self.note = Some(note);
        self
    }
}

impl core::fmt::Debug for SelectedModel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SelectedModel")
            .field("model_id", &self.model_id)
            .field("name", &self.name)
            .field("quant", &self.quant)
            .field("sha256", &self.sha256)
            .field("source", &self.source)
            .field("integrity", &self.integrity)
            .finish_non_exhaustive()
    }
}

/// Where [`ModelHost::verify_step`] has got to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyStep {
    /// Bytes read, of all there are.
    Working {
        done: u64,
        total: u64,
    },
    Done(IntegrityState),
}

/// Where [`ModelHost::load_step`] has got to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadStep {
    Working {
        done: u64,
        total: u64,
    },
    /// [`ModelHost::select`] may be called now.
    Ready,
}

/// Platform model-catalogue service. Implementations must not panic; every
/// failure maps to a [`ModelHostError`] with a display-ready message.
pub trait ModelHost {
    fn list(&mut self) -> Result<ModelListing, ModelHostError>;
    fn inspect(&mut self, id: usize) -> Result<ModelDetails, ModelHostError>;
    fn verify(&mut self, id: usize) -> Result<IntegrityState, ModelHostError>;

    /// One bounded piece of [`Self::verify`], so that the screen and the rest
    /// of the loop go on; the first call for `id` begins. A host that cannot
    /// divide the work does all of it here.
    fn verify_step(&mut self, id: usize) -> Result<VerifyStep, ModelHostError> {
        self.verify(id).map(VerifyStep::Done)
    }

    /// Give up what [`Self::verify_step`] began.
    fn verify_cancel(&mut self) {}

    /// One bounded piece of getting the bytes of `id` ready for
    /// [`Self::select`], called once a turn until it says `Ready`. A host that
    /// cannot divide the work does all of it in `select`.
    fn load_step(
        &mut self,
        _id: usize,
        _config: &SelectConfig,
    ) -> Result<LoadStep, ModelHostError> {
        Ok(LoadStep::Ready)
    }

    /// Give up what [`Self::load_step`] began and release what it took.
    fn load_cancel(&mut self) {}

    fn select(&mut self, id: usize, config: &SelectConfig)
        -> Result<SelectedModel, ModelHostError>;

    /// Whether the models there are differ from the last [`Self::list`].
    fn changed(&mut self) -> bool {
        false
    }

    /// Whether the model before is to be selected again when another one
    /// could not be loaded.
    fn restores_previous(&self) -> bool {
        false
    }

    /// The image encoder that goes with the loaded model.
    fn media_file(&mut self) -> Result<Box<dyn MediaFile>, ModelHostError> {
        Err(ModelHostError::new(
            ModelErrorKind::Other,
            "there is no image encoder",
        ))
    }

    /// Latest profiler snapshot from the host (model load time, storage
    /// throughput, peak heap, allocator failures). Default: empty snapshot.
    fn profile_snapshot(&mut self) -> ProfileSnapshot {
        ProfileSnapshot::default()
    }
}

#[cfg(test)]
pub(crate) mod tests_support {
    use telemetry::ProfileSnapshot;

    pub(crate) fn sample_profile() -> ProfileSnapshot {
        ProfileSnapshot {
            enabled: true,
            ttft_ms: Some(12.5),
            prompt_tok_s: Some(100.0),
            decode_tok_s: Some(20.0),
            model_load_ns: Some(2_000_000),
            model_load_bytes: Some(4096),
            storage_bytes_per_s: Some(1024.0 * 1024.0),
            peak_heap_bytes: Some(8 * 1024 * 1024),
            kv_cache_bytes: Some(2048),
            kv_cache_used_tokens: Some(5),
            kv_cache_capacity_tokens: Some(64),
            kv_cache_used_permille: Some(78),
            alloc_failures: 2,
            ..ProfileSnapshot::default()
        }
    }
}
