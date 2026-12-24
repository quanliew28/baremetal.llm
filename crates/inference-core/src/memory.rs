//! Unified memory ledger fill (Phase 20, Wave 2, frozen contract 5).
//!
//! `inference-core` must not depend on `telemetry`, so the ledger is a plain
//! `[u64; 12]` indexed in exactly the frozen `telemetry::memory::MemCategory`
//! order:
//!
//! 0 `Weights`, 1 `RepackedWeights`, 2 `Tokenizer`, 3 `Metadata`,
//! 4 `KvCache`, 5 `RecurrentState`, 6 `ConvHistory`, 7 `Scratch`,
//! 8 `WorkerLocal`, 9 `BackendBuffers`, 10 `StorageCache`, 11 `Temporary`.
//!
//! The ledger is filled from three sources so every classification has one
//! path:
//! * [`fill_model_weights`] walks every weight matrix of both Llama and
//!   Qwen3.5 through `Model::for_each_matrix_mut` and classifies each matrix
//!   from its `GgmlType` (`Q4_0x4` / `Q8_0x4` -> `RepackedWeights`,
//!   everything else -> `Weights`; non-matrix tensors such as norm vectors
//!   stay in `Weights`).
//!   It needs `&mut Model` and is therefore called before `Session::new`
//!   borrows the model. Resident models are unchanged; paged models have no
//!   resident matrices (the logical `weight_bytes()` is full-file size), so
//!   they are accounted by [`fill_paged_model_weights`] instead.
//! * [`fill_paged_model_weights`] reports what a paged provider actually
//!   keeps resident from its [`paged_weights::PagedStats`] and budget:
//!   resident weight bytes = frame-cache bytes in use + resident small
//!   tensors, plus provider metadata under `Metadata`.
//! * [`fill_session_memory`] fills session state from `Session`:
//!   `KvCache` is the attention KV cache only, with Qwen3.5's
//!   `RecurrentState` and `ConvHistory` reported separately and `Scratch`
//!   from either architecture.
//! * [`fill_tokenizer_bytes`] adds the tokenizer's estimated heap bytes
//!   (`Tokenizer::heap_bytes`).
//!
//! Categories not owned by these three (`WorkerLocal`, `StorageCache`,
//! `Temporary`) stay 0. `BackendBuffers` is filled from the attached
//! accelerator's fixed-size [`BackendBufferBreakdown`], whose classes roll up
//! into that one frozen category (never adding bytes twice).

use crate::{InferenceError, Model, Session, SessionOptions, SessionPlan, SessionState};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use backend_api::{DeviceClass, FenceId, TensorHandle};
use compute::{GgmlType, WeightMatrix};
use paged_weights::OwnedPinToken;

/// Frontend-owned bridge from accelerator buffer lifecycle to the memory
/// ledger. `admit_and_charge(bytes)` must call the ledger's
/// `admit(bytes)` and, only on `true`, `add(BackendBuffers, bytes)`;
/// `release(bytes)` calls `sub(BackendBuffers, bytes)`. `inference-core`
/// calls `admit_and_charge` before every accelerator allocation and `release`
/// only after the corresponding buffers are freed or a refused attach rolls
/// back.
pub trait BackendMemory {
    fn admit_and_charge(&mut self, bytes: u64) -> bool;
    fn release(&mut self, bytes: u64);
}

/// Number of ledger categories (matches `telemetry::memory::MemCategory::COUNT`).
pub const LEDGER_LEN: usize = 12;

pub const WEIGHTS: usize = 0;
pub const REPACKED_WEIGHTS: usize = 1;
pub const TOKENIZER: usize = 2;
pub const METADATA: usize = 3;
pub const KV_CACHE: usize = 4;
pub const RECURRENT_STATE: usize = 5;
pub const CONV_HISTORY: usize = 6;
pub const SCRATCH: usize = 7;
pub const WORKER_LOCAL: usize = 8;
pub const BACKEND_BUFFERS: usize = 9;
pub const STORAGE_CACHE: usize = 10;
pub const TEMPORARY: usize = 11;

/// Per-class sidecar rows that roll up into the frozen `BackendBuffers`
/// category. These are internal accounting labels, not new `MemCategory`
/// variants; every class adds to the same `BACKEND_BUFFERS` ledger total.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendBufferClass {
    /// Backend-owned prepared weight copies on a CPU-class backend.
    CpuPrepared = 0,
    /// Backend-owned prepared weight copies on a GPU-class backend.
    GpuPrepared = 1,
    /// Backend-owned prepared weight copies on a DSP-class backend.
    DspPrepared = 2,
    /// Backend-owned device buffers (activation inputs/outputs, future KV).
    DeviceBuffer = 3,
    /// Host-side transfer staging buffers for accelerator copies.
    HostStaging = 4,
    /// DMA buffers owned through a platform transport (0 until wired).
    DmaBuffer = 5,
    /// Host-side boxed prepared-weight metadata table.
    PreparedTable = 6,
}

/// Number of [`BackendBufferClass`] rows.
pub const BACKEND_BUFFER_CLASS_COUNT: usize = 7;

impl BackendBufferClass {
    /// All classes in stable order.
    pub const ALL: [Self; BACKEND_BUFFER_CLASS_COUNT] = [
        Self::CpuPrepared,
        Self::GpuPrepared,
        Self::DspPrepared,
        Self::DeviceBuffer,
        Self::HostStaging,
        Self::DmaBuffer,
        Self::PreparedTable,
    ];

    /// Dense index for fixed-size breakdown arrays.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Stable human-readable name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::CpuPrepared => "cpu-prepared",
            Self::GpuPrepared => "gpu-prepared",
            Self::DspPrepared => "dsp-prepared",
            Self::DeviceBuffer => "device-buffer",
            Self::HostStaging => "host-staging",
            Self::DmaBuffer => "dma-buffer",
            Self::PreparedTable => "prepared-table",
        }
    }

    /// Prepared-weight class for `device_class`.
    pub const fn prepared_for(device_class: DeviceClass) -> Self {
        match device_class {
            DeviceClass::Cpu => Self::CpuPrepared,
            DeviceClass::Gpu => Self::GpuPrepared,
            DeviceClass::Dsp => Self::DspPrepared,
        }
    }

    /// Device class when this is a prepared-weight class.
    pub const fn device_class(self) -> Option<DeviceClass> {
        match self {
            Self::CpuPrepared => Some(DeviceClass::Cpu),
            Self::GpuPrepared => Some(DeviceClass::Gpu),
            Self::DspPrepared => Some(DeviceClass::Dsp),
            _ => None,
        }
    }
}

/// Fixed-capacity, allocation-free per-class accounting for live accelerator
/// bytes. The saturating sum of all rows always equals the `BackendBuffers`
/// bytes charged by the owning session; in-flight holds are reported
/// separately and are never added to this total.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackendBufferBreakdown {
    bytes: [u64; BACKEND_BUFFER_CLASS_COUNT],
}

impl BackendBufferBreakdown {
    /// Empty breakdown.
    pub const fn new() -> Self {
        Self {
            bytes: [0; BACKEND_BUFFER_CLASS_COUNT],
        }
    }

    /// Live bytes in one class.
    pub const fn get(self, class: BackendBufferClass) -> u64 {
        self.bytes[class.index()]
    }

    /// Adds `bytes` to `class` (saturating) and returns the new class total.
    pub fn add(&mut self, class: BackendBufferClass, bytes: u64) -> u64 {
        let idx = class.index();
        self.bytes[idx] = self.bytes[idx].saturating_add(bytes);
        self.bytes[idx]
    }

    /// Subtracts `bytes` from `class` (saturating at zero).
    pub fn sub(&mut self, class: BackendBufferClass, bytes: u64) -> u64 {
        let idx = class.index();
        self.bytes[idx] = self.bytes[idx].saturating_sub(bytes);
        self.bytes[idx]
    }

    /// Sum across all classes, matching the `BackendBuffers` ledger value.
    pub fn total(&self) -> u64 {
        self.bytes
            .iter()
            .fold(0u64, |acc, &b| acc.saturating_add(b))
    }

    /// True when every class is zero.
    pub fn is_empty(&self) -> bool {
        self.bytes.iter().all(|&b| b == 0)
    }

    /// Sum of prepared-weight classes for one device class.
    pub fn prepared_total(&self, device_class: DeviceClass) -> u64 {
        self.get(BackendBufferClass::prepared_for(device_class))
    }

    /// Raw per-class rows in [`BackendBufferClass::ALL`] order.
    pub const fn rows(&self) -> &[u64; BACKEND_BUFFER_CLASS_COUNT] {
        &self.bytes
    }
}

/// View of the accelerator's in-flight hold. Held bytes are claims over
/// storage classes that are already charged once in the live
/// [`BackendBufferBreakdown`]; they are a view only and must never be added
/// again to `BackendBuffers` or to the live total.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InflightHoldReport {
    /// True from a submission's hold reservation until confirmed completion
    /// or explicit quarantine/reset.
    pub active: bool,
    /// Fence of the accepted submission, once a submission has been issued.
    pub fence: Option<FenceId>,
    /// Claimed bytes by storage class (a view over already-charged bytes).
    pub held: BackendBufferBreakdown,
}

impl InflightHoldReport {
    /// Empty (no in-flight hold).
    pub const fn new() -> Self {
        Self {
            active: false,
            fence: None,
            held: BackendBufferBreakdown::new(),
        }
    }

    /// Total claimed bytes across classes (already counted in the live total).
    pub fn held_bytes(&self) -> u64 {
        self.held.total()
    }
}

/// Default fixed capacity of the per-session in-flight submission table.
/// Capacity 1 preserves the pre-M5 synchronous one-submission behavior.
pub const DEFAULT_INFLIGHT_CAPACITY: usize = 1;
/// Maximum referenced handles recorded per in-flight submission slot.
pub const MAX_INFLIGHT_HANDLES: usize = 4;

/// Public view of one in-flight table slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InflightSlotReport {
    pub active: bool,
    pub fence: Option<FenceId>,
    pub node: u32,
    pub handles: [Option<TensorHandle>; MAX_INFLIGHT_HANDLES],
    pub handle_count: u8,
    pub has_source_pin: bool,
    pub held: BackendBufferBreakdown,
    pub wait_budget_ticks: u64,
}

impl Default for InflightSlotReport {
    fn default() -> Self {
        Self {
            active: false,
            fence: None,
            node: 0,
            handles: [None; MAX_INFLIGHT_HANDLES],
            handle_count: 0,
            has_source_pin: false,
            held: BackendBufferBreakdown::new(),
            wait_budget_ticks: 0,
        }
    }
}

/// Public report of the fixed-capacity in-flight submission table.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InflightTableReport {
    pub capacity: usize,
    pub active: usize,
    pub free: usize,
    pub held: BackendBufferBreakdown,
    pub slots: Vec<InflightSlotReport>,
}

/// Internal fixed-capacity in-flight slot. A slot owns its hold reservation
/// view and, when present, the paged source pin token until confirmed release.
#[derive(Debug)]
pub(crate) struct InflightSlot {
    pub active: bool,
    pub fence: Option<FenceId>,
    pub node: u32,
    pub handles: [Option<TensorHandle>; MAX_INFLIGHT_HANDLES],
    pub handle_count: u8,
    pub source_pin: Option<OwnedPinToken>,
    pub held: BackendBufferBreakdown,
    pub wait_budget_ticks: u64,
}

impl Default for InflightSlot {
    fn default() -> Self {
        Self {
            active: false,
            fence: None,
            node: 0,
            handles: [None; MAX_INFLIGHT_HANDLES],
            handle_count: 0,
            source_pin: None,
            held: BackendBufferBreakdown::new(),
            wait_budget_ticks: 0,
        }
    }
}

/// Fixed-capacity table tracking admitted in-flight accelerator submissions.
/// Preallocated at attach, allocated no further in the decode path.
#[derive(Debug, Default)]
pub(crate) struct InflightSubmissionTable {
    slots: Vec<InflightSlot>,
}

impl InflightSubmissionTable {
    pub(crate) fn new(capacity: usize) -> Result<Self, InferenceError> {
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(capacity)
            .map_err(|_| InferenceError::AllocFailed)?;
        for _ in 0..capacity {
            slots.push(InflightSlot::default());
        }
        Ok(Self { slots })
    }

    pub(crate) fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn active_count(&self) -> usize {
        self.slots.iter().filter(|slot| slot.active).count()
    }

    pub(crate) fn free_count(&self) -> usize {
        self.capacity().saturating_sub(self.active_count())
    }

    pub(crate) fn any_active(&self) -> bool {
        self.slots.iter().any(|slot| slot.active)
    }

    pub(crate) fn has_free_slot(&self) -> bool {
        self.slots.iter().any(|slot| !slot.active)
    }

    pub(crate) fn slot(&self, index: usize) -> Option<&InflightSlot> {
        self.slots.get(index)
    }

    pub(crate) fn reserve(
        &mut self,
        node: u32,
        handles: &[Option<TensorHandle>],
        source_pin: &mut Option<OwnedPinToken>,
        held: BackendBufferBreakdown,
        wait_budget_ticks: u64,
    ) -> Option<usize> {
        let index = self.slots.iter().position(|slot| !slot.active)?;
        let slot = &mut self.slots[index];
        *slot = InflightSlot {
            active: true,
            fence: None,
            node,
            handles: [None; MAX_INFLIGHT_HANDLES],
            handle_count: 0,
            source_pin: source_pin.take(),
            held,
            wait_budget_ticks,
        };
        for (i, handle) in handles.iter().take(MAX_INFLIGHT_HANDLES).enumerate() {
            if let Some(handle) = *handle {
                slot.handles[i] = Some(handle);
                slot.handle_count = slot.handle_count.saturating_add(1);
            }
        }
        Some(index)
    }

    pub(crate) fn set_fence(&mut self, index: usize, fence: FenceId) {
        if let Some(slot) = self.slots.get_mut(index) {
            if slot.active {
                slot.fence = Some(fence);
            }
        }
    }

    pub(crate) fn find_by_fence(&self, fence: FenceId) -> Option<usize> {
        self.slots
            .iter()
            .position(|slot| slot.active && slot.fence == Some(fence))
    }

    pub(crate) fn release_slot(&mut self, index: usize) -> Option<OwnedPinToken> {
        let slot = self.slots.get_mut(index)?;
        if !slot.active {
            return None;
        }
        let pin = slot.source_pin.take();
        *slot = InflightSlot::default();
        pin
    }

    pub(crate) fn aggregate(&self) -> InflightHoldReport {
        let mut report = InflightHoldReport::new();
        for slot in self.slots.iter().filter(|slot| slot.active) {
            report.active = true;
            if report.fence.is_none() {
                report.fence = slot.fence;
            }
            for class in BackendBufferClass::ALL {
                report.held.add(class, slot.held.get(class));
            }
        }
        report
    }

    pub(crate) fn report(&self) -> InflightTableReport {
        let mut slots = Vec::with_capacity(self.slots.len());
        let mut active = 0usize;
        let mut held = BackendBufferBreakdown::new();
        for slot in &self.slots {
            if slot.active {
                active += 1;
                for class in BackendBufferClass::ALL {
                    held.add(class, slot.held.get(class));
                }
            }
            slots.push(InflightSlotReport {
                active: slot.active,
                fence: slot.fence,
                node: slot.node,
                handles: slot.handles,
                handle_count: slot.handle_count,
                has_source_pin: slot.source_pin.is_some(),
                held: slot.held,
                wait_budget_ticks: slot.wait_budget_ticks,
            });
        }
        InflightTableReport {
            capacity: self.capacity(),
            active,
            free: self.capacity().saturating_sub(active),
            held,
            slots,
        }
    }
}

/// Single classification of a weight matrix type: the interleaved layouts are
/// repacked weights, every other tensor type is plain weights.
fn weight_category(ty: GgmlType) -> usize {
    if ty.is_interleaved() {
        REPACKED_WEIGHTS
    } else {
        WEIGHTS
    }
}

/// Fills the model-weight entries (`Weights`, `RepackedWeights`) of `out`.
///
/// Visits every weight matrix of both architectures through the model's
/// matrix visitor and classifies each one with [`weight_category`]. The
/// remainder of `Model::weight_bytes()` (norm vectors and other non-matrix
/// tensors) is reported under `Weights`. Tied embedding views share one buffer
/// and are counted once.
pub fn fill_model_weights<'a>(model: &mut Model<'a>, out: &mut [u64; LEDGER_LEN]) {
    if model.is_paged() {
        // Paged models hold only descriptors + small tensors; their logical
        // `weight_bytes()` is the full file tensor size, not resident memory.
        // Callers with a provider use `fill_paged_model_weights` instead.
        out[WEIGHTS] = 0;
        out[REPACKED_WEIGHTS] = 0;
        return;
    }
    let total = model.weight_bytes();
    let mut by_category = [0u64; LEDGER_LEN];
    let mut seen_matrix_bytes = 0u64;
    let mut prev: Option<(*const u8, usize)> = None;
    let mut visit = |w: &mut WeightMatrix<'a>| -> Result<(), InferenceError> {
        let data = w.held_data();
        let key = (data.as_ptr(), data.len());
        // Tied embeddings visit the same buffer twice (adjacent views).
        if prev == Some(key) {
            return Ok(());
        }
        prev = Some(key);
        let len = data.len() as u64;
        let cat = weight_category(w.ty());
        by_category[cat] = by_category[cat].saturating_add(len);
        seen_matrix_bytes = seen_matrix_bytes.saturating_add(len);
        Ok(())
    };
    let _ = model.for_each_matrix_mut(&mut visit);
    let non_matrix = total.saturating_sub(seen_matrix_bytes);
    out[WEIGHTS] = by_category[WEIGHTS].saturating_add(non_matrix);
    out[REPACKED_WEIGHTS] = by_category[REPACKED_WEIGHTS];
}

/// Fills the model-weight entries for a paged model from the provider's
/// [`PagedStats`](paged_weights::PagedStats) and configured cache budget,
/// instead of the full logical file size reported by `Model::weight_bytes()`.
///
/// * `Weights` = frame-cache bytes in use (`cache_live_bytes`, capped at the
///   provider's `budget_bytes`) + resident small tensors
///   (`small_weight_bytes`, i.e. norms/conv/SSM vectors loaded once per D3);
/// * `Metadata` = provider header/descriptor metadata bytes;
/// * `RepackedWeights` = 0 (paged models refuse Q4_0x4/Q8_0x4 repacking);
/// * `StorageCache` stays 0 because the live frame cache is already the
///   resident weight bytes above (never double-counted).
pub fn fill_paged_model_weights(
    stats: &paged_weights::PagedStats,
    budget_bytes: u64,
    out: &mut [u64; LEDGER_LEN],
) {
    let cache_live = stats.cache_live_bytes.min(budget_bytes);
    out[WEIGHTS] = stats.small_weight_bytes.saturating_add(cache_live);
    out[REPACKED_WEIGHTS] = 0;
    out[METADATA] = stats.metadata_bytes;
}

/// Fills the session-state entries (`KvCache`, `RecurrentState`,
/// `ConvHistory`, `Scratch`) of `out`.
///
/// For Llama only the KV cache and scratch exist (recurrent/conv stay 0). For
/// Qwen3.5 the attention KV cache, DeltaNet recurrent state, causal-conv
/// history and scratch are reported separately; their sum still equals
/// `Session::memory().kv_cache_bytes + scratch_bytes`.
pub fn fill_session_memory(session: &Session<'_, '_>, out: &mut [u64; LEDGER_LEN]) {
    match &session.state {
        SessionState::Llama(ls) => {
            out[KV_CACHE] = ls.kv_cache_bytes;
            out[SCRATCH] = ls.scratch_bytes;
        }
        SessionState::Qwen35(q) => {
            let (kv, recurrent, conv, scratch) = q.memory_parts();
            out[KV_CACHE] = kv;
            out[RECURRENT_STATE] = recurrent;
            out[CONV_HISTORY] = conv;
            out[SCRATCH] = scratch;
        }
        SessionState::Lfm3(s) => {
            let (kv, conv) = s.state_bytes();
            out[KV_CACHE] = kv;
            out[CONV_HISTORY] = conv;
            out[SCRATCH] = s.memory().scratch_bytes;
        }
    }
    out[BACKEND_BUFFERS] = out[BACKEND_BUFFERS].saturating_add(session.accelerator_memory());
}

/// Adds a turn-boundary recurrent-state checkpoint snapshot's bytes to the
/// `RecurrentState` and `ConvHistory` categories (decision 2 of phase 20 D2:
/// the snapshot is an exact copy of those buffers, so it is classified with
/// them rather than under `Temporary`). Zero values add nothing.
pub fn fill_checkpoint_memory(recurrent_bytes: u64, conv_bytes: u64, out: &mut [u64; LEDGER_LEN]) {
    out[RECURRENT_STATE] = out[RECURRENT_STATE].saturating_add(recurrent_bytes);
    out[CONV_HISTORY] = out[CONV_HISTORY].saturating_add(conv_bytes);
}

/// Fills the session-state entries plus the conversation's admitted
/// checkpoint snapshot (if any) into `out`. Frontends that own a
/// [`crate::conversation::Conversation`] use this instead of
/// [`fill_session_memory`] so the single checkpoint is counted under
/// `RecurrentState` + `ConvHistory`.
pub fn fill_conversation_memory(
    conversation: &crate::conversation::Conversation<'_, '_, '_, '_>,
    out: &mut [u64; LEDGER_LEN],
) {
    fill_session_memory(conversation.session(), out);
    let (recurrent_bytes, conv_bytes) = conversation.checkpoint_memory_bytes();
    fill_checkpoint_memory(recurrent_bytes, conv_bytes, out);
}

/// Adds what a Qwen3.5 model owns on the heap beyond its weight matrices to
/// the `Metadata` entry: the f32 copies of the small tensors (resident only; a
/// paged provider reports its own), the layer descriptors and the rotation
/// tables. Call after [`fill_model_weights`] or
/// [`fill_paged_model_weights`], which set rather than add. Other
/// architectures add nothing.
pub fn fill_model_metadata(model: &Model<'_>, out: &mut [u64; LEDGER_LEN]) {
    if let crate::Arch::Qwen35(w) = &model.arch {
        let (copies, tables) = w.heap_bytes();
        let copies = if w.is_paged() { 0 } else { copies };
        out[METADATA] = out[METADATA].saturating_add(copies.saturating_add(tables));
    }
    if let crate::Arch::Lfm3(w) = &model.arch {
        out[METADATA] = out[METADATA].saturating_add(w.heap_bytes());
    }
}

/// Fills the `Tokenizer` entry of `out` from `Tokenizer::heap_bytes()`, which
/// is an estimate of the tokenizer's owned heap allocations.
pub fn fill_tokenizer_bytes(tokenizer: &tokenizer::Tokenizer, out: &mut [u64; LEDGER_LEN]) {
    out[TOKENIZER] = tokenizer.heap_bytes() as u64;
}

/// Typed refusal returned by [`admit_session_plan`].
///
/// Mirrors `telemetry::memory::ContiguousAdmission::Refused` and additionally
/// records the exact plan total and the configured budget so every frontend can
/// name both in its refusal message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionAdmissionRefusal {
    /// Index into [`SessionPlan::buffers`] of the buffer that did not fit.
    pub index: usize,
    /// Static name of the refused buffer.
    pub buffer_name: &'static str,
    /// Bytes requested by the refused buffer.
    pub bytes: u64,
    /// Sum of every buffer in the plan.
    pub plan_total_bytes: u64,
    /// Configured budget, when one exists.
    pub budget: Option<u64>,
    /// Remaining budget headroom at the point of refusal, when a budget exists.
    pub budget_headroom: Option<u64>,
    /// Largest contiguous free block observed by the caller, when measured.
    pub largest_free_block: Option<u64>,
}

impl SessionAdmissionRefusal {
    /// Human-readable refusal naming the buffer, the plan total and the
    /// largest free block (or `N/A` when no observation was supplied).
    pub fn message(&self) -> String {
        let largest = match self.largest_free_block {
            Some(v) => format!("{} bytes", v),
            None => String::from("N/A"),
        };
        let budget = match self.budget {
            Some(v) => format!("{} bytes", v),
            None => String::from("N/A"),
        };
        let headroom = match self.budget_headroom {
            Some(v) => format!("{} bytes", v),
            None => String::from("N/A"),
        };
        format!(
            "session buffer {} needs {} bytes but largest free block is {} (plan total {} bytes, budget {}, budget headroom {}; total free memory alone is not proof of contiguous space)",
            self.buffer_name,
            self.bytes,
            largest,
            self.plan_total_bytes,
            budget,
            headroom,
        )
    }
}

/// Runs the contract-8 contiguous-allocation admission gate for `plan`.
///
/// Same eager semantics as `telemetry::memory::admit_contiguous`: each admitted
/// buffer consumes budget headroom and only `largest_free_block - bytes` of the
/// largest observed block is assumed to remain contiguous for later buffers.
/// `budget` and `largest_free_block` are both optional; without either
/// observation the sequence is admitted and the caller relies on Session::new's
/// fallible allocation.
pub fn admit_session_plan(
    plan: &SessionPlan,
    budget: Option<u64>,
    largest_free_block: Option<u64>,
) -> Result<(), SessionAdmissionRefusal> {
    let mut live = 0u64;
    let mut largest = largest_free_block;
    for (index, buffer) in plan.buffers().iter().enumerate() {
        let over_budget = match budget {
            Some(limit) => buffer.bytes > limit.saturating_sub(live),
            None => false,
        };
        let fragmented = match largest {
            Some(limit) => buffer.bytes > limit,
            None => false,
        };
        if over_budget || fragmented {
            return Err(SessionAdmissionRefusal {
                index,
                buffer_name: buffer.name,
                bytes: buffer.bytes,
                plan_total_bytes: plan.total_bytes(),
                budget,
                budget_headroom: budget.map(|limit| limit.saturating_sub(live)),
                largest_free_block,
            });
        }
        live = live.saturating_add(buffer.bytes);
        largest = largest.map(|limit| limit.saturating_sub(buffer.bytes));
    }
    Ok(())
}

/// Writes the sizes of the heap's free blocks, in the order it searches them,
/// and returns how many it wrote. Blocks that do not fit in the slice or are
/// too small to matter are left out, which only makes an admission stricter.
pub type FreeBlocksFn = fn(&mut [u64]) -> usize;

/// [`admit_session_plan`] over every free block, each buffer in the first that
/// holds it as the heap does it, instead of
/// the largest one alone: a session's buffers need not lie in one block.
/// `free` is used up as the buffers are placed.
pub fn admit_session_plan_in(
    plan: &SessionPlan,
    budget: Option<u64>,
    free: &mut [u64],
) -> Result<(), SessionAdmissionRefusal> {
    let largest_free_block = Some(free.iter().copied().max().unwrap_or(0));
    let mut live = 0u64;
    for (index, buffer) in plan.buffers().iter().enumerate() {
        let headroom = budget.map(|limit| limit.saturating_sub(live));
        let block = free.iter_mut().find(|size| **size >= buffer.bytes);
        match block {
            Some(size) if headroom.is_none_or(|h| buffer.bytes <= h) => *size -= buffer.bytes,
            _ => {
                return Err(SessionAdmissionRefusal {
                    index,
                    buffer_name: buffer.name,
                    bytes: buffer.bytes,
                    plan_total_bytes: plan.total_bytes(),
                    budget,
                    budget_headroom: headroom,
                    largest_free_block,
                });
            }
        }
        live = live.saturating_add(buffer.bytes);
    }
    Ok(())
}

/// Plans `model` with `opts` and runs [`admit_session_plan`] before any
/// session allocation. The returned plan may be dropped before `Session::new`.
pub fn plan_and_admit_session(
    model: &Model<'_>,
    opts: &SessionOptions,
    budget: Option<u64>,
    largest_free_block: Option<u64>,
) -> Result<SessionPlan, PlanAdmissionError> {
    let plan = Session::plan(model, opts).map_err(PlanAdmissionError::Plan)?;
    admit_session_plan(&plan, budget, largest_free_block).map_err(PlanAdmissionError::Refused)?;
    Ok(plan)
}

/// Error from [`plan_and_admit_session`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanAdmissionError {
    /// [`Session::plan`] refused (for example `OutOfMemoryBudget`).
    Plan(InferenceError),
    /// Contiguous admission refused a planned buffer.
    Refused(SessionAdmissionRefusal),
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use crate::SessionOptions;
    use model_format::{Gguf, Limits};
    use std::path::{Path, PathBuf};

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn model_path(root: &Path, filename: &str) -> Option<PathBuf> {
        [
            root.join("models").join(filename),
            root.join("tools/models/.cache/models").join(filename),
        ]
        .into_iter()
        .find(|p| p.exists())
    }

    fn check_model_totals(filename: &str, expect_qwen: bool) {
        let root = repo_root();
        let Some(path) = model_path(&root, filename) else {
            std::println!("skipping memory ledger test: {filename} not found");
            return;
        };
        let bytes: &'static mut [u8] =
            std::boxed::Box::leak(std::fs::read(&path).unwrap().into_boxed_slice());
        // Exercise the repacked path too, as the hosted CLI does on DotProd
        // hosts; the ledger must still sum to the memory-line total and the
        // in-place repack must not change the logical weight bytes.
        let mut shards = [&mut bytes[..]];
        let proof4 = crate::repack_q4_0x4(&mut shards, &Limits::default(), &mut || true).unwrap();
        let proof8 = crate::repack_q8_0x4(&mut shards, &Limits::default(), &mut || true).unwrap();
        let gguf = Gguf::parse(&bytes[..], &Limits::default()).unwrap();
        let mut model = Model::load(&gguf).unwrap();
        assert_eq!(model.is_qwen35(), expect_qwen);
        model.adopt_q4_0x4(&proof4).unwrap();
        model.adopt_q8_0x4(&proof8).unwrap();
        let mut out = [0u64; LEDGER_LEN];
        fill_model_weights(&mut model, &mut out);
        assert!(
            out[REPACKED_WEIGHTS] > 0,
            "{filename}: expected repacked matrices to be reported as RepackedWeights"
        );
        assert!(
            out[WEIGHTS] > 0,
            "{filename}: non-repacked weights (norms/other tensors) stay under Weights"
        );
        let tokenizer = tokenizer::Tokenizer::from_gguf(&gguf).unwrap();
        fill_tokenizer_bytes(&tokenizer, &mut out);
        assert!(out[TOKENIZER] > 0, "{filename}: tokenizer bytes missing");
        assert_eq!(out[TOKENIZER], tokenizer.heap_bytes() as u64);

        let context_len = model.config.max_seq_len.min(4096);
        let session = Session::new(
            &model,
            SessionOptions {
                kv_type: crate::KvType::F32,
                context_len,
                max_bytes: u64::MAX,
            },
        )
        .unwrap();
        fill_session_memory(&session, &mut out);

        let mem = session.memory();
        assert_eq!(
            out[WEIGHTS].saturating_add(out[REPACKED_WEIGHTS]),
            model.weight_bytes(),
            "{filename}: weight categories must sum to the memory-line weights"
        );
        assert_eq!(
            out[KV_CACHE]
                .saturating_add(out[RECURRENT_STATE])
                .saturating_add(out[CONV_HISTORY]),
            mem.kv_cache_bytes,
            "{filename}: state categories must sum to the memory-line kv_cache"
        );
        assert_eq!(
            out[SCRATCH], mem.scratch_bytes,
            "{filename}: scratch must equal the memory-line scratch"
        );
        if expect_qwen {
            assert!(out[KV_CACHE] > 0, "{filename}: missing attention KV cache");
            assert!(
                out[RECURRENT_STATE] > 0,
                "{filename}: missing Qwen3.5 recurrent state"
            );
            assert!(
                out[CONV_HISTORY] > 0,
                "{filename}: missing Qwen3.5 conv history"
            );
            assert!(
                out[KV_CACHE] < mem.kv_cache_bytes,
                "{filename}: KV cache must exclude recurrent/conv state"
            );
        } else {
            assert_eq!(out[RECURRENT_STATE], 0);
            assert_eq!(out[CONV_HISTORY], 0);
            assert_eq!(out[KV_CACHE], mem.kv_cache_bytes);
        }

        // Live total equals memory-line weights + kv_cache + scratch, plus
        // the tokenizer estimate.
        let live = out.iter().fold(0u64, |acc, &v| acc.saturating_add(v));
        assert_eq!(
            live,
            model
                .weight_bytes()
                .saturating_add(mem.kv_cache_bytes)
                .saturating_add(mem.scratch_bytes)
                .saturating_add(out[TOKENIZER]),
            "{filename}: ledger total must match memory line plus tokenizer"
        );
    }

    #[test]
    fn a_session_may_lie_in_several_free_blocks() {
        let mut plan = SessionPlan::new();
        for bytes in [70, 40, 30, 20] {
            plan.push("b", crate::SessionBufferClass::Scratch, bytes)
                .unwrap();
        }
        // 160 bytes: no block holds them all, two do.
        assert!(admit_session_plan(&plan, None, Some(100)).is_err());
        assert!(admit_session_plan_in(&plan, None, &mut [60, 100]).is_ok());
        // First fit puts the 40 and the 20 in the first block, 70 and 30 in the second.
        assert!(admit_session_plan_in(&plan, None, &mut [60, 99]).is_err());
        assert!(admit_session_plan_in(&plan, Some(160), &mut [60, 100]).is_ok());
        let refusal = admit_session_plan_in(&plan, Some(159), &mut [60, 100]).unwrap_err();
        assert_eq!((refusal.index, refusal.budget_headroom), (3, Some(19)));
        assert_eq!(refusal.largest_free_block, Some(100));
        assert!(admit_session_plan_in(&plan, None, &mut []).is_err());
    }

    #[test]
    fn llama_ledger_categories_and_totals() {
        check_model_totals("smollm2-135m-instruct-q4_0.gguf", false);
    }

    #[test]
    fn qwen35_ledger_categories_and_totals() {
        check_model_totals("qwen3.5-0.8b-q4_0.gguf", true);
    }

    #[test]
    fn llama_q8_ledger_categories_and_totals() {
        check_model_totals("smollm2-135m-q8_0.gguf", false);
    }

    fn push_str(out: &mut std::vec::Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    fn kv_str(out: &mut std::vec::Vec<u8>, key: &str, val: &str) {
        push_str(out, key);
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(out, val);
    }
    fn kv_u32(out: &mut std::vec::Vec<u8>, key: &str, val: u32) {
        push_str(out, key);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    }
    fn kv_f32(out: &mut std::vec::Vec<u8>, key: &str, val: f32) {
        push_str(out, key);
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    }

    fn push_mat(
        entries: &mut std::vec::Vec<(std::string::String, std::vec::Vec<u64>, std::vec::Vec<f32>)>,
        name: std::string::String,
        rows: usize,
        cols: usize,
        make: &mut impl FnMut(usize, f32) -> std::vec::Vec<f32>,
    ) {
        entries.push((
            name,
            std::vec![cols as u64, rows as u64],
            make(rows * cols, 0.2),
        ));
    }

    /// Minimal synthetic Llama Q4_0-less (F32) fixture for the paged ledger
    /// unit test (no model file dependency).
    fn build_tiny_llama() -> std::vec::Vec<u8> {
        const VOCAB: usize = 8;
        const DIM: usize = 8;
        const HIDDEN: usize = 8;
        const N_LAYERS: usize = 1;
        const N_HEADS: usize = 1;
        const N_KV_HEADS: usize = 1;
        const HEAD_DIM: usize = 8;
        const MAX_SEQ: usize = 8;
        let mut entries: std::vec::Vec<(
            std::string::String,
            std::vec::Vec<u64>,
            std::vec::Vec<f32>,
        )> = std::vec::Vec::new();
        let mut seed = 0u64;
        let mut make = |n: usize, scale: f32| -> std::vec::Vec<f32> {
            seed = seed.wrapping_add(1);
            let mut x = seed;
            let mut v = std::vec::Vec::with_capacity(n);
            for _ in 0..n {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((x >> 33) as u32) as f32 / (u32::MAX as f32 * 0.5) - 1.0;
                v.push(u * scale);
            }
            v
        };
        push_mat(
            &mut entries,
            "token_embd.weight".into(),
            VOCAB,
            DIM,
            &mut make,
        );
        push_mat(&mut entries, "output.weight".into(), VOCAB, DIM, &mut make);
        entries.push((
            "output_norm.weight".into(),
            std::vec![DIM as u64],
            make(DIM, 0.05),
        ));
        for i in 0..N_LAYERS {
            entries.push((
                std::format!("blk.{i}.attn_norm.weight"),
                std::vec![DIM as u64],
                make(DIM, 0.05),
            ));
            entries.push((
                std::format!("blk.{i}.ffn_norm.weight"),
                std::vec![DIM as u64],
                make(DIM, 0.05),
            ));
            push_mat(
                &mut entries,
                std::format!("blk.{i}.attn_q.weight"),
                DIM,
                DIM,
                &mut make,
            );
            push_mat(
                &mut entries,
                std::format!("blk.{i}.attn_k.weight"),
                DIM,
                DIM,
                &mut make,
            );
            push_mat(
                &mut entries,
                std::format!("blk.{i}.attn_v.weight"),
                DIM,
                DIM,
                &mut make,
            );
            push_mat(
                &mut entries,
                std::format!("blk.{i}.attn_output.weight"),
                DIM,
                DIM,
                &mut make,
            );
            push_mat(
                &mut entries,
                std::format!("blk.{i}.ffn_gate.weight"),
                HIDDEN,
                DIM,
                &mut make,
            );
            push_mat(
                &mut entries,
                std::format!("blk.{i}.ffn_up.weight"),
                HIDDEN,
                DIM,
                &mut make,
            );
            push_mat(
                &mut entries,
                std::format!("blk.{i}.ffn_down.weight"),
                DIM,
                HIDDEN,
                &mut make,
            );
        }
        let mut offsets = std::vec::Vec::new();
        let mut off = 0u64;
        for (_, _, data) in &entries {
            offsets.push(off);
            off = (off + (data.len() * 4) as u64).div_ceil(32) * 32;
        }
        let mut out = std::vec::Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        out.extend_from_slice(&11u64.to_le_bytes());
        let mut kv = std::vec::Vec::new();
        kv_str(&mut kv, "general.architecture", "llama");
        push_str(&mut kv, "tokenizer.ggml.tokens");
        kv.extend_from_slice(&9u32.to_le_bytes());
        kv.extend_from_slice(&8u32.to_le_bytes());
        kv.extend_from_slice(&(VOCAB as u64).to_le_bytes());
        for i in 0..VOCAB {
            push_str(&mut kv, &std::format!("t{i}"));
        }
        kv_u32(&mut kv, "llama.embedding_length", DIM as u32);
        kv_u32(&mut kv, "llama.feed_forward_length", HIDDEN as u32);
        kv_u32(&mut kv, "llama.block_count", N_LAYERS as u32);
        kv_u32(&mut kv, "llama.attention.head_count", N_HEADS as u32);
        kv_u32(&mut kv, "llama.attention.head_count_kv", N_KV_HEADS as u32);
        kv_u32(&mut kv, "llama.context_length", MAX_SEQ as u32);
        kv_f32(&mut kv, "llama.rope.freq_base", 10_000.0);
        kv_f32(&mut kv, "llama.attention.layer_norm_rms_epsilon", 1e-5);
        kv_u32(&mut kv, "llama.rope.dimension_count", HEAD_DIM as u32);
        out.extend_from_slice(&kv);
        for ((name, dims, _), offset) in entries.iter().zip(offsets.iter()) {
            push_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
        }
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        let data_start = out.len();
        for ((_, _, data), offset) in entries.iter().zip(offsets.iter()) {
            let want = data_start + *offset as usize;
            if out.len() < want {
                out.resize(want, 0);
            }
            for &v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    struct MemShard(std::vec::Vec<u8>);

    impl paged_weights::ShardStore for MemShard {
        fn shard_count(&self) -> u32 {
            1
        }
        fn size(&mut self, shard: u32) -> Result<u64, storage_api::StorageError> {
            if shard == 0 {
                Ok(self.0.len() as u64)
            } else {
                Err(storage_api::StorageError::BadPath)
            }
        }
        fn read_exact_at(
            &mut self,
            shard: u32,
            offset: u64,
            buf: &mut [u8],
        ) -> Result<(), storage_api::StorageError> {
            if shard != 0 {
                return Err(storage_api::StorageError::BadPath);
            }
            let start = usize::try_from(offset)
                .map_err(|_| storage_api::StorageError::Corrupt(paged_weights::SHORT_READ))?;
            let end = start
                .checked_add(buf.len())
                .ok_or(storage_api::StorageError::Corrupt(
                    paged_weights::SHORT_READ,
                ))?;
            let data = self
                .0
                .get(start..end)
                .ok_or(storage_api::StorageError::Corrupt(
                    paged_weights::SHORT_READ,
                ))?;
            buf.copy_from_slice(data);
            Ok(())
        }
    }

    #[test]
    fn paged_model_ledger_counts_resident_bytes_not_file_size() {
        use crate::{NoHook, Session};
        use paged_weights::{CacheConfig, HeaderLimits, PagedWeights};
        let bytes = build_tiny_llama();
        let budget = 512u64;
        let frame = 128u32;
        let mut provider = PagedWeights::open(
            std::boxed::Box::new(MemShard(bytes)),
            CacheConfig {
                budget_bytes: budget,
                max_frame_bytes: frame,
            },
            &HeaderLimits::default(),
        )
        .unwrap();
        let mut model = Model::load_paged(&mut provider).unwrap();
        assert!(model.is_paged());
        assert!(!model.is_qwen35());
        let logical = model.weight_bytes();
        assert!(logical > budget);

        // `fill_model_weights` never reports the full logical file size for a
        // paged model; callers with a provider use the paged fill below.
        let mut unaccounted = [0u64; LEDGER_LEN];
        fill_model_weights(&mut model, &mut unaccounted);
        assert_eq!(unaccounted[WEIGHTS], 0);
        assert_eq!(unaccounted[REPACKED_WEIGHTS], 0);

        let backend = backend_scalar::Scalar;
        let pool = platform_api::InlinePool;
        let mut session = Session::new(
            &model,
            SessionOptions {
                kv_type: crate::KvType::F32,
                context_len: 4,
                max_bytes: u64::MAX,
            },
        )
        .unwrap();
        session
            .prefill_paged(&[1], &backend, &pool, &mut NoHook, &mut provider)
            .unwrap();
        let stats = provider.stats();
        assert!(stats.cache_live_bytes > 0);
        assert!(stats.small_weight_bytes > 0);
        assert!(stats.cache_live_bytes <= budget);

        let mut out = [0u64; LEDGER_LEN];
        fill_paged_model_weights(&stats, budget, &mut out);
        assert_eq!(
            out[WEIGHTS],
            stats.cache_live_bytes + stats.small_weight_bytes,
            "resident paged weights = frame cache in use + resident small tensors"
        );
        assert!(out[WEIGHTS] < logical);
        assert_eq!(out[METADATA], stats.metadata_bytes);
        assert_eq!(out[REPACKED_WEIGHTS], 0);
        assert_eq!(out[STORAGE_CACHE], 0);
        std::println!(
            "paged ledger: weights={} metadata={} logical_weight_bytes={} budget={} cache_live={} small={}",
            out[WEIGHTS],
            out[METADATA],
            logical,
            budget,
            stats.cache_live_bytes,
            stats.small_weight_bytes
        );
    }

    #[test]
    fn session_plan_admission_refusal_names_total_and_largest_block() {
        let bytes = build_tiny_llama();
        let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&gguf).unwrap();
        let opts = SessionOptions {
            kv_type: crate::KvType::F32,
            context_len: 4,
            max_bytes: u64::MAX,
        };
        let plan = Session::plan(&model, &opts).unwrap();
        assert!(plan.total_bytes() > 0);
        admit_session_plan(&plan, None, Some(plan.total_bytes())).unwrap();
        let refusal = admit_session_plan(&plan, None, Some(plan.total_bytes() - 1)).unwrap_err();
        assert_eq!(refusal.plan_total_bytes, plan.total_bytes());
        assert_eq!(refusal.largest_free_block, Some(plan.total_bytes() - 1));
        assert_eq!(refusal.buffer_name, plan.buffers()[refusal.index].name);
        assert_eq!(refusal.bytes, plan.buffers()[refusal.index].bytes);
        let message = refusal.message();
        assert!(message.contains(&std::format!("plan total {} bytes", plan.total_bytes())));
        assert!(message.contains(&std::format!(
            "largest free block is {} bytes",
            plan.total_bytes() - 1
        )));
    }
}

#[cfg(test)]
mod inflight_table_tests {
    use super::*;
    use backend_api::{Alignment, DeviceClass};

    #[test]
    fn fixed_capacity_inflight_table_tracks_slots_and_reports_holds() {
        let mut table = InflightSubmissionTable::new(2).unwrap();
        assert_eq!(table.capacity(), 2);
        assert_eq!(table.active_count(), 0);
        assert_eq!(table.free_count(), 2);
        let handle = TensorHandle {
            slot: 1,
            generation: 1,
            len_bytes: 64,
            alignment: Alignment::BYTE,
        };
        let mut held = BackendBufferBreakdown::new();
        held.add(BackendBufferClass::DeviceBuffer, 128);
        let mut pin = None;
        assert_eq!(
            table.reserve(7, &[Some(handle)], &mut pin, held, 42),
            Some(0)
        );
        assert_eq!(table.reserve(8, &[], &mut pin, held, 43), Some(1));
        assert_eq!(table.reserve(9, &[], &mut pin, held, 44), None);
        table.set_fence(0, FenceId(3));
        let report = table.report();
        assert_eq!((report.capacity, report.active, report.free), (2, 2, 0));
        assert_eq!(report.held.total(), 256);
        assert_eq!(report.slots[0].node, 7);
        assert_eq!(report.slots[0].fence, Some(FenceId(3)));
        assert_eq!(report.slots[0].handle_count, 1);
        assert_eq!(report.slots[0].handles[0], Some(handle));
        assert_eq!(report.slots[0].wait_budget_ticks, 42);
        assert_eq!(report.slots[1].node, 8);
        assert_eq!(report.slots[1].fence, None);
        let aggregate = table.aggregate();
        assert!(aggregate.active);
        assert_eq!(aggregate.fence, Some(FenceId(3)));
        assert_eq!(aggregate.held.total(), 256);
        assert!(table.release_slot(0).is_none());
        assert_eq!(table.active_count(), 1);
        assert_eq!(table.free_count(), 1);
        assert_eq!(table.reserve(9, &[], &mut pin, held, 44), Some(0));
        // Class aggregate helper remains consistent for one slot.
        let one = BackendBufferBreakdown::new();
        assert_eq!(one.prepared_total(DeviceClass::Cpu), 0);
    }
}
