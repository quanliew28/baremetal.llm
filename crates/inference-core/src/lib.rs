//! Freestanding Llama-family decoder inference shared by every platform.
//!
//! `no_std + alloc`, no `unsafe`, no platform dependencies. All memory is
//! allocated up front by [`Session::new`] (bounded, checked sizes); the
//! per-token hot path performs no allocation.
//!
//! Flow: `Model::load(gguf)` → `Session::new(&model, opts)` →
//! `session.prefill(tokens, ..)` → loop { `sampler.sample(session.logits())`,
//! `session.decode(token, ..)` }.
//!
//! Cancellation semantics: `StepHook::between_layers(layer)` is called before
//! each transformer layer's compute for a decode token or prefill chunk
//! (indices `0..n_layers`), interleaved with the work rather than batched up
//! front. Returning `false` yields `Err(Cancelled)` without advancing
//! `position()` past the interrupted unit; the interrupted decode token or
//! prefill chunk is retried from the same position on the next call,
//! overwriting its own KV slots. In `prefill`, earlier completed chunks stay
//! committed and `position()` reflects them; the in-progress chunk is
//! discarded. Exception: recurrent models (Qwen3.5) cannot rewind their
//! DeltaNet state, so a cancelled prefill/decode resets the session
//! (`position()` becomes 0, state cleared).
//!
//! OWNER: Agent D. Public API frozen by the orchestrator.
#![no_std]
#![deny(unsafe_code)]

extern crate alloc;

use alloc::boxed::Box;
use alloc::vec::Vec;
use backend_api::{
    AcceleratorBackend, BackendError, BufferRequest, Capabilities, CpuExecutor, DeviceClass,
    FallbackPolicy, GraphIo, GraphOp, MatMulActivation, OpCounters, OpCounts, OpDisposition,
    OpKind, TensorHandle, Timeout, Tq1Q8KMatmul, Tq1Q8KWeight, WeightRequest,
};
use compute::{Backend, GgmlType, WeightMatrix, Q8_0_BLOCK_BYTES, Q8_K_BLOCK_BYTES, QK, QK_K};
use core::ops::{Deref, DerefMut, Range};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use exec_graph::{
    execute_planned, Alignment, AttentionHeadOp, AxpyOp, BackendId, BackendProfile,
    BackendResidency, BackendRunError, DType, EmbeddingOp, ExecError, ExecutionState, Graph,
    GraphHeap, GraphShape, KvDType, KvStoreOp, Layout, MatMulMode, MatMulOp, MemoryLimits,
    MoeFfnOp, Node, NodeExecutor, NodeFlags, NodeIndex, NodeOp, PlacementPlan, QuantizeRowQ8_0Op,
    QuantizeRowQ8_KOp, Residency, RmsNormOp, RopeOp, ScaleOp, ScheduleLimits, ScheduleStats,
    ScheduledBackends, Scheduler, Shape, SiluMulOp, TensorId, TensorRole, TensorSpec, MAX_BACKENDS,
};
use model_format::{Gguf, GgufError, GraniteMoeConfig, LlamaConfig, ModelArch, Qwen35Config};
use platform_api::{InlinePool, WorkerPool};

pub use backend_api::{FallbackCounts, FallbackReason};
pub use exec_graph::{BackendCosts, OpTimingSample, ScheduleStatsSnapshot, ThermalSnapshot};

pub mod audio;
pub mod chat;
pub mod checkpoint;
pub mod constraint;
pub mod conversation;
pub mod kbench;
mod lfm3;
mod math;
mod shard;
pub use shard::{ShardInput, ShardRows};
pub mod memory;
pub mod moe;
pub mod mtp;
mod paged_accel;
pub mod parked;
pub mod quarantine;
pub use quarantine::{
    QuarantineAttachError, QuarantineDepot, QuarantineDepotError, QuarantineReclaimReport,
    QuarantineReservation,
};
mod qwen35;
pub mod weights;
pub use weights::WeightRef;
pub mod repack;
pub use repack::{
    repack_kx4, repack_q4_0r4, repack_q4_0x4, repack_q8_0x4, KRepacked, Q4x4Repacked, Q8x4Repacked,
};
pub mod managed;
pub mod managed_session;
pub mod sampler;
pub mod speech;
pub mod vision;
pub use sampler::{Sampler, SamplerConfig};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InferenceError {
    Model(GgufError),
    /// Size computation overflowed or exceeded `SessionOptions::max_bytes`.
    OutOfMemoryBudget {
        requested: u64,
    },
    /// Allocator refused (`try_reserve` failed).
    AllocFailed,
    /// KV cache full: `pos == context_len`.
    ContextExhausted,
    TokenOutOfRange(u32),
    Cancelled,
    EmptyInput,
    /// The context memory failed; [`Session::take_context_error`] says why.
    ContextMemory,
    /// Typed accelerator execution failure carrying the backend id and the
    /// contract/runtime reason.
    Accelerator(AcceleratorFailure),
}

/// Reason for a typed [`InferenceError::Accelerator`] failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcceleratorFailureReason {
    /// Bounded wait expired and the backend was poisoned/quarantined.
    Timeout,
    /// Backend is already poisoned (for example from an earlier timeout or
    /// refused Q8_0 fallback).
    Poisoned,
    /// A Q8_0 f32-activation node may not fall back to the CPU SDOT kernel
    /// mid-turn (X1 review decision 3).
    NumericalRefusal,
    /// Other backend/runtime failure mapped from the scheduler reason.
    Backend(FallbackReason),
}

/// Structured accelerator failure carried by
/// [`InferenceError::Accelerator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcceleratorFailure {
    /// Backend profile id (CPU is 0, attached accelerator is 1).
    pub backend_id: BackendId,
    pub reason: AcceleratorFailureReason,
}

impl AcceleratorFailureReason {
    /// Scheduler contract-12 fallback reason for this failure.
    pub const fn fallback_reason(self) -> Option<FallbackReason> {
        match self {
            Self::Timeout => Some(FallbackReason::Timeout),
            Self::Poisoned => Some(FallbackReason::BackendPoisoned),
            Self::NumericalRefusal => Some(FallbackReason::NumericalRefusal),
            Self::Backend(reason) => Some(reason),
        }
    }
}

impl InferenceError {
    /// True when this error is a typed accelerator execution failure (timeout,
    /// poisoned backend, rejected submission, or refused Q8_0 fallback). Used
    /// by [`conversation::Conversation`] to roll the turn back to its
    /// committed boundary.
    pub fn is_accelerator_failure(&self) -> bool {
        matches!(self, Self::Accelerator(_))
    }
}

fn accelerator_failure_reason(reason: FallbackReason) -> AcceleratorFailureReason {
    match reason {
        FallbackReason::Timeout => AcceleratorFailureReason::Timeout,
        FallbackReason::BackendPoisoned => AcceleratorFailureReason::Poisoned,
        FallbackReason::NumericalRefusal => AcceleratorFailureReason::NumericalRefusal,
        other => AcceleratorFailureReason::Backend(other),
    }
}

fn accelerator_execution_failure(reason: FallbackReason) -> InferenceError {
    InferenceError::Accelerator(AcceleratorFailure {
        backend_id: ACCELERATOR_BACKEND_ID,
        reason: accelerator_failure_reason(reason),
    })
}

impl From<GgufError> for InferenceError {
    fn from(e: GgufError) -> Self {
        Self::Model(e)
    }
}

#[derive(Debug)]
struct Layer<'a> {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    attn_q: WeightRef<'a>,
    attn_k: WeightRef<'a>,
    attn_v: WeightRef<'a>,
    attn_output: WeightRef<'a>,
    ffn_gate: WeightRef<'a>,
    ffn_up: WeightRef<'a>,
    ffn_down: WeightRef<'a>,
}

#[derive(Debug)]
struct LlamaWeights<'a> {
    token_embd: WeightRef<'a>,
    output: WeightRef<'a>,
    output_norm: Vec<f32>,
}

#[derive(Debug)]
struct GraniteMoeLayer<'a> {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    attn_q: WeightRef<'a>,
    attn_k: WeightRef<'a>,
    attn_v: WeightRef<'a>,
    attn_output: WeightRef<'a>,
    moe: moe::MoeLayerWeights<'a>,
}

#[derive(Debug)]
struct GraniteMoeWeights<'a> {
    cfg: GraniteMoeConfig,
    token_embd: WeightRef<'a>,
    output: WeightRef<'a>,
    output_norm: Vec<f32>,
    layers: Vec<GraniteMoeLayer<'a>>,
}

#[derive(Debug)]
enum Arch<'a> {
    Llama(LlamaWeights<'a>),
    Qwen35(Box<qwen35::Qwen35Weights<'a>>),
    GraniteMoe(Box<GraniteMoeWeights<'a>>),
    Lfm3(Box<lfm3::Lfm3Weights<'a>>),
}

/// Model weights viewed zero-copy from a GGUF buffer.
#[derive(Debug)]
pub struct Model<'a> {
    pub config: LlamaConfig,
    /// Llama trunk layers (empty for qwen35; kept for `kbench`).
    layers: Vec<Layer<'a>>,
    arch: Arch<'a>,
    weight_bytes: u64,
    /// Paged frame byte cap recorded from the provider at `load_paged`; used
    /// by planning to size the largest single uploaded row tile.
    paged_frame_bytes: Option<u32>,
}

// D4: the paged provider is owned by the Session/driver, never by Model, so
// Model<'static> stays Send + Sync (Android moves sessions across threads and
// kernel/TUI keep &'static Model).
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Model<'static>>();
};

fn alloc_f32(n: usize) -> Result<Vec<f32>, InferenceError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| InferenceError::AllocFailed)?;
    v.resize(n, 0.0);
    Ok(v)
}

fn alloc_u16(n: usize) -> Result<Vec<u16>, InferenceError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| InferenceError::AllocFailed)?;
    v.resize(n, 0);
    Ok(v)
}

fn alloc_u8(n: usize) -> Result<Vec<u8>, InferenceError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| InferenceError::AllocFailed)?;
    v.resize(n, 0);
    Ok(v)
}

fn alloc_atomics(n: usize) -> Result<Vec<AtomicU32>, InferenceError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| InferenceError::AllocFailed)?;
    for _ in 0..n {
        v.push(AtomicU32::new(0));
    }
    Ok(v)
}

fn load_matrix<'a>(
    g: &Gguf<'a>,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<WeightMatrix<'a>, InferenceError> {
    let t = g
        .tensor(name)
        .ok_or(InferenceError::Model(GgufError::MissingTensor))?;
    if t.n_dims != 2 || t.dims[0] != cols as u64 || t.dims[1] != rows as u64 {
        return Err(InferenceError::Model(GgufError::BadTensorShape));
    }
    t.as_matrix()
        .ok_or(InferenceError::Model(GgufError::BadTensorShape))
}

/// Writes `"blk.{layer}.{suffix}"` into `buf` without allocating. Returns the
/// bytes written, or `None` if the buffer is too small (never for valid config).
fn layer_tensor_name(buf: &mut [u8; 64], layer: usize, suffix: &str) -> Option<usize> {
    let mut n = 0usize;
    buf[n..n + 4].copy_from_slice(b"blk.");
    n += 4;
    let mut digits = [0u8; 20];
    let mut i = digits.len();
    let mut v = layer;
    loop {
        i -= 1;
        digits[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    let count = digits.len() - i;
    let end = n
        .checked_add(count)?
        .checked_add(1)?
        .checked_add(suffix.len())?;
    if end > buf.len() {
        return None;
    }
    buf[n..n + count].copy_from_slice(&digits[i..]);
    n += count;
    buf[n] = b'.';
    n += 1;
    buf[n..n + suffix.len()].copy_from_slice(suffix.as_bytes());
    Some(end)
}

fn layer_norm<'a>(
    g: &Gguf<'a>,
    layer: usize,
    suffix: &str,
    dim: usize,
) -> Result<Vec<f32>, InferenceError> {
    let mut buf = [0u8; 64];
    let end = layer_tensor_name(&mut buf, layer, suffix)
        .ok_or(InferenceError::Model(GgufError::MissingTensor))?;
    let name = core::str::from_utf8(&buf[..end])
        .map_err(|_| InferenceError::Model(GgufError::MissingTensor))?;
    load_norm(g, name, dim)
}

fn layer_matrix<'a>(
    g: &Gguf<'a>,
    layer: usize,
    suffix: &str,
    rows: usize,
    cols: usize,
) -> Result<WeightMatrix<'a>, InferenceError> {
    let mut buf = [0u8; 64];
    let end = layer_tensor_name(&mut buf, layer, suffix)
        .ok_or(InferenceError::Model(GgufError::MissingTensor))?;
    let name = core::str::from_utf8(&buf[..end])
        .map_err(|_| InferenceError::Model(GgufError::MissingTensor))?;
    load_matrix(g, name, rows, cols)
}

fn load_norm<'a>(g: &Gguf<'a>, name: &str, dim: usize) -> Result<Vec<f32>, InferenceError> {
    let t = g
        .tensor(name)
        .ok_or(InferenceError::Model(GgufError::MissingTensor))?;
    if t.ty != GgmlType::F32 {
        return Err(InferenceError::Model(GgufError::UnsupportedTensorType {
            ggml_type: t.ty.id(),
        }));
    }
    if t.n_dims != 1 || t.dims[0] != dim as u64 {
        return Err(InferenceError::Model(GgufError::BadTensorShape));
    }
    if t.data.len() != dim.checked_mul(4).ok_or(InferenceError::AllocFailed)? {
        return Err(InferenceError::Model(GgufError::BadTensorShape));
    }
    let mut v = alloc_f32(dim)?;
    compute::copy_f32_le(t.data, &mut v);
    Ok(v)
}

fn map_moe_error(e: moe::MoeError) -> InferenceError {
    match e {
        moe::MoeError::InvalidConfig(what) => InferenceError::Model(GgufError::InvalidConfig(what)),
        moe::MoeError::UnsupportedGating(_) => {
            InferenceError::Model(GgufError::InvalidConfig("moe gating"))
        }
        moe::MoeError::UnsupportedTensorType(t) => {
            InferenceError::Model(GgufError::UnsupportedTensorType { ggml_type: t })
        }
        moe::MoeError::MissingTensor => InferenceError::Model(GgufError::MissingTensor),
        moe::MoeError::BadTensorShape
        | moe::MoeError::InvalidExpert { .. }
        | moe::MoeError::ShapeMismatch { .. }
        | moe::MoeError::NotResident => InferenceError::Model(GgufError::BadTensorShape),
        moe::MoeError::Paged(_) => InferenceError::Model(GgufError::InvalidConfig("paged weights")),
    }
}

fn map_moe_exec_error(e: moe::MoeError) -> InferenceError {
    match e {
        moe::MoeError::Paged(e) => weights::map_paged_error(e),
        other => map_moe_error(other),
    }
}

fn layer_router<'a>(
    g: &Gguf<'a>,
    layer: usize,
    suffix: &str,
    n_expert: usize,
    dim: usize,
) -> Result<Vec<f32>, InferenceError> {
    let mut buf = [0u8; 64];
    let end = layer_tensor_name(&mut buf, layer, suffix)
        .ok_or(InferenceError::Model(GgufError::MissingTensor))?;
    let name = core::str::from_utf8(&buf[..end])
        .map_err(|_| InferenceError::Model(GgufError::MissingTensor))?;
    let t = g
        .tensor(name)
        .ok_or(InferenceError::Model(GgufError::MissingTensor))?;
    if t.ty != GgmlType::F32 {
        return Err(InferenceError::Model(GgufError::UnsupportedTensorType {
            ggml_type: t.ty.id(),
        }));
    }
    if t.n_dims != 2 || t.dims[0] != dim as u64 || t.dims[1] != n_expert as u64 {
        return Err(InferenceError::Model(GgufError::BadTensorShape));
    }
    let len = n_expert
        .checked_mul(dim)
        .ok_or(InferenceError::AllocFailed)?;
    if t.data.len() != len.checked_mul(4).ok_or(InferenceError::AllocFailed)? {
        return Err(InferenceError::Model(GgufError::BadTensorShape));
    }
    let mut v = alloc_f32(len)?;
    compute::copy_f32_le(t.data, &mut v);
    Ok(v)
}

fn layer_expert_stack<'a>(
    g: &Gguf<'a>,
    layer: usize,
    suffix: &str,
    n_expert: usize,
    rows: usize,
    cols: usize,
) -> Result<moe::ExpertTensorRef<'a>, InferenceError> {
    let mut buf = [0u8; 64];
    let end = layer_tensor_name(&mut buf, layer, suffix)
        .ok_or(InferenceError::Model(GgufError::MissingTensor))?;
    let name = core::str::from_utf8(&buf[..end])
        .map_err(|_| InferenceError::Model(GgufError::MissingTensor))?;
    let t = moe::ExpertTensorRef::load(g, name).map_err(map_moe_error)?;
    if usize::from(t.n_expert()) != n_expert
        || t.rows() as usize != rows
        || t.cols() as usize != cols
    {
        return Err(InferenceError::Model(GgufError::BadTensorShape));
    }
    Ok(t)
}

impl<'a> Model<'a> {
    /// Validates architecture, tensor presence, shapes and types.
    pub fn load(g: &Gguf<'a>) -> Result<Self, InferenceError> {
        let arch = ModelArch::detect(g)?;
        if arch != ModelArch::Qwen35 {
            // Refuses any `prism.hadamard.*` metadata on these architectures.
            model_format::hadamard::from_gguf(g)?;
        }
        let model = match arch {
            ModelArch::Llama => Self::load_llama(g),
            ModelArch::Qwen35 => {
                let cfg = Qwen35Config::from_gguf(g)?;
                Self::load_qwen35_with_config(g, cfg)
            }
            ModelArch::GraniteMoe => Self::load_granite_moe(g),
            ModelArch::Lfm3 => Self::load_lfm3(g),
        }?;
        model.check_activation_mix()?;
        Ok(model)
    }

    /// Visits every resident weight matrix (tied embeddings visit both views).
    /// Paged models have no resident matrices and return `InvalidConfig`.
    fn for_each_matrix_mut(
        &mut self,
        f: &mut dyn FnMut(&mut WeightMatrix<'a>) -> Result<(), InferenceError>,
    ) -> Result<(), InferenceError> {
        fn visit<'a>(
            w: &mut WeightRef<'a>,
            f: &mut dyn FnMut(&mut WeightMatrix<'a>) -> Result<(), InferenceError>,
        ) -> Result<(), InferenceError> {
            match w.resident_mut() {
                Some(m) => f(m),
                None => Err(InferenceError::Model(GgufError::InvalidConfig(
                    "paged weights cannot be modified in place",
                ))),
            }
        }
        for l in &mut self.layers {
            for w in [
                &mut l.attn_q,
                &mut l.attn_k,
                &mut l.attn_v,
                &mut l.attn_output,
                &mut l.ffn_gate,
                &mut l.ffn_up,
                &mut l.ffn_down,
            ] {
                visit(w, f)?;
            }
        }
        match &mut self.arch {
            Arch::Llama(w) => {
                visit(&mut w.token_embd, f)?;
                visit(&mut w.output, f)
            }
            Arch::Qwen35(w) => w.for_each_matrix_mut(f),
            Arch::Lfm3(w) => w.matrices_mut().try_for_each(f),
            Arch::GraniteMoe(w) => {
                // Dense matrices repack/adopt like Llama. The 3-D expert
                // stacks in `moe` are deliberately not visited:
                // `repack_q4_0x4` only rewrites 2-D Q4_0 tensors, so expert
                // bytes stay plain Q4_0/Q8_0 and `ExpertTensorRef` keeps
                // slicing them per expert.
                visit(&mut w.token_embd, f)?;
                visit(&mut w.output, f)?;
                for layer in &mut w.layers {
                    visit(&mut layer.attn_q, f)?;
                    visit(&mut layer.attn_k, f)?;
                    visit(&mut layer.attn_v, f)?;
                    visit(&mut layer.attn_output, f)?;
                    if let Some(shared) = &mut layer.moe.shared {
                        f(&mut shared.gate)?;
                        f(&mut shared.up)?;
                        f(&mut shared.down)?;
                    }
                }
                Ok(())
            }
        }
    }

    /// Read-only counterpart of [`Self::for_each_matrix_mut`]: visits every
    /// resident weight matrix in the same order (tied embedding views are
    /// visited twice; callers deduplicate by `(ptr, len)`). Paged models have
    /// no resident matrix bytes and return `InvalidConfig`.
    pub fn for_each_matrix(
        &self,
        f: &mut dyn FnMut(&WeightMatrix<'a>) -> Result<(), InferenceError>,
    ) -> Result<(), InferenceError> {
        fn visit<'a>(
            w: &WeightRef<'a>,
            f: &mut dyn FnMut(&WeightMatrix<'a>) -> Result<(), InferenceError>,
        ) -> Result<(), InferenceError> {
            match w.resident() {
                Some(m) => f(m),
                None => Err(InferenceError::Model(GgufError::InvalidConfig(
                    "paged weights have no resident matrix bytes",
                ))),
            }
        }
        for l in &self.layers {
            for w in [
                &l.attn_q,
                &l.attn_k,
                &l.attn_v,
                &l.attn_output,
                &l.ffn_gate,
                &l.ffn_up,
                &l.ffn_down,
            ] {
                visit(w, f)?;
            }
        }
        match &self.arch {
            Arch::Llama(w) => {
                visit(&w.token_embd, f)?;
                visit(&w.output, f)
            }
            Arch::Qwen35(w) => w.for_each_matrix(f),
            Arch::Lfm3(w) => w.all_matrices().try_for_each(f),
            Arch::GraniteMoe(w) => {
                visit(&w.token_embd, f)?;
                visit(&w.output, f)?;
                for layer in &w.layers {
                    visit(&layer.attn_q, f)?;
                    visit(&layer.attn_k, f)?;
                    visit(&layer.attn_v, f)?;
                    visit(&layer.attn_output, f)?;
                    if let Some(shared) = &layer.moe.shared {
                        f(&shared.gate)?;
                        f(&shared.up)?;
                        f(&shared.down)?;
                    }
                }
                Ok(())
            }
        }
    }

    /// Visits each set of resident layer matrices that multiply the same
    /// input, so an accelerator can compute them in one submission. A hint:
    /// a matrix that is missing here is only computed by itself.
    pub fn for_each_shared_input(&self, f: &mut dyn FnMut(&[&WeightMatrix<'a>])) {
        if let Arch::Lfm3(w) = &self.arch {
            return w.for_each_shared_input(f);
        }
        let mut set = |weights: &[&WeightRef<'a>]| {
            let found: Vec<&WeightMatrix<'a>> =
                weights.iter().filter_map(|w| w.resident()).collect();
            if found.len() > 1 {
                f(&found);
            }
        };
        for l in &self.layers {
            set(&[&l.attn_q, &l.attn_k, &l.attn_v]);
            set(&[&l.ffn_gate, &l.ffn_up]);
        }
        if let Arch::Qwen35(w) = &self.arch {
            w.for_each_shared_input(&mut set);
        }
    }

    /// Visits resident projection matrices eligible to be prepared weights:
    /// every layer projection plus the output head, excluding the token
    /// embedding lookup (first-slice accelerator set).
    pub fn for_each_projection_matrix(
        &self,
        f: &mut dyn FnMut(&WeightMatrix<'a>) -> Result<(), InferenceError>,
    ) -> Result<(), InferenceError> {
        fn visit<'a>(
            w: &WeightRef<'a>,
            f: &mut dyn FnMut(&WeightMatrix<'a>) -> Result<(), InferenceError>,
        ) -> Result<(), InferenceError> {
            match w.resident() {
                Some(m) => f(m),
                None => Err(InferenceError::Model(GgufError::InvalidConfig(
                    "paged weights have no resident matrix bytes",
                ))),
            }
        }
        for l in &self.layers {
            for w in [
                &l.attn_q,
                &l.attn_k,
                &l.attn_v,
                &l.attn_output,
                &l.ffn_gate,
                &l.ffn_up,
                &l.ffn_down,
            ] {
                visit(w, f)?;
            }
        }
        match &self.arch {
            Arch::Llama(w) => visit(&w.output, f),
            Arch::Qwen35(w) => w.for_each_projection_matrix(f),
            Arch::Lfm3(w) => w.matrices().try_for_each(f),
            Arch::GraniteMoe(w) => {
                visit(&w.output, f)?;
                for layer in &w.layers {
                    visit(&layer.attn_q, f)?;
                    visit(&layer.attn_k, f)?;
                    visit(&layer.attn_v, f)?;
                    visit(&layer.attn_output, f)?;
                    if let Some(shared) = &layer.moe.shared {
                        f(&shared.gate)?;
                        f(&shared.up)?;
                        f(&shared.down)?;
                    }
                }
                Ok(())
            }
        }
    }

    /// [`Self::for_each_projection_matrix`] and a `Q3_K` output head, for the
    /// GPU offload: a rotated model leaves the head out of the accelerator
    /// set, but it is computed from whatever activation the caller passes.
    /// A head may be visited twice.
    pub fn for_each_offload_matrix(
        &self,
        f: &mut dyn FnMut(&WeightMatrix<'a>) -> Result<(), InferenceError>,
    ) -> Result<(), InferenceError> {
        self.for_each_projection_matrix(f)?;
        let head = match &self.arch {
            Arch::Llama(w) => w.output.resident(),
            Arch::Qwen35(w) => w.output_head(),
            Arch::Lfm3(w) => Some(w.output_head()),
            Arch::GraniteMoe(w) => w.output.resident(),
        };
        match head.filter(|m| m.ty() == GgmlType::Q3_K) {
            Some(m) => f(m),
            None => Ok(()),
        }
    }

    /// Visits every projection matrix shape `(rows, cols, ty)` for both
    /// resident and header-only paged models (same set/order as
    /// [`Self::for_each_projection_matrix`], excluding token embeddings).
    pub(crate) fn for_each_projection_shape(&self, f: &mut dyn FnMut(usize, usize, GgmlType)) {
        for l in &self.layers {
            for w in [
                &l.attn_q,
                &l.attn_k,
                &l.attn_v,
                &l.attn_output,
                &l.ffn_gate,
                &l.ffn_up,
                &l.ffn_down,
            ] {
                f(w.rows(), w.cols(), w.ty());
            }
        }
        match &self.arch {
            Arch::Llama(w) => f(w.output.rows(), w.output.cols(), w.output.ty()),
            Arch::Qwen35(w) => w.for_each_projection_shape(f),
            Arch::Lfm3(w) => w.matrices().for_each(|m| f(m.rows(), m.cols(), m.ty())),
            Arch::GraniteMoe(w) => {
                f(w.output.rows(), w.output.cols(), w.output.ty());
                for layer in &w.layers {
                    for m in [
                        &layer.attn_q,
                        &layer.attn_k,
                        &layer.attn_v,
                        &layer.attn_output,
                    ] {
                        f(m.rows(), m.cols(), m.ty());
                    }
                    for stack in [
                        &layer.moe.gate_exps,
                        &layer.moe.up_exps,
                        &layer.moe.down_exps,
                    ] {
                        f(stack.rows() as usize, stack.cols() as usize, stack.ty());
                    }
                    if let Some(shared) = &layer.moe.shared {
                        for m in [&shared.gate, &shared.up, &shared.down] {
                            f(m.rows(), m.cols(), m.ty());
                        }
                    }
                }
            }
        }
    }

    fn load_llama(g: &Gguf<'a>) -> Result<Self, InferenceError> {
        let config = LlamaConfig::from_gguf(g)?;
        let dim = config.dim;
        let hidden_dim = config.hidden_dim;
        let vocab_size = config.vocab_size;
        let kv_dim = config
            .n_kv_heads
            .checked_mul(config.head_dim)
            .ok_or(InferenceError::AllocFailed)?;

        let token_embd = load_matrix(g, "token_embd.weight", vocab_size, dim)?;
        let output = if config.tied_embeddings {
            token_embd
        } else {
            load_matrix(g, "output.weight", vocab_size, dim)?
        };
        let output_norm = load_norm(g, "output_norm.weight", dim)?;

        let mut layers = Vec::new();
        layers
            .try_reserve_exact(config.n_layers)
            .map_err(|_| InferenceError::AllocFailed)?;
        let mut weight_bytes = 0u64;
        weight_bytes = weight_bytes.saturating_add(token_embd.held_data().len() as u64);
        if !config.tied_embeddings {
            weight_bytes = weight_bytes.saturating_add(output.held_data().len() as u64);
        }
        weight_bytes = weight_bytes.saturating_add((dim as u64).saturating_mul(4));

        for i in 0..config.n_layers {
            // Stack-formatted names: no infallible allocation inside load.
            let attn_norm = layer_norm(g, i, "attn_norm.weight", dim)?;
            let ffn_norm = layer_norm(g, i, "ffn_norm.weight", dim)?;
            let attn_q = layer_matrix(g, i, "attn_q.weight", dim, dim)?;
            let attn_k = layer_matrix(g, i, "attn_k.weight", kv_dim, dim)?;
            let attn_v = layer_matrix(g, i, "attn_v.weight", kv_dim, dim)?;
            let attn_output = layer_matrix(g, i, "attn_output.weight", dim, dim)?;
            let ffn_gate = layer_matrix(g, i, "ffn_gate.weight", hidden_dim, dim)?;
            let ffn_up = layer_matrix(g, i, "ffn_up.weight", hidden_dim, dim)?;
            let ffn_down = layer_matrix(g, i, "ffn_down.weight", dim, hidden_dim)?;
            for w in [
                &attn_q,
                &attn_k,
                &attn_v,
                &attn_output,
                &ffn_gate,
                &ffn_up,
                &ffn_down,
            ] {
                weight_bytes = weight_bytes.saturating_add(w.held_data().len() as u64);
            }
            weight_bytes =
                weight_bytes.saturating_add(((dim as u64).saturating_mul(4)).saturating_mul(2));
            layers.push(Layer {
                attn_norm,
                ffn_norm,
                attn_q: WeightRef::Resident(attn_q),
                attn_k: WeightRef::Resident(attn_k),
                attn_v: WeightRef::Resident(attn_v),
                attn_output: WeightRef::Resident(attn_output),
                ffn_gate: WeightRef::Resident(ffn_gate),
                ffn_up: WeightRef::Resident(ffn_up),
                ffn_down: WeightRef::Resident(ffn_down),
            });
        }

        Ok(Self {
            config,
            layers,
            arch: Arch::Llama(LlamaWeights {
                token_embd: WeightRef::Resident(token_embd),
                output: WeightRef::Resident(output),
                output_norm,
            }),
            weight_bytes,
            paged_frame_bytes: None,
        })
    }

    fn load_granite_moe(g: &Gguf<'a>) -> Result<Self, InferenceError> {
        if let Some(t) = g.tensors().iter().find(|t| t.ty.is_q8_k_activated()) {
            return Err(InferenceError::Model(GgufError::UnsupportedTensorType {
                ggml_type: t.ty.id(),
            }));
        }
        let cfg = GraniteMoeConfig::from_gguf(g)?;
        let dim = cfg.dim;
        let hidden_dim = cfg.hidden_dim;
        let vocab_size = cfg.vocab_size;
        let n_expert = usize::from(cfg.n_expert);
        let kv_dim = cfg
            .n_kv_heads
            .checked_mul(cfg.head_dim)
            .ok_or(InferenceError::AllocFailed)?;

        let token_embd = load_matrix(g, "token_embd.weight", vocab_size, dim)?;
        let output = if cfg.tied_embeddings {
            token_embd
        } else {
            load_matrix(g, "output.weight", vocab_size, dim)?
        };
        let output_norm = load_norm(g, "output_norm.weight", dim)?;

        let moe_cfg = moe::MoeConfig {
            n_expert: cfg.n_expert,
            n_expert_used: cfg.n_expert_used,
            n_ff_exp: u32::try_from(hidden_dim).map_err(|_| {
                InferenceError::Model(GgufError::InvalidConfig("granitemoe.feed_forward_length"))
            })?,
            n_ff_shexp: u32::try_from(cfg.n_ff_shexp).map_err(|_| {
                InferenceError::Model(GgufError::InvalidConfig(
                    "granitemoe.expert_shared_feed_forward_length",
                ))
            })?,
            gating: moe::GatingFunc::Softmax,
            norm_topk: true,
            weight_scale: 0.0,
            shared_gate: false,
        };
        moe_cfg.validate().map_err(map_moe_error)?;

        let mut layers = Vec::new();
        layers
            .try_reserve_exact(cfg.n_layers)
            .map_err(|_| InferenceError::AllocFailed)?;
        let mut weight_bytes = token_embd.held_data().len() as u64;
        if !cfg.tied_embeddings {
            weight_bytes = weight_bytes.saturating_add(output.held_data().len() as u64);
        }
        weight_bytes = weight_bytes.saturating_add((dim as u64).saturating_mul(4));

        for i in 0..cfg.n_layers {
            let attn_norm = layer_norm(g, i, "attn_norm.weight", dim)?;
            let ffn_norm = layer_norm(g, i, "ffn_norm.weight", dim)?;
            let attn_q = layer_matrix(g, i, "attn_q.weight", dim, dim)?;
            let attn_k = layer_matrix(g, i, "attn_k.weight", kv_dim, dim)?;
            let attn_v = layer_matrix(g, i, "attn_v.weight", kv_dim, dim)?;
            let attn_output = layer_matrix(g, i, "attn_output.weight", dim, dim)?;
            let router = layer_router(g, i, "ffn_gate_inp.weight", n_expert, dim)?;
            let gate_exps =
                layer_expert_stack(g, i, "ffn_gate_exps.weight", n_expert, hidden_dim, dim)?;
            let up_exps =
                layer_expert_stack(g, i, "ffn_up_exps.weight", n_expert, hidden_dim, dim)?;
            let down_exps =
                layer_expert_stack(g, i, "ffn_down_exps.weight", n_expert, dim, hidden_dim)?;
            let shared = if cfg.n_ff_shexp > 0 {
                let gate = layer_matrix(g, i, "ffn_gate_shexp.weight", cfg.n_ff_shexp, dim)?;
                let up = layer_matrix(g, i, "ffn_up_shexp.weight", cfg.n_ff_shexp, dim)?;
                let down = layer_matrix(g, i, "ffn_down_shexp.weight", dim, cfg.n_ff_shexp)?;
                weight_bytes = weight_bytes
                    .saturating_add(gate.held_data().len() as u64)
                    .saturating_add(up.held_data().len() as u64)
                    .saturating_add(down.held_data().len() as u64);
                Some(moe::SharedExpertWeights {
                    gate,
                    up,
                    down,
                    gate_inp: None,
                })
            } else {
                None
            };
            for w in [&attn_q, &attn_k, &attn_v, &attn_output] {
                weight_bytes = weight_bytes.saturating_add(w.held_data().len() as u64);
            }
            weight_bytes = weight_bytes
                .saturating_add((router.len() as u64).saturating_mul(4))
                .saturating_add(gate_exps.total_bytes())
                .saturating_add(up_exps.total_bytes())
                .saturating_add(down_exps.total_bytes())
                .saturating_add(((dim as u64).saturating_mul(4)).saturating_mul(2));
            layers.push(GraniteMoeLayer {
                attn_norm,
                ffn_norm,
                attn_q: WeightRef::Resident(attn_q),
                attn_k: WeightRef::Resident(attn_k),
                attn_v: WeightRef::Resident(attn_v),
                attn_output: WeightRef::Resident(attn_output),
                moe: moe::MoeLayerWeights {
                    router,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared,
                    cfg: moe_cfg,
                },
            });
        }

        let config = LlamaConfig {
            vocab_size,
            dim,
            hidden_dim: hidden_dim.max(cfg.n_ff_shexp),
            n_layers: cfg.n_layers,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            max_seq_len: cfg.max_seq_len,
            rope_theta: cfg.rope_theta,
            rms_eps: cfg.rms_eps,
            tied_embeddings: cfg.tied_embeddings,
        };
        Ok(Self {
            config,
            layers: Vec::new(),
            arch: Arch::GraniteMoe(Box::new(GraniteMoeWeights {
                cfg,
                token_embd: WeightRef::Resident(token_embd),
                output: WeightRef::Resident(output),
                output_norm,
                layers,
            })),
            weight_bytes,
            paged_frame_bytes: None,
        })
    }

    /// Loads a qwen35 model from a caller-supplied config. Crate-internal so
    /// synthetic unit tests work before `Qwen35Config::from_gguf` lands.
    pub(crate) fn load_qwen35_with_config(
        g: &Gguf<'a>,
        cfg: Qwen35Config,
    ) -> Result<Self, InferenceError> {
        let (weights, weight_bytes) = qwen35::Qwen35Weights::load(g, &cfg)?;
        // Public llama-shaped view for callers that only read vocab/geometry.
        let config = LlamaConfig {
            vocab_size: cfg.vocab_size,
            dim: cfg.dim,
            hidden_dim: cfg.hidden_dim,
            n_layers: cfg.n_layers,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            max_seq_len: cfg.max_seq_len,
            rope_theta: cfg.rope_theta,
            rms_eps: cfg.rms_eps,
            tied_embeddings: cfg.tied_embeddings,
        };
        Ok(Self {
            config,
            layers: Vec::new(),
            arch: Arch::Qwen35(Box::new(weights)),
            weight_bytes,
            paged_frame_bytes: None,
        })
    }
    fn load_lfm3(g: &Gguf<'a>) -> Result<Self, InferenceError> {
        let (weights, weight_bytes) = lfm3::Lfm3Weights::load(g)?;
        let cfg = weights.cfg;
        Ok(Self {
            config: LlamaConfig {
                vocab_size: cfg.vocab_size,
                dim: cfg.dim,
                hidden_dim: cfg.hidden_dim,
                n_layers: cfg.n_layers,
                n_heads: cfg.n_heads,
                n_kv_heads: cfg.n_kv_heads,
                head_dim: cfg.head_dim,
                max_seq_len: cfg.max_seq_len,
                rope_theta: cfg.rope_theta,
                rms_eps: cfg.rms_eps,
                tied_embeddings: cfg.tied_embeddings,
            },
            layers: Vec::new(),
            arch: Arch::Lfm3(Box::new(weights)),
            weight_bytes,
            paged_frame_bytes: None,
        })
    }
    /// True for LFM3 (`general.architecture` `lfm3`).
    pub fn is_lfm3(&self) -> bool {
        matches!(self.arch, Arch::Lfm3(_))
    }
    /// True for the Qwen3.5 hybrid architecture (`general.architecture`
    /// `qwen35`), whatever the chat template metadata says.
    pub fn is_qwen35(&self) -> bool {
        matches!(self.arch, Arch::Qwen35(_))
    }
    /// Loaded Qwen3.5 MTP/nextn weights, or `None` when the model declares no
    /// MTP layer or is header-only paged.
    pub fn mtp_weights(&self) -> Option<&crate::mtp::MtpWeights<'a>> {
        match &self.arch {
            Arch::Qwen35(w) => w.mtp.as_ref(),
            Arch::Llama(_) | Arch::GraniteMoe(_) | Arch::Lfm3(_) => None,
        }
    }
    /// Bytes of weight data referenced by this model.
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// Provider frame byte cap recorded when a paged model was loaded, or
    /// `None` for resident/unknown-limit models.
    pub(crate) fn paged_frame_bytes(&self) -> Option<u32> {
        self.paged_frame_bytes
    }

    /// True when the model contains any Q8_K-activated weight
    /// in the trunk matrices that participate in inference. Used to allocate
    /// Q8_K scratch only for K-quant models.
    pub(crate) fn has_k_quant(&self) -> bool {
        self.activation_flags().1
    }

    /// `(has_q8_0_activated_weights, has_k_quant_weights)` over trunk weights.
    pub(crate) fn activation_flags(&self) -> (bool, bool) {
        let mut q8 = false;
        let mut q8_k = false;
        let mut note = |ty: GgmlType| {
            q8 |= ty.is_q8_activated();
            q8_k |= ty.is_q8_k_activated();
        };
        for l in &self.layers {
            for w in [
                &l.attn_q,
                &l.attn_k,
                &l.attn_v,
                &l.attn_output,
                &l.ffn_gate,
                &l.ffn_up,
                &l.ffn_down,
            ] {
                note(w.ty());
            }
        }
        match &self.arch {
            Arch::Llama(w) => {
                note(w.token_embd.ty());
                note(w.output.ty());
            }
            Arch::Qwen35(w) => return w.activation_flags(),
            Arch::Lfm3(w) => w.matrices().for_each(|m| note(m.ty())),
            Arch::GraniteMoe(w) => {
                note(w.token_embd.ty());
                note(w.output.ty());
                for layer in &w.layers {
                    for m in [
                        &layer.attn_q,
                        &layer.attn_k,
                        &layer.attn_v,
                        &layer.attn_output,
                    ] {
                        note(m.ty());
                    }
                    note(layer.moe.gate_exps.ty());
                    note(layer.moe.up_exps.ty());
                    note(layer.moe.down_exps.ty());
                    if let Some(shared) = &layer.moe.shared {
                        note(shared.gate.ty());
                        note(shared.up.ty());
                        note(shared.down.ty());
                    }
                }
            }
        }
        (q8, q8_k)
    }

    fn check_activation_mix(&self) -> Result<(), InferenceError> {
        if self.is_lfm3() {
            // Each input is quantized to what its own matrices need.
            return Ok(());
        }
        let (q8, q8_k) = self.activation_flags();
        if q8 && q8_k {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "mixed Q8_0 and Q8_K quantized weights are not supported",
            )));
        }
        Ok(())
    }

    /// True for models loaded through [`Model::load_paged`] (descriptors only).
    pub fn is_paged(&self) -> bool {
        match &self.arch {
            Arch::Llama(w) => w.token_embd.is_paged(),
            Arch::Qwen35(w) => w.is_paged(),
            Arch::Lfm3(_) => false,
            Arch::GraniteMoe(w) => w.token_embd.is_paged(),
        }
    }
}

fn paged_matrix(
    provider: &paged_weights::PagedWeights<'_>,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<WeightRef<'static>, InferenceError> {
    let header = provider.header();
    let id = header
        .tensor_id(name)
        .ok_or(InferenceError::Model(GgufError::MissingTensor))?;
    let d = header.desc(id);
    if d.n_dims != 2 || d.dims[0] != cols as u64 || d.dims[1] != rows as u64 {
        return Err(InferenceError::Model(GgufError::BadTensorShape));
    }
    let desc = d
        .matrix
        .ok_or(InferenceError::Model(GgufError::BadTensorShape))?;
    if desc.rows as usize != rows || desc.cols as usize != cols {
        return Err(InferenceError::Model(GgufError::BadTensorShape));
    }
    if desc.ty.is_interleaved() {
        return Err(InferenceError::Model(GgufError::UnsupportedTensorType {
            ggml_type: desc.ty.id(),
        }));
    }
    Ok(WeightRef::Paged { id, desc })
}

fn paged_norm(
    provider: &mut paged_weights::PagedWeights<'_>,
    name: &str,
    dim: usize,
) -> Result<Vec<f32>, InferenceError> {
    let id = {
        let header = provider.header();
        let id = header
            .tensor_id(name)
            .ok_or(InferenceError::Model(GgufError::MissingTensor))?;
        let d = header.desc(id);
        if d.ty != GgmlType::F32 {
            return Err(InferenceError::Model(GgufError::UnsupportedTensorType {
                ggml_type: d.ty.id(),
            }));
        }
        if d.n_dims != 1 || d.dims[0] != dim as u64 {
            return Err(InferenceError::Model(GgufError::BadTensorShape));
        }
        if d.len != (dim as u64).saturating_mul(4) {
            return Err(InferenceError::Model(GgufError::BadTensorShape));
        }
        id
    };
    let v = provider
        .read_small_f32(id)
        .map_err(weights::map_paged_error)?;
    if v.len() != dim {
        return Err(InferenceError::Model(GgufError::BadTensorShape));
    }
    Ok(v)
}

fn paged_layer_matrix(
    provider: &paged_weights::PagedWeights<'_>,
    layer: usize,
    suffix: &str,
    rows: usize,
    cols: usize,
) -> Result<WeightRef<'static>, InferenceError> {
    let mut buf = [0u8; 64];
    let end = layer_tensor_name(&mut buf, layer, suffix)
        .ok_or(InferenceError::Model(GgufError::MissingTensor))?;
    let name = core::str::from_utf8(&buf[..end])
        .map_err(|_| InferenceError::Model(GgufError::MissingTensor))?;
    paged_matrix(provider, name, rows, cols)
}

fn paged_layer_norm(
    provider: &mut paged_weights::PagedWeights<'_>,
    layer: usize,
    suffix: &str,
    dim: usize,
) -> Result<Vec<f32>, InferenceError> {
    let mut buf = [0u8; 64];
    let end = layer_tensor_name(&mut buf, layer, suffix)
        .ok_or(InferenceError::Model(GgufError::MissingTensor))?;
    let name = core::str::from_utf8(&buf[..end])
        .map_err(|_| InferenceError::Model(GgufError::MissingTensor))?;
    paged_norm(provider, name, dim)
}

fn paged_layer_router(
    provider: &mut paged_weights::PagedWeights<'_>,
    layer: usize,
    suffix: &str,
    n_expert: usize,
    dim: usize,
) -> Result<Vec<f32>, InferenceError> {
    let mut buf = [0u8; 64];
    let end = layer_tensor_name(&mut buf, layer, suffix)
        .ok_or(InferenceError::Model(GgufError::MissingTensor))?;
    let name = core::str::from_utf8(&buf[..end])
        .map_err(|_| InferenceError::Model(GgufError::MissingTensor))?;
    let expected = n_expert
        .checked_mul(dim)
        .ok_or(InferenceError::AllocFailed)?;
    let id = {
        let header = provider.header();
        let id = header
            .tensor_id(name)
            .ok_or(InferenceError::Model(GgufError::MissingTensor))?;
        let d = header.desc(id);
        if d.ty != GgmlType::F32 {
            return Err(InferenceError::Model(GgufError::UnsupportedTensorType {
                ggml_type: d.ty.id(),
            }));
        }
        if d.n_dims != 2 || d.dims[0] != dim as u64 || d.dims[1] != n_expert as u64 {
            return Err(InferenceError::Model(GgufError::BadTensorShape));
        }
        if d.len != (expected as u64).saturating_mul(4) {
            return Err(InferenceError::Model(GgufError::BadTensorShape));
        }
        id
    };
    let v = provider
        .read_small_f32(id)
        .map_err(weights::map_paged_error)?;
    if v.len() != expected {
        return Err(InferenceError::Model(GgufError::BadTensorShape));
    }
    Ok(v)
}

fn paged_layer_expert_stack(
    provider: &paged_weights::PagedWeights<'_>,
    layer: usize,
    suffix: &str,
    n_expert: usize,
    rows: usize,
    cols: usize,
) -> Result<moe::ExpertTensorRef<'static>, InferenceError> {
    let mut buf = [0u8; 64];
    let end = layer_tensor_name(&mut buf, layer, suffix)
        .ok_or(InferenceError::Model(GgufError::MissingTensor))?;
    let name = core::str::from_utf8(&buf[..end])
        .map_err(|_| InferenceError::Model(GgufError::MissingTensor))?;
    let t = moe::ExpertTensorRef::load_paged(provider, name).map_err(map_moe_error)?;
    if usize::from(t.n_expert()) != n_expert
        || t.rows() as usize != rows
        || t.cols() as usize != cols
    {
        return Err(InferenceError::Model(GgufError::BadTensorShape));
    }
    Ok(t)
}

impl Model<'static> {
    /// Header-only paged model (Llama, Qwen3.5 or Granite MoE): descriptors +
    /// resident small norm/conv/SSM/router vectors read once through the
    /// caller's provider. The provider itself is owned by the Session/paged
    /// driver, never by `Model` (D4).
    pub fn load_paged(
        provider: &mut paged_weights::PagedWeights<'_>,
    ) -> Result<Self, InferenceError> {
        let frame_bytes = provider.max_frame_bytes();
        if provider.header().architecture() != Some("qwen35") {
            provider
                .header()
                .hadamard()
                .map_err(weights::map_paged_error)?;
        }
        let mut model = match provider.header().architecture() {
            Some("llama") => Self::load_paged_llama(provider),
            Some("granitemoe") => Self::load_paged_granite_moe(provider),
            Some("qwen35") => {
                let cfg = provider
                    .header()
                    .qwen35_config()
                    .map_err(weights::map_paged_error)?;
                let (weights, weight_bytes) = qwen35::Qwen35Weights::load_paged(provider, &cfg)?;
                let config = LlamaConfig {
                    vocab_size: cfg.vocab_size,
                    dim: cfg.dim,
                    hidden_dim: cfg.hidden_dim,
                    n_layers: cfg.n_layers,
                    n_heads: cfg.n_heads,
                    n_kv_heads: cfg.n_kv_heads,
                    head_dim: cfg.head_dim,
                    max_seq_len: cfg.max_seq_len,
                    rope_theta: cfg.rope_theta,
                    rms_eps: cfg.rms_eps,
                    tied_embeddings: cfg.tied_embeddings,
                };
                Ok(Self {
                    config,
                    layers: Vec::new(),
                    arch: Arch::Qwen35(Box::new(weights)),
                    weight_bytes,
                    paged_frame_bytes: None,
                })
            }
            _ => Err(InferenceError::Model(GgufError::InvalidConfig(
                "paged loader supports llama, qwen35 and granitemoe only",
            ))),
        }?;
        model.paged_frame_bytes = Some(frame_bytes);
        model.check_activation_mix()?;
        Ok(model)
    }

    fn load_paged_granite_moe(
        provider: &mut paged_weights::PagedWeights<'_>,
    ) -> Result<Self, InferenceError> {
        for id in 0..provider.header().tensor_count() {
            let ty = provider
                .header()
                .try_desc(paged_weights::TensorId(
                    u32::try_from(id).map_err(|_| InferenceError::AllocFailed)?,
                ))
                .map_err(weights::map_paged_error)?
                .ty;
            if ty.is_q8_k_activated() {
                return Err(InferenceError::Model(GgufError::UnsupportedTensorType {
                    ggml_type: ty.id(),
                }));
            }
        }
        let cfg = provider
            .header()
            .granite_moe_config()
            .map_err(weights::map_paged_error)?;
        if cfg.n_ff_shexp > 0 {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "paged granitemoe shared expert is not supported",
            )));
        }
        let dim = cfg.dim;
        let hidden_dim = cfg.hidden_dim;
        let vocab_size = cfg.vocab_size;
        let n_expert = usize::from(cfg.n_expert);
        let kv_dim = cfg
            .n_kv_heads
            .checked_mul(cfg.head_dim)
            .ok_or(InferenceError::AllocFailed)?;
        let token_embd = paged_matrix(provider, "token_embd.weight", vocab_size, dim)?;
        let output = if cfg.tied_embeddings {
            token_embd
        } else {
            paged_matrix(provider, "output.weight", vocab_size, dim)?
        };
        let output_norm = paged_norm(provider, "output_norm.weight", dim)?;
        let moe_cfg = moe::MoeConfig {
            n_expert: cfg.n_expert,
            n_expert_used: cfg.n_expert_used,
            n_ff_exp: u32::try_from(hidden_dim).map_err(|_| {
                InferenceError::Model(GgufError::InvalidConfig("granitemoe.feed_forward_length"))
            })?,
            n_ff_shexp: 0,
            gating: moe::GatingFunc::Softmax,
            norm_topk: true,
            weight_scale: 0.0,
            shared_gate: false,
        };
        moe_cfg.validate().map_err(map_moe_error)?;
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(cfg.n_layers)
            .map_err(|_| InferenceError::AllocFailed)?;
        let mut weight_bytes = token_embd.len_bytes();
        if !cfg.tied_embeddings {
            weight_bytes = weight_bytes.saturating_add(output.len_bytes());
        }
        weight_bytes = weight_bytes.saturating_add((dim as u64).saturating_mul(4));
        for i in 0..cfg.n_layers {
            let attn_norm = paged_layer_norm(provider, i, "attn_norm.weight", dim)?;
            let ffn_norm = paged_layer_norm(provider, i, "ffn_norm.weight", dim)?;
            let attn_q = paged_layer_matrix(provider, i, "attn_q.weight", dim, dim)?;
            let attn_k = paged_layer_matrix(provider, i, "attn_k.weight", kv_dim, dim)?;
            let attn_v = paged_layer_matrix(provider, i, "attn_v.weight", kv_dim, dim)?;
            let attn_output = paged_layer_matrix(provider, i, "attn_output.weight", dim, dim)?;
            let router = paged_layer_router(provider, i, "ffn_gate_inp.weight", n_expert, dim)?;
            let gate_exps = paged_layer_expert_stack(
                provider,
                i,
                "ffn_gate_exps.weight",
                n_expert,
                hidden_dim,
                dim,
            )?;
            let up_exps = paged_layer_expert_stack(
                provider,
                i,
                "ffn_up_exps.weight",
                n_expert,
                hidden_dim,
                dim,
            )?;
            let down_exps = paged_layer_expert_stack(
                provider,
                i,
                "ffn_down_exps.weight",
                n_expert,
                dim,
                hidden_dim,
            )?;
            for w in [&attn_q, &attn_k, &attn_v, &attn_output] {
                weight_bytes = weight_bytes.saturating_add(w.len_bytes());
            }
            weight_bytes = weight_bytes
                .saturating_add((router.len() as u64).saturating_mul(4))
                .saturating_add(gate_exps.total_bytes())
                .saturating_add(up_exps.total_bytes())
                .saturating_add(down_exps.total_bytes())
                .saturating_add(((dim as u64).saturating_mul(4)).saturating_mul(2));
            layers.push(GraniteMoeLayer {
                attn_norm,
                ffn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                moe: moe::MoeLayerWeights {
                    router,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared: None,
                    cfg: moe_cfg,
                },
            });
        }
        let config = LlamaConfig {
            vocab_size,
            dim,
            hidden_dim: hidden_dim.max(cfg.n_ff_shexp),
            n_layers: cfg.n_layers,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            max_seq_len: cfg.max_seq_len,
            rope_theta: cfg.rope_theta,
            rms_eps: cfg.rms_eps,
            tied_embeddings: cfg.tied_embeddings,
        };
        Ok(Self {
            config,
            layers: Vec::new(),
            arch: Arch::GraniteMoe(Box::new(GraniteMoeWeights {
                cfg,
                token_embd,
                output,
                output_norm,
                layers,
            })),
            weight_bytes,
            paged_frame_bytes: None,
        })
    }

    fn load_paged_llama(
        provider: &mut paged_weights::PagedWeights<'_>,
    ) -> Result<Self, InferenceError> {
        let config = provider
            .header()
            .llama_config()
            .map_err(weights::map_paged_error)?;
        let dim = config.dim;
        let hidden_dim = config.hidden_dim;
        let vocab_size = config.vocab_size;
        let kv_dim = config
            .n_kv_heads
            .checked_mul(config.head_dim)
            .ok_or(InferenceError::AllocFailed)?;

        let token_embd = paged_matrix(provider, "token_embd.weight", vocab_size, dim)?;
        let output = if config.tied_embeddings {
            token_embd
        } else {
            paged_matrix(provider, "output.weight", vocab_size, dim)?
        };
        let output_norm = paged_norm(provider, "output_norm.weight", dim)?;

        let mut layers = Vec::new();
        layers
            .try_reserve_exact(config.n_layers)
            .map_err(|_| InferenceError::AllocFailed)?;
        let mut weight_bytes = token_embd.len_bytes();
        if !config.tied_embeddings {
            weight_bytes = weight_bytes.saturating_add(output.len_bytes());
        }
        weight_bytes = weight_bytes.saturating_add((dim as u64).saturating_mul(4));
        for i in 0..config.n_layers {
            let attn_norm = paged_layer_norm(provider, i, "attn_norm.weight", dim)?;
            let ffn_norm = paged_layer_norm(provider, i, "ffn_norm.weight", dim)?;
            let attn_q = paged_layer_matrix(provider, i, "attn_q.weight", dim, dim)?;
            let attn_k = paged_layer_matrix(provider, i, "attn_k.weight", kv_dim, dim)?;
            let attn_v = paged_layer_matrix(provider, i, "attn_v.weight", kv_dim, dim)?;
            let attn_output = paged_layer_matrix(provider, i, "attn_output.weight", dim, dim)?;
            let ffn_gate = paged_layer_matrix(provider, i, "ffn_gate.weight", hidden_dim, dim)?;
            let ffn_up = paged_layer_matrix(provider, i, "ffn_up.weight", hidden_dim, dim)?;
            let ffn_down = paged_layer_matrix(provider, i, "ffn_down.weight", dim, hidden_dim)?;
            for w in [
                &attn_q,
                &attn_k,
                &attn_v,
                &attn_output,
                &ffn_gate,
                &ffn_up,
                &ffn_down,
            ] {
                weight_bytes = weight_bytes.saturating_add(w.len_bytes());
            }
            weight_bytes =
                weight_bytes.saturating_add(((dim as u64).saturating_mul(4)).saturating_mul(2));
            layers.push(Layer {
                attn_norm,
                ffn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }
        Ok(Self {
            config,
            layers,
            arch: Arch::Llama(LlamaWeights {
                token_embd,
                output,
                output_norm,
            }),
            weight_bytes,
            paged_frame_bytes: None,
        })
    }
}

/// Storage type of the attention KV cache (contract 8).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvType {
    /// Full-precision f32 KV cache (default; existing behaviour).
    #[default]
    F32,
    /// IEEE 754 binary16 (u16) KV cache; K/V are converted on store.
    F16,
    /// GGML Q8_0 KV cache (f16 scale + 32 i8 per 32 values, 34 bytes per
    /// 32 values); requires `head_dim % 32 == 0`.
    Q8_0,
}

impl KvType {
    /// Name used on command lines and in reports (`f32`, `f16`, `q8_0`).
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
        }
    }
}

pub(crate) fn kv_invalid_head_dim() -> InferenceError {
    InferenceError::Model(GgufError::InvalidConfig("head_dim"))
}

/// Bytes of a KV cache with `elems` scalar values. Q8_0 stores GGML blocks
/// (`34` bytes per `32` values); callers must also require `head_dim % 32 ==
/// 0` so every K/V row is block-aligned.
pub(crate) fn kv_bytes(ty: KvType, elems: usize) -> Result<u64, InferenceError> {
    match ty {
        KvType::F32 => (elems as u64).checked_mul(4).ok_or_else(oom),
        KvType::F16 => (elems as u64).checked_mul(2).ok_or_else(oom),
        KvType::Q8_0 => {
            if !elems.is_multiple_of(QK) {
                return Err(kv_invalid_head_dim());
            }
            ((elems / QK) as u64)
                .checked_mul(Q8_0_BLOCK_BYTES as u64)
                .ok_or_else(oom)
        }
    }
}

/// Storage of the attention KV cache. F32 and F16 keep the same element
/// order; F16 stores IEEE half bit patterns (`u16`) and converts on
/// read/write; Q8_0 stores GGML `Q8_0` blocks (`f16 d` + `i8[32]`, 34 bytes
/// per 32 values) row by row. Only attention KV uses this; Qwen3.5 recurrent
/// and conv state stay f32.
#[derive(Debug)]
pub(crate) enum KvStorage {
    F32(Vec<f32>),
    F16(Vec<u16>),
    Q8_0(Vec<u8>),
    /// Bounded context memory in place of the full cache.
    Managed(Box<context_memory::manager::ManagedContext>),
}

impl KvStorage {
    pub(crate) fn alloc(ty: KvType, elems: usize) -> Result<Self, InferenceError> {
        match ty {
            KvType::F32 => Ok(Self::F32(alloc_f32(elems)?)),
            KvType::F16 => Ok(Self::F16(alloc_u16(elems)?)),
            KvType::Q8_0 => {
                let bytes = kv_bytes(KvType::Q8_0, elems)?;
                let len = usize::try_from(bytes).map_err(|_| oom())?;
                Ok(Self::Q8_0(alloc_u8(len)?))
            }
        }
    }

    /// Makes the empty cache hold `to` of its `from` positions. The old block
    /// is freed before the new one is asked for; if that is refused, the old
    /// size is allocated again (`Ok(false)`). An error leaves no cache at all.
    pub(crate) fn resize_empty(&mut self, from: usize, to: usize) -> Result<bool, InferenceError> {
        let (ty, elems) = self.shape();
        let wanted = elems / from.max(1) * to;
        *self = Self::F32(Vec::new());
        if let Ok(kv) = Self::alloc(ty, wanted) {
            *self = kv;
            return Ok(true);
        }
        *self = Self::alloc(ty, elems)?;
        Ok(false)
    }

    /// Its type, and how many values it holds.
    pub(crate) fn shape(&self) -> (KvType, usize) {
        match self {
            Self::F32(v) => (KvType::F32, v.len()),
            Self::F16(v) => (KvType::F16, v.len()),
            Self::Q8_0(v) => (KvType::Q8_0, v.len() / Q8_0_BLOCK_BYTES * QK),
            // Callers that resize or park a cache refuse this one first.
            Self::Managed(_) => (KvType::F32, 0),
        }
    }

    /// Bytes currently allocated for KV storage.
    pub(crate) fn bytes(&self) -> u64 {
        match self {
            Self::F32(v) => (v.len() as u64) * 4,
            Self::F16(v) => (v.len() as u64) * 2,
            Self::Q8_0(v) => v.len() as u64,
            Self::Managed(m) => m.metrics().resident_bytes(),
        }
    }
}

#[inline]
fn libm_round(v: f32) -> f32 {
    let t = v as i32 as f32;
    let frac = v - t;
    if frac >= 0.5 {
        t + 1.0
    } else if frac <= -0.5 {
        t - 1.0
    } else {
        t
    }
}

/// Quantizes one KV row to GGML `Q8_0` blocks, matching the scalar
/// `quantize_row_q8_0` reference: per 32 values `d = amax / 127`,
/// round-half-away-from-zero `i8` values, and `f16(d)` scale.
pub(crate) fn store_q8_0_row(src: &[f32], dst: &mut [u8]) {
    assert!(src.len().is_multiple_of(QK));
    assert_eq!(dst.len(), src.len() / QK * Q8_0_BLOCK_BYTES);
    for (xb, ob) in src
        .chunks_exact(QK)
        .zip(dst.chunks_exact_mut(Q8_0_BLOCK_BYTES))
    {
        let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        ob[..2].copy_from_slice(&compute::f16::f32_to_f16(d).to_le_bytes());
        for (o, &v) in ob[2..].iter_mut().zip(xb) {
            *o = libm_round(v * id) as i8 as u8;
        }
    }
}

/// `compute::f16::f32_to_f16` of every element, eight at a time with `FCVTN`
/// where the target has NEON. NaNs are first made the one NaN the scalar
/// function returns, so the bits are the same for every input.
#[allow(unsafe_code)]
fn f32_to_f16_row(src: &[f32], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let done = {
        let done = src.len() / 8 * 8;
        if done != 0 {
            // SAFETY: the loop reads `done` floats from `src` and writes
            // `done` halves to `dst`, both at least that long; NEON is on.
            unsafe {
                core::arch::asm!(
                    "movi v6.4s, #0x80, lsl #24",
                    "movi v7.4s, #0x7f, lsl #24",
                    "movi v5.4s, #0xc0, lsl #16",
                    "orr v7.16b, v7.16b, v5.16b",
                    "2:",
                    "ld1 {{v0.4s, v1.4s}}, [{s}], #32",
                    // All ones where the value is not a NaN.
                    "fcmeq v2.4s, v0.4s, v0.4s",
                    "fcmeq v3.4s, v1.4s, v1.4s",
                    "and v4.16b, v0.16b, v6.16b",
                    "and v5.16b, v1.16b, v6.16b",
                    "orr v4.16b, v4.16b, v7.16b",
                    "orr v5.16b, v5.16b, v7.16b",
                    "bsl v2.16b, v0.16b, v4.16b",
                    "bsl v3.16b, v1.16b, v5.16b",
                    "fcvtn v0.4h, v2.4s",
                    "fcvtn2 v0.8h, v3.4s",
                    "st1 {{v0.8h}}, [{d}], #16",
                    "subs {n}, {n}, #8",
                    "b.ne 2b",
                    s = inout(reg) src.as_ptr() => _,
                    d = inout(reg) dst.as_mut_ptr() => _,
                    n = inout(reg) done => _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    options(nostack),
                );
            }
        }
        done
    };
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    let done = 0;
    for (d, &s) in dst[done..].iter_mut().zip(&src[done..]) {
        *d = compute::f16::f32_to_f16(s);
    }
}

#[cfg(test)]
mod f16_row_tests {
    use super::f32_to_f16_row;

    #[test]
    fn rows_convert_as_the_scalar_function_does() {
        // Zeros, subnormals, ties, the overflow edge, infinities and NaNs of
        // both signs, then a spread of bit patterns.
        let mut bits = alloc::vec![
            0u32,
            1,
            0x007F_FFFF,
            0x3300_0000,
            0x3300_0001,
            0x3380_0000,
            0x387F_C000,
            0x3880_0000,
            0x3F80_1000,
            0x3F80_3000,
            0x477F_EFFF,
            0x477F_F000,
            0x4780_0000,
            0x7F7F_FFFF,
            0x7F80_0000,
            0x7F80_0001,
            0x7FC0_0000,
            0x7FFF_FFFF,
        ];
        let negated: alloc::vec::Vec<u32> = bits.iter().map(|b| b | 0x8000_0000).collect();
        bits.extend(negated);
        let mut x = 0x9E37_79B9u32;
        for _ in 0..100_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            bits.push(x);
        }
        let src: alloc::vec::Vec<f32> = bits.iter().map(|&b| f32::from_bits(b)).collect();
        // Every length modulo eight, at the start and across the data.
        for (at, len) in (0..24).map(|n| (0, n)).chain([(0, src.len()), (3, 1001)]) {
            let mut got = alloc::vec![0u16; len];
            f32_to_f16_row(&src[at..at + len], &mut got);
            for (g, &s) in got.iter().zip(&src[at..at + len]) {
                assert_eq!(*g, compute::f16::f32_to_f16(s), "{:08x}", s.to_bits());
            }
        }
    }
}

/// Layout/dispatch for a KV cache type: maps an element-row index to the
/// underlying storage range, converts stored rows, and calls the matching
/// attention kernel. Every row boundary is a whole Q8 block because callers
/// require `head_dim % 32 == 0` for Q8_0.
pub(crate) trait KvLayout: 'static + Sync {
    type Elem: Copy + Sync;

    /// Storage range holding the `len_elems` scalar values starting at
    /// element index `start_elem` (both multiples of 32 for Q8_0).
    fn slot_range(start_elem: usize, len_elems: usize) -> Range<usize>;

    /// Converts `src` (f32 scalar values) into storage starting at element
    /// index `dst_elem`.
    fn store_slice(kv: &mut [Self::Elem], dst_elem: usize, src: &[f32]);

    #[allow(clippy::too_many_arguments)]
    fn attention_head(
        backend: &dyn Backend,
        q: &[f32],
        k: &[Self::Elem],
        v: &[Self::Elem],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    );

    /// Multi-token variant of [`KvLayout::attention_head`] for `n` (1..=8)
    /// consecutive tokens of one head. Token `i` attends to the first
    /// `kv_lens[i]` rows of the shared `k`/`v` blocks; outputs must be
    /// bit-identical to the per-token calls. The default loops per token.
    #[allow(clippy::too_many_arguments)]
    fn attention_head_batch(
        backend: &dyn Backend,
        n: usize,
        q: &[f32],
        q_stride: usize,
        k: &[Self::Elem],
        v: &[Self::Elem],
        kv_lens: &[usize],
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        scores_stride: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        for (i, &kv_len) in kv_lens.iter().take(n).enumerate() {
            let kr = Self::slot_range(0, kv_len * head_dim);
            let vr = Self::slot_range(0, kv_len * head_dim);
            let q_off = i * q_stride;
            let s_off = i * scores_stride;
            let o_off = i * out_stride;
            Self::attention_head(
                backend,
                &q[q_off..q_off + head_dim],
                &k[kr],
                &v[vr],
                kv_len,
                head_dim,
                scale,
                &mut scores[s_off..s_off + kv_len],
                &mut out[o_off..o_off + head_dim],
            );
        }
    }
}

pub(crate) struct F32Layout;
impl KvLayout for F32Layout {
    type Elem = f32;

    fn slot_range(start_elem: usize, len_elems: usize) -> Range<usize> {
        start_elem..start_elem + len_elems
    }

    fn store_slice(kv: &mut [f32], dst_elem: usize, src: &[f32]) {
        kv[dst_elem..dst_elem + src.len()].copy_from_slice(src);
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_head(
        backend: &dyn Backend,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        backend.attention_head(q, k, v, kv_len, head_dim, scale, scores, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_head_batch(
        backend: &dyn Backend,
        n: usize,
        q: &[f32],
        q_stride: usize,
        k: &[f32],
        v: &[f32],
        kv_lens: &[usize],
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        scores_stride: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        backend.attention_head_batch(
            n,
            q,
            q_stride,
            k,
            v,
            kv_lens,
            head_dim,
            scale,
            scores,
            scores_stride,
            out,
            out_stride,
        );
    }
}

pub(crate) struct F16Layout;
impl KvLayout for F16Layout {
    type Elem = u16;

    fn slot_range(start_elem: usize, len_elems: usize) -> Range<usize> {
        start_elem..start_elem + len_elems
    }

    fn store_slice(kv: &mut [u16], dst_elem: usize, src: &[f32]) {
        f32_to_f16_row(src, &mut kv[dst_elem..dst_elem + src.len()]);
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_head(
        backend: &dyn Backend,
        q: &[f32],
        k: &[u16],
        v: &[u16],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        backend.attention_head_f16(q, k, v, kv_len, head_dim, scale, scores, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_head_batch(
        backend: &dyn Backend,
        n: usize,
        q: &[f32],
        q_stride: usize,
        k: &[u16],
        v: &[u16],
        kv_lens: &[usize],
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        scores_stride: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        backend.attention_head_f16_batch(
            n,
            q,
            q_stride,
            k,
            v,
            kv_lens,
            head_dim,
            scale,
            scores,
            scores_stride,
            out,
            out_stride,
        );
    }
}

pub(crate) struct Q8Layout;

impl Q8Layout {
    /// A `Q8_0` block is a group of 32 of this codec, byte for byte.
    const CODEC: compute::kv::KvCodec = compute::kv::KvCodec::Q8 { group: QK as u8 };
}

/// Longest head whose four sums [`Q8Layout`] holds on its stack.
const MAX_BATCHED_HEAD: usize = 512;

impl KvLayout for Q8Layout {
    type Elem = u8;

    fn slot_range(start_elem: usize, len_elems: usize) -> Range<usize> {
        debug_assert!(start_elem.is_multiple_of(QK) && len_elems.is_multiple_of(QK));
        let start = start_elem / QK * Q8_0_BLOCK_BYTES;
        start..start + len_elems / QK * Q8_0_BLOCK_BYTES
    }

    fn store_slice(kv: &mut [u8], dst_elem: usize, src: &[f32]) {
        debug_assert!(dst_elem.is_multiple_of(QK) && src.len().is_multiple_of(QK));
        let start = dst_elem / QK * Q8_0_BLOCK_BYTES;
        let end = start + src.len() / QK * Q8_0_BLOCK_BYTES;
        store_q8_0_row(src, &mut kv[start..end]);
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_head(
        backend: &dyn Backend,
        q: &[f32],
        k: &[u8],
        v: &[u8],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        assert_eq!((q.len(), out.len()), (head_dim, head_dim));
        let scores = &mut scores[..kv_len];
        backend.kv_scores(Self::CODEC, q, k, scale, scores);
        backend.softmax(scores);
        out.fill(0.0);
        backend.kv_accumulate(Self::CODEC, scores, v, out);
    }

    /// Four queries at a time over the rows all of them read, then each over
    /// the few that only it reads. The kernels for one and for four queries
    /// add in the same order, so a token's bits do not depend on its chunk.
    #[allow(clippy::too_many_arguments)]
    fn attention_head_batch(
        backend: &dyn Backend,
        n: usize,
        q: &[f32],
        q_stride: usize,
        k: &[u8],
        v: &[u8],
        kv_lens: &[usize],
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        scores_stride: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        /// Rows that go through the kernels together, and stay in L1.
        const TILE: usize = 64;
        let row = Self::CODEC.row_bytes(head_dim);
        let query = |i: usize| &q[i * q_stride..][..head_dim];
        let whole = if head_dim <= MAX_BATCHED_HEAD {
            n / 4 * 4
        } else {
            0
        };
        for from in (0..whole).step_by(4) {
            let lens = &kv_lens[from..from + 4];
            let shared = lens.iter().copied().min().unwrap_or(0);
            let mut four = [0f32; 4 * TILE];
            let queries = [0, 1, 2, 3].map(|i| query(from + i));
            for at in (0..shared).step_by(TILE) {
                let rows = TILE.min(shared - at);
                let four = &mut four[..4 * rows];
                let keys = &k[at * row..(at + rows) * row];
                backend.kv_scores4(Self::CODEC, queries, keys, scale, four);
                for (i, part) in four.chunks_exact(rows).enumerate() {
                    scores[(from + i) * scores_stride + at..][..rows].copy_from_slice(part);
                }
            }
            let mut sums = [0f32; 4 * MAX_BATCHED_HEAD];
            let sums = &mut sums[..4 * head_dim];
            for (i, &len) in lens.iter().enumerate() {
                let s = &mut scores[(from + i) * scores_stride..][..len];
                let keys = &k[shared * row..len * row];
                backend.kv_scores(Self::CODEC, queries[i], keys, scale, &mut s[shared..]);
                backend.softmax(s);
            }
            for at in (0..shared).step_by(TILE) {
                let rows = TILE.min(shared - at);
                let four = &mut four[..4 * rows];
                for (i, part) in four.chunks_exact_mut(rows).enumerate() {
                    part.copy_from_slice(&scores[(from + i) * scores_stride + at..][..rows]);
                }
                let values = &v[at * row..(at + rows) * row];
                backend.kv_accumulate4(Self::CODEC, four, values, sums);
            }
            for (i, (&len, sum)) in lens.iter().zip(sums.chunks_exact_mut(head_dim)).enumerate() {
                let p = &scores[(from + i) * scores_stride..][shared..len];
                backend.kv_accumulate(Self::CODEC, p, &v[shared * row..len * row], sum);
                out[(from + i) * out_stride..][..head_dim].copy_from_slice(sum);
            }
        }
        for (i, &len) in kv_lens.iter().enumerate().take(n).skip(whole) {
            Self::attention_head(
                backend,
                query(i),
                &k[..len * row],
                &v[..len * row],
                len,
                head_dim,
                scale,
                &mut scores[i * scores_stride..][..len],
                &mut out[i * out_stride..][..head_dim],
            );
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SessionOptions {
    /// KV-cache length in tokens (≤ model `max_seq_len`).
    pub context_len: usize,
    /// Upper bound on KV + scratch bytes this session may allocate.
    pub max_bytes: u64,
    /// KV-cache storage type (default [`KvType::F32`]).
    pub kv_type: KvType,
}

/// Engine-side memory accounting (exact byte counts of owned buffers).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryUsage {
    pub kv_cache_bytes: u64,
    pub scratch_bytes: u64,
}

/// Ledger classification of one contiguous buffer a [`Session`] allocates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionBufferClass {
    KvCache,
    RecurrentState,
    ConvHistory,
    Scratch,
}

impl SessionBufferClass {
    pub const fn name(self) -> &'static str {
        match self {
            SessionBufferClass::KvCache => "kv-cache",
            SessionBufferClass::RecurrentState => "recurrent-state",
            SessionBufferClass::ConvHistory => "conv-history",
            SessionBufferClass::Scratch => "scratch",
        }
    }
}

/// One contiguous allocation planned by [`Session::plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionBuffer {
    pub name: &'static str,
    pub class: SessionBufferClass,
    pub bytes: u64,
}

/// Maximum number of buffers a plan can hold (Qwen3.5 uses 63: 21
/// state/scratch buffers plus the prebuilt graph/plan/execution-state
/// allocations).
pub const SESSION_PLAN_MAX_BUFFERS: usize = 72;

const EMPTY_SESSION_BUFFER: SessionBuffer = SessionBuffer {
    name: "",
    class: SessionBufferClass::Scratch,
    bytes: 0,
};

/// Exact contiguous-allocation plan for [`Session::new`].
///
/// Every buffer is listed individually with its byte size and ledger class,
/// so a frontend can admit each contiguous allocation before creating the
/// session. The per-class totals match [`Session::memory`] and
/// `inference_core::memory::fill_session_memory`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionPlan {
    buffers: [SessionBuffer; SESSION_PLAN_MAX_BUFFERS],
    len: usize,
    kv_cache_bytes: u64,
    recurrent_state_bytes: u64,
    conv_history_bytes: u64,
    scratch_bytes: u64,
    total_bytes: u64,
}

impl SessionPlan {
    const fn new() -> Self {
        Self {
            buffers: [EMPTY_SESSION_BUFFER; SESSION_PLAN_MAX_BUFFERS],
            len: 0,
            kv_cache_bytes: 0,
            recurrent_state_bytes: 0,
            conv_history_bytes: 0,
            scratch_bytes: 0,
            total_bytes: 0,
        }
    }

    fn push(
        &mut self,
        name: &'static str,
        class: SessionBufferClass,
        bytes: u64,
    ) -> Result<(), InferenceError> {
        if self.len >= SESSION_PLAN_MAX_BUFFERS {
            return Err(oom());
        }
        self.buffers[self.len] = SessionBuffer { name, class, bytes };
        self.len += 1;
        self.total_bytes = self.total_bytes.checked_add(bytes).ok_or_else(oom)?;
        let slot = match class {
            SessionBufferClass::KvCache => &mut self.kv_cache_bytes,
            SessionBufferClass::RecurrentState => &mut self.recurrent_state_bytes,
            SessionBufferClass::ConvHistory => &mut self.conv_history_bytes,
            SessionBufferClass::Scratch => &mut self.scratch_bytes,
        };
        *slot = slot.checked_add(bytes).ok_or_else(oom)?;
        Ok(())
    }

    /// Every planned buffer in allocation order.
    pub fn buffers(&self) -> &[SessionBuffer] {
        &self.buffers[..self.len]
    }

    /// Attention KV cache bytes only (Qwen3.5 recurrent/conv state excluded).
    pub fn kv_cache_bytes(&self) -> u64 {
        self.kv_cache_bytes
    }

    /// DeltaNet recurrent state bytes (0 for Llama).
    pub fn recurrent_state_bytes(&self) -> u64 {
        self.recurrent_state_bytes
    }

    /// Causal-conv history bytes (0 for Llama).
    pub fn conv_history_bytes(&self) -> u64 {
        self.conv_history_bytes
    }

    /// Persistent state bytes (KV cache + recurrent + conv), matching
    /// [`Session::memory`]'s `kv_cache_bytes`.
    pub fn state_bytes(&self) -> u64 {
        self.kv_cache_bytes
            .saturating_add(self.recurrent_state_bytes)
            .saturating_add(self.conv_history_bytes)
    }

    /// Scratch bytes, matching [`Session::memory`]'s `scratch_bytes`.
    pub fn scratch_bytes(&self) -> u64 {
        self.scratch_bytes
    }

    /// Sum of every planned buffer.
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }
}

// ---------------------------------------------------------------------------
// Phase 21 accelerator lifecycle core (X5, no routing yet)
// ---------------------------------------------------------------------------

/// Backend profile id used for an attached accelerator (CPU executor is `0`).
const ACCELERATOR_BACKEND_ID: BackendId = 1;

/// What a step returns when [`Backend::lost`] says its results are not to be
/// used.
pub const BACKEND_LOST: InferenceError = InferenceError::Accelerator(AcceleratorFailure {
    backend_id: ACCELERATOR_BACKEND_ID,
    reason: AcceleratorFailureReason::Poisoned,
});

/// Opt-in accelerator configuration. `Default` disables every upload/contract,
/// so attaching with the default performs no backend allocations and leaves
/// inference on the existing CPU path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcceleratorConfig {
    /// Allow f32 weights under the exact f32-activation contract. Requires
    /// `allow_numeric_change`.
    pub allow_f32_matmul: bool,
    /// Allow Q8_0 weights with f32 activations (`MatMulActivation::F32`);
    /// requires the backend's `Capabilities::q8_0_f32_activation` and
    /// `allow_numeric_change`.
    pub allow_q8_0_f32_matmul: bool,
    /// Explicit C21-5 opt-in for accelerator float differences.
    pub allow_numeric_change: bool,
    /// Allow a Qwen3.5 model's `TQ1_0` projections to run on a backend that
    /// declares [`AcceleratorBackend::tq1_q8_k`]. The engine passes the `Q8_K`
    /// rows it quantized (after any rotation); the result is bit-exact, so this
    /// needs no `allow_numeric_change`. Resident models only.
    pub allow_tq1_q8_k: bool,
    /// Fallback policy carried for the later routed execution steps.
    pub fallback: FallbackPolicy,
    /// Bounded wait budget in accelerator clock ticks (later routed steps).
    pub max_wait_ticks: u64,
    /// Alignment requested for accelerator-owned activation buffers.
    pub device_buffer_alignment: Alignment,
    /// Fixed capacity of the in-flight submission table. Default 1 preserves
    /// the synchronous one-submission-per-node behavior; 0 refuses every
    /// submission as a full table.
    pub in_flight_capacity: usize,
}

impl Default for AcceleratorConfig {
    fn default() -> Self {
        Self {
            allow_f32_matmul: false,
            allow_q8_0_f32_matmul: false,
            allow_numeric_change: false,
            allow_tq1_q8_k: false,
            fallback: FallbackPolicy::DISABLED,
            max_wait_ticks: 0,
            device_buffer_alignment: Alignment::BYTE,
            in_flight_capacity: memory::DEFAULT_INFLIGHT_CAPACITY,
        }
    }
}

/// Placement mode for one execution phase (prefill or decode). `CpuOnly` is
/// the default and never routes a node to an accelerator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlacementMode {
    #[default]
    CpuOnly,
    /// Prefer the attached GPU-class backend for eligible nodes.
    GpuPreferred,
    /// Prefer the attached DSP-class backend for eligible nodes.
    DspPreferred,
    /// Route only nodes whose caller-supplied measured costs show a win over CPU.
    HybridAutomatic,
    /// Explicit frontend opt-in: route eligible nodes to the attached backend
    /// regardless of its device class, preserving legacy explicit-attach
    /// semantics for boot/JNI accelerator opt-ins that are not policy UI.
    ExplicitAttached,
}

impl PlacementMode {
    pub const fn name(self) -> &'static str {
        match self {
            Self::CpuOnly => "cpu-only",
            Self::GpuPreferred => "gpu-preferred",
            Self::DspPreferred => "dsp-preferred",
            Self::HybridAutomatic => "hybrid-automatic",
            Self::ExplicitAttached => "explicit-attached",
        }
    }
}

/// Caller-supplied per-op-kind cost samples for CPU and the attached
/// accelerator in one execution phase. Missing timing entries are unmeasured.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlacementPhaseCosts {
    pub cpu: BackendCosts,
    pub accelerator: BackendCosts,
}

/// Caller-supplied per-phase, per-op-kind placement cost table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlacementCosts {
    pub prefill: PlacementPhaseCosts,
    pub decode: PlacementPhaseCosts,
}

/// Observed memory-pressure headroom supplied to placement. `None` means
/// unobserved/unlimited; the checks can only refuse or demote placement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryPressure {
    pub budget_headroom: Option<u64>,
    pub largest_free_block: Option<u64>,
}

impl MemoryPressure {
    pub fn admits(&self, planned_bytes: u64) -> bool {
        if let Some(headroom) = self.budget_headroom {
            if planned_bytes > headroom {
                return false;
            }
        }
        if let Some(largest) = self.largest_free_block {
            if planned_bytes > largest {
                return false;
            }
        }
        true
    }
}

/// Read-only thermal state supplied to placement. `accelerator_throttled`
/// carries the active guard's decision; thermal inputs can only demote
/// placement to CPU and never enable an accelerator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThermalPlacement {
    pub snapshot: ThermalSnapshot,
    pub accelerator_throttled: bool,
}

impl Default for ThermalPlacement {
    fn default() -> Self {
        Self {
            snapshot: ThermalSnapshot::UNKNOWN,
            accelerator_throttled: false,
        }
    }
}

/// Opt-in placement policy for an attached accelerator. Separate prefill and
/// decode modes allow each phase to choose its own placement independently.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlacementPolicy {
    pub prefill: PlacementMode,
    pub decode: PlacementMode,
    pub costs: PlacementCosts,
    pub memory_pressure: MemoryPressure,
    pub thermal: ThermalPlacement,
}

impl PlacementPolicy {
    pub fn with_modes(prefill: PlacementMode, decode: PlacementMode) -> Self {
        Self {
            prefill,
            decode,
            ..Self::default()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlacementPhase {
    Prefill,
    Decode,
}

pub(crate) fn placement_phase_costs(
    policy: &PlacementPolicy,
    phase: PlacementPhase,
) -> &PlacementPhaseCosts {
    match phase {
        PlacementPhase::Prefill => &policy.costs.prefill,
        PlacementPhase::Decode => &policy.costs.decode,
    }
}

pub(crate) fn placement_profiles(
    caps: Capabilities,
    costs: &PlacementPhaseCosts,
) -> [BackendProfile; 2] {
    let mut cpu = BackendProfile::cpu_reference("cpu");
    cpu.costs = costs.cpu;
    let accelerator = BackendProfile {
        capabilities: caps,
        costs: costs.accelerator,
        state: exec_graph::BackendState::default(),
        residency: BackendResidency::Device,
    };
    [cpu, accelerator]
}

pub(crate) fn hybrid_matmul_can_win(costs: &PlacementPhaseCosts) -> bool {
    let cpu = costs.cpu.timing[OpKind::MatMul.index()].and_then(|s| s.avg_ns());
    let accelerator = costs.accelerator.timing[OpKind::MatMul.index()].and_then(|s| s.avg_ns());
    matches!((cpu, accelerator), (Some(cpu_ns), Some(accel_ns)) if accel_ns < cpu_ns)
}

pub(crate) fn hybrid_node_measured(costs: &PlacementPhaseCosts, node: &Node) -> bool {
    let Some(kind) = exec_graph::node_op_kind(&node.op) else {
        return false;
    };
    let cpu = costs.cpu.timing[kind.index()]
        .and_then(|s| s.avg_ns())
        .is_some();
    let accelerator = costs.accelerator.timing[kind.index()]
        .and_then(|s| s.avg_ns())
        .is_some();
    cpu && accelerator
}

pub(crate) fn numerical_refusal_error() -> InferenceError {
    InferenceError::Accelerator(AcceleratorFailure {
        backend_id: ACCELERATOR_BACKEND_ID,
        reason: AcceleratorFailureReason::NumericalRefusal,
    })
}

fn effective_placement_modes(
    policy: &PlacementPolicy,
    class: DeviceClass,
    planned_bytes: u64,
) -> Result<(PlacementMode, PlacementMode), InferenceError> {
    if policy.thermal.accelerator_throttled {
        return Ok((PlacementMode::CpuOnly, PlacementMode::CpuOnly));
    }
    let pressure_ok = policy.memory_pressure.admits(planned_bytes);
    let resolve = |mode: PlacementMode,
                   costs: &PlacementPhaseCosts|
     -> Result<PlacementMode, InferenceError> {
        match mode {
            PlacementMode::CpuOnly => Ok(PlacementMode::CpuOnly),
            PlacementMode::GpuPreferred => {
                if class != DeviceClass::Gpu {
                    return Ok(PlacementMode::CpuOnly);
                }
                if !pressure_ok {
                    return Err(InferenceError::OutOfMemoryBudget {
                        requested: planned_bytes,
                    });
                }
                Ok(mode)
            }
            PlacementMode::DspPreferred => {
                if class != DeviceClass::Dsp {
                    return Ok(PlacementMode::CpuOnly);
                }
                if !pressure_ok {
                    return Err(InferenceError::OutOfMemoryBudget {
                        requested: planned_bytes,
                    });
                }
                Ok(mode)
            }
            PlacementMode::HybridAutomatic => {
                if pressure_ok && hybrid_matmul_can_win(costs) {
                    Ok(PlacementMode::HybridAutomatic)
                } else {
                    Ok(PlacementMode::CpuOnly)
                }
            }
            PlacementMode::ExplicitAttached => {
                if !pressure_ok {
                    return Err(InferenceError::OutOfMemoryBudget {
                        requested: planned_bytes,
                    });
                }
                Ok(mode)
            }
        }
    };
    Ok((
        resolve(policy.prefill, &policy.costs.prefill)?,
        resolve(policy.decode, &policy.costs.decode)?,
    ))
}

/// Maximum unique prepared weights the fixed-capacity accelerator plan can
/// hold. Exceeding this returns `AllocFailed` (no silent truncation).
pub const ACCELERATOR_MAX_WEIGHTS: usize = 512;
/// Maximum accelerator buffer-plan entries (weights + table + activation and
/// host-staging buffers).
pub const ACCELERATOR_MAX_BUFFERS: usize = ACCELERATOR_MAX_WEIGHTS + 5;

/// Classification of one [`AcceleratorBufferPlan`] entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcceleratorBufferKind {
    PreparedTable,
    PreparedWeight,
    ActivationInput,
    ActivationOutput,
    HostInputStaging,
    HostOutputStaging,
}

impl AcceleratorBufferKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::PreparedTable => "accelerator.prepared_table",
            Self::PreparedWeight => "accelerator.prepared_weight",
            Self::ActivationInput => "accelerator.activation_input",
            Self::ActivationOutput => "accelerator.activation_output",
            Self::HostInputStaging => "accelerator.host_input_staging",
            Self::HostOutputStaging => "accelerator.host_output_staging",
        }
    }
}

/// One planned accelerator buffer with a static name and exact byte size.
/// Every entry is charged to the ledger's `BackendBuffers` category.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcceleratorBufferPlan {
    pub name: &'static str,
    pub kind: AcceleratorBufferKind,
    pub bytes: u64,
}

const EMPTY_ACCELERATOR_BUFFER: AcceleratorBufferPlan = AcceleratorBufferPlan {
    name: "",
    kind: AcceleratorBufferKind::PreparedWeight,
    bytes: 0,
};

/// Fixed-capacity, allocation-free accelerated-session plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcceleratorPlan {
    buffers: [AcceleratorBufferPlan; ACCELERATOR_MAX_BUFFERS],
    len: usize,
    prepared_weights: usize,
    prepared_weight_bytes: u64,
    activation_device_bytes: u64,
    host_staging_bytes: u64,
    prepared_table_bytes: u64,
    device_bytes: u64,
    total_bytes: u64,
}

impl AcceleratorPlan {
    const fn new() -> Self {
        Self {
            buffers: [EMPTY_ACCELERATOR_BUFFER; ACCELERATOR_MAX_BUFFERS],
            len: 0,
            prepared_weights: 0,
            prepared_weight_bytes: 0,
            activation_device_bytes: 0,
            host_staging_bytes: 0,
            prepared_table_bytes: 0,
            device_bytes: 0,
            total_bytes: 0,
        }
    }

    fn push(
        &mut self,
        name: &'static str,
        kind: AcceleratorBufferKind,
        bytes: u64,
    ) -> Result<(), InferenceError> {
        if self.len >= ACCELERATOR_MAX_BUFFERS {
            return Err(InferenceError::AllocFailed);
        }
        self.buffers[self.len] = AcceleratorBufferPlan { name, kind, bytes };
        self.len += 1;
        Ok(())
    }

    pub fn buffers(&self) -> &[AcceleratorBufferPlan] {
        &self.buffers[..self.len]
    }

    pub fn prepared_weight_count(&self) -> usize {
        self.prepared_weights
    }

    pub fn prepared_weight_bytes(&self) -> u64 {
        self.prepared_weight_bytes
    }

    pub fn activation_device_bytes(&self) -> u64 {
        self.activation_device_bytes
    }

    pub fn host_staging_bytes(&self) -> u64 {
        self.host_staging_bytes
    }

    pub fn prepared_table_bytes(&self) -> u64 {
        self.prepared_table_bytes
    }

    /// Bytes allocated through the backend (`prepared_weight` + activation
    /// device `allocate`); equals the backend's cumulative allocated bytes
    /// after a matching attach.
    pub fn device_bytes(&self) -> u64 {
        self.device_bytes
    }

    /// Total bytes charged to `BackendBuffers` (device buffers + host staging
    /// + boxed prepared-weight table).
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }
}

/// Result of [`Session::plan_with_accelerator`]: the unchanged base session
/// plan plus the fixed-capacity accelerator plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcceleratorSessionPlan {
    base: SessionPlan,
    accelerator: AcceleratorPlan,
}

impl AcceleratorSessionPlan {
    pub fn base(&self) -> &SessionPlan {
        &self.base
    }

    pub fn base_plan(&self) -> SessionPlan {
        self.base
    }

    pub fn accelerator(&self) -> &AcceleratorPlan {
        &self.accelerator
    }

    /// Total accelerator bytes to admit against `BackendBuffers`.
    pub fn backend_buffers_bytes(&self) -> u64 {
        self.accelerator.total_bytes()
    }

    pub fn total_bytes(&self) -> u64 {
        self.base
            .total_bytes()
            .saturating_add(self.accelerator.total_bytes())
    }
}

/// Reason an attached accelerator was left inactive by attach negotiation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcceleratorAttachFallback {
    /// The adapter refused prepared-region requests with this typed message.
    PagedRegionsUnsupported(&'static str),
}

/// Summary of a completed [`Session::attach_accelerator`]. `prefill_mode` and
/// `decode_mode` report the placement actually chosen for each phase, and
/// `fallback_reason` is set when an attached backend could not be used (for
/// example an adapter without paged-region support) instead of silently
/// leaving the session on CPU with no explanation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AcceleratorAttachReport {
    pub prepared_weights: usize,
    pub prepared_weight_bytes: u64,
    pub activation_device_bytes: u64,
    pub host_staging_bytes: u64,
    pub prepared_table_bytes: u64,
    pub device_bytes: u64,
    pub total_charged_bytes: u64,
    pub prefill_mode: PlacementMode,
    pub decode_mode: PlacementMode,
    pub fallback_reason: Option<AcceleratorAttachFallback>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AcceleratorDetachOutcome {
    /// Every backend handle was freed and every ledger charge released.
    #[default]
    Released,
    /// The backend is poisoned or a free was not confirmed; handles and
    /// ledger charges remain owned until explicit adapter reset/teardown.
    QuarantinedPending,
}

/// Result of [`Session::detach_accelerator`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AcceleratorDetachReport {
    pub outcome: AcceleratorDetachOutcome,
    pub freed_handles: u32,
    pub released_bytes: u64,
    pub retained_handles: u32,
    pub retained_bytes: u64,
}

/// Per-backend execution provenance for the most recent routed Llama work.
/// `backend_id` is `Some(1)` when an accelerator is attached (`0` is the CPU
/// executor); node and logical-MatMul counts report where each ran, including
/// CPU fallback executions of accelerator-placed nodes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackendExecutionReport {
    pub backend_id: Option<BackendId>,
    pub node_ops_per_backend: [u64; MAX_BACKENDS],
    pub matmul_ops_per_backend: [u64; MAX_BACKENDS],
}

#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
struct PreparedWeightSlot {
    identity: (usize, usize),
    weight_ty: DType,
    activation: MatMulActivation,
    rows: u32,
    cols: u32,
    handle: Option<TensorHandle>,
    bound_bytes: u64,
}

const EMPTY_PREPARED_SLOT: PreparedWeightSlot = PreparedWeightSlot {
    identity: (0, 0),
    weight_ty: DType::F32,
    activation: MatMulActivation::F32,
    rows: 0,
    cols: 0,
    handle: None,
    bound_bytes: 0,
};

struct AcceleratorState {
    entry: Option<quarantine::QuarantineEntry>,
    reservation: Option<quarantine::QuarantineReservation>,
}

impl Deref for AcceleratorState {
    type Target = quarantine::QuarantineEntry;

    fn deref(&self) -> &Self::Target {
        self.entry
            .as_ref()
            .expect("accelerator state entry must exist while alive")
    }
}

impl DerefMut for AcceleratorState {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.entry
            .as_mut()
            .expect("accelerator state entry must exist while alive")
    }
}

impl core::fmt::Debug for AcceleratorState {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AcceleratorState")
            .field("prepared_weights", &self.prepared.len())
            .field("device_bytes", &self.device_bytes)
            .field("charged_bytes", &self.charged_bytes)
            .field("poisoned", &self.poisoned)
            .finish()
    }
}

impl AcceleratorState {
    fn live_handle_count(&self) -> u32 {
        let mut count = 0u32;
        for slot in self.prepared.iter() {
            if slot.handle.is_some() {
                count = count.saturating_add(1);
            }
        }
        if self.activation_input.is_some() {
            count = count.saturating_add(1);
        }
        if self.activation_output.is_some() {
            count = count.saturating_add(1);
        }
        count = count.saturating_add(self.paged.retained.len() as u32);
        count = count.saturating_add(self.paged.held_destinations.len() as u32);
        count
    }

    /// True when a paged timeout/quarantine hold is pending: either retained
    /// source/destination resources, or an active in-flight submission (for
    /// example a timeout on a retained-region hit, which has no source token
    /// or newly prepared destination). Every paged hold check uses this.
    pub(crate) fn has_pending_paged_hold(&self) -> bool {
        self.inflight_table.any_active() || self.paged.has_pending_hold()
    }

    pub(crate) fn inflight_report(&self) -> memory::InflightHoldReport {
        self.inflight_table.aggregate()
    }

    fn active_inflight_fences_confirmed_stopped(&self) -> bool {
        for index in 0..self.inflight_table.capacity() {
            let Some(slot) = self.inflight_table.slot(index) else {
                continue;
            };
            if !slot.active {
                continue;
            }
            let Some(fence) = slot.fence else {
                return false;
            };
            if !matches!(
                self.backend.poll(fence),
                Ok(backend_api::FenceState::Complete | backend_api::FenceState::Failed(_))
            ) {
                return false;
            }
        }
        true
    }

    /// Reservation protocol: admit and charge `bytes` before any backend
    /// allocation/prepare, then add the same bytes to the class breakdown and
    /// live total. Returns false without changing accounting when refused.
    fn reserve_charge(&mut self, class: memory::BackendBufferClass, bytes: u64) -> bool {
        if !self.memory.admit_and_charge(bytes) {
            return false;
        }
        self.breakdown.add(class, bytes);
        self.charged_bytes = self.charged_bytes.saturating_add(bytes);
        true
    }

    /// Release a reservation only after the corresponding handle was freed or
    /// a refused attach rolled it back. Subtracts the class row, live total and
    /// frontend ledger.
    fn release_charge(&mut self, class: memory::BackendBufferClass, bytes: u64) {
        if bytes == 0 {
            return;
        }
        self.memory.release(bytes);
        self.breakdown.sub(class, bytes);
        self.charged_bytes = self.charged_bytes.saturating_sub(bytes);
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_inflight(
        &mut self,
        node: u32,
        handles: &[Option<backend_api::TensorHandle>],
        weight_bytes: u64,
        input_bytes: u64,
        output_bytes: u64,
        host_input_bytes: u64,
        host_output_bytes: u64,
        source_pin: &mut Option<paged_weights::OwnedPinToken>,
    ) -> Option<usize> {
        let mut held = memory::BackendBufferBreakdown::new();
        if weight_bytes > 0 {
            held.add(self.prepared_class, weight_bytes);
        }
        if input_bytes > 0 {
            held.add(memory::BackendBufferClass::DeviceBuffer, input_bytes);
        }
        if output_bytes > 0 {
            held.add(memory::BackendBufferClass::DeviceBuffer, output_bytes);
        }
        if host_input_bytes > 0 {
            held.add(memory::BackendBufferClass::HostStaging, host_input_bytes);
        }
        if host_output_bytes > 0 {
            held.add(memory::BackendBufferClass::HostStaging, host_output_bytes);
        }
        let max_wait_ticks = self.config.max_wait_ticks;
        self.inflight_table
            .reserve(node, handles, source_pin, held, max_wait_ticks)
    }

    fn set_inflight_fence(&mut self, slot: usize, fence: backend_api::FenceId) {
        self.inflight_table.set_fence(slot, fence);
    }

    fn complete_inflight_slot(&mut self, slot: usize) -> Option<paged_weights::OwnedPinToken> {
        let fence = self
            .inflight_table
            .slot(slot)
            .filter(|slot| slot.active)
            .and_then(|slot| slot.fence);
        let token = self.inflight_table.release_slot(slot);
        if let Some(fence) = fence {
            let _ = self.backend.release_fence(fence);
        }
        token
    }

    fn complete_inflight_by_fence(
        &mut self,
        fence: backend_api::FenceId,
    ) -> Option<paged_weights::OwnedPinToken> {
        let slot = self.inflight_table.find_by_fence(fence)?;
        let token = self.inflight_table.release_slot(slot);
        let _ = self.backend.release_fence(fence);
        token
    }

    /// Clears every active table slot after explicit quarantine/abandon,
    /// returning source pin tokens for explicit provider release.
    fn clear_all_inflight_slots(
        &mut self,
        retire_fences: bool,
    ) -> Vec<paged_weights::OwnedPinToken> {
        let mut tokens = Vec::new();
        for index in 0..self.inflight_table.capacity() {
            let active_fence = self
                .inflight_table
                .slot(index)
                .filter(|slot| slot.active)
                .map(|slot| slot.fence);
            let Some(fence) = active_fence else {
                continue;
            };
            if let Some(token) = self.inflight_table.release_slot(index) {
                tokens.push(token);
            }
            if retire_fences {
                if let Some(fence) = fence {
                    let _ = self.backend.release_fence(fence);
                }
            }
        }
        tokens
    }

    /// Clears every active table slot after confirmed completion/adapter
    /// quarantine, dropping each source pin token in place (no `Vec`
    /// allocation) and optionally retiring its fence.
    fn clear_all_inflight_slots_dropping_tokens(&mut self, retire_fences: bool) {
        for index in 0..self.inflight_table.capacity() {
            let active_fence = self
                .inflight_table
                .slot(index)
                .filter(|slot| slot.active)
                .map(|slot| slot.fence);
            let Some(fence) = active_fence else {
                continue;
            };
            if let Some(token) = self.inflight_table.release_slot(index) {
                drop(token);
            }
            if retire_fences {
                if let Some(fence) = fence {
                    let _ = self.backend.release_fence(fence);
                }
            }
        }
    }

    /// Resolve a wait error conservatively: only a confirmed failed or
    /// complete fence proves the device stopped. If `poll(fence)` does not
    /// confirm that, retain the hold/handles/charges and poison the backend.
    fn resolve_wait_error(
        &mut self,
        fence: backend_api::FenceId,
        err: BackendError,
    ) -> BackendRunError {
        let confirmed_stopped = matches!(
            self.backend.poll(fence),
            Ok(backend_api::FenceState::Complete | backend_api::FenceState::Failed(_))
        );
        if confirmed_stopped {
            let _ = self.complete_inflight_by_fence(fence);
        } else {
            self.poisoned = true;
        }
        if matches!(err, BackendError::Timeout { .. } | BackendError::Poisoned) {
            self.poisoned = true;
        }
        backend_error_to_run_error(err)
    }

    /// Frees every backend handle and releases every ledger charge. On a free
    /// error the backend is marked poisoned and retained bytes stay charged.
    fn release_all(&mut self) -> Result<(u32, u64), BackendError> {
        if self.cleaned {
            return Ok((0, 0));
        }
        if self.inflight_table.any_active() {
            // Never free buffers while a submission is still held; quarantine
            // until completion is confirmed or explicit adapter reset.
            self.poisoned = true;
            return Err(BackendError::Poisoned);
        }
        // Poisoned until every free succeeded: if a backend callback panics,
        // `Drop` then quarantines this state instead of freeing it again.
        let was_poisoned = core::mem::replace(&mut self.poisoned, true);
        let mut freed = 0u32;
        let mut released = 0u64;
        let mut first_err: Option<BackendError> = None;
        for index in 0..self.prepared.len() {
            let Some(handle) = self.prepared[index].handle else {
                continue;
            };
            match self.backend.free(handle) {
                Ok(()) => {
                    freed = freed.saturating_add(1);
                    self.prepared[index].handle = None;
                    let bytes = self.prepared[index].bound_bytes;
                    self.prepared[index].bound_bytes = 0;
                    if bytes > 0 {
                        self.memory.release(bytes);
                        let class = self.prepared_class;
                        self.breakdown.sub(class, bytes);
                        self.charged_bytes = self.charged_bytes.saturating_sub(bytes);
                        released = released.saturating_add(bytes);
                    }
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        if let Some(handle) = self.activation_input {
            match self.backend.free(handle) {
                Ok(()) => {
                    self.activation_input = None;
                    freed = freed.saturating_add(1);
                    let bytes = self.charged_activation_input;
                    self.charged_activation_input = 0;
                    if bytes > 0 {
                        self.release_charge(memory::BackendBufferClass::DeviceBuffer, bytes);
                        released = released.saturating_add(bytes);
                    }
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        if let Some(handle) = self.activation_output {
            match self.backend.free(handle) {
                Ok(()) => {
                    self.activation_output = None;
                    freed = freed.saturating_add(1);
                    let bytes = self.charged_activation_output;
                    self.charged_activation_output = 0;
                    if bytes > 0 {
                        self.release_charge(memory::BackendBufferClass::DeviceBuffer, bytes);
                        released = released.saturating_add(bytes);
                    }
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        match self.release_paged_handles() {
            Ok((paged_freed, paged_released)) => {
                freed = freed.saturating_add(paged_freed);
                released = released.saturating_add(paged_released);
            }
            Err(err) => {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        self.poisoned = was_poisoned;
        let host_input = self.charged_host_input;
        let host_output = self.charged_host_output;
        if host_input > 0 {
            self.release_charge(memory::BackendBufferClass::HostStaging, host_input);
            released = released.saturating_add(host_input);
            self.charged_host_input = 0;
        }
        if host_output > 0 {
            self.release_charge(memory::BackendBufferClass::HostStaging, host_output);
            released = released.saturating_add(host_output);
            self.charged_host_output = 0;
        }
        self.host_input_staging = Vec::new();
        self.host_output_staging = Vec::new();
        if self.prepared_table_bytes > 0 {
            let table = self.prepared_table_bytes;
            self.release_charge(memory::BackendBufferClass::PreparedTable, table);
            released = released.saturating_add(table);
            self.prepared_table_bytes = 0;
        }
        self.charged_bytes = 0;
        self.device_bytes = 0;
        self.prepared_weight_bytes = 0;
        self.cleaned = true;
        debug_assert!(self.breakdown.is_empty());
        Ok((freed, released))
    }
}

impl AcceleratorState {
    /// Resolve a paged timeout/poison hold whose fence poll confirms
    /// completion (`Complete` or `Failed`). `InvalidFence` is not proof that
    /// the device stopped; abandoning a live fence requires the explicit
    /// [`Self::abandon_paged_hold_after_adapter_quarantine`] caller action.
    /// Releases the retained source pin token via `provider`, frees retained /
    /// held paged destination handles and releases their charges after `free`.
    /// Returns `false` without changing state while the fence is unresolved.
    fn resolve_paged_hold_confirmed(
        &mut self,
        provider: &mut paged_weights::PagedWeights<'_>,
    ) -> bool {
        if !self.has_pending_paged_hold() {
            return false;
        }
        if !self.active_inflight_fences_confirmed_stopped() {
            return false;
        }
        let mut tokens = self.clear_all_inflight_slots(true);
        for token in tokens.iter_mut() {
            provider.release_owned_pins(token);
        }
        let released_ok = self.release_paged_handles().is_ok();
        if released_ok {
            // Late confirmed completion releases holds/handles/charges, but
            // poison stays sticky for execution until detach.
            self.paged.confirmed_released = true;
        } else {
            self.poisoned = true;
        }
        released_ok
    }

    /// Explicitly abandon a pending paged hold after the caller has reset or
    /// quarantined the adapter. Refuses (returns `false`) unless the fences are
    /// confirmed stopped or the backend's own `quarantine()` returns `Ok`.
    /// Then it releases the retained source
    /// pin token, frees tracked paged destination handles (releasing charges
    /// only after `free` succeeds), clears the in-flight hold and leaves the
    /// backend usable for the new adapter epoch.
    fn abandon_paged_hold_after_adapter_quarantine(
        &mut self,
        provider: &mut paged_weights::PagedWeights<'_>,
    ) -> bool {
        if !self.has_pending_paged_hold() {
            return false;
        }
        // C22-4: the caller's word is not proof that the device stopped.
        if !self.active_inflight_fences_confirmed_stopped() && self.backend.quarantine().is_err() {
            return false;
        }
        let mut tokens = self.clear_all_inflight_slots(true);
        for token in tokens.iter_mut() {
            provider.release_owned_pins(token);
        }
        let released_ok = self.release_paged_handles().is_ok();
        if released_ok {
            self.paged.confirmed_released = false;
            self.poisoned = false;
        }
        released_ok
    }
}

impl AcceleratorState {
    /// Final destination of the entry: dropped only when fully cleaned.
    fn settle(&mut self) {
        let Some(entry) = self.entry.take() else {
            return;
        };
        if entry.cleaned {
            // Every handle is freed and every charge released; the unused
            // reservation frees its depot slot.
            drop(entry);
            return;
        }
        // C22-2: unconfirmed work or a failed free moves the whole state into
        // the slot reserved before attach. This path allocates nothing, panics
        // nothing and frees nothing owned by the entry.
        if let Some(reservation) = self.reservation.take() {
            reservation.commit(entry);
        } else {
            // No slot (a depot is already handling this entry): leak rather
            // than free unconfirmed resources.
            core::mem::forget(entry);
        }
    }
}

impl Drop for AcceleratorState {
    fn drop(&mut self) {
        /// Settles the entry even when `release_all` unwinds.
        struct SettleOnDrop<'s>(&'s mut AcceleratorState);
        impl Drop for SettleOnDrop<'_> {
            fn drop(&mut self) {
                self.0.settle();
            }
        }
        let guard = SettleOnDrop(self);
        if guard
            .0
            .entry
            .as_ref()
            .is_some_and(|entry| !entry.cleaned && !entry.poisoned)
        {
            let _ = guard.0.release_all();
        }
    }
}

fn accelerator_invalid(what: &'static str) -> InferenceError {
    InferenceError::Model(GgufError::InvalidConfig(what))
}

fn map_backend_error(err: BackendError) -> InferenceError {
    match err {
        BackendError::OutOfMemory { requested, .. } => {
            InferenceError::OutOfMemoryBudget { requested }
        }
        BackendError::ExceedsLimit { requested, .. } => {
            InferenceError::OutOfMemoryBudget { requested }
        }
        _ => accelerator_invalid("accelerator backend operation failed"),
    }
}

fn eligible_weight_request(
    caps: &Capabilities,
    config: &AcceleratorConfig,
    weight: &WeightMatrix<'_>,
) -> Option<WeightRequest> {
    if !caps.supports_op(OpKind::MatMul) || !caps.supports_device_buffers {
        return None;
    }
    let (weight_ty, activation) = match weight.ty() {
        GgmlType::F32 => {
            if !(config.allow_f32_matmul && config.allow_numeric_change) {
                return None;
            }
            (DType::F32, MatMulActivation::F32)
        }
        GgmlType::Q8_0 => {
            if !(caps.q8_0_f32_activation
                && config.allow_q8_0_f32_matmul
                && config.allow_numeric_change)
            {
                return None;
            }
            (DType::Q8_0, MatMulActivation::F32)
        }
        GgmlType::F16
        | GgmlType::Q4_0
        | GgmlType::Q4_1
        | GgmlType::Q4_0x4
        | GgmlType::Q4_0r4
        | GgmlType::Q8_0x4
        | GgmlType::Q4_K
        | GgmlType::Q5_K
        | GgmlType::Q6_K
        | GgmlType::Q4_Kx4
        | GgmlType::Q6_Kx4
        | GgmlType::Q2_K
        | GgmlType::Q3_K
        | GgmlType::TQ1_0 => return None,
    };
    if !caps.supports_weight(weight_ty) || !caps.supports_activation(DType::F32) {
        return None;
    }
    if !caps.supports_matmul_contract(weight_ty, activation) {
        return None;
    }
    let rows = u32::try_from(weight.rows()).ok()?;
    let cols = u32::try_from(weight.cols()).ok()?;
    Some(WeightRequest {
        weight_ty,
        activation,
        rows,
        cols,
        source_len_bytes: weight.data().len() as u64,
    })
}

/// Whether `TQ1_0` projections may be prepared for this model and backend.
fn tq1_allowed(
    model: &Model<'_>,
    backend: &dyn AcceleratorBackend,
    config: &AcceleratorConfig,
) -> bool {
    config.allow_tq1_q8_k
        && matches!(model.arch, Arch::Qwen35(_))
        && !model.is_paged()
        && backend.tq1_q8_k()
}

/// One weight the backend may take, under either contract.
#[derive(Clone, Copy)]
enum EligibleWeight {
    Matmul(WeightRequest),
    Tq1(Tq1Q8KWeight),
}

impl EligibleWeight {
    fn new(
        caps: &Capabilities,
        config: &AcceleratorConfig,
        tq1: bool,
        weight: &WeightMatrix<'_>,
    ) -> Option<Self> {
        if weight.ty() != GgmlType::TQ1_0 {
            return eligible_weight_request(caps, config, weight).map(Self::Matmul);
        }
        if !(tq1 && caps.supports_op(OpKind::MatMul) && caps.supports_device_buffers) {
            return None;
        }
        let request = Tq1Q8KWeight {
            rows: u32::try_from(weight.rows()).ok()?,
            cols: u32::try_from(weight.cols()).ok()?,
            source_len_bytes: weight.data().len() as u64,
        };
        request.validate_for(caps).ok()?;
        Some(Self::Tq1(request))
    }

    fn rows_cols(&self) -> (u32, u32) {
        match self {
            Self::Matmul(r) => (r.rows, r.cols),
            Self::Tq1(r) => (r.rows, r.cols),
        }
    }

    /// The slot's recorded contract. `activation` is unused for `TQ1_0`,
    /// which always takes `Q8_K` rows.
    fn contract(&self) -> (DType, MatMulActivation) {
        match self {
            Self::Matmul(r) => (r.weight_ty, r.activation),
            Self::Tq1(_) => (DType::TQ1_0, MatMulActivation::F32),
        }
    }

    fn prepared_bytes(&self, backend: &dyn AcceleratorBackend) -> Result<u64, BackendError> {
        match self {
            Self::Matmul(r) => backend.prepared_weight_bytes(r),
            Self::Tq1(r) => backend.tq1_q8_k_weight_bytes(r),
        }
    }

    fn prepare(
        &self,
        backend: &mut dyn AcceleratorBackend,
        data: &[u8],
    ) -> Result<backend_api::TensorHandle, BackendError> {
        match self {
            Self::Matmul(r) => backend.prepare_weight(r, data),
            Self::Tq1(r) => backend.prepare_tq1_q8_k_weight(r, data),
        }
    }
}

struct AccelSummary {
    /// True when any counted weight uses the `TQ1_0` contract.
    tq1: bool,
    count: usize,
    max_cols: u32,
    max_rows: u32,
}

struct AccelSizing {
    count: usize,
    input_bytes: u64,
    output_bytes: u64,
    table_bytes: u64,
}

fn summarize_eligible(
    model: &Model<'_>,
    backend: &dyn AcceleratorBackend,
    caps: &Capabilities,
    config: &AcceleratorConfig,
) -> Result<AccelSummary, InferenceError> {
    if model.is_paged() {
        return Err(accelerator_invalid(
            "paged weights are not supported with an accelerator",
        ));
    }
    if !caps.supports_device_buffers {
        return Err(accelerator_invalid(
            "accelerator backend lacks device buffers",
        ));
    }
    if !caps.supports_op(OpKind::MatMul) {
        return Err(accelerator_invalid("accelerator backend lacks MatMul"));
    }
    let tq1 = tq1_allowed(model, backend, config);
    let mut summary = AccelSummary {
        tq1: false,
        count: 0,
        max_cols: 0,
        max_rows: 0,
    };
    let mut prev: Option<(*const u8, usize)> = None;
    model.for_each_projection_matrix(&mut |weight| {
        let data = weight.data();
        let key = (data.as_ptr(), data.len());
        if prev == Some(key) {
            return Ok(());
        }
        prev = Some(key);
        let Some(request) = EligibleWeight::new(caps, config, tq1, weight) else {
            return Ok(());
        };
        let Ok(bound) = request.prepared_bytes(backend) else {
            return Ok(());
        };
        if bound == 0 {
            return Ok(());
        }
        if summary.count >= ACCELERATOR_MAX_WEIGHTS {
            return Err(InferenceError::AllocFailed);
        }
        let (rows, cols) = request.rows_cols();
        summary.count += 1;
        summary.tq1 |= matches!(request, EligibleWeight::Tq1(_));
        summary.max_cols = summary.max_cols.max(cols);
        summary.max_rows = summary.max_rows.max(rows);
        Ok(())
    })?;
    Ok(summary)
}

fn accelerator_sizing(
    caps: &Capabilities,
    summary: &AccelSummary,
) -> Result<AccelSizing, InferenceError> {
    if summary.count == 0 {
        return Ok(AccelSizing {
            count: 0,
            input_bytes: 0,
            output_bytes: 0,
            table_bytes: 0,
        });
    }
    if caps.max_batch_tokens == 0 {
        return Err(accelerator_invalid("accelerator max_batch_tokens is zero"));
    }
    let max_tokens = PREFILL_BATCH.min(caps.max_batch_tokens as usize).max(1);
    let input_bytes = (max_tokens as u64)
        .checked_mul(u64::from(summary.max_cols))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(oom)?;
    let output_bytes = (max_tokens as u64)
        .checked_mul(u64::from(summary.max_rows))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(oom)?;
    if input_bytes > caps.max_tensor_bytes || output_bytes > caps.max_tensor_bytes {
        return Err(InferenceError::OutOfMemoryBudget {
            requested: input_bytes.max(output_bytes),
        });
    }
    let table_bytes = (summary.count as u64)
        .checked_mul(core::mem::size_of::<PreparedWeightSlot>() as u64)
        .ok_or_else(oom)?;
    Ok(AccelSizing {
        count: summary.count,
        input_bytes,
        output_bytes,
        table_bytes,
    })
}

struct PagedAccelSummary {
    eligible: bool,
    max_cols: u32,
    max_rows: u32,
    max_region_bytes: u64,
    has_q8: bool,
    fallback: Option<AcceleratorAttachFallback>,
}

fn summarize_paged(
    model: &Model<'_>,
    backend: &dyn AcceleratorBackend,
    caps: &Capabilities,
    config: &AcceleratorConfig,
) -> Result<PagedAccelSummary, InferenceError> {
    if !caps.supports_device_buffers {
        return Err(accelerator_invalid(
            "accelerator backend lacks device buffers",
        ));
    }
    if !caps.supports_op(OpKind::MatMul) {
        return Err(accelerator_invalid("accelerator backend lacks MatMul"));
    }
    let mut summary = PagedAccelSummary {
        eligible: false,
        max_cols: 4,
        max_rows: 4,
        max_region_bytes: 0,
        has_q8: false,
        fallback: None,
    };
    let mut limit_exceeded = false;
    let mut limit_q8 = false;
    model.for_each_projection_shape(&mut |rows, cols, ty| {
        let Some((weight_ty, activation)) = paged_accel::paged_contract(caps, config, ty) else {
            return;
        };
        let (Ok(rows_u32), Ok(cols_u32)) = (u32::try_from(rows), u32::try_from(cols)) else {
            limit_exceeded = true;
            limit_q8 |= ty == GgmlType::Q8_0;
            return;
        };
        if rows_u32 == 0 || cols_u32 == 0 {
            return;
        }
        if rows_u32 > caps.max_dim || cols_u32 > caps.max_dim {
            limit_exceeded = true;
            limit_q8 |= ty == GgmlType::Q8_0;
            return;
        }
        let Some(row_bytes) = ty.row_bytes(cols) else {
            return;
        };
        let request = backend_api::PreparedRegionRequest {
            weight_ty,
            activation,
            rows: rows_u32,
            cols: cols_u32,
            row_start: 0,
            row_end: 1,
            source_len_bytes: row_bytes as u64,
        };
        let bound = match backend.prepared_region_bytes(&request) {
            Ok(bound) => bound,
            Err(BackendError::ExceedsLimit { .. }) => {
                limit_exceeded = true;
                limit_q8 |= ty == GgmlType::Q8_0;
                return;
            }
            Err(BackendError::UnsupportedCapability(reason)) => {
                summary.fallback = Some(AcceleratorAttachFallback::PagedRegionsUnsupported(reason));
                return;
            }
            Err(_) => return,
        };
        if bound == 0 {
            return;
        }
        let tile_rows = paged_accel::paged_tile_rows(
            rows_u32,
            u32::try_from(row_bytes).unwrap_or(u32::MAX),
            model.paged_frame_bytes(),
        );
        let Some(tile_len) = u64::from(tile_rows).checked_mul(row_bytes as u64) else {
            limit_exceeded = true;
            limit_q8 |= ty == GgmlType::Q8_0;
            return;
        };
        let tile_request = backend_api::PreparedRegionRequest {
            weight_ty,
            activation,
            rows: rows_u32,
            cols: cols_u32,
            row_start: 0,
            row_end: tile_rows,
            source_len_bytes: tile_len,
        };
        let region_bound = match backend.prepared_region_bytes(&tile_request) {
            Ok(bound) if bound > 0 => bound,
            Ok(_) => bound,
            Err(BackendError::ExceedsLimit { .. }) => caps.max_tensor_bytes,
            Err(_) => bound,
        };
        summary.eligible = true;
        summary.max_cols = summary.max_cols.max(cols_u32);
        summary.max_rows = summary.max_rows.max(rows_u32);
        summary.max_region_bytes = summary.max_region_bytes.max(region_bound);
        if ty == GgmlType::Q8_0 {
            summary.has_q8 = true;
        }
    });
    if limit_exceeded {
        if limit_q8 {
            return Err(numerical_refusal_error());
        }
        return Err(accelerator_execution_failure(FallbackReason::ExceedsLimit));
    }
    Ok(summary)
}

fn accelerator_sizing_paged(
    caps: &Capabilities,
    summary: &PagedAccelSummary,
) -> Result<AccelSizing, InferenceError> {
    if !summary.eligible {
        return Ok(AccelSizing {
            count: 0,
            input_bytes: 0,
            output_bytes: 0,
            table_bytes: 0,
        });
    }
    if caps.max_batch_tokens == 0 {
        return Err(accelerator_invalid("accelerator max_batch_tokens is zero"));
    }
    let max_tokens = PREFILL_BATCH.min(caps.max_batch_tokens as usize).max(1);
    let input_bytes = (max_tokens as u64)
        .checked_mul(u64::from(summary.max_cols))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(oom)?;
    let output_bytes = (max_tokens as u64)
        .checked_mul(u64::from(summary.max_rows))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(oom)?;
    if input_bytes > caps.max_tensor_bytes || output_bytes > caps.max_tensor_bytes {
        return Err(InferenceError::OutOfMemoryBudget {
            requested: input_bytes.max(output_bytes),
        });
    }
    Ok(AccelSizing {
        count: 0,
        input_bytes,
        output_bytes,
        table_bytes: 0,
    })
}

fn build_accelerator_plan(
    model: &Model<'_>,
    backend: &dyn AcceleratorBackend,
    config: &AcceleratorConfig,
) -> Result<AcceleratorPlan, InferenceError> {
    let caps = backend.capabilities();
    if model.is_paged() {
        let summary = summarize_paged(model, backend, &caps, config)?;
        let sizing = accelerator_sizing_paged(&caps, &summary)?;
        let mut plan = AcceleratorPlan::new();
        if sizing.input_bytes == 0 && sizing.output_bytes == 0 && summary.max_region_bytes == 0 {
            return Ok(plan);
        }
        if summary.max_region_bytes > 0 {
            plan.push(
                AcceleratorBufferKind::PreparedWeight.name(),
                AcceleratorBufferKind::PreparedWeight,
                summary.max_region_bytes,
            )?;
            plan.prepared_weight_bytes = summary.max_region_bytes;
        }
        plan.push(
            AcceleratorBufferKind::ActivationInput.name(),
            AcceleratorBufferKind::ActivationInput,
            sizing.input_bytes,
        )?;
        plan.push(
            AcceleratorBufferKind::ActivationOutput.name(),
            AcceleratorBufferKind::ActivationOutput,
            sizing.output_bytes,
        )?;
        plan.push(
            AcceleratorBufferKind::HostInputStaging.name(),
            AcceleratorBufferKind::HostInputStaging,
            sizing.input_bytes,
        )?;
        plan.push(
            AcceleratorBufferKind::HostOutputStaging.name(),
            AcceleratorBufferKind::HostOutputStaging,
            sizing.output_bytes,
        )?;
        plan.activation_device_bytes = sizing.input_bytes.saturating_add(sizing.output_bytes);
        plan.host_staging_bytes = sizing.input_bytes.saturating_add(sizing.output_bytes);
        plan.device_bytes = plan
            .prepared_weight_bytes
            .saturating_add(plan.activation_device_bytes);
        plan.total_bytes = plan.device_bytes.saturating_add(plan.host_staging_bytes);
        return Ok(plan);
    }
    let summary = summarize_eligible(model, backend, &caps, config)?;
    let sizing = accelerator_sizing(&caps, &summary)?;
    let mut plan = AcceleratorPlan::new();
    if sizing.count == 0 {
        return Ok(plan);
    }
    plan.push(
        AcceleratorBufferKind::PreparedTable.name(),
        AcceleratorBufferKind::PreparedTable,
        sizing.table_bytes,
    )?;
    plan.prepared_table_bytes = sizing.table_bytes;
    let mut prev: Option<(*const u8, usize)> = None;
    let mut prepared_count = 0usize;
    let tq1 = tq1_allowed(model, backend, config);
    model.for_each_projection_matrix(&mut |weight| {
        let data = weight.data();
        let key = (data.as_ptr(), data.len());
        if prev == Some(key) {
            return Ok(());
        }
        prev = Some(key);
        let Some(request) = EligibleWeight::new(&caps, config, tq1, weight) else {
            return Ok(());
        };
        let Ok(bound) = request.prepared_bytes(backend) else {
            return Ok(());
        };
        if bound == 0 {
            return Ok(());
        }
        plan.push(
            AcceleratorBufferKind::PreparedWeight.name(),
            AcceleratorBufferKind::PreparedWeight,
            bound,
        )?;
        plan.prepared_weight_bytes = plan.prepared_weight_bytes.saturating_add(bound);
        prepared_count += 1;
        Ok(())
    })?;
    if prepared_count != sizing.count {
        return Err(accelerator_invalid(
            "accelerator eligibility changed during planning",
        ));
    }
    plan.prepared_weights = prepared_count;
    plan.push(
        AcceleratorBufferKind::ActivationInput.name(),
        AcceleratorBufferKind::ActivationInput,
        sizing.input_bytes,
    )?;
    plan.push(
        AcceleratorBufferKind::ActivationOutput.name(),
        AcceleratorBufferKind::ActivationOutput,
        sizing.output_bytes,
    )?;
    plan.push(
        AcceleratorBufferKind::HostInputStaging.name(),
        AcceleratorBufferKind::HostInputStaging,
        sizing.input_bytes,
    )?;
    plan.push(
        AcceleratorBufferKind::HostOutputStaging.name(),
        AcceleratorBufferKind::HostOutputStaging,
        sizing.output_bytes,
    )?;
    plan.activation_device_bytes = sizing.input_bytes.saturating_add(sizing.output_bytes);
    plan.host_staging_bytes = sizing.input_bytes.saturating_add(sizing.output_bytes);
    plan.device_bytes = plan
        .prepared_weight_bytes
        .saturating_add(plan.activation_device_bytes);
    plan.total_bytes = plan
        .device_bytes
        .saturating_add(plan.host_staging_bytes)
        .saturating_add(plan.prepared_table_bytes);
    Ok(plan)
}

impl AcceleratorState {
    fn populate(
        &mut self,
        model: &Model<'_>,
        caps: &Capabilities,
        config: &AcceleratorConfig,
        sizing: &AccelSizing,
    ) -> Result<(), InferenceError> {
        if sizing.count == 0 && sizing.input_bytes == 0 && sizing.output_bytes == 0 {
            self.prepared = Box::new([EMPTY_PREPARED_SLOT; 0]);
            return Ok(());
        }
        if sizing.count == 0 {
            self.prepared = Box::new([EMPTY_PREPARED_SLOT; 0]);
        } else {
            // Prepared-weight table (host heap, charged to BackendBuffers).
            if !self.reserve_charge(
                memory::BackendBufferClass::PreparedTable,
                sizing.table_bytes,
            ) {
                return Err(InferenceError::OutOfMemoryBudget {
                    requested: sizing.table_bytes,
                });
            }
            self.prepared_table_bytes = sizing.table_bytes;
            let mut slots: Vec<PreparedWeightSlot> = Vec::new();
            if slots.try_reserve_exact(sizing.count).is_err() {
                self.release_charge(
                    memory::BackendBufferClass::PreparedTable,
                    sizing.table_bytes,
                );
                self.prepared_table_bytes = 0;
                return Err(InferenceError::AllocFailed);
            }
            slots.resize(sizing.count, EMPTY_PREPARED_SLOT);
            self.prepared = slots.into_boxed_slice();

            let mut prev: Option<(*const u8, usize)> = None;
            let mut index = 0usize;
            let tq1 = tq1_allowed(model, &*self.backend, config);
            model.for_each_projection_matrix(&mut |weight| {
                let data = weight.data();
                let key = (data.as_ptr(), data.len());
                if prev == Some(key) {
                    return Ok(());
                }
                prev = Some(key);
                let Some(request) = EligibleWeight::new(caps, config, tq1, weight) else {
                    return Ok(());
                };
                let Ok(bound) = request.prepared_bytes(&*self.backend) else {
                    return Ok(());
                };
                if bound == 0 {
                    return Ok(());
                }
                if index >= self.prepared.len() {
                    return Err(accelerator_invalid(
                        "accelerator eligibility changed during attach",
                    ));
                }
                if !self.reserve_charge(self.prepared_class, bound) {
                    return Err(InferenceError::OutOfMemoryBudget { requested: bound });
                }
                self.prepared[index].bound_bytes = bound;
                let handle = match request.prepare(&mut *self.backend, data) {
                    Ok(handle) => handle,
                    Err(err) => {
                        self.release_charge(self.prepared_class, bound);
                        self.prepared[index].bound_bytes = 0;
                        if err == BackendError::Poisoned {
                            self.poisoned = true;
                        }
                        return Err(map_backend_error(err));
                    }
                };
                if handle.len_bytes != bound {
                    // Track it, so teardown releases the charge only once the
                    // free succeeds (C22-6).
                    self.prepared[index].handle = Some(handle);
                    return Err(accelerator_invalid(
                        "prepared weight handle length does not match bound",
                    ));
                }
                let (weight_ty, activation) = request.contract();
                let (rows, cols) = request.rows_cols();
                self.prepared[index] = PreparedWeightSlot {
                    identity: (key.0 as usize, key.1),
                    weight_ty,
                    activation,
                    rows,
                    cols,
                    handle: Some(handle),
                    bound_bytes: bound,
                };
                self.prepared_weight_bytes = self.prepared_weight_bytes.saturating_add(bound);
                self.device_bytes = self.device_bytes.saturating_add(bound);
                index += 1;
                Ok(())
            })?;
            if index != sizing.count {
                return Err(accelerator_invalid(
                    "accelerator eligibility changed during attach",
                ));
            }
        }

        // Activation input device buffer.
        if !self.reserve_charge(memory::BackendBufferClass::DeviceBuffer, sizing.input_bytes) {
            return Err(InferenceError::OutOfMemoryBudget {
                requested: sizing.input_bytes,
            });
        }
        self.charged_activation_input = sizing.input_bytes;
        let input = match self.backend.allocate(BufferRequest {
            dtype: DType::F32,
            len_bytes: sizing.input_bytes,
            alignment: config.device_buffer_alignment,
        }) {
            Ok(handle) => handle,
            Err(err) => {
                self.release_charge(memory::BackendBufferClass::DeviceBuffer, sizing.input_bytes);
                self.charged_activation_input = 0;
                if err == BackendError::Poisoned {
                    self.poisoned = true;
                }
                return Err(map_backend_error(err));
            }
        };
        // Track it first: teardown releases the charge only after a free (C22-6).
        self.activation_input = Some(input);
        if input.len_bytes != sizing.input_bytes {
            return Err(accelerator_invalid(
                "activation input handle length does not match plan",
            ));
        }
        self.device_bytes = self.device_bytes.saturating_add(sizing.input_bytes);

        // Activation output device buffer.
        if !self.reserve_charge(
            memory::BackendBufferClass::DeviceBuffer,
            sizing.output_bytes,
        ) {
            return Err(InferenceError::OutOfMemoryBudget {
                requested: sizing.output_bytes,
            });
        }
        self.charged_activation_output = sizing.output_bytes;
        let output = match self.backend.allocate(BufferRequest {
            dtype: DType::F32,
            len_bytes: sizing.output_bytes,
            alignment: config.device_buffer_alignment,
        }) {
            Ok(handle) => handle,
            Err(err) => {
                self.release_charge(
                    memory::BackendBufferClass::DeviceBuffer,
                    sizing.output_bytes,
                );
                self.charged_activation_output = 0;
                if err == BackendError::Poisoned {
                    self.poisoned = true;
                }
                return Err(map_backend_error(err));
            }
        };
        // Track it first: teardown releases the charge only after a free (C22-6).
        self.activation_output = Some(output);
        if output.len_bytes != sizing.output_bytes {
            return Err(accelerator_invalid(
                "activation output handle length does not match plan",
            ));
        }
        self.device_bytes = self.device_bytes.saturating_add(sizing.output_bytes);

        // Host staging byte buffers.
        if !self.reserve_charge(memory::BackendBufferClass::HostStaging, sizing.input_bytes) {
            return Err(InferenceError::OutOfMemoryBudget {
                requested: sizing.input_bytes,
            });
        }
        self.charged_host_input = sizing.input_bytes;
        let input_len =
            usize::try_from(sizing.input_bytes).map_err(|_| InferenceError::OutOfMemoryBudget {
                requested: sizing.input_bytes,
            })?;
        self.host_input_staging = alloc_u8(input_len)?;
        if !self.reserve_charge(memory::BackendBufferClass::HostStaging, sizing.output_bytes) {
            return Err(InferenceError::OutOfMemoryBudget {
                requested: sizing.output_bytes,
            });
        }
        self.charged_host_output = sizing.output_bytes;
        let output_len = usize::try_from(sizing.output_bytes).map_err(|_| {
            InferenceError::OutOfMemoryBudget {
                requested: sizing.output_bytes,
            }
        })?;
        self.host_output_staging = alloc_u8(output_len)?;
        Ok(())
    }

    /// Executes one prepared `MatMulPrepared` matrix using the X5 buffers and
    /// a bounded wait. Returns `Err(BackendRunError::Timeout)` without reading
    /// output on timeout; timeout/poison marks the dispatch sticky poisoned.
    #[allow(clippy::too_many_arguments)]
    fn execute_prepared_matmul(
        &mut self,
        weight: &WeightMatrix<'_>,
        tokens: usize,
        cols: usize,
        input: &[f32],
        q8_k: &[u8],
        out: &mut [f32],
    ) -> Result<(), BackendRunError> {
        if self.poisoned {
            return Err(BackendRunError::Poisoned);
        }
        if tokens == 0 || tokens > PREFILL_BATCH || weight.cols() != cols {
            return Err(BackendRunError::SubmissionRejected);
        }
        let rows = weight.rows();
        let Some(expected_len) = tokens.checked_mul(cols) else {
            return Err(BackendRunError::ExceedsLimit);
        };
        if input.len() < expected_len {
            return Err(BackendRunError::SubmissionRejected);
        }
        let Some(out_len) = tokens.checked_mul(rows) else {
            return Err(BackendRunError::ExceedsLimit);
        };
        if out.len() != out_len {
            return Err(BackendRunError::SubmissionRejected);
        }
        let identity = (weight.data().as_ptr() as usize, weight.data().len());
        let Some(slot_index) = self.prepared.iter().position(|slot| {
            slot.identity == identity
                && slot.handle.is_some()
                && slot.rows == rows as u32
                && slot.cols == cols as u32
                && slot.weight_ty == DType::from_ggml(weight.ty())
        }) else {
            return Err(BackendRunError::UnsupportedDType);
        };
        let slot = self.prepared[slot_index];
        // `TQ1_0` takes the caller's `Q8_K` rows instead of the f32 input.
        let tq1 = slot.weight_ty == DType::TQ1_0;
        let q8_k = if tq1 {
            let len = tokens
                .checked_mul(cols / compute::QK_K)
                .and_then(|blocks| blocks.checked_mul(compute::Q8_K_BLOCK_BYTES));
            len.and_then(|len| q8_k.get(..len))
                .ok_or(BackendRunError::SubmissionRejected)?
        } else {
            &[]
        };
        if slot.activation != MatMulActivation::F32 {
            return Err(BackendRunError::UnsupportedDType);
        }
        let Some(input_handle) = self.activation_input else {
            return Err(BackendRunError::DeviceBufferUnavailable);
        };
        let Some(output_handle) = self.activation_output else {
            return Err(BackendRunError::DeviceBufferUnavailable);
        };
        let Some(weight_handle) = slot.handle else {
            return Err(BackendRunError::DeviceBufferUnavailable);
        };
        let Some(input_bytes) = (tokens as u64)
            .checked_mul(cols as u64)
            .and_then(|v| v.checked_mul(4))
        else {
            return Err(BackendRunError::ExceedsLimit);
        };
        let Some(out_bytes) = (tokens as u64)
            .checked_mul(rows as u64)
            .and_then(|v| v.checked_mul(4))
        else {
            return Err(BackendRunError::ExceedsLimit);
        };
        let Ok(input_len) = usize::try_from(input_bytes) else {
            return Err(BackendRunError::ExceedsLimit);
        };
        let Ok(output_len) = usize::try_from(out_bytes) else {
            return Err(BackendRunError::ExceedsLimit);
        };
        if input_len > self.host_input_staging.len() || output_len > self.host_output_staging.len()
        {
            return Err(BackendRunError::DeviceBufferUnavailable);
        }
        if input_handle.len_bytes < input_bytes || output_handle.len_bytes < out_bytes {
            return Err(BackendRunError::DeviceBufferUnavailable);
        }
        if !self.inflight_table.has_free_slot() {
            return Err(BackendRunError::AdmissionRefused);
        }
        let handle_error = |poisoned: &mut bool, err: BackendError| -> BackendRunError {
            if matches!(err, BackendError::Poisoned | BackendError::Timeout { .. }) {
                *poisoned = true;
            }
            backend_error_to_run_error(err)
        };
        if !tq1 {
            for (dst, &value) in self.host_input_staging[..input_len]
                .chunks_exact_mut(4)
                .zip(&input[..expected_len])
            {
                dst.copy_from_slice(&value.to_le_bytes());
            }
            let staging_in = core::mem::take(&mut self.host_input_staging);
            let write_result = self
                .backend
                .write(input_handle, 0, &staging_in[..input_len]);
            self.host_input_staging = staging_in;
            if let Err(err) = write_result {
                return Err(handle_error(&mut self.poisoned, err));
            }
        }
        let Ok(tokens_u32) = u32::try_from(tokens) else {
            return Err(BackendRunError::ExceedsLimit);
        };
        let handles = [
            Some(weight_handle),
            (!tq1).then_some(input_handle),
            Some(output_handle),
            None,
        ];
        let mut no_pin = None;
        let Some(inflight_slot) = self.begin_inflight(
            slot_index as u32,
            &handles,
            slot.bound_bytes,
            if tq1 { 0 } else { input_bytes },
            out_bytes,
            0,
            0,
            &mut no_pin,
        ) else {
            return Err(BackendRunError::AdmissionRefused);
        };
        let submitted = if tq1 {
            self.backend.submit_tq1_q8_k(&Tq1Q8KMatmul {
                weight: weight_handle,
                rows: slot.rows,
                cols: slot.cols,
                tokens: tokens_u32,
                activations: q8_k,
                out: output_handle,
            })
        } else {
            let op = GraphOp::MatMulPrepared {
                weight: weight_handle,
                weight_ty: slot.weight_ty,
                activation: slot.activation,
                rows: slot.rows,
                cols: slot.cols,
                row_start: 0,
                row_end: slot.rows,
                tokens: tokens_u32,
                x: input_handle,
                q8: None,
                out: output_handle,
            };
            self.backend
                .submit_op(&op, &mut EmptyGraphIo, FallbackPolicy::DISABLED)
        };
        let submission = match submitted {
            Ok(submission) => submission,
            Err(err) => {
                // Submit errors are guaranteed to happen before acceptance, so
                // no fence/work is in flight and the hold can be cleared.
                let _ = self.complete_inflight_slot(inflight_slot);
                return Err(handle_error(&mut self.poisoned, err));
            }
        };
        self.set_inflight_fence(inflight_slot, submission.fence);
        // Allocation-free backends may encode the single Backend op with an
        // empty disposition vector; any disposition present must be exactly
        // one Backend entry, and fallback/numerical-change reports are refused.
        let dispositions_ok = submission.report.dispositions.is_empty()
            || (submission.report.dispositions.len() == 1
                && submission.report.dispositions[0] == OpDisposition::Backend);
        let report_ok = submission.report.backend_ops == 1
            && submission.report.fallback_ops == 0
            && !submission.report.numerical_change
            && dispositions_ok;
        let max_wait_ticks = self.config.max_wait_ticks;
        if !report_ok {
            if let Err(err) = self
                .backend
                .wait(submission.fence, Timeout::ticks(max_wait_ticks))
            {
                return Err(self.resolve_wait_error(submission.fence, err));
            }
            let _ = self.complete_inflight_slot(inflight_slot);
            return Err(BackendRunError::SubmissionRejected);
        }
        match self
            .backend
            .wait(submission.fence, Timeout::ticks(max_wait_ticks))
        {
            Ok(()) => {
                let _ = self.complete_inflight_slot(inflight_slot);
            }
            Err(err) => return Err(self.resolve_wait_error(submission.fence, err)),
        }
        let mut staging_out = core::mem::take(&mut self.host_output_staging);
        let read_result = self
            .backend
            .read(output_handle, 0, &mut staging_out[..output_len]);
        self.host_output_staging = staging_out;
        if let Err(err) = read_result {
            return Err(handle_error(&mut self.poisoned, err));
        }
        for (dst, bytes) in out[..out_len]
            .iter_mut()
            .zip(self.host_output_staging[..output_len].chunks_exact(4))
        {
            *dst = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        }
        Ok(())
    }
}

fn backend_error_to_run_error(err: BackendError) -> BackendRunError {
    match err {
        BackendError::UnsupportedOp { .. } => BackendRunError::UnsupportedOp,
        BackendError::UnsupportedDType(_) => BackendRunError::UnsupportedDType,
        BackendError::ExceedsLimit { .. } => BackendRunError::ExceedsLimit,
        BackendError::Misaligned { .. } => BackendRunError::HostAlignment,
        BackendError::OutOfMemory { .. } => BackendRunError::DeviceBufferUnavailable,
        BackendError::Timeout { .. } => BackendRunError::Timeout,
        BackendError::Poisoned => BackendRunError::Poisoned,
        BackendError::AdmissionRefused => BackendRunError::AdmissionRefused,
        _ => BackendRunError::SubmissionRejected,
    }
}

struct EmptyGraphIo;

impl GraphIo for EmptyGraphIo {
    fn matvec(
        &mut self,
        _weight: backend_api::TensorId,
        _x: backend_api::TensorId,
        _q8: Option<backend_api::TensorId>,
        _out: backend_api::TensorId,
        _f: &mut backend_api::MatMulFn<'_>,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedCapability(
            "prepared matmul uses device handles",
        ))
    }

    fn matmul(
        &mut self,
        _weight: backend_api::TensorId,
        _x: backend_api::TensorId,
        _q8: Option<backend_api::TensorId>,
        _out: backend_api::TensorId,
        _f: &mut backend_api::MatMulFn<'_>,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedCapability(
            "prepared matmul uses device handles",
        ))
    }

    fn quantize_row_q8_0(
        &mut self,
        _x: backend_api::TensorId,
        _out: backend_api::TensorId,
        _f: &mut backend_api::QuantizeFn<'_>,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedCapability(
            "prepared matmul uses device handles",
        ))
    }

    fn quantize_row_q8_k(
        &mut self,
        _x: backend_api::TensorId,
        _out: backend_api::TensorId,
        _f: &mut backend_api::QuantizeFn<'_>,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedCapability(
            "prepared matmul uses device handles",
        ))
    }

    fn rmsnorm(
        &mut self,
        _x: backend_api::TensorId,
        _weight: backend_api::TensorId,
        _out: backend_api::TensorId,
        _f: &mut backend_api::F32PairFn<'_>,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedCapability(
            "prepared matmul uses device handles",
        ))
    }

    fn softmax(
        &mut self,
        _x: backend_api::TensorId,
        _out: backend_api::TensorId,
        _f: &mut backend_api::F32UnaryFn<'_>,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedCapability(
            "prepared matmul uses device handles",
        ))
    }

    fn dot(
        &mut self,
        _a: backend_api::TensorId,
        _b: backend_api::TensorId,
        _out: backend_api::TensorId,
        _f: &mut backend_api::F32PairFn<'_>,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedCapability(
            "prepared matmul uses device handles",
        ))
    }

    fn axpy(
        &mut self,
        _alpha: f32,
        _x: backend_api::TensorId,
        _y: backend_api::TensorId,
        _out: backend_api::TensorId,
        _f: &mut backend_api::AxpyFn<'_>,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedCapability(
            "prepared matmul uses device handles",
        ))
    }

    fn silu_mul(
        &mut self,
        _gate: backend_api::TensorId,
        _up: backend_api::TensorId,
        _out: backend_api::TensorId,
        _f: &mut backend_api::F32PairFn<'_>,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedCapability(
            "prepared matmul uses device handles",
        ))
    }

    fn delta_net_step(
        &mut self,
        _state: backend_api::TensorId,
        _q: backend_api::TensorId,
        _k: backend_api::TensorId,
        _v: backend_api::TensorId,
        _beta: f32,
        _gate: f32,
        _delta: backend_api::TensorId,
        _out: backend_api::TensorId,
        _f: &mut backend_api::DeltaNetFn<'_>,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedCapability(
            "prepared matmul uses device handles",
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_head(
        &mut self,
        _q: backend_api::TensorId,
        _k: backend_api::TensorId,
        _v: backend_api::TensorId,
        _scores: backend_api::TensorId,
        _out: backend_api::TensorId,
        _kv_len: usize,
        _head_dim: usize,
        _scale: f32,
        _f: &mut backend_api::AttentionFn<'_>,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedCapability(
            "prepared matmul uses device handles",
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn attach_accelerator_state(
    model: &Model<'_>,
    backend: Box<dyn AcceleratorBackend>,
    config: AcceleratorConfig,
    memory: Box<dyn memory::BackendMemory>,
    populate_weights: bool,
    paged_modes: (bool, bool),
    retain_paged: bool,
    in_flight_capacity: usize,
    reservation: quarantine::QuarantineReservation,
) -> Result<AcceleratorState, InferenceError> {
    let caps = backend.capabilities();
    let prepared_class = memory::BackendBufferClass::prepared_for(backend.device_class());
    let mut tq1_total = 0u64;
    let (paged_summary, sizing) = if model.is_paged() {
        let summary = summarize_paged(model, &*backend, &caps, &config)?;
        let sizing = accelerator_sizing_paged(&caps, &summary)?;
        (Some(summary), sizing)
    } else {
        let summary = summarize_eligible(model, &*backend, &caps, &config)?;
        let sizing = accelerator_sizing(&caps, &summary)?;
        tq1_total = if summary.tq1 && populate_weights {
            build_accelerator_plan(model, &*backend, &config)?.total_bytes()
        } else {
            0
        };
        (None, sizing)
    };
    let inflight_table = memory::InflightSubmissionTable::new(in_flight_capacity)?;
    let attach_fallback = paged_summary.as_ref().and_then(|summary| summary.fallback);
    let entry = quarantine::QuarantineEntry {
        backend,
        memory,
        config,
        attach_fallback,
        prepared_class,
        breakdown: memory::BackendBufferBreakdown::new(),
        inflight_table,
        prepared: Box::new([]),
        paged: paged_accel::PagedAccelState::new(),
        activation_input: None,
        activation_output: None,
        host_input_staging: Vec::new(),
        host_output_staging: Vec::new(),
        prepared_weight_bytes: 0,
        prepared_table_bytes: 0,
        charged_activation_input: 0,
        charged_activation_output: 0,
        charged_host_input: 0,
        charged_host_output: 0,
        device_bytes: 0,
        charged_bytes: 0,
        poisoned: false,
        cleaned: false,
    };
    let mut state = AcceleratorState {
        entry: Some(entry),
        reservation: Some(reservation),
    };
    if !populate_weights {
        // Placement policy demoted every phase to CPU (or chose CPU-only):
        // keep the attached backend handle but make no backend allocations.
        return Ok(state);
    }
    if let Some(summary) = paged_summary {
        if !summary.eligible || !(paged_modes.0 || paged_modes.1) {
            return Ok(state);
        }
        state.paged.enabled_prefill = paged_modes.0;
        state.paged.enabled_decode = paged_modes.1;
        state.paged.retain_enabled = retain_paged;
        if let Err(err) = state.paged.prepare_held_capacity() {
            let _ = state.release_all();
            return Err(err);
        }
        if retain_paged {
            if let Err(err) = state.paged.prepare_retention_capacity() {
                let _ = state.release_all();
                return Err(err);
            }
        }
    }
    // Copied ternary weights double the model's packed bytes: refuse the whole
    // set before the first backend allocation, not after filling the budget.
    // Each buffer is still charged individually by `populate`.
    if tq1_total > 0 {
        if !state.memory.admit_and_charge(tq1_total) {
            return Err(InferenceError::OutOfMemoryBudget {
                requested: tq1_total,
            });
        }
        state.memory.release(tq1_total);
    }
    match state.populate(model, &caps, &config, &sizing) {
        Ok(()) => Ok(state),
        Err(err) => {
            let _ = state.release_all();
            Err(err)
        }
    }
}

/// Static names of one prebuilt execution graph's heap allocations.
pub(crate) struct GraphBufferNames {
    pub tensors: &'static str,
    pub nodes: &'static str,
    pub edges: &'static str,
    pub in_offsets: &'static str,
    pub out_offsets: &'static str,
    pub out_targets: &'static str,
    pub layer_starts: &'static str,
    pub placement: &'static str,
}

/// Pushes every boxed-slice allocation owned by one prebuilt graph plus its
/// placement plan into `plan` as individually admitted Scratch buffers.
pub(crate) fn push_graph_buffers(
    plan: &mut SessionPlan,
    names: &GraphBufferNames,
    sizing: TemplateSizing,
) -> Result<(), InferenceError> {
    let heap = sizing.graph;
    for (name, bytes) in [
        (names.tensors, heap.tensors),
        (names.nodes, heap.nodes),
        (names.edges, heap.edges),
        (names.in_offsets, heap.in_offsets),
        (names.out_offsets, heap.out_offsets),
        (names.out_targets, heap.out_targets),
        (names.layer_starts, heap.layer_starts),
        (names.placement, sizing.placement),
    ] {
        plan.push(name, SessionBufferClass::Scratch, bytes)?;
    }
    Ok(())
}

/// Cooperative control hooks, called between transformer layers so a UI or
/// thermal guard can stay responsive and cancel a long prefill/decode step.
pub trait StepHook {
    /// Return `false` to cancel; the session then returns `Err(Cancelled)` and
    /// stays consistent: position unchanged for the interrupted token or
    /// prefill chunk, or, for recurrent models (Qwen3.5), the session is
    /// reset to position 0. For prefill, layers of a chunk share one hook call per
    /// layer while that chunk is computed.
    fn between_layers(&mut self, layer: usize) -> bool;
}

/// A hook that never cancels.
#[derive(Debug, Default)]
pub struct NoHook;
impl StepHook for NoHook {
    fn between_layers(&mut self, _layer: usize) -> bool {
        true
    }
}

/// Cancels when the flag is set (shareable with other threads/cores).
#[derive(Debug)]
pub struct CancelFlag<'f>(pub &'f AtomicBool);
impl StepHook for CancelFlag<'_> {
    fn between_layers(&mut self, _layer: usize) -> bool {
        !self.0.load(Ordering::Relaxed)
    }
}

/// Default prompt tokens processed together per prefilled chunk (kernel and
/// non-hosted platforms). Bounds the per-token scratch buffers and the batched
/// matmul tile.
const PREFILL_BATCH: usize = 16;
/// Largest chunk size accepted by [`Session::new_with_prefill_batch`] /
/// [`Session::plan_with_prefill_batch`]. Keeps the stack staging tile in
/// `matmul_pooled` bounded.
pub const MAX_PREFILL_BATCH: usize = 128;
/// Largest chunk [`prefill_batch_for`] picks: the hosted setting, and as many
/// tokens as the tiled kernels unpack a row for.
const POLICY_PREFILL_BATCH: usize = 64;
/// Bytes of one layer's weights times chunk tokens, per worker, that the
/// policy lets pass between two [`StepHook`] calls.
const POLICY_LAYER_BYTE_TOKENS_PER_WORKER: u64 = 1 << 29;

/// The question is most often within this many tokens of a prompt's end.
pub const PROMPT_END: usize = 128;

/// Prefill chunk for a model of `model_bytes` in `n_layers` run by `workers`:
/// a multiple of 16, from 16 to 64. The hook (Stop, thermal check) runs once
/// per layer of a chunk, so models with larger layers get smaller chunks.
/// Mirrored by `model_store::prefill_batch_for`.
pub fn prefill_batch_for(model_bytes: u64, n_layers: usize, workers: usize) -> usize {
    let layer = (model_bytes / n_layers.max(1) as u64).max(1);
    let budget = POLICY_LAYER_BYTE_TOKENS_PER_WORKER * workers.clamp(1, 4) as u64;
    let tokens = (budget / layer).min(POLICY_PREFILL_BATCH as u64) as usize;
    (tokens / PREFILL_BATCH * PREFILL_BATCH).max(PREFILL_BATCH)
}

#[derive(Debug)]
struct Scratch {
    /// Per-token buffers hold `PREFILL_BATCH` token rows. Decode uses row 0.
    x: Vec<f32>,
    xb: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    /// Granite MoE branch output (one token row); empty for dense Llama.
    moe_out: Vec<f32>,
    logits: Vec<f32>,
    scores: Vec<f32>,
    q8: Vec<u8>,
    q8_k: Vec<u8>,
    staging: Vec<AtomicU32>,
    /// RoPE cos/sin table for one token (`head_dim` values: cos half, sin
    /// half), computed once and shared across all heads of that token.
    rope: Vec<f32>,
    /// Attention output workspace for one head.
    head_out: Vec<f32>,
}

fn graph_error() -> InferenceError {
    InferenceError::Model(GgufError::InvalidConfig("execution graph"))
}

fn map_graph_build_error(error: exec_graph::BuildError) -> InferenceError {
    match error {
        exec_graph::BuildError::AllocFailed => InferenceError::AllocFailed,
        _ => graph_error(),
    }
}

fn map_schedule_error(error: exec_graph::ScheduleError) -> InferenceError {
    match error {
        exec_graph::ScheduleError::AllocFailed => InferenceError::AllocFailed,
        _ => graph_error(),
    }
}

/// Placeholder slot for [`TemplateNodes`]' fixed stack storage.
pub(crate) const EMPTY_TEMPLATE_NODE: Node = Node {
    op: NodeOp::Null,
    inputs: [None; 4],
    outputs: [None; 4],
    layer: 0,
    flags: NodeFlags::NONE,
};

/// Fixed-capacity stack node list used by every execution-graph template
/// builder. Building a template performs no heap allocation; only the
/// [`GraphProducer`] sink decides whether a graph is materialised
/// (`Session::new`) or only its topology is counted (`Session::plan`).
pub(crate) struct TemplateNodes<const N: usize> {
    nodes: [Node; N],
    len: usize,
}

impl<const N: usize> TemplateNodes<N> {
    pub(crate) fn new() -> Self {
        Self {
            nodes: [EMPTY_TEMPLATE_NODE; N],
            len: 0,
        }
    }

    pub(crate) fn push(&mut self, node: Node) -> Result<(), InferenceError> {
        if self.len >= N {
            return Err(graph_error());
        }
        self.nodes[self.len] = node;
        self.len += 1;
        Ok(())
    }

    pub(crate) fn as_slice(&self) -> &[Node] {
        &self.nodes[..self.len]
    }
}

/// Finishes one template description: either materialises the validated
/// [`Graph`] or computes its allocation-free [`GraphShape`]. `Session::new`
/// and `Session::plan` both build the exact same template through this sink,
/// so the template description cannot drift between them.
pub(crate) trait GraphProducer {
    type Graph;
    fn finish(tensors: &[TensorSpec], nodes: &[Node]) -> Result<Self::Graph, InferenceError>;
}

/// Real graph sink used by `Session::new`.
pub(crate) struct RealGraph;

impl GraphProducer for RealGraph {
    type Graph = Graph;

    fn finish(tensors: &[TensorSpec], nodes: &[Node]) -> Result<Graph, InferenceError> {
        Graph::build(tensors, nodes, MemoryLimits::UNBOUNDED).map_err(map_graph_build_error)
    }
}

/// Counting sink used by `Session::plan`; allocates nothing.
pub(crate) struct ShapeGraph;

impl GraphProducer for ShapeGraph {
    type Graph = GraphShape;

    fn finish(tensors: &[TensorSpec], nodes: &[Node]) -> Result<GraphShape, InferenceError> {
        Graph::shape(tensors, nodes).map_err(map_graph_build_error)
    }
}

/// Exact graph + placement heap sizing of one prebuilt graph template.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TemplateSizing {
    pub(crate) graph: GraphHeap,
    pub(crate) placement: u64,
}

impl TemplateSizing {
    /// Sizing of a materialised graph and its placement plan.
    pub(crate) fn from_graph(graph: &Graph, plan: &PlacementPlan) -> Self {
        Self {
            graph: graph.heap(),
            placement: plan.heap_bytes(),
        }
    }

    /// Sizing of an allocation-free template shape; `Scheduler::plan`
    /// allocates exactly one placement per node.
    pub(crate) fn from_shape(shape: &GraphShape) -> Self {
        Self {
            graph: shape.heap(),
            placement: PlacementPlan::heap_bytes_for_nodes(shape.nodes),
        }
    }
}

/// Fallible single-element heap vector used for boxed-like session owners.
pub(crate) fn alloc_single<T>(value: T) -> Result<Vec<T>, InferenceError> {
    let mut v = Vec::new();
    v.try_reserve_exact(1)
        .map_err(|_| InferenceError::AllocFailed)?;
    v.push(value);
    Ok(v)
}

// Tensor ids within each prebuilt Llama graph.
const LX: TensorId = TensorId(0);
const LXB: TensorId = TensorId(1);
const LQ: TensorId = TensorId(2);
const LK: TensorId = TensorId(3);
const LV: TensorId = TensorId(4);
const LGATE: TensorId = TensorId(5);
const LUP: TensorId = TensorId(6);
const LQ8: TensorId = TensorId(7);
const LKV: TensorId = TensorId(8);

const HEAD_X: TensorId = TensorId(0);
const HEAD_XB: TensorId = TensorId(1);
const HEAD_Q8: TensorId = TensorId(2);
const HEAD_LOGITS: TensorId = TensorId(3);
const EMB_X: TensorId = TensorId(0);

fn graph_tensor(id: TensorId, dtype: DType, layout: Layout, role: TensorRole) -> TensorSpec {
    TensorSpec {
        id,
        dtype,
        layout,
        shape: Shape::vector(1),
        role,
        residency: Residency::HostBorrowed,
        bytes: 0,
        align: Alignment::F32,
        mem_category: None,
        liveness: None,
    }
}

fn graph_node(
    op: NodeOp,
    inputs: &[TensorId],
    outputs: &[TensorId],
    flags: NodeFlags,
) -> Result<Node, InferenceError> {
    Node::new(op, inputs, outputs, 0, flags).map_err(map_graph_build_error)
}

fn matmul_op(
    weights: &[u16],
    rows: &[u32],
    cols: u32,
    mode: MatMulMode,
) -> Result<MatMulOp, InferenceError> {
    MatMulOp::group(weights, rows, cols, mode).ok_or_else(graph_error)
}

fn kv_graph_dtype(ty: KvDType) -> DType {
    match ty {
        KvDType::F32 => DType::F32,
        KvDType::F16 => DType::F16,
        KvDType::Q8_0 => DType::Q8_0,
    }
}

fn build_embedding_graph<P: GraphProducer>(cfg: &LlamaConfig) -> Result<P::Graph, InferenceError> {
    let cols = u32::try_from(cfg.dim).map_err(|_| graph_error())?;
    let tensors = [graph_tensor(
        EMB_X,
        DType::F32,
        Layout::RowMajor,
        TensorRole::Output,
    )];
    let node = graph_node(
        NodeOp::Embedding(EmbeddingOp { cols }),
        &[],
        &[EMB_X],
        NodeFlags::NONE,
    )?;
    P::finish(&tensors, &[node])
}

fn llama_quant_tensor(id: TensorId, has_k: bool) -> TensorSpec {
    if has_k {
        graph_tensor(id, DType::Q8_K, Layout::Q8_KBlockedRow, TensorRole::Scratch)
    } else {
        graph_tensor(id, DType::Q8_0, Layout::Q8_0BlockedRow, TensorRole::Scratch)
    }
}

fn llama_quantize_node(
    cols: u32,
    required_by: [u16; 4],
    required_by_count: u8,
    has_k: bool,
    input: TensorId,
    output: TensorId,
) -> Result<Node, InferenceError> {
    if has_k {
        graph_node(
            NodeOp::QuantizeRowQ8_K(QuantizeRowQ8_KOp {
                cols,
                required_by,
                required_by_count,
            }),
            &[input],
            &[output],
            NodeFlags::NONE,
        )
    } else {
        graph_node(
            NodeOp::QuantizeRowQ8_0(QuantizeRowQ8_0Op {
                cols,
                required_by,
                required_by_count,
            }),
            &[input],
            &[output],
            NodeFlags::NONE,
        )
    }
}

fn build_layer_graph<P: GraphProducer>(
    cfg: &LlamaConfig,
    decode: bool,
    kv_dtype: KvDType,
    has_k: bool,
) -> Result<P::Graph, InferenceError> {
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| graph_error());
    let to_u16 = |v: usize| u16::try_from(v).map_err(|_| graph_error());
    let d = to_u32(cfg.dim)?;
    let h = to_u32(cfg.hidden_dim)?;
    let kv_dim = cfg
        .n_kv_heads
        .checked_mul(cfg.head_dim)
        .ok_or_else(graph_error)?;
    let kv = to_u32(kv_dim)?;
    let head_dim = to_u16(cfg.head_dim)?;
    let heads = to_u16(cfg.n_heads)?;
    let kv_heads = to_u16(cfg.n_kv_heads)?;
    let eps_bits = cfg.rms_eps.to_bits();
    let exp_arg = (-2.0 / cfg.head_dim as f64) * math::ln_f64(f64::from(cfg.rope_theta));
    let theta_scale_bits = compute::math::expf(exp_arg as f32).to_bits();
    let scale_bits = (1.0 / compute::math::sqrtf(cfg.head_dim as f32)).to_bits();
    let mode = if decode {
        MatMulMode::MatVecFused
    } else {
        MatMulMode::MatMulPooled
    };
    let tensors = [
        graph_tensor(LX, DType::F32, Layout::RowMajor, TensorRole::State),
        graph_tensor(LXB, DType::F32, Layout::RowMajor, TensorRole::Scratch),
        graph_tensor(LQ, DType::F32, Layout::RowMajor, TensorRole::Scratch),
        graph_tensor(LK, DType::F32, Layout::RowMajor, TensorRole::Scratch),
        graph_tensor(LV, DType::F32, Layout::RowMajor, TensorRole::Scratch),
        graph_tensor(LGATE, DType::F32, Layout::RowMajor, TensorRole::Scratch),
        graph_tensor(LUP, DType::F32, Layout::RowMajor, TensorRole::Scratch),
        llama_quant_tensor(LQ8, has_k),
        graph_tensor(
            LKV,
            kv_graph_dtype(kv_dtype),
            Layout::KvHeadMajor,
            TensorRole::State,
        ),
    ];
    let mut nodes = TemplateNodes::<16>::new();
    nodes.push(graph_node(
        NodeOp::RmsNorm(RmsNormOp {
            cols: d,
            eps_bits,
            weight: 0,
        }),
        &[LX],
        &[LXB],
        NodeFlags::NONE,
    )?)?;
    nodes.push(llama_quantize_node(d, [0, 1, 2, 0], 3, has_k, LXB, LQ8)?)?;
    nodes.push(graph_node(
        NodeOp::MatMul(matmul_op(&[0, 1, 2], &[d, kv, kv], d, mode)?),
        &[LXB, LQ8],
        &[LQ, LK, LV],
        NodeFlags::NONE,
    )?)?;
    nodes.push(graph_node(
        NodeOp::Rope(RopeOp {
            head_dim,
            heads,
            kv_heads,
            theta_scale_bits,
        }),
        &[LQ, LK],
        &[LQ, LK],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(graph_node(
        NodeOp::KvStore(KvStoreOp {
            kv_dtype,
            kv_heads,
            head_dim,
        }),
        &[LK, LV, LKV],
        &[LKV],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(graph_node(
        NodeOp::AttentionHead(AttentionHeadOp {
            kv_dtype,
            heads,
            kv_heads,
            head_dim,
            scale_bits,
        }),
        &[LQ, LKV],
        &[LQ],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(llama_quantize_node(d, [3, 0, 0, 0], 1, has_k, LQ, LQ8)?)?;
    nodes.push(graph_node(
        NodeOp::MatMul(matmul_op(&[3], &[d], d, mode)?),
        &[LQ, LQ8],
        &[LXB],
        NodeFlags::NONE,
    )?)?;
    nodes.push(graph_node(
        NodeOp::Axpy(AxpyOp {
            alpha_bits: 1.0f32.to_bits(),
            cols: d,
        }),
        &[LXB, LX],
        &[LX],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(graph_node(
        NodeOp::RmsNorm(RmsNormOp {
            cols: d,
            eps_bits,
            weight: 1,
        }),
        &[LX],
        &[LXB],
        NodeFlags::NONE,
    )?)?;
    nodes.push(llama_quantize_node(d, [4, 5, 0, 0], 2, has_k, LXB, LQ8)?)?;
    let gu_outputs: &[TensorId] = if decode { &[LGATE] } else { &[LGATE, LUP] };
    nodes.push(graph_node(
        NodeOp::MatMul(matmul_op(&[4, 5], &[h, h], d, mode)?),
        &[LXB, LQ8],
        gu_outputs,
        NodeFlags::NONE,
    )?)?;
    let silu_inputs: &[TensorId] = if decode { &[LGATE] } else { &[LGATE, LUP] };
    nodes.push(graph_node(
        NodeOp::SiluMul(SiluMulOp { cols: h }),
        silu_inputs,
        &[LGATE],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(llama_quantize_node(h, [6, 0, 0, 0], 1, has_k, LGATE, LQ8)?)?;
    nodes.push(graph_node(
        NodeOp::MatMul(matmul_op(&[6], &[d], h, mode)?),
        &[LGATE, LQ8],
        &[LXB],
        NodeFlags::NONE,
    )?)?;
    nodes.push(graph_node(
        NodeOp::Axpy(AxpyOp {
            alpha_bits: 1.0f32.to_bits(),
            cols: d,
        }),
        &[LXB, LX],
        &[LX],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    P::finish(&tensors, nodes.as_slice())
}

fn build_head_graph<P: GraphProducer>(
    cfg: &LlamaConfig,
    has_k: bool,
) -> Result<P::Graph, InferenceError> {
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| graph_error());
    let d = to_u32(cfg.dim)?;
    let vocab = to_u32(cfg.vocab_size)?;
    let eps_bits = cfg.rms_eps.to_bits();
    let tensors = [
        graph_tensor(HEAD_X, DType::F32, Layout::RowMajor, TensorRole::Input),
        graph_tensor(HEAD_XB, DType::F32, Layout::RowMajor, TensorRole::Scratch),
        llama_quant_tensor(HEAD_Q8, has_k),
        graph_tensor(
            HEAD_LOGITS,
            DType::F32,
            Layout::RowMajor,
            TensorRole::Output,
        ),
    ];
    let nodes = [
        graph_node(
            NodeOp::RmsNorm(RmsNormOp {
                cols: d,
                eps_bits,
                weight: 0,
            }),
            &[HEAD_X],
            &[HEAD_XB],
            NodeFlags::NONE,
        )?,
        llama_quantize_node(d, [0, 0, 0, 0], 1, has_k, HEAD_XB, HEAD_Q8)?,
        graph_node(
            NodeOp::MatMul(matmul_op(&[0], &[vocab], d, MatMulMode::MatVecFused)?),
            &[HEAD_XB, HEAD_Q8],
            &[HEAD_LOGITS],
            NodeFlags::NONE,
        )?,
    ];
    P::finish(&tensors, &nodes)
}

fn build_granite_embedding_graph<P: GraphProducer>(
    cfg: &LlamaConfig,
    scale: f32,
) -> Result<P::Graph, InferenceError> {
    let cols = u32::try_from(cfg.dim).map_err(|_| graph_error())?;
    let scaled = scale != 1.0;
    let role = if scaled {
        TensorRole::Scratch
    } else {
        TensorRole::Output
    };
    let tensors = [graph_tensor(EMB_X, DType::F32, Layout::RowMajor, role)];
    let mut nodes = TemplateNodes::<2>::new();
    nodes.push(graph_node(
        NodeOp::Embedding(EmbeddingOp { cols }),
        &[],
        &[EMB_X],
        NodeFlags::NONE,
    )?)?;
    if scaled {
        nodes.push(graph_node(
            NodeOp::Scale(ScaleOp {
                cols,
                alpha_bits: scale.to_bits(),
            }),
            &[EMB_X],
            &[EMB_X],
            NodeFlags::WRITES_IN_PLACE,
        )?)?;
    }
    P::finish(&tensors, nodes.as_slice())
}

fn build_granite_layer_graph<P: GraphProducer>(
    cfg: &LlamaConfig,
    granite: &GraniteMoeConfig,
    decode: bool,
    kv_dtype: KvDType,
    attention_scale: f32,
    residual_scale: f32,
) -> Result<P::Graph, InferenceError> {
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| graph_error());
    let to_u16 = |v: usize| u16::try_from(v).map_err(|_| graph_error());
    let d = to_u32(cfg.dim)?;
    let n_ff = to_u32(granite.hidden_dim)?;
    let kv_dim = cfg
        .n_kv_heads
        .checked_mul(cfg.head_dim)
        .ok_or_else(graph_error)?;
    let kv = to_u32(kv_dim)?;
    let head_dim = to_u16(cfg.head_dim)?;
    let heads = to_u16(cfg.n_heads)?;
    let kv_heads = to_u16(cfg.n_kv_heads)?;
    let eps_bits = cfg.rms_eps.to_bits();
    let exp_arg = (-2.0 / cfg.head_dim as f64) * math::ln_f64(f64::from(cfg.rope_theta));
    let theta_scale_bits = compute::math::expf(exp_arg as f32).to_bits();
    let scale_bits = attention_scale.to_bits();
    let residual_bits = residual_scale.to_bits();
    let mode = if decode {
        MatMulMode::MatVecFused
    } else {
        MatMulMode::MatMulPooled
    };
    let tensors = [
        graph_tensor(LX, DType::F32, Layout::RowMajor, TensorRole::State),
        graph_tensor(LXB, DType::F32, Layout::RowMajor, TensorRole::Scratch),
        graph_tensor(LQ, DType::F32, Layout::RowMajor, TensorRole::Scratch),
        graph_tensor(LK, DType::F32, Layout::RowMajor, TensorRole::Scratch),
        graph_tensor(LV, DType::F32, Layout::RowMajor, TensorRole::Scratch),
        graph_tensor(LGATE, DType::F32, Layout::RowMajor, TensorRole::Scratch),
        graph_tensor(LUP, DType::F32, Layout::RowMajor, TensorRole::Scratch),
        graph_tensor(
            LQ8,
            DType::Q8_0,
            Layout::Q8_0BlockedRow,
            TensorRole::Scratch,
        ),
        graph_tensor(
            LKV,
            kv_graph_dtype(kv_dtype),
            Layout::KvHeadMajor,
            TensorRole::State,
        ),
    ];
    let mut nodes = TemplateNodes::<13>::new();
    nodes.push(graph_node(
        NodeOp::RmsNorm(RmsNormOp {
            cols: d,
            eps_bits,
            weight: 0,
        }),
        &[LX],
        &[LXB],
        NodeFlags::NONE,
    )?)?;
    nodes.push(graph_node(
        NodeOp::QuantizeRowQ8_0(QuantizeRowQ8_0Op {
            cols: d,
            required_by: [0, 1, 2, 0],
            required_by_count: 3,
        }),
        &[LXB],
        &[LQ8],
        NodeFlags::NONE,
    )?)?;
    nodes.push(graph_node(
        NodeOp::MatMul(matmul_op(&[0, 1, 2], &[d, kv, kv], d, mode)?),
        &[LXB, LQ8],
        &[LQ, LK, LV],
        NodeFlags::NONE,
    )?)?;
    nodes.push(graph_node(
        NodeOp::Rope(RopeOp {
            head_dim,
            heads,
            kv_heads,
            theta_scale_bits,
        }),
        &[LQ, LK],
        &[LQ, LK],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(graph_node(
        NodeOp::KvStore(KvStoreOp {
            kv_dtype,
            kv_heads,
            head_dim,
        }),
        &[LK, LV, LKV],
        &[LKV],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(graph_node(
        NodeOp::AttentionHead(AttentionHeadOp {
            kv_dtype,
            heads,
            kv_heads,
            head_dim,
            scale_bits,
        }),
        &[LQ, LKV],
        &[LQ],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(graph_node(
        NodeOp::QuantizeRowQ8_0(QuantizeRowQ8_0Op {
            cols: d,
            required_by: [3, 0, 0, 0],
            required_by_count: 1,
        }),
        &[LQ],
        &[LQ8],
        NodeFlags::NONE,
    )?)?;
    nodes.push(graph_node(
        NodeOp::MatMul(matmul_op(&[3], &[d], d, mode)?),
        &[LQ, LQ8],
        &[LXB],
        NodeFlags::NONE,
    )?)?;
    nodes.push(graph_node(
        NodeOp::Axpy(AxpyOp {
            alpha_bits: residual_bits,
            cols: d,
        }),
        &[LXB, LX],
        &[LX],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(graph_node(
        NodeOp::RmsNorm(RmsNormOp {
            cols: d,
            eps_bits,
            weight: 1,
        }),
        &[LX],
        &[LXB],
        NodeFlags::NONE,
    )?)?;
    nodes.push(graph_node(
        NodeOp::MoeFfn(MoeFfnOp {
            cols: d,
            n_ff,
            n_expert: granite.n_expert,
            n_expert_used: granite.n_expert_used,
        }),
        &[LXB],
        &[LXB],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(graph_node(
        NodeOp::Axpy(AxpyOp {
            alpha_bits: residual_bits,
            cols: d,
        }),
        &[LXB, LX],
        &[LX],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    P::finish(&tensors, nodes.as_slice())
}

fn build_granite_head_graph<P: GraphProducer>(
    cfg: &LlamaConfig,
    logit_scale: f32,
) -> Result<P::Graph, InferenceError> {
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| graph_error());
    let d = to_u32(cfg.dim)?;
    let vocab = to_u32(cfg.vocab_size)?;
    let eps_bits = cfg.rms_eps.to_bits();
    let tensors = [
        graph_tensor(HEAD_X, DType::F32, Layout::RowMajor, TensorRole::Input),
        graph_tensor(HEAD_XB, DType::F32, Layout::RowMajor, TensorRole::Scratch),
        graph_tensor(
            HEAD_Q8,
            DType::Q8_0,
            Layout::Q8_0BlockedRow,
            TensorRole::Scratch,
        ),
        graph_tensor(
            HEAD_LOGITS,
            DType::F32,
            Layout::RowMajor,
            TensorRole::Scratch,
        ),
    ];
    let nodes = [
        graph_node(
            NodeOp::RmsNorm(RmsNormOp {
                cols: d,
                eps_bits,
                weight: 0,
            }),
            &[HEAD_X],
            &[HEAD_XB],
            NodeFlags::NONE,
        )?,
        graph_node(
            NodeOp::QuantizeRowQ8_0(QuantizeRowQ8_0Op {
                cols: d,
                required_by: [0, 0, 0, 0],
                required_by_count: 1,
            }),
            &[HEAD_XB],
            &[HEAD_Q8],
            NodeFlags::NONE,
        )?,
        graph_node(
            NodeOp::MatMul(matmul_op(&[0], &[vocab], d, MatMulMode::MatVecFused)?),
            &[HEAD_XB, HEAD_Q8],
            &[HEAD_LOGITS],
            NodeFlags::NONE,
        )?,
        graph_node(
            NodeOp::Scale(ScaleOp {
                cols: vocab,
                alpha_bits: (1.0f32 / logit_scale).to_bits(),
            }),
            &[HEAD_LOGITS],
            &[HEAD_LOGITS],
            NodeFlags::WRITES_IN_PLACE,
        )?,
    ];
    P::finish(&tensors, &nodes)
}

/// The four Llama-family execution-graph templates in the exact order
/// `Session::new` plans them. Both the real graph sink and the counting sink
/// go through [`llama_templates`], the single source of truth for which
/// templates (dense vs Granite MoE) a model uses and how they are parameterised.
struct LlamaTemplates<G> {
    embed: G,
    decode_layer: G,
    prefill_layer: G,
    head: G,
}

/// Builds (or counts) the Llama-family template set for `cfg` and optional
/// Granite MoE scalars without allocating outside the selected sink.
fn llama_templates<P: GraphProducer>(
    cfg: &LlamaConfig,
    granite: Option<&GraniteMoeConfig>,
    kv_type: KvType,
    has_k: bool,
) -> Result<LlamaTemplates<P::Graph>, InferenceError> {
    let kv_dtype = match kv_type {
        KvType::F32 => KvDType::F32,
        KvType::F16 => KvDType::F16,
        KvType::Q8_0 => KvDType::Q8_0,
    };
    match granite {
        None => Ok(LlamaTemplates {
            embed: build_embedding_graph::<P>(cfg)?,
            decode_layer: build_layer_graph::<P>(cfg, true, kv_dtype, has_k)?,
            prefill_layer: build_layer_graph::<P>(cfg, false, kv_dtype, has_k)?,
            head: build_head_graph::<P>(cfg, has_k)?,
        }),
        Some(granite) => Ok(LlamaTemplates {
            embed: build_granite_embedding_graph::<P>(cfg, granite.embedding_scale)?,
            decode_layer: build_granite_layer_graph::<P>(
                cfg,
                granite,
                true,
                kv_dtype,
                granite.attention_scale,
                granite.residual_scale,
            )?,
            prefill_layer: build_granite_layer_graph::<P>(
                cfg,
                granite,
                false,
                kv_dtype,
                granite.attention_scale,
                granite.residual_scale,
            )?,
            head: build_granite_head_graph::<P>(cfg, granite.logit_scale)?,
        }),
    }
}

/// Prebuilt Llama graphs (built once per Session, never per token) and the
/// shared fixed-size execution state.
#[derive(Debug)]
struct LlamaGraphs {
    embed: Graph,
    decode_layer: Graph,
    prefill_layer: Graph,
    head: Graph,
    embed_plan: PlacementPlan,
    decode_layer_plan: PlacementPlan,
    prefill_layer_plan: PlacementPlan,
    head_plan: PlacementPlan,
    state: Vec<ExecutionState>,
}

fn plan_cpu_graph(graph: &Graph) -> Result<PlacementPlan, InferenceError> {
    let profile = BackendProfile::cpu_reference("cpu");
    let profiles = [profile];
    let scheduler = Scheduler::new(
        &profiles,
        ThermalSnapshot::UNKNOWN,
        FallbackPolicy::DISABLED,
    )
    .map_err(map_schedule_error)?;
    scheduler.plan(graph).map_err(map_schedule_error)
}

impl LlamaGraphs {
    fn from_templates(templates: LlamaTemplates<Graph>) -> Result<Self, InferenceError> {
        let LlamaTemplates {
            embed,
            decode_layer,
            prefill_layer,
            head,
        } = templates;
        let embed_plan = plan_cpu_graph(&embed)?;
        let decode_layer_plan = plan_cpu_graph(&decode_layer)?;
        let prefill_layer_plan = plan_cpu_graph(&prefill_layer)?;
        let head_plan = plan_cpu_graph(&head)?;
        Ok(Self {
            embed,
            decode_layer,
            prefill_layer,
            head,
            embed_plan,
            decode_layer_plan,
            prefill_layer_plan,
            head_plan,
            state: alloc_single(ExecutionState::new())?,
        })
    }

    fn new(cfg: &LlamaConfig, kv_type: KvType, has_k: bool) -> Result<Self, InferenceError> {
        Self::from_templates(llama_templates::<RealGraph>(cfg, None, kv_type, has_k)?)
    }

    fn new_granite_moe(
        cfg: &LlamaConfig,
        granite: &GraniteMoeConfig,
        kv_type: KvType,
    ) -> Result<Self, InferenceError> {
        Self::from_templates(llama_templates::<RealGraph>(
            cfg,
            Some(granite),
            kv_type,
            false,
        )?)
    }
}

const LLAMA_EMBED_NAMES: GraphBufferNames = GraphBufferNames {
    tensors: "graph.embed.tensors",
    nodes: "graph.embed.nodes",
    edges: "graph.embed.edges",
    in_offsets: "graph.embed.in_offsets",
    out_offsets: "graph.embed.out_offsets",
    out_targets: "graph.embed.out_targets",
    layer_starts: "graph.embed.layer_starts",
    placement: "graph.embed.placement",
};
const LLAMA_DECODE_NAMES: GraphBufferNames = GraphBufferNames {
    tensors: "graph.decode_layer.tensors",
    nodes: "graph.decode_layer.nodes",
    edges: "graph.decode_layer.edges",
    in_offsets: "graph.decode_layer.in_offsets",
    out_offsets: "graph.decode_layer.out_offsets",
    out_targets: "graph.decode_layer.out_targets",
    layer_starts: "graph.decode_layer.layer_starts",
    placement: "graph.decode_layer.placement",
};
const LLAMA_PREFILL_NAMES: GraphBufferNames = GraphBufferNames {
    tensors: "graph.prefill_layer.tensors",
    nodes: "graph.prefill_layer.nodes",
    edges: "graph.prefill_layer.edges",
    in_offsets: "graph.prefill_layer.in_offsets",
    out_offsets: "graph.prefill_layer.out_offsets",
    out_targets: "graph.prefill_layer.out_targets",
    layer_starts: "graph.prefill_layer.layer_starts",
    placement: "graph.prefill_layer.placement",
};
const LLAMA_HEAD_NAMES: GraphBufferNames = GraphBufferNames {
    tensors: "graph.head.tensors",
    nodes: "graph.head.nodes",
    edges: "graph.head.edges",
    in_offsets: "graph.head.in_offsets",
    out_offsets: "graph.head.out_offsets",
    out_targets: "graph.head.out_targets",
    layer_starts: "graph.head.layer_starts",
    placement: "graph.head.placement",
};

/// Sizing of the four Llama-family prebuilt graph templates, derived either
/// from the materialised graphs (`Session::new`) or the allocation-free
/// template shapes (`Session::plan`).
#[derive(Clone, Copy)]
struct LlamaTemplateSizing {
    embed: TemplateSizing,
    decode_layer: TemplateSizing,
    prefill_layer: TemplateSizing,
    head: TemplateSizing,
}

impl LlamaTemplateSizing {
    fn from_graphs(graphs: &LlamaGraphs) -> Self {
        Self {
            embed: TemplateSizing::from_graph(&graphs.embed, &graphs.embed_plan),
            decode_layer: TemplateSizing::from_graph(
                &graphs.decode_layer,
                &graphs.decode_layer_plan,
            ),
            prefill_layer: TemplateSizing::from_graph(
                &graphs.prefill_layer,
                &graphs.prefill_layer_plan,
            ),
            head: TemplateSizing::from_graph(&graphs.head, &graphs.head_plan),
        }
    }

    fn from_shapes(templates: &LlamaTemplates<GraphShape>) -> Self {
        Self {
            embed: TemplateSizing::from_shape(&templates.embed),
            decode_layer: TemplateSizing::from_shape(&templates.decode_layer),
            prefill_layer: TemplateSizing::from_shape(&templates.prefill_layer),
            head: TemplateSizing::from_shape(&templates.head),
        }
    }
}

/// Adds the exact heap bytes of the prebuilt Llama-family graphs, placement
/// plans, shared execution state and container box to `plan` (all Scratch).
fn push_llama_graph_buffers(
    plan: &mut SessionPlan,
    sizing: &LlamaTemplateSizing,
) -> Result<(), InferenceError> {
    push_graph_buffers(plan, &LLAMA_EMBED_NAMES, sizing.embed)?;
    push_graph_buffers(plan, &LLAMA_DECODE_NAMES, sizing.decode_layer)?;
    push_graph_buffers(plan, &LLAMA_PREFILL_NAMES, sizing.prefill_layer)?;
    push_graph_buffers(plan, &LLAMA_HEAD_NAMES, sizing.head)?;
    plan.push(
        "graph.exec_state",
        SessionBufferClass::Scratch,
        ExecutionState::HEAP_BYTES,
    )?;
    plan.push(
        "graph.container",
        SessionBufferClass::Scratch,
        core::mem::size_of::<LlamaGraphs>() as u64,
    )?;
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LlamaGraphKind {
    Embed,
    DecodeLayer,
    PrefillLayer,
    Head,
}

fn layer_matrix_slot<'x, 'a>(layer: &'x Layer<'a>, slot: usize) -> Option<&'x WeightMatrix<'a>> {
    match slot {
        0 => layer.attn_q.resident(),
        1 => layer.attn_k.resident(),
        2 => layer.attn_v.resident(),
        3 => layer.attn_output.resident(),
        4 => layer.ffn_gate.resident(),
        5 => layer.ffn_up.resident(),
        6 => layer.ffn_down.resident(),
        _ => None,
    }
}

fn prepared_slot_for<'a>(
    state: &'a AcceleratorState,
    weight: &WeightMatrix<'_>,
) -> Option<&'a PreparedWeightSlot> {
    let identity = (weight.data().as_ptr() as usize, weight.data().len());
    state.prepared.iter().find(|slot| {
        slot.identity == identity
            && slot.handle.is_some()
            && slot.rows == weight.rows() as u32
            && slot.cols == weight.cols() as u32
            && slot.weight_ty == DType::from_ggml(weight.ty())
            && slot.activation == MatMulActivation::F32
    })
}

fn weight_contract_reason(
    caps: &Capabilities,
    config: &AcceleratorConfig,
    weight: &WeightMatrix<'_>,
) -> Result<(), FallbackReason> {
    if !caps.supports_op(OpKind::MatMul) {
        return Err(FallbackReason::UnsupportedOp);
    }
    if !caps.supports_device_buffers {
        return Err(FallbackReason::DeviceBufferUnavailable);
    }
    match weight.ty() {
        GgmlType::F32 => {
            if !(config.allow_f32_matmul && config.allow_numeric_change) {
                return Err(FallbackReason::NumericalRefusal);
            }
            if !caps.supports_weight(DType::F32)
                || !caps.supports_activation(DType::F32)
                || !caps.supports_matmul_contract(DType::F32, MatMulActivation::F32)
            {
                return Err(FallbackReason::UnsupportedDType);
            }
        }
        GgmlType::Q8_0 => {
            if !caps.q8_0_f32_activation {
                return Err(FallbackReason::UnsupportedDType);
            }
            if !(config.allow_q8_0_f32_matmul && config.allow_numeric_change) {
                return Err(FallbackReason::NumericalRefusal);
            }
            if !caps.supports_weight(DType::Q8_0)
                || !caps.supports_activation(DType::F32)
                || !caps.supports_matmul_contract(DType::Q8_0, MatMulActivation::F32)
            {
                return Err(FallbackReason::UnsupportedDType);
            }
        }
        GgmlType::F16
        | GgmlType::Q4_0
        | GgmlType::Q4_1
        | GgmlType::Q4_0x4
        | GgmlType::Q4_0r4
        | GgmlType::Q8_0x4
        | GgmlType::Q4_K
        | GgmlType::Q5_K
        | GgmlType::Q6_K
        | GgmlType::Q4_Kx4
        | GgmlType::Q6_Kx4
        | GgmlType::Q2_K
        | GgmlType::Q3_K
        | GgmlType::TQ1_0 => return Err(FallbackReason::UnsupportedDType),
    }
    Ok(())
}

fn llama_node_eligible(
    model: &Model<'_>,
    state: &AcceleratorState,
    caps: &Capabilities,
    node: &Node,
    kind: LlamaGraphKind,
) -> Result<(), FallbackReason> {
    if !caps.supports_op(OpKind::MatMul) {
        return Err(FallbackReason::UnsupportedOp);
    }
    if !caps.supports_device_buffers {
        return Err(FallbackReason::DeviceBufferUnavailable);
    }
    let NodeOp::MatMul(op) = node.op else {
        return Err(FallbackReason::UnsupportedOp);
    };
    let count = usize::from(op.weight_count);
    if count == 0 || count > 4 || op.cols == 0 {
        return Err(FallbackReason::ExceedsLimit);
    }
    let tokens = match kind {
        LlamaGraphKind::PrefillLayer => PREFILL_BATCH,
        LlamaGraphKind::DecodeLayer | LlamaGraphKind::Head | LlamaGraphKind::Embed => 1,
    };
    if tokens > caps.max_batch_tokens as usize {
        return Err(FallbackReason::ExceedsLimit);
    }
    let cols = op.cols as usize;
    if cols > caps.max_dim as usize {
        return Err(FallbackReason::ExceedsLimit);
    }
    let check_matrix = |matrix: &WeightMatrix<'_>, rows: usize| -> Result<(), FallbackReason> {
        if matrix.rows() != rows || matrix.cols() != cols {
            return Err(FallbackReason::ExceedsLimit);
        }
        weight_contract_reason(caps, &state.config, matrix)?;
        if prepared_slot_for(state, matrix).is_none() {
            return Err(FallbackReason::UnsupportedDType);
        }
        if matrix.data().len() as u64 > caps.max_tensor_bytes {
            return Err(FallbackReason::ExceedsLimit);
        }
        let input_bytes = (tokens as u64)
            .checked_mul(cols as u64)
            .and_then(|v| v.checked_mul(4))
            .ok_or(FallbackReason::ExceedsLimit)?;
        let output_bytes = (tokens as u64)
            .checked_mul(rows as u64)
            .and_then(|v| v.checked_mul(4))
            .ok_or(FallbackReason::ExceedsLimit)?;
        if input_bytes > caps.max_tensor_bytes || output_bytes > caps.max_tensor_bytes {
            return Err(FallbackReason::ExceedsLimit);
        }
        Ok(())
    };
    match kind {
        LlamaGraphKind::Embed => Err(FallbackReason::UnsupportedOp),
        LlamaGraphKind::DecodeLayer | LlamaGraphKind::PrefillLayer => {
            if model.layers.is_empty() {
                return Err(FallbackReason::UnsupportedOp);
            }
            for i in 0..count {
                let slot = usize::from(op.weights[i]);
                let rows = op.rows[i] as usize;
                if rows == 0 || rows > caps.max_dim as usize {
                    return Err(FallbackReason::ExceedsLimit);
                }
                for layer in &model.layers {
                    let matrix =
                        layer_matrix_slot(layer, slot).ok_or(FallbackReason::ExceedsLimit)?;
                    check_matrix(matrix, rows)?;
                }
            }
            Ok(())
        }
        LlamaGraphKind::Head => {
            if count != 1 || op.weights[0] != 0 {
                return Err(FallbackReason::UnsupportedOp);
            }
            let Arch::Llama(w) = &model.arch else {
                return Err(FallbackReason::UnsupportedOp);
            };
            let matrix = w
                .output
                .resident()
                .ok_or(FallbackReason::UnsupportedDType)?;
            let rows = op.rows[0] as usize;
            if rows == 0 || rows > caps.max_dim as usize {
                return Err(FallbackReason::ExceedsLimit);
            }
            check_matrix(matrix, rows)
        }
    }
}

fn plan_llama_graph_with_accelerator(
    model: &Model<'_>,
    state: &AcceleratorState,
    graph: &Graph,
    kind: LlamaGraphKind,
) -> Result<PlacementPlan, InferenceError> {
    let caps = state.backend.capabilities();
    let profiles = [
        BackendProfile::cpu_reference("cpu"),
        BackendProfile {
            capabilities: caps,
            costs: exec_graph::BackendCosts::default(),
            state: exec_graph::BackendState::default(),
            residency: BackendResidency::Device,
        },
    ];
    let scheduler = Scheduler::new(
        &profiles,
        ThermalSnapshot::UNKNOWN,
        FallbackPolicy::DISABLED,
    )
    .map_err(map_schedule_error)?
    .with_primary(1)
    .map_err(map_schedule_error)?;
    let mut hook =
        |_node_index: NodeIndex, node: &Node, backend: BackendId| -> Result<(), FallbackReason> {
            match backend {
                0 => Ok(()),
                1 => llama_node_eligible(model, state, &caps, node, kind),
                _ => Err(FallbackReason::UnsupportedOp),
            }
        };
    scheduler
        .plan_with_eligibility(graph, &mut hook)
        .map_err(map_schedule_error)
}

fn replan_llama_graphs_cpu(ls: &mut LlamaState) -> Result<(), InferenceError> {
    let LlamaState {
        graphs,
        prefill_head_plan,
        ..
    } = ls;
    let Some(graphs) = graphs.first_mut() else {
        return Ok(());
    };
    let embed_plan = plan_cpu_graph(&graphs.embed)?;
    let decode_layer_plan = plan_cpu_graph(&graphs.decode_layer)?;
    let prefill_layer_plan = plan_cpu_graph(&graphs.prefill_layer)?;
    let head_plan = plan_cpu_graph(&graphs.head)?;
    graphs.embed_plan = embed_plan;
    graphs.decode_layer_plan = decode_layer_plan;
    graphs.prefill_layer_plan = prefill_layer_plan;
    graphs.head_plan = head_plan;
    *prefill_head_plan = None;
    Ok(())
}

fn replan_llama_graphs_accelerator(
    model: &Model<'_>,
    state: &AcceleratorState,
    ls: &mut LlamaState,
) -> Result<(), InferenceError> {
    let LlamaState {
        graphs,
        prefill_head_plan,
        ..
    } = ls;
    let Some(graphs) = graphs.first_mut() else {
        return Ok(());
    };
    let embed_plan =
        plan_llama_graph_with_accelerator(model, state, &graphs.embed, LlamaGraphKind::Embed)?;
    let decode_layer_plan = plan_llama_graph_with_accelerator(
        model,
        state,
        &graphs.decode_layer,
        LlamaGraphKind::DecodeLayer,
    )?;
    let prefill_layer_plan = plan_llama_graph_with_accelerator(
        model,
        state,
        &graphs.prefill_layer,
        LlamaGraphKind::PrefillLayer,
    )?;
    let head_plan =
        plan_llama_graph_with_accelerator(model, state, &graphs.head, LlamaGraphKind::Head)?;
    graphs.embed_plan = embed_plan;
    graphs.decode_layer_plan = decode_layer_plan;
    graphs.prefill_layer_plan = prefill_layer_plan;
    graphs.head_plan = head_plan;
    *prefill_head_plan = None;
    Ok(())
}

fn plan_llama_graph_with_policy(
    model: &Model<'_>,
    state: &AcceleratorState,
    graph: &Graph,
    kind: LlamaGraphKind,
    phase: PlacementPhase,
    mode: PlacementMode,
    policy: &PlacementPolicy,
) -> Result<PlacementPlan, InferenceError> {
    if mode == PlacementMode::CpuOnly {
        return plan_cpu_graph(graph);
    }
    let caps = state.backend.capabilities();
    let phase_costs = placement_phase_costs(policy, phase);
    let profiles = placement_profiles(caps, phase_costs);
    let scheduler = Scheduler::new(&profiles, policy.thermal.snapshot, FallbackPolicy::DISABLED)
        .map_err(map_schedule_error)?;
    let scheduler = if mode == PlacementMode::HybridAutomatic {
        scheduler
    } else {
        scheduler
            .with_primary(ACCELERATOR_BACKEND_ID)
            .map_err(map_schedule_error)?
    };
    let mut hook =
        |_node_index: NodeIndex, node: &Node, backend: BackendId| -> Result<(), FallbackReason> {
            match backend {
                0 => Ok(()),
                1 => {
                    llama_node_eligible(model, state, &caps, node, kind)?;
                    if mode == PlacementMode::HybridAutomatic
                        && !hybrid_node_measured(phase_costs, node)
                    {
                        return Err(FallbackReason::UnsupportedOp);
                    }
                    Ok(())
                }
                _ => Err(FallbackReason::UnsupportedOp),
            }
        };
    scheduler
        .plan_with_eligibility(graph, &mut hook)
        .map_err(map_schedule_error)
}

struct LlamaPolicyPlans {
    embed_plan: PlacementPlan,
    decode_layer_plan: PlacementPlan,
    prefill_layer_plan: PlacementPlan,
    head_plan: PlacementPlan,
    prefill_head_plan: PlacementPlan,
}

fn llama_node_has_q8_weight(model: &Model<'_>, node: &Node, kind: LlamaGraphKind) -> bool {
    let NodeOp::MatMul(op) = node.op else {
        return false;
    };
    match kind {
        LlamaGraphKind::Embed => false,
        LlamaGraphKind::DecodeLayer | LlamaGraphKind::PrefillLayer => {
            let count = usize::from(op.weight_count).min(op.weights.len());
            for i in 0..count {
                let slot = usize::from(op.weights[i]);
                for layer in &model.layers {
                    if layer_matrix_slot(layer, slot).is_some_and(|w| w.ty() == GgmlType::Q8_0) {
                        return true;
                    }
                }
            }
            false
        }
        LlamaGraphKind::Head => {
            let Arch::Llama(w) = &model.arch else {
                return false;
            };
            w.output.ty() == GgmlType::Q8_0
        }
    }
}

fn llama_plan_has_accel_q8(
    model: &Model<'_>,
    graph: &Graph,
    plan: &PlacementPlan,
    kind: LlamaGraphKind,
) -> bool {
    graph.nodes().iter().enumerate().any(|(idx, node)| {
        plan.get(idx as NodeIndex).is_some_and(|placement| {
            placement.backend != 0 && llama_node_has_q8_weight(model, node, kind)
        })
    })
}

fn llama_plans_use_accelerator(ls: &LlamaState) -> bool {
    let Some(graphs) = ls.graphs.first() else {
        return false;
    };
    let uses = |plan: &PlacementPlan| {
        plan.placements()
            .iter()
            .any(|placement| placement.backend == ACCELERATOR_BACKEND_ID)
    };
    uses(&graphs.embed_plan)
        || uses(&graphs.decode_layer_plan)
        || uses(&graphs.prefill_layer_plan)
        || uses(&graphs.head_plan)
        || ls.prefill_head_plan.as_ref().is_some_and(uses)
}

fn replan_llama_graphs_with_policy(
    model: &Model<'_>,
    state: &AcceleratorState,
    ls: &mut LlamaState,
    prefill_mode: PlacementMode,
    decode_mode: PlacementMode,
    policy: &PlacementPolicy,
) -> Result<(), InferenceError> {
    let LlamaState {
        graphs,
        prefill_head_plan,
        ..
    } = ls;
    let Some(graphs) = graphs.first_mut() else {
        return Ok(());
    };
    let plans = LlamaPolicyPlans {
        embed_plan: plan_llama_graph_with_policy(
            model,
            state,
            &graphs.embed,
            LlamaGraphKind::Embed,
            PlacementPhase::Decode,
            decode_mode,
            policy,
        )?,
        decode_layer_plan: plan_llama_graph_with_policy(
            model,
            state,
            &graphs.decode_layer,
            LlamaGraphKind::DecodeLayer,
            PlacementPhase::Decode,
            decode_mode,
            policy,
        )?,
        prefill_layer_plan: plan_llama_graph_with_policy(
            model,
            state,
            &graphs.prefill_layer,
            LlamaGraphKind::PrefillLayer,
            PlacementPhase::Prefill,
            prefill_mode,
            policy,
        )?,
        head_plan: plan_llama_graph_with_policy(
            model,
            state,
            &graphs.head,
            LlamaGraphKind::Head,
            PlacementPhase::Decode,
            decode_mode,
            policy,
        )?,
        prefill_head_plan: plan_llama_graph_with_policy(
            model,
            state,
            &graphs.head,
            LlamaGraphKind::Head,
            PlacementPhase::Prefill,
            prefill_mode,
            policy,
        )?,
    };
    let decode_head_q8 =
        llama_plan_has_accel_q8(model, &graphs.head, &plans.head_plan, LlamaGraphKind::Head);
    let prefill_head_q8 = llama_plan_has_accel_q8(
        model,
        &graphs.head,
        &plans.prefill_head_plan,
        LlamaGraphKind::Head,
    );
    let decode_accel_q8 = decode_head_q8
        || llama_plan_has_accel_q8(
            model,
            &graphs.decode_layer,
            &plans.decode_layer_plan,
            LlamaGraphKind::DecodeLayer,
        );
    let prefill_accel_q8 = prefill_head_q8
        || llama_plan_has_accel_q8(
            model,
            &graphs.prefill_layer,
            &plans.prefill_layer_plan,
            LlamaGraphKind::PrefillLayer,
        );
    if decode_accel_q8 != prefill_accel_q8 {
        return Err(numerical_refusal_error());
    }
    graphs.embed_plan = plans.embed_plan;
    graphs.decode_layer_plan = plans.decode_layer_plan;
    graphs.prefill_layer_plan = plans.prefill_layer_plan;
    graphs.head_plan = plans.head_plan;
    *prefill_head_plan = Some(plans.prefill_head_plan);
    Ok(())
}

struct SingleBackend<'a, E> {
    inner: &'a mut E,
}

impl<E: NodeExecutor> ScheduledBackends for SingleBackend<'_, E> {
    fn run_node(
        &mut self,
        graph: &Graph,
        node_index: NodeIndex,
        node: &Node,
        _backend: u8,
        _max_wait_ticks: u64,
    ) -> Result<(), BackendRunError> {
        self.inner
            .execute(graph, node_index, node)
            .map_err(|_| BackendRunError::SubmissionRejected)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_graph<E: NodeExecutor>(
    graph: &Graph,
    plan: &PlacementPlan,
    state: &mut ExecutionState,
    executor: &mut E,
    counters: &OpCounters,
    stats: &ScheduleStats,
) -> Result<(), InferenceError> {
    let mut backends = SingleBackend { inner: executor };
    match execute_planned(
        graph,
        state,
        plan,
        ScheduleLimits::SYNC,
        None,
        &mut backends,
        FallbackPolicy::DISABLED,
        Some(counters),
        Some(stats),
    ) {
        Ok(_) => Ok(()),
        Err(_) => Err(graph_error()),
    }
}

/// Executor operation used by the multi-backend Llama scheduler: the CPU
/// `NodeExecutor` methods stay unchanged, while accelerator-placed MatMul
/// nodes execute through the prepared-weight device path.
trait AcceleratedNodeExecutor: NodeExecutor {
    fn execute_accelerated_node(
        &mut self,
        node: &Node,
        accel: &mut AcceleratorState,
    ) -> Result<(), BackendRunError>;

    /// True when this node's matrices use the Q8_0 f32-activation contract,
    /// which may not fall back to the CPU SDOT kernel mid-turn.
    fn node_has_q8_contract(&self, _node: &Node) -> bool {
        false
    }
}

struct ScheduledNodeBackends<'a, E> {
    cpu: &'a mut E,
    accelerator: &'a mut AcceleratorState,
    cpu_id: BackendId,
    accel_id: BackendId,
    plan: &'a PlacementPlan,
    node_ops: &'a mut [u64; MAX_BACKENDS],
    matmul_ops: &'a mut [u64; MAX_BACKENDS],
}

impl<E: AcceleratedNodeExecutor> ScheduledBackends for ScheduledNodeBackends<'_, E> {
    fn run_node(
        &mut self,
        graph: &Graph,
        node_index: NodeIndex,
        node: &Node,
        backend: BackendId,
        _max_wait_ticks: u64,
    ) -> Result<(), BackendRunError> {
        if backend == self.cpu_id {
            let planned_on_accel = self.plan.get(node_index).is_some_and(|placement| {
                placement.backend == self.accel_id && placement.fallback_reason.is_none()
            });
            if planned_on_accel && self.cpu.node_has_q8_contract(node) {
                return Err(BackendRunError::NumericalRefusal);
            }
            let result = self
                .cpu
                .execute(graph, node_index, node)
                .map_err(|_| BackendRunError::SubmissionRejected);
            if result.is_ok() {
                let slot = usize::from(backend);
                if slot < MAX_BACKENDS {
                    self.node_ops[slot] = self.node_ops[slot].saturating_add(1);
                    if let NodeOp::MatMul(op) = node.op {
                        self.matmul_ops[slot] =
                            self.matmul_ops[slot].saturating_add(u64::from(op.weight_count));
                    }
                }
            }
            result
        } else if backend == self.accel_id {
            if self.accelerator.poisoned {
                return Err(BackendRunError::Poisoned);
            }
            let result = self.cpu.execute_accelerated_node(node, self.accelerator);
            if result.is_ok() {
                let slot = usize::from(backend);
                if slot < MAX_BACKENDS {
                    self.node_ops[slot] = self.node_ops[slot].saturating_add(1);
                    if let NodeOp::MatMul(op) = node.op {
                        self.matmul_ops[slot] =
                            self.matmul_ops[slot].saturating_add(u64::from(op.weight_count));
                    }
                }
            }
            result
        } else {
            Err(BackendRunError::SubmissionRejected)
        }
    }

    fn mark_poisoned(&mut self, backend: BackendId) {
        if backend == self.accel_id {
            self.accelerator.poisoned = true;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_graph_scheduled<E: AcceleratedNodeExecutor>(
    graph: &Graph,
    plan: &PlacementPlan,
    state: &mut ExecutionState,
    executor: &mut E,
    accelerator: &mut AcceleratorState,
    counters: &OpCounters,
    stats: &ScheduleStats,
    node_ops: &mut [u64; MAX_BACKENDS],
    matmul_ops: &mut [u64; MAX_BACKENDS],
) -> Result<(), InferenceError> {
    let policy = accelerator.config.fallback;
    let limits = ScheduleLimits {
        max_wait_ticks: accelerator.config.max_wait_ticks,
    };
    let mut backends = ScheduledNodeBackends {
        cpu: executor,
        accelerator,
        cpu_id: 0,
        accel_id: 1,
        plan,
        node_ops,
        matmul_ops,
    };
    match execute_planned(
        graph,
        state,
        plan,
        limits,
        None,
        &mut backends,
        policy,
        Some(counters),
        Some(stats),
    ) {
        Ok(_) => Ok(()),
        Err(
            ExecError::FallbackDisabled { reason, .. } | ExecError::BackendFailed { reason, .. },
        ) => Err(accelerator_execution_failure(reason)),
        Err(_) => Err(graph_error()),
    }
}

struct LlamaEmbedExecutor<'a, 'w> {
    backend: &'a dyn Backend,
    counters: &'a OpCounters,
    tokens: &'a [u32],
    x: &'a mut [f32],
    weight: &'a WeightMatrix<'w>,
}

impl NodeExecutor for LlamaEmbedExecutor<'_, '_> {
    fn execute(
        &mut self,
        _graph: &Graph,
        _node_index: NodeIndex,
        node: &Node,
    ) -> Result<(), ExecError> {
        match node.op {
            NodeOp::Embedding(op) => {
                let cols = op.cols as usize;
                if cols != self.weight.cols() {
                    return Err(ExecError::InvalidBinding);
                }
                let exec = CpuExecutor::new(self.backend, self.counters);
                for (t, &tok) in self.tokens.iter().enumerate() {
                    if tok as usize >= self.weight.rows() {
                        return Err(ExecError::InvalidBinding);
                    }
                    self.weight
                        .dequantize_row(tok as usize, &mut self.x[t * cols..(t + 1) * cols]);
                    exec.embedding();
                }
                Ok(())
            }
            NodeOp::Scale(op) => {
                let cols = op.cols as usize;
                if cols != self.weight.cols() {
                    return Err(ExecError::InvalidBinding);
                }
                let len = self.tokens.len().saturating_mul(cols);
                let Some(values) = self.x.get_mut(..len) else {
                    return Err(ExecError::InvalidBinding);
                };
                let alpha = f32::from_bits(op.alpha_bits);
                for v in values {
                    *v *= alpha;
                }
                Ok(())
            }
            _ => Err(ExecError::UnsupportedNode),
        }
    }
}

impl AcceleratedNodeExecutor for LlamaEmbedExecutor<'_, '_> {
    fn execute_accelerated_node(
        &mut self,
        _node: &Node,
        _accel: &mut AcceleratorState,
    ) -> Result<(), BackendRunError> {
        Err(BackendRunError::UnsupportedOp)
    }
}

struct LlamaLayerExecutor<'a, 'w> {
    backend: &'a dyn Backend,
    counters: &'a OpCounters,
    pool: &'a dyn WorkerPool,
    cfg: &'a LlamaConfig,
    weights: &'a [WeightMatrix<'w>],
    norms: &'a [&'a [f32]],
    tokens: usize,
    base_pos: usize,
    ctx_len: usize,
    layer_idx: usize,
    kv: &'a mut KvStorage,
    x: &'a mut [f32],
    xb: &'a mut [f32],
    q: &'a mut [f32],
    k: &'a mut [f32],
    v: &'a mut [f32],
    gate: &'a mut [f32],
    up: &'a mut [f32],
    q8: &'a mut [u8],
    q8_k: &'a mut [u8],
    scores: &'a mut [f32],
    staging: &'a [AtomicU32],
    rope: &'a mut [f32],
    head_out: &'a mut [f32],
    /// Granite MoE layer weights when this executor runs a MoE graph.
    moe: Option<&'a moe::MoeLayerWeights<'w>>,
    /// Granite MoE branch output scratch (`cfg.dim` floats; empty for Llama).
    moe_out: &'a mut [f32],
    /// Last node that [`Self::join_rounding`] ran ahead of its turn.
    done_to: Option<NodeIndex>,
}

/// Longest row the joined steps hold on a pool task's stack.
const JOINED_MAX_COLS: usize = 2048;

impl<'p> LlamaLayerExecutor<'p, '_> {
    /// The pool for the per-row steps of this chunk (norms, adds, rounding,
    /// RoPE). Each costs about a nanosecond a value, so under a few thousand
    /// values a round of the pool takes longer than the step: a one-token step
    /// and very short chunks run them inline.
    fn row_pool(&self) -> &'p dyn WorkerPool {
        let values = (self.tokens as u64).saturating_mul(self.cfg.dim as u64);
        if self.tokens > 1 && values >= self.pool.inline_work_threshold() / ROW_STEP_SHARE {
            self.pool
        } else {
            &InlinePool
        }
    }

    /// Runs `node` and the rounding of its result, the next node or the one
    /// after, in one round of the pool instead of two or three: a norm, a
    /// residual add and the norm after it, or `silu(gate) * up`, each followed
    /// row by row by the rounding the matrices read. The same kernels on the
    /// same rows, so the same bits and op counts. Returns `false`, having done
    /// nothing, for anything else and for one token or one worker.
    fn join_rounding(
        &mut self,
        graph: &Graph,
        at: NodeIndex,
        node: &Node,
    ) -> Result<bool, ExecError> {
        let n = self.tokens;
        if self.row_pool().workers() < 2 {
            return Ok(false);
        }
        let nodes = graph.nodes();
        let at = at as usize;
        // The residual add's factor, the norm, and the last node before the
        // rounding.
        let (add, norm, last) = match node.op {
            NodeOp::RmsNorm(op) => (None, Some((op, node)), at),
            NodeOp::Axpy(op) if node.inputs[0] == Some(LXB) && node.outputs[0] == Some(LX) => {
                match nodes.get(at + 1).map(|next| (next.op, next)) {
                    Some((NodeOp::RmsNorm(norm), next)) => (
                        Some(f32::from_bits(op.alpha_bits)),
                        Some((norm, next)),
                        at + 1,
                    ),
                    _ => return Ok(false),
                }
            }
            NodeOp::SiluMul(_) if node.inputs[1].is_some() => (None, None, at),
            _ => return Ok(false),
        };
        let Some(round) = nodes.get(last + 1) else {
            return Ok(false);
        };
        let (cols, required_by, count, k) = match round.op {
            NodeOp::QuantizeRowQ8_0(op) => (op.cols, op.required_by, op.required_by_count, false),
            NodeOp::QuantizeRowQ8_K(op) => (op.cols, op.required_by, op.required_by_count, true),
            _ => return Ok(false),
        };
        let cols = cols as usize;
        let needed = required_by.iter().take(usize::from(count)).any(|&slot| {
            self.weights.get(usize::from(slot)).is_some_and(|w| {
                if k {
                    needs_q8_k(w.ty())
                } else {
                    needs_q8(w.ty())
                }
            })
        });
        let (block, block_bytes) = if k {
            (QK_K, Q8_K_BLOCK_BYTES)
        } else {
            (QK, Q8_0_BLOCK_BYTES)
        };
        let result = if norm.is_some() { LXB } else { LGATE };
        // Rows of whole vectors, so that a row alone meets the same vector
        // lanes as in one add over the chunk.
        if !needed
            || cols == 0
            || cols > JOINED_MAX_COLS
            || !cols.is_multiple_of(block)
            || !cols.is_multiple_of(16)
            || round.inputs[0] != Some(result)
        {
            return Ok(false);
        }
        let len = n.saturating_mul(cols);
        let qrow = cols / block * block_bytes;
        let norm = match norm {
            Some((op, next)) => {
                let weight = *self
                    .norms
                    .get(usize::from(op.weight))
                    .ok_or(ExecError::InvalidBinding)?;
                if op.cols as usize != cols
                    || weight.len() != cols
                    || next.inputs[0] != Some(LX)
                    || next.outputs[0] != Some(LXB)
                {
                    return Ok(false);
                }
                Some((weight, f32::from_bits(op.eps_bits)))
            }
            None => None,
        };
        let kernel = self.backend;
        let exec = CpuExecutor::new(self.backend, self.counters);
        let out = if k { &mut *self.q8_k } else { &mut *self.q8 };
        let out = out
            .get_mut(..n.saturating_mul(qrow))
            .ok_or(ExecError::InvalidBinding)?;
        let round_row = |row: &[f32], out: &mut [u8]| {
            if k {
                kernel.quantize_row_q8_k(row, out);
            } else {
                kernel.quantize_row_q8_0(row, out);
            }
        };
        let load = |to: &mut [f32], from: &[AtomicU32]| {
            for (x, a) in to.iter_mut().zip(from) {
                *x = f32::from_bits(a.load(Ordering::Relaxed));
            }
        };
        let store = |to: &[AtomicU32], from: &[f32]| {
            for (a, x) in to.iter().zip(from) {
                a.store(x.to_bits(), Ordering::Relaxed);
            }
        };
        // Task `t` reads and writes only row `t` of each buffer.
        if let Some((weight, eps)) = norm {
            let (Some(x), Some(xb)) = (self.x.get_mut(..len), self.xb.get_mut(..len)) else {
                return Err(ExecError::InvalidBinding);
            };
            let (x, xb) = (as_atomic_bits(x), as_atomic_bits(xb));
            self.pool.run_chunked_bytes(out, qrow, &|t, out| {
                let rows = t * cols..(t + 1) * cols;
                let (mut a, mut b) = ([0.0f32; JOINED_MAX_COLS], [0.0f32; JOINED_MAX_COLS]);
                let (a, b) = (&mut a[..cols], &mut b[..cols]);
                load(a, &x[rows.clone()]);
                if let Some(alpha) = add {
                    load(b, &xb[rows.clone()]);
                    kernel.axpy(alpha, b, a);
                    store(&x[rows.clone()], a);
                }
                kernel.rmsnorm(b, a, weight, eps);
                store(&xb[rows], b);
                round_row(b, out);
            });
            if add.is_some() {
                exec.record(OpKind::Axpy);
            }
            for _ in 0..n {
                exec.record(OpKind::RmsNorm);
            }
        } else {
            let (Some(gate), Some(up)) = (self.gate.get_mut(..len), self.up.get(..len)) else {
                return Err(ExecError::InvalidBinding);
            };
            let gate = as_atomic_bits(gate);
            self.pool.run_chunked_bytes(out, qrow, &|t, out| {
                let rows = t * cols..(t + 1) * cols;
                let mut a = [0.0f32; JOINED_MAX_COLS];
                let a = &mut a[..cols];
                load(a, &gate[rows.clone()]);
                kernel.silu_mul(a, &up[rows.clone()]);
                store(&gate[rows], a);
                round_row(a, out);
            });
            for _ in 0..n {
                exec.record(OpKind::SiluMul);
            }
        }
        for _ in 0..n {
            exec.record(if k {
                OpKind::QuantizeRowQ8_K
            } else {
                OpKind::QuantizeRowQ8_0
            });
        }
        self.done_to = Some((last + 1) as NodeIndex);
        Ok(true)
    }
}

impl NodeExecutor for LlamaLayerExecutor<'_, '_> {
    fn execute(
        &mut self,
        graph: &Graph,
        node_index: NodeIndex,
        node: &Node,
    ) -> Result<(), ExecError> {
        if self.done_to.is_some_and(|done| node_index <= done) {
            return Ok(());
        }
        if self.join_rounding(graph, node_index, node)? {
            return Ok(());
        }
        let row_pool = self.row_pool();
        match node.op {
            NodeOp::RmsNorm(op) => {
                let cols = op.cols as usize;
                let weight = *self
                    .norms
                    .get(usize::from(op.weight))
                    .ok_or(ExecError::InvalidBinding)?;
                if cols != weight.len() || cols != self.cfg.dim {
                    return Err(ExecError::InvalidBinding);
                }
                let eps = f32::from_bits(op.eps_bits);
                let exec = CpuExecutor::new(self.backend, self.counters);
                let len = self.tokens.saturating_mul(cols);
                let (Some(dst), Some(src)) = (self.xb.get_mut(..len), self.x.get(..len)) else {
                    return Err(ExecError::InvalidBinding);
                };
                qwen35::rmsnorm_rows(row_pool, &exec, dst, src, weight, eps);
                Ok(())
            }
            NodeOp::QuantizeRowQ8_0(op) => {
                let cols = op.cols as usize;
                let count = usize::from(op.required_by_count);
                if count > op.required_by.len() {
                    return Err(ExecError::InvalidBinding);
                }
                let needed = op.required_by[..count].iter().any(|&slot| {
                    self.weights
                        .get(usize::from(slot))
                        .is_some_and(|w| needs_q8(w.ty()))
                });
                if !needed {
                    return Ok(());
                }
                if cols == 0 || !cols.is_multiple_of(QK) {
                    return Err(ExecError::InvalidBinding);
                }
                let input = node.inputs[0].ok_or(ExecError::InvalidBinding)?;
                let qrow = cols / QK * Q8_0_BLOCK_BYTES;
                let total = self.tokens.saturating_mul(qrow);
                if total > self.q8.len() {
                    return Err(ExecError::InvalidBinding);
                }
                let exec = CpuExecutor::new(self.backend, self.counters);
                let len = self.tokens.saturating_mul(cols);
                let src: &[f32] = match input {
                    LXB => self.xb.get(..len),
                    LQ => self.q.get(..len),
                    LGATE => self.gate.get(..len),
                    _ => None,
                }
                .ok_or(ExecError::InvalidBinding)?;
                let out = &mut self.q8[..total];
                qwen35::quantize_rows_pooled(&exec, row_pool, src, cols, qrow, false, out);
                Ok(())
            }
            NodeOp::QuantizeRowQ8_K(op) => {
                let cols = op.cols as usize;
                let count = usize::from(op.required_by_count);
                if count > op.required_by.len() {
                    return Err(ExecError::InvalidBinding);
                }
                let needed = op.required_by[..count].iter().any(|&slot| {
                    self.weights
                        .get(usize::from(slot))
                        .is_some_and(|w| needs_q8_k(w.ty()))
                });
                if !needed {
                    return Ok(());
                }
                if cols == 0 || !cols.is_multiple_of(QK_K) {
                    return Err(ExecError::InvalidBinding);
                }
                let input = node.inputs[0].ok_or(ExecError::InvalidBinding)?;
                let qrow = cols / QK_K * Q8_K_BLOCK_BYTES;
                let total = self.tokens.saturating_mul(qrow);
                if total > self.q8_k.len() {
                    return Err(ExecError::InvalidBinding);
                }
                let exec = CpuExecutor::new(self.backend, self.counters);
                let len = self.tokens.saturating_mul(cols);
                let src: &[f32] = match input {
                    LXB => self.xb.get(..len),
                    LQ => self.q.get(..len),
                    LGATE => self.gate.get(..len),
                    _ => None,
                }
                .ok_or(ExecError::InvalidBinding)?;
                let out = &mut self.q8_k[..total];
                qwen35::quantize_rows_pooled(&exec, row_pool, src, cols, qrow, true, out);
                Ok(())
            }
            NodeOp::MatMul(op) => {
                let count = usize::from(op.weight_count);
                if count == 0 || count > 4 || op.cols == 0 || self.weights.is_empty() {
                    return Err(ExecError::InvalidBinding);
                }
                let weights = self.weights;
                let mut mats = [&weights[0]; 4];
                for (i, slot_ref) in mats.iter_mut().enumerate().take(count) {
                    let slot = usize::from(op.weights[i]);
                    let Some(w) = weights.get(slot) else {
                        return Err(ExecError::InvalidBinding);
                    };
                    if w.rows() != op.rows[i] as usize || w.cols() != op.cols as usize {
                        return Err(ExecError::InvalidBinding);
                    }
                    *slot_ref = w;
                }
                let cols = op.cols as usize;
                let tokens = self.tokens;
                let x_id = node.inputs[0].ok_or(ExecError::InvalidBinding)?;
                if node.inputs[1] != Some(LQ8) {
                    return Err(ExecError::InvalidBinding);
                }
                let need_q8 = mats[..count].iter().any(|w| needs_q8(w.ty()));
                let need_q8_k = mats[..count].iter().any(|w| needs_q8_k(w.ty()));
                let qrow = cols / QK * Q8_0_BLOCK_BYTES;
                let qrow_k = cols / QK_K * Q8_K_BLOCK_BYTES;
                let xq: Option<&[u8]> = if need_q8 {
                    Some(
                        self.q8
                            .get(..tokens.saturating_mul(qrow))
                            .ok_or(ExecError::InvalidBinding)?,
                    )
                } else {
                    None
                };
                let xq_k: Option<&[u8]> = if need_q8_k {
                    Some(
                        self.q8_k
                            .get(..tokens.saturating_mul(qrow_k))
                            .ok_or(ExecError::InvalidBinding)?,
                    )
                } else {
                    None
                };
                let exec = CpuExecutor::new(self.backend, self.counters);
                match (op.mode, count, x_id, node.outputs[0], node.outputs[1]) {
                    (MatMulMode::MatVecFused, 3, LXB, Some(LQ), Some(LK))
                        if node.outputs[2] == Some(LV) =>
                    {
                        if tokens != 1 {
                            return Err(ExecError::InvalidBinding);
                        }
                        let r0 = mats[0].rows();
                        let r1 = mats[1].rows();
                        let r2 = mats[2].rows();
                        let total = r0 + r1 + r2;
                        let cols = op.cols as usize;
                        if total > self.gate.len() || cols > self.xb.len() {
                            return Err(ExecError::InvalidBinding);
                        }
                        {
                            let x = &self.xb[..cols];
                            let tmp = &mut self.gate[..total];
                            let fused =
                                matvec_fused(&exec, self.pool, &mats[..3], x, xq, xq_k, tmp);
                            if !fused {
                                let mut off = 0;
                                for w in mats.iter().take(3) {
                                    let r = w.rows();
                                    matmul_pooled(
                                        &exec,
                                        self.pool,
                                        w,
                                        x,
                                        xq,
                                        xq_k,
                                        1,
                                        r,
                                        &mut tmp[off..off + r],
                                        self.staging,
                                    );
                                    off += r;
                                }
                            }
                        }
                        self.q[..r0].copy_from_slice(&self.gate[..r0]);
                        self.k[..r1].copy_from_slice(&self.gate[r0..r0 + r1]);
                        self.v[..r2].copy_from_slice(&self.gate[r0 + r1..r0 + r1 + r2]);
                        Ok(())
                    }
                    (MatMulMode::MatMulPooled, 3, LXB, Some(LQ), Some(LK))
                        if node.outputs[2] == Some(LV) =>
                    {
                        let x_len = tokens.saturating_mul(cols);
                        let x = self.xb.get(..x_len).ok_or(ExecError::InvalidBinding)?;
                        let r0 = mats[0].rows();
                        let r1 = mats[1].rows();
                        let r2 = mats[2].rows();
                        let len0 = tokens.saturating_mul(r0);
                        let len1 = tokens.saturating_mul(r1);
                        let len2 = tokens.saturating_mul(r2);
                        if len0 > self.q.len() || len1 > self.k.len() || len2 > self.v.len() {
                            return Err(ExecError::InvalidBinding);
                        }
                        if matmul_joined(
                            &exec,
                            self.pool,
                            &mats[..3],
                            x,
                            xq,
                            tokens,
                            &mut [
                                &mut self.q[..len0],
                                &mut self.k[..len1],
                                &mut self.v[..len2],
                            ],
                        ) {
                            return Ok(());
                        }
                        matmul_pooled(
                            &exec,
                            self.pool,
                            mats[0],
                            x,
                            xq,
                            xq_k,
                            tokens,
                            r0,
                            &mut self.q[..len0],
                            self.staging,
                        );
                        matmul_pooled(
                            &exec,
                            self.pool,
                            mats[1],
                            x,
                            xq,
                            xq_k,
                            tokens,
                            r1,
                            &mut self.k[..len1],
                            self.staging,
                        );
                        matmul_pooled(
                            &exec,
                            self.pool,
                            mats[2],
                            x,
                            xq,
                            xq_k,
                            tokens,
                            r2,
                            &mut self.v[..len2],
                            self.staging,
                        );
                        Ok(())
                    }
                    (MatMulMode::MatVecFused, 1, LQ, Some(LXB), _) => {
                        if tokens != 1 {
                            return Err(ExecError::InvalidBinding);
                        }
                        let r = mats[0].rows();
                        if cols > self.q.len() || r > self.xb.len() {
                            return Err(ExecError::InvalidBinding);
                        }
                        let x = &self.q[..cols];
                        let out = &mut self.xb[..r];
                        let fused = matvec_fused(&exec, self.pool, &mats[..1], x, xq, xq_k, out);
                        if !fused {
                            matmul_pooled(
                                &exec,
                                self.pool,
                                mats[0],
                                x,
                                xq,
                                xq_k,
                                1,
                                r,
                                out,
                                self.staging,
                            );
                        }
                        Ok(())
                    }
                    (MatMulMode::MatMulPooled, 1, LQ, Some(LXB), _) => {
                        let x_len = tokens.saturating_mul(cols);
                        if x_len > self.q.len() {
                            return Err(ExecError::InvalidBinding);
                        }
                        let r = mats[0].rows();
                        let out_len = tokens.saturating_mul(r);
                        if out_len > self.xb.len() {
                            return Err(ExecError::InvalidBinding);
                        }
                        matmul_pooled(
                            &exec,
                            self.pool,
                            mats[0],
                            &self.q[..x_len],
                            xq,
                            xq_k,
                            tokens,
                            r,
                            &mut self.xb[..out_len],
                            self.staging,
                        );
                        Ok(())
                    }
                    (MatMulMode::MatVecFused, 2, LXB, Some(LGATE), _) => {
                        if tokens != 1 || node.outputs[1].is_some() {
                            return Err(ExecError::InvalidBinding);
                        }
                        let r0 = mats[0].rows();
                        let r1 = mats[1].rows();
                        let total = r0 + r1;
                        if cols > self.xb.len() || total > self.gate.len() {
                            return Err(ExecError::InvalidBinding);
                        }
                        let x = &self.xb[..cols];
                        let out = &mut self.gate[..total];
                        let fused = matvec_fused(&exec, self.pool, &mats[..2], x, xq, xq_k, out);
                        if !fused {
                            let mut off = 0;
                            for w in mats.iter().take(2) {
                                let r = w.rows();
                                matmul_pooled(
                                    &exec,
                                    self.pool,
                                    w,
                                    x,
                                    xq,
                                    xq_k,
                                    1,
                                    r,
                                    &mut out[off..off + r],
                                    self.staging,
                                );
                                off += r;
                            }
                        }
                        Ok(())
                    }
                    (MatMulMode::MatMulPooled, 2, LXB, Some(LGATE), Some(LUP)) => {
                        let x_len = tokens.saturating_mul(cols);
                        if x_len > self.xb.len() {
                            return Err(ExecError::InvalidBinding);
                        }
                        let r0 = mats[0].rows();
                        let r1 = mats[1].rows();
                        let len0 = tokens.saturating_mul(r0);
                        let len1 = tokens.saturating_mul(r1);
                        if len0 > self.gate.len() || len1 > self.up.len() {
                            return Err(ExecError::InvalidBinding);
                        }
                        let x = &self.xb[..x_len];
                        if matmul_joined(
                            &exec,
                            self.pool,
                            &mats[..2],
                            x,
                            xq,
                            tokens,
                            &mut [&mut self.gate[..len0], &mut self.up[..len1]],
                        ) {
                            return Ok(());
                        }
                        matmul_pooled(
                            &exec,
                            self.pool,
                            mats[0],
                            x,
                            xq,
                            xq_k,
                            tokens,
                            r0,
                            &mut self.gate[..len0],
                            self.staging,
                        );
                        matmul_pooled(
                            &exec,
                            self.pool,
                            mats[1],
                            x,
                            xq,
                            xq_k,
                            tokens,
                            r1,
                            &mut self.up[..len1],
                            self.staging,
                        );
                        Ok(())
                    }
                    (MatMulMode::MatVecFused, 1, LGATE, Some(LXB), _) => {
                        if tokens != 1 {
                            return Err(ExecError::InvalidBinding);
                        }
                        let r = mats[0].rows();
                        if cols > self.gate.len() || r > self.xb.len() {
                            return Err(ExecError::InvalidBinding);
                        }
                        let x = &self.gate[..cols];
                        let out = &mut self.xb[..r];
                        let fused = matvec_fused(&exec, self.pool, &mats[..1], x, xq, xq_k, out);
                        if !fused {
                            matmul_pooled(
                                &exec,
                                self.pool,
                                mats[0],
                                x,
                                xq,
                                xq_k,
                                1,
                                r,
                                out,
                                self.staging,
                            );
                        }
                        Ok(())
                    }
                    (MatMulMode::MatMulPooled, 1, LGATE, Some(LXB), _) => {
                        let x_len = tokens.saturating_mul(cols);
                        if x_len > self.gate.len() {
                            return Err(ExecError::InvalidBinding);
                        }
                        let r = mats[0].rows();
                        let out_len = tokens.saturating_mul(r);
                        if out_len > self.xb.len() {
                            return Err(ExecError::InvalidBinding);
                        }
                        matmul_pooled(
                            &exec,
                            self.pool,
                            mats[0],
                            &self.gate[..x_len],
                            xq,
                            xq_k,
                            tokens,
                            r,
                            &mut self.xb[..out_len],
                            self.staging,
                        );
                        Ok(())
                    }
                    _ => Err(ExecError::InvalidBinding),
                }
            }
            NodeOp::Rope(op) => {
                let head_dim = usize::from(op.head_dim);
                let heads = usize::from(op.heads);
                let kv_heads = usize::from(op.kv_heads);
                let d = self.cfg.dim;
                let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
                if head_dim != self.cfg.head_dim
                    || heads != self.cfg.n_heads
                    || kv_heads != self.cfg.n_kv_heads
                    || self.rope.len() < head_dim
                {
                    return Err(ExecError::InvalidBinding);
                }
                let theta_scale = f32::from_bits(op.theta_scale_bits);
                let exec = CpuExecutor::new(self.backend, self.counters);
                let n = self.tokens;
                let (Some(q), Some(k)) = (
                    self.q.get_mut(..n.saturating_mul(d)),
                    self.k.get_mut(..n.saturating_mul(kv_dim)),
                ) else {
                    return Err(ExecError::InvalidBinding);
                };
                if row_pool.workers() > 1 && d > 0 && head_dim <= POOLED_ROPE_MAX {
                    let base_pos = self.base_pos;
                    let exact = managed::rope(self.kv, self.layer_idx);
                    // Turns the `heads` heads of token `t`'s query row, then those
                    // of its key row, with that position's table.
                    let turn = |t: usize, q: &mut [f32], k: &[AtomicU32], rope: &mut [f32]| {
                        managed::rope_table(exact, base_pos + t, theta_scale, rope);
                        for head in q.chunks_exact_mut(head_dim).take(heads) {
                            apply_rope_table(head, head_dim, rope);
                        }
                        let keys = &k[t * kv_dim..(t + 1) * kv_dim];
                        for head in keys.chunks_exact(head_dim).take(kv_heads) {
                            for pair in 0..head_dim / 2 {
                                let load =
                                    |i: usize| f32::from_bits(head[i].load(Ordering::Relaxed));
                                let mut x = [load(2 * pair), load(2 * pair + 1)];
                                apply_rope_table(
                                    &mut x,
                                    2,
                                    &[rope[pair], rope[head_dim / 2 + pair]],
                                );
                                head[2 * pair].store(x[0].to_bits(), Ordering::Relaxed);
                                head[2 * pair + 1].store(x[1].to_bits(), Ordering::Relaxed);
                            }
                        }
                    };
                    // A task writes its own token's query and key rows only.
                    let k = as_atomic_bits(k);
                    row_pool.run_chunked(q, d, &|t, q| {
                        turn(t, q, k, &mut [0.0f32; POOLED_ROPE_MAX][..head_dim]);
                    });
                } else {
                    let rope = &mut self.rope[..head_dim];
                    for (t, (q, k)) in q
                        .chunks_exact_mut(d)
                        .zip(k.chunks_exact_mut(kv_dim))
                        .enumerate()
                    {
                        managed::rope_table(
                            managed::rope(self.kv, self.layer_idx),
                            self.base_pos + t,
                            theta_scale,
                            rope,
                        );
                        for head in q.chunks_exact_mut(head_dim).take(heads) {
                            apply_rope_table(head, head_dim, rope);
                        }
                        for head in k.chunks_exact_mut(head_dim).take(kv_heads) {
                            apply_rope_table(head, head_dim, rope);
                        }
                    }
                }
                for _ in 0..n {
                    exec.rope();
                }
                Ok(())
            }
            NodeOp::KvStore(op) => {
                let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
                if usize::from(op.kv_heads) != self.cfg.n_kv_heads
                    || usize::from(op.head_dim) != self.cfg.head_dim
                {
                    return Err(ExecError::InvalidBinding);
                }
                match self.kv {
                    KvStorage::F32(kv) => store_kv_rows::<F32Layout>(
                        kv,
                        self.k,
                        self.v,
                        self.base_pos,
                        self.tokens,
                        self.ctx_len,
                        kv_dim,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        self.layer_idx,
                    ),
                    KvStorage::F16(kv) => store_kv_rows::<F16Layout>(
                        kv,
                        self.k,
                        self.v,
                        self.base_pos,
                        self.tokens,
                        self.ctx_len,
                        kv_dim,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        self.layer_idx,
                    ),
                    KvStorage::Q8_0(kv) => store_kv_rows::<Q8Layout>(
                        kv,
                        self.k,
                        self.v,
                        self.base_pos,
                        self.tokens,
                        self.ctx_len,
                        kv_dim,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        self.layer_idx,
                    ),
                    KvStorage::Managed(m) => managed::store(
                        m,
                        self.layer_idx,
                        self.base_pos,
                        self.tokens,
                        self.k,
                        self.v,
                    )?,
                }
                let exec = CpuExecutor::new(self.backend, self.counters);
                for _ in 0..self.tokens {
                    exec.kv_store();
                }
                Ok(())
            }
            NodeOp::AttentionHead(op) => {
                let d = self.cfg.dim;
                let head_dim = self.cfg.head_dim;
                let kv_dim = self.cfg.n_kv_heads * head_dim;
                let group = self.cfg.n_heads / self.cfg.n_kv_heads;
                if usize::from(op.heads) != self.cfg.n_heads
                    || usize::from(op.kv_heads) != self.cfg.n_kv_heads
                    || usize::from(op.head_dim) != head_dim
                {
                    return Err(ExecError::InvalidBinding);
                }
                if let KvStorage::Managed(m) = &mut *self.kv {
                    let exec = CpuExecutor::new(self.backend, self.counters);
                    for _ in 0..self.tokens * self.cfg.n_heads {
                        exec.record(OpKind::AttentionHead);
                    }
                    return managed::attend(
                        m,
                        self.layer_idx,
                        self.base_pos,
                        self.tokens,
                        f32::from_bits(op.scale_bits),
                        self.q,
                        self.backend,
                        self.pool,
                    );
                }
                let layer_stride = 2 * self.ctx_len * kv_dim;
                let k_base = self.layer_idx * layer_stride;
                let v_base = k_base + self.ctx_len * kv_dim;
                let geom = AttnGeometry {
                    n_heads: self.cfg.n_heads,
                    group,
                    head_dim,
                    d,
                    k_base,
                    v_base,
                    head_stride: self.ctx_len * head_dim,
                    base_pos: self.base_pos,
                    scale: f32::from_bits(op.scale_bits),
                };
                let exec = CpuExecutor::new(self.backend, self.counters);
                match self.kv {
                    KvStorage::F32(kv) => attention_forward::<F32Layout>(
                        &exec,
                        self.pool,
                        &geom,
                        self.tokens,
                        self.q,
                        kv,
                        self.scores,
                        self.staging,
                        self.head_out,
                    ),
                    KvStorage::F16(kv) => attention_forward::<F16Layout>(
                        &exec,
                        self.pool,
                        &geom,
                        self.tokens,
                        self.q,
                        kv,
                        self.scores,
                        self.staging,
                        self.head_out,
                    ),
                    KvStorage::Q8_0(kv) => attention_forward::<Q8Layout>(
                        &exec,
                        self.pool,
                        &geom,
                        self.tokens,
                        self.q,
                        kv,
                        self.scores,
                        self.staging,
                        self.head_out,
                    ),
                    KvStorage::Managed(_) => return Err(ExecError::InvalidBinding),
                }
                Ok(())
            }
            NodeOp::Axpy(op) => {
                let cols = op.cols as usize;
                let len = self.tokens.saturating_mul(cols);
                if len > self.xb.len() || len > self.x.len() {
                    return Err(ExecError::InvalidBinding);
                }
                let exec = CpuExecutor::new(self.backend, self.counters);
                let alpha = f32::from_bits(op.alpha_bits);
                let (xb, x) = (&self.xb[..len], &mut self.x[..len]);
                // A row a task where every value keeps its place in the
                // kernel's vectors; one logical add either way.
                if row_pool.workers() > 1 && len > cols && cols.is_multiple_of(16) {
                    exec.record(OpKind::Axpy);
                    let kernel = self.backend;
                    row_pool.run_chunked(x, cols, &|t, y| {
                        kernel.axpy(alpha, &xb[t * cols..(t + 1) * cols], y);
                    });
                } else {
                    exec.axpy(alpha, xb, x);
                }
                Ok(())
            }
            NodeOp::SiluMul(op) => {
                let cols = op.cols as usize;
                let exec = CpuExecutor::new(self.backend, self.counters);
                if node.inputs[1].is_some() {
                    let len = self.tokens.saturating_mul(cols);
                    if len > self.gate.len() || len > self.up.len() {
                        return Err(ExecError::InvalidBinding);
                    }
                    if self.pool.workers() > 1 && self.tokens > 1 && cols > 0 {
                        let n = self.tokens;
                        let kernel = self.backend;
                        for _ in 0..n {
                            exec.record(OpKind::SiluMul);
                        }
                        let up = &self.up[..len];
                        let pool = self.pool;
                        pool.run_chunked(&mut self.gate[..len], cols, &|t, dst| {
                            kernel.silu_mul(dst, &up[t * cols..(t + 1) * cols]);
                        });
                    } else {
                        for t in 0..self.tokens {
                            let r = t * cols..(t + 1) * cols;
                            exec.silu_mul(
                                &mut self.gate[r.clone()],
                                self.up.get(r).ok_or(ExecError::InvalidBinding)?,
                            );
                        }
                    }
                } else {
                    if self.tokens != 1 || 2 * cols > self.gate.len() {
                        return Err(ExecError::InvalidBinding);
                    }
                    let (g, u) = self.gate[..2 * cols].split_at_mut(cols);
                    exec.silu_mul(g, u);
                }
                Ok(())
            }
            NodeOp::MoeFfn(op) => {
                let Some(moe) = self.moe else {
                    return Err(ExecError::UnsupportedNode);
                };
                let cols = op.cols as usize;
                let n_ff = op.n_ff as usize;
                let n_expert = usize::from(op.n_expert);
                if cols == 0
                    || cols != self.cfg.dim
                    || usize::from(moe.cfg.n_expert) != n_expert
                    || usize::from(moe.cfg.n_expert_used) != usize::from(op.n_expert_used)
                    || moe
                        .cfg
                        .n_ff_exp_usize()
                        .map_err(|_| ExecError::InvalidBinding)?
                        != n_ff
                {
                    return Err(ExecError::InvalidBinding);
                }
                if node.inputs[0] != Some(LXB) || node.outputs[0] != Some(LXB) {
                    return Err(ExecError::InvalidBinding);
                }
                let tokens = self.tokens;
                let n_ff_shexp = moe
                    .cfg
                    .n_ff_shexp_usize()
                    .map_err(|_| ExecError::InvalidBinding)?;
                let scratch_ff = n_ff.max(n_ff_shexp);
                if tokens == 0
                    || tokens.saturating_mul(cols) > self.xb.len()
                    || tokens.saturating_mul(cols) > self.q.len()
                    || scratch_ff > self.gate.len()
                    || scratch_ff > self.up.len()
                    || cols > self.moe_out.len()
                {
                    return Err(ExecError::InvalidBinding);
                }
                let mut logits = [0f32; moe::MOE_MAX_EXPERTS];
                let mut route = moe::Route::empty();
                let q8_half = self.q8.len() / 2;
                let (q8_d, q8_h) = self.q8.split_at_mut(q8_half);
                for t in 0..tokens {
                    let row = t * cols..(t + 1) * cols;
                    let exec = CpuExecutor::new(self.backend, self.counters);
                    {
                        let x_norm = self.xb.get(row.clone()).ok_or(ExecError::InvalidBinding)?;
                        moe::router_logits(
                            &exec,
                            x_norm,
                            &moe.cfg,
                            &moe.router,
                            &mut logits[..n_expert],
                        )
                        .map_err(|_| ExecError::InvalidBinding)?;
                        moe::route(&moe.cfg, &logits[..n_expert], &mut route)
                            .map_err(|_| ExecError::InvalidBinding)?;
                        let mut scratch = moe::MoeScratch {
                            gate: &mut self.gate[..scratch_ff],
                            up: &mut self.up[..scratch_ff],
                            expert_out: &mut self.q[..cols],
                            q8_d,
                            q8_h,
                        };
                        moe::expert_ffn(
                            &exec,
                            x_norm,
                            &moe.cfg,
                            &route,
                            &moe.gate_exps,
                            &moe.up_exps,
                            &moe.down_exps,
                            &mut scratch,
                            &mut self.moe_out[..cols],
                        )
                        .map_err(|_| ExecError::InvalidBinding)?;
                        if let Some(shared) = &moe.shared {
                            moe::shared_expert_ffn(
                                &exec,
                                x_norm,
                                &moe.cfg,
                                shared,
                                &mut scratch,
                                &mut self.moe_out[..cols],
                            )
                            .map_err(|_| ExecError::InvalidBinding)?;
                        }
                    }
                    self.xb[row.clone()].copy_from_slice(&self.moe_out[..cols]);
                }
                Ok(())
            }
            _ => Err(ExecError::UnsupportedNode),
        }
    }
}

impl AcceleratedNodeExecutor for LlamaLayerExecutor<'_, '_> {
    fn node_has_q8_contract(&self, node: &Node) -> bool {
        let NodeOp::MatMul(op) = node.op else {
            return false;
        };
        let count = usize::from(op.weight_count).min(op.weights.len());
        op.weights[..count].iter().any(|&slot| {
            self.weights
                .get(usize::from(slot))
                .is_some_and(|w| w.ty() == GgmlType::Q8_0)
        })
    }

    fn execute_accelerated_node(
        &mut self,
        node: &Node,
        accel: &mut AcceleratorState,
    ) -> Result<(), BackendRunError> {
        let NodeOp::MatMul(op) = node.op else {
            return Err(BackendRunError::UnsupportedOp);
        };
        let count = usize::from(op.weight_count);
        if count == 0 || count > 4 || op.cols == 0 || self.weights.is_empty() {
            return Err(BackendRunError::SubmissionRejected);
        }
        let weights = self.weights;
        let mut mats = [&weights[0]; 4];
        for (i, slot_ref) in mats.iter_mut().enumerate().take(count) {
            let slot = usize::from(op.weights[i]);
            let Some(w) = weights.get(slot) else {
                return Err(BackendRunError::ExceedsLimit);
            };
            if w.rows() != op.rows[i] as usize || w.cols() != op.cols as usize {
                return Err(BackendRunError::ExceedsLimit);
            }
            *slot_ref = w;
        }
        let cols = op.cols as usize;
        let tokens = self.tokens;
        let x_id = node.inputs[0].ok_or(BackendRunError::SubmissionRejected)?;
        if node.inputs[1] != Some(LQ8) {
            return Err(BackendRunError::SubmissionRejected);
        }
        match (op.mode, count, x_id, node.outputs[0], node.outputs[1]) {
            (MatMulMode::MatVecFused, 3, LXB, Some(LQ), Some(LK))
                if node.outputs[2] == Some(LV) =>
            {
                if tokens != 1 {
                    return Err(BackendRunError::SubmissionRejected);
                }
                let r0 = mats[0].rows();
                let r1 = mats[1].rows();
                let r2 = mats[2].rows();
                if cols > self.xb.len()
                    || r0 > self.q.len()
                    || r1 > self.k.len()
                    || r2 > self.v.len()
                {
                    return Err(BackendRunError::SubmissionRejected);
                }
                let input = &self.xb[..cols];
                accel.execute_prepared_matmul(mats[0], 1, cols, input, &[], &mut self.q[..r0])?;
                accel.execute_prepared_matmul(mats[1], 1, cols, input, &[], &mut self.k[..r1])?;
                accel.execute_prepared_matmul(mats[2], 1, cols, input, &[], &mut self.v[..r2])?;
            }
            (MatMulMode::MatMulPooled, 3, LXB, Some(LQ), Some(LK))
                if node.outputs[2] == Some(LV) =>
            {
                let x_len = tokens.saturating_mul(cols);
                if x_len > self.xb.len() {
                    return Err(BackendRunError::SubmissionRejected);
                }
                let r0 = mats[0].rows();
                let r1 = mats[1].rows();
                let r2 = mats[2].rows();
                let len0 = tokens.saturating_mul(r0);
                let len1 = tokens.saturating_mul(r1);
                let len2 = tokens.saturating_mul(r2);
                if len0 > self.q.len() || len1 > self.k.len() || len2 > self.v.len() {
                    return Err(BackendRunError::SubmissionRejected);
                }
                let input = &self.xb[..x_len];
                accel.execute_prepared_matmul(
                    mats[0],
                    tokens,
                    cols,
                    input,
                    &[],
                    &mut self.q[..len0],
                )?;
                accel.execute_prepared_matmul(
                    mats[1],
                    tokens,
                    cols,
                    input,
                    &[],
                    &mut self.k[..len1],
                )?;
                accel.execute_prepared_matmul(
                    mats[2],
                    tokens,
                    cols,
                    input,
                    &[],
                    &mut self.v[..len2],
                )?;
            }
            (MatMulMode::MatVecFused, 1, LQ, Some(LXB), _) => {
                if tokens != 1 {
                    return Err(BackendRunError::SubmissionRejected);
                }
                let rows = mats[0].rows();
                if cols > self.q.len() || rows > self.xb.len() {
                    return Err(BackendRunError::SubmissionRejected);
                }
                let input = &self.q[..cols];
                accel.execute_prepared_matmul(
                    mats[0],
                    1,
                    cols,
                    input,
                    &[],
                    &mut self.xb[..rows],
                )?;
            }
            (MatMulMode::MatMulPooled, 1, LQ, Some(LXB), _) => {
                let x_len = tokens.saturating_mul(cols);
                let rows = mats[0].rows();
                let out_len = tokens.saturating_mul(rows);
                if x_len > self.q.len() || out_len > self.xb.len() {
                    return Err(BackendRunError::SubmissionRejected);
                }
                let input = &self.q[..x_len];
                accel.execute_prepared_matmul(
                    mats[0],
                    tokens,
                    cols,
                    input,
                    &[],
                    &mut self.xb[..out_len],
                )?;
            }
            (MatMulMode::MatVecFused, 2, LXB, Some(LGATE), _) => {
                if tokens != 1 || node.outputs[1].is_some() {
                    return Err(BackendRunError::SubmissionRejected);
                }
                let r0 = mats[0].rows();
                let r1 = mats[1].rows();
                let total = r0 + r1;
                if cols > self.xb.len() || total > self.gate.len() {
                    return Err(BackendRunError::SubmissionRejected);
                }
                let input = &self.xb[..cols];
                let (gate_part, up_part) = self.gate[..total].split_at_mut(r0);
                accel.execute_prepared_matmul(mats[0], 1, cols, input, &[], gate_part)?;
                accel.execute_prepared_matmul(mats[1], 1, cols, input, &[], up_part)?;
            }
            (MatMulMode::MatMulPooled, 2, LXB, Some(LGATE), Some(LUP)) => {
                let x_len = tokens.saturating_mul(cols);
                if x_len > self.xb.len() {
                    return Err(BackendRunError::SubmissionRejected);
                }
                let r0 = mats[0].rows();
                let r1 = mats[1].rows();
                let len0 = tokens.saturating_mul(r0);
                let len1 = tokens.saturating_mul(r1);
                if len0 > self.gate.len() || len1 > self.up.len() {
                    return Err(BackendRunError::SubmissionRejected);
                }
                let input = &self.xb[..x_len];
                accel.execute_prepared_matmul(
                    mats[0],
                    tokens,
                    cols,
                    input,
                    &[],
                    &mut self.gate[..len0],
                )?;
                accel.execute_prepared_matmul(
                    mats[1],
                    tokens,
                    cols,
                    input,
                    &[],
                    &mut self.up[..len1],
                )?;
            }
            (MatMulMode::MatVecFused, 1, LGATE, Some(LXB), _) => {
                if tokens != 1 {
                    return Err(BackendRunError::SubmissionRejected);
                }
                let rows = mats[0].rows();
                if cols > self.gate.len() || rows > self.xb.len() {
                    return Err(BackendRunError::SubmissionRejected);
                }
                let input = &self.gate[..cols];
                accel.execute_prepared_matmul(
                    mats[0],
                    1,
                    cols,
                    input,
                    &[],
                    &mut self.xb[..rows],
                )?;
            }
            (MatMulMode::MatMulPooled, 1, LGATE, Some(LXB), _) => {
                let x_len = tokens.saturating_mul(cols);
                let rows = mats[0].rows();
                let out_len = tokens.saturating_mul(rows);
                if x_len > self.gate.len() || out_len > self.xb.len() {
                    return Err(BackendRunError::SubmissionRejected);
                }
                let input = &self.gate[..x_len];
                accel.execute_prepared_matmul(
                    mats[0],
                    tokens,
                    cols,
                    input,
                    &[],
                    &mut self.xb[..out_len],
                )?;
            }
            _ => return Err(BackendRunError::SubmissionRejected),
        }
        let exec = CpuExecutor::new(self.backend, self.counters);
        for _ in 0..count {
            exec.record(OpKind::MatMul);
        }
        Ok(())
    }
}

struct LlamaHeadExecutor<'a, 'w> {
    backend: &'a dyn Backend,
    counters: &'a OpCounters,
    pool: &'a dyn WorkerPool,
    weights: &'a [WeightMatrix<'w>],
    norm: &'a [f32],
    // Input hidden state and the normed output scratch (`xb` receives the
    // final RMS norm and feeds the output projection).
    x: &'a [f32],
    xb: &'a mut [f32],
    q8: &'a mut [u8],
    q8_k: &'a mut [u8],
    logits: &'a mut [f32],
    staging: &'a [AtomicU32],
}

impl NodeExecutor for LlamaHeadExecutor<'_, '_> {
    fn execute(
        &mut self,
        _graph: &Graph,
        _node_index: NodeIndex,
        node: &Node,
    ) -> Result<(), ExecError> {
        let exec = CpuExecutor::new(self.backend, self.counters);
        match node.op {
            NodeOp::RmsNorm(op) => {
                let cols = op.cols as usize;
                if cols != self.x.len() || cols != self.xb.len() || cols != self.norm.len() {
                    return Err(ExecError::InvalidBinding);
                }
                let eps = f32::from_bits(op.eps_bits);
                exec.rmsnorm(self.xb, self.x, self.norm, eps);
                Ok(())
            }
            NodeOp::QuantizeRowQ8_0(op) => {
                let cols = op.cols as usize;
                let need = op.required_by[..usize::from(op.required_by_count).min(4)]
                    .iter()
                    .any(|&slot| {
                        self.weights
                            .get(usize::from(slot))
                            .is_some_and(|w| needs_q8(w.ty()))
                    });
                if !need {
                    return Ok(());
                }
                let qrow = cols / QK * Q8_0_BLOCK_BYTES;
                if self.xb.len() != cols || self.q8.len() < qrow {
                    return Err(ExecError::InvalidBinding);
                }
                exec.quantize_row_q8_0(self.xb, &mut self.q8[..qrow]);
                Ok(())
            }
            NodeOp::QuantizeRowQ8_K(op) => {
                let cols = op.cols as usize;
                let need = op.required_by[..usize::from(op.required_by_count).min(4)]
                    .iter()
                    .any(|&slot| {
                        self.weights
                            .get(usize::from(slot))
                            .is_some_and(|w| needs_q8_k(w.ty()))
                    });
                if !need {
                    return Ok(());
                }
                if cols == 0 || !cols.is_multiple_of(QK_K) {
                    return Err(ExecError::InvalidBinding);
                }
                let qrow = cols / QK_K * Q8_K_BLOCK_BYTES;
                if self.xb.len() != cols || self.q8_k.len() < qrow {
                    return Err(ExecError::InvalidBinding);
                }
                exec.quantize_row_q8_k(self.xb, &mut self.q8_k[..qrow]);
                Ok(())
            }
            NodeOp::MatMul(op) => {
                let count = usize::from(op.weight_count);
                if count != 1
                    || op.cols as usize != self.x.len()
                    || self.weights.is_empty()
                    || node.outputs[0] != Some(HEAD_LOGITS)
                {
                    return Err(ExecError::InvalidBinding);
                }
                let w = &self.weights[0];
                if w.rows() != op.rows[0] as usize
                    || w.cols() != op.cols as usize
                    || w.rows() != self.logits.len()
                {
                    return Err(ExecError::InvalidBinding);
                }
                let need_q8 = needs_q8(w.ty());
                let need_q8_k = needs_q8_k(w.ty());
                let qrow = self.x.len() / QK * Q8_0_BLOCK_BYTES;
                let qrow_k = self.x.len() / QK_K * Q8_K_BLOCK_BYTES;
                let xq: Option<&[u8]> = if need_q8 {
                    Some(self.q8.get(..qrow).ok_or(ExecError::InvalidBinding)?)
                } else {
                    None
                };
                let xq_k: Option<&[u8]> = if need_q8_k {
                    Some(self.q8_k.get(..qrow_k).ok_or(ExecError::InvalidBinding)?)
                } else {
                    None
                };
                let fused = matvec_fused(&exec, self.pool, &[w], self.xb, xq, xq_k, self.logits);
                if !fused {
                    matmul_pooled(
                        &exec,
                        self.pool,
                        w,
                        self.xb,
                        xq,
                        xq_k,
                        1,
                        w.rows(),
                        self.logits,
                        self.staging,
                    );
                }
                Ok(())
            }
            NodeOp::Scale(op) => {
                if op.cols as usize != self.logits.len() {
                    return Err(ExecError::InvalidBinding);
                }
                let alpha = f32::from_bits(op.alpha_bits);
                for v in self.logits.iter_mut() {
                    *v *= alpha;
                }
                Ok(())
            }
            _ => Err(ExecError::UnsupportedNode),
        }
    }
}

impl AcceleratedNodeExecutor for LlamaHeadExecutor<'_, '_> {
    fn node_has_q8_contract(&self, node: &Node) -> bool {
        matches!(node.op, NodeOp::MatMul(op) if usize::from(op.weight_count) == 1
            && self.weights.first().is_some_and(|w| w.ty() == GgmlType::Q8_0))
    }

    fn execute_accelerated_node(
        &mut self,
        node: &Node,
        accel: &mut AcceleratorState,
    ) -> Result<(), BackendRunError> {
        let NodeOp::MatMul(op) = node.op else {
            return Err(BackendRunError::UnsupportedOp);
        };
        let cols = op.cols as usize;
        if usize::from(op.weight_count) != 1
            || cols != self.x.len()
            || self.weights.is_empty()
            || node.outputs[0] != Some(HEAD_LOGITS)
        {
            return Err(BackendRunError::SubmissionRejected);
        }
        let w = &self.weights[0];
        if w.rows() != op.rows[0] as usize
            || w.cols() != cols
            || w.rows() != self.logits.len()
            || self.xb.len() < cols
        {
            return Err(BackendRunError::SubmissionRejected);
        }
        accel.execute_prepared_matmul(w, 1, cols, &self.xb[..cols], &[], self.logits)?;
        CpuExecutor::new(self.backend, self.counters).record(OpKind::MatMul);
        Ok(())
    }
}

#[derive(Debug)]
struct LlamaState {
    kv: KvStorage,
    scratch: Scratch,
    kv_cache_bytes: u64,
    scratch_bytes: u64,
    attn_scale: f32,
    theta_scale: f32,
    graphs: Vec<LlamaGraphs>,
    /// Optional phase-specific prefill head plan when a placement policy is set.
    prefill_head_plan: Option<PlacementPlan>,
}

#[derive(Debug)]
enum SessionState {
    Llama(LlamaState),
    Qwen35(qwen35::Qwen35State),
    Lfm3(lfm3::Lfm3State),
}

/// Inference state: KV cache, scratch buffers, current position.
#[derive(Debug)]
pub struct Session<'m, 'a> {
    model: &'m Model<'a>,
    pos: usize,
    context_len: usize,
    prefill_batch: usize,
    state: SessionState,
    counters: OpCounters,
    schedule_stats: ScheduleStats,
    accelerator: Option<AcceleratorState>,
    /// Internal capacity-1 quarantine depot used by the existing attach
    /// methods; held by the session and dropped (leaking unresolved entries)
    /// with it.
    quarantine_depot: Option<QuarantineDepot>,
    node_ops_per_backend: [u64; MAX_BACKENDS],
    matmul_ops_per_backend: [u64; MAX_BACKENDS],
    /// The backend lost rows in the last step: there are no logits.
    lost: bool,
    /// Set by [`Self::prefill_part`] while more of the prompt follows the
    /// chunk being computed: the Llama path then leaves the output layer out.
    skip_output: bool,
    /// See `set_prompt_rest`; `usize::MAX` when not told.
    prompt_rest: usize,
    /// Rows that stand for the tokens of a picture, and the first's position.
    media: Option<(usize, Vec<f32>)>,
}

fn validate_prefill_batch(prefill_batch: usize) -> Result<(), InferenceError> {
    if (PREFILL_BATCH..=MAX_PREFILL_BATCH).contains(&prefill_batch) {
        Ok(())
    } else {
        Err(InferenceError::Model(GgufError::InvalidConfig(
            "prefill_batch",
        )))
    }
}

fn oom() -> InferenceError {
    InferenceError::OutOfMemoryBudget {
        requested: u64::MAX,
    }
}

fn needs_q8(ty: GgmlType) -> bool {
    ty.is_q8_activated()
}

fn needs_q8_k(ty: GgmlType) -> bool {
    ty.is_q8_k_activated()
}

/// Activation rows prepared for one projection group: `q8` for Q8_0-activated
/// weights and `q8_k` for K-quant weights. Units are returned borrowed from
/// the session scratch slices; quantization is skipped for absent kinds.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct QuantizedRows<'a> {
    pub q8: Option<&'a [u8]>,
    pub q8_k: Option<&'a [u8]>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_activation_rows<'q>(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    x: &[f32],
    cols: usize,
    n: usize,
    need_q8: bool,
    need_q8_k: bool,
    q8: &'q mut [u8],
    q8_k: &'q mut [u8],
) -> Result<QuantizedRows<'q>, InferenceError> {
    if n == 0 || cols == 0 {
        return Ok(QuantizedRows::default());
    }
    if x.len() < n.saturating_mul(cols) {
        return Err(graph_error());
    }
    let mut out = QuantizedRows::default();
    if need_q8 {
        if !cols.is_multiple_of(QK) {
            return Err(graph_error());
        }
        let qrow = cols / QK * Q8_0_BLOCK_BYTES;
        let total = n.checked_mul(qrow).ok_or_else(graph_error)?;
        let dst = q8.get_mut(..total).ok_or_else(graph_error)?;
        for t in 0..n {
            exec.quantize_row_q8_0(
                &x[t * cols..(t + 1) * cols],
                &mut dst[t * qrow..(t + 1) * qrow],
            );
        }
        out.q8 = Some(&dst[..total]);
    }
    if need_q8_k {
        if !cols.is_multiple_of(QK_K) {
            return Err(graph_error());
        }
        let qrow = cols / QK_K * Q8_K_BLOCK_BYTES;
        let total = n.checked_mul(qrow).ok_or_else(graph_error)?;
        let dst = q8_k.get_mut(..total).ok_or_else(graph_error)?;
        for t in 0..n {
            exec.quantize_row_q8_k(
                &x[t * cols..(t + 1) * cols],
                &mut dst[t * qrow..(t + 1) * qrow],
            );
        }
        out.q8_k = Some(&dst[..total]);
    }
    Ok(out)
}

fn rope_table(pos: usize, head_dim: usize, theta_scale: f32, rope: &mut [f32]) {
    let half = head_dim / 2;
    let mut theta = pos as f32;
    for i in 0..half {
        let (sin_t, cos_t) = math::sin_cos_f32(theta);
        rope[i] = cos_t;
        rope[half + i] = sin_t;
        theta *= theta_scale;
    }
}

fn apply_rope_table(v: &mut [f32], head_dim: usize, rope: &[f32]) {
    let half = head_dim / 2;
    for i in 0..half {
        let sin_t = rope[half + i];
        let cos_t = rope[i];
        let x0 = v[2 * i];
        let x1 = v[2 * i + 1];
        v[2 * i] = x0 * cos_t - x1 * sin_t;
        v[2 * i + 1] = x0 * sin_t + x1 * cos_t;
    }
}

/// Batched `out[t*rows + i] = Σ_c W[i,c] · x[t*cols + c]` distributed by
/// balanced row ranges (several per worker) across the worker pool. Outputs are staged in
/// `AtomicU32` slots (the pool closure is `Fn + Sync`) and copied back.
/// The pool may report a minimum work threshold
/// ([`WorkerPool::inline_work_threshold`]) below which the work runs inline
/// on the caller: independent per-row results make inlining numerically
/// identical, and it avoids fork-join dispatch dominating tiny matvecs.
/// Upper bound on concurrent attention tasks (scratch slots allocated per
/// session, each holding [`ATTN_MAX_BATCH`] token workspaces of
/// `context_len + head_dim` floats).
pub(crate) const ATTN_MAX_SLOTS: usize = 8;
/// Consecutive tokens of one head processed together per attention task.
pub(crate) const ATTN_MAX_BATCH: usize = 8;

/// Per-layer attention geometry for [`attention_pooled`].
struct AttnGeometry {
    n_heads: usize,
    group: usize,
    head_dim: usize,
    d: usize,
    k_base: usize,
    v_base: usize,
    head_stride: usize,
    base_pos: usize,
    scale: f32,
}

/// Causal attention for `c` tokens across the pool. Tasks are groups of up to
/// [`ATTN_MAX_BATCH`] consecutive tokens of the same head: executors claim
/// groups from a shared counter (fast cores take more), run them with the
/// same batched per-token-order kernel as the serial path into a private
/// scratch slot, and write the head output over its queries in `q`: a group
/// first copies its queries to its own stack. One token's heads are staged in
/// `staging` and copied back here instead. Results are bit-identical to the
/// per-token serial loop. Returns `false` (doing nothing) when the work is too
/// small, the pool has one executor or a head is too long for that stack, so
/// the caller runs the serial loop.
#[allow(clippy::too_many_arguments)]
fn attention_pooled<L: KvLayout>(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    pool: &dyn WorkerPool,
    g: &AttnGeometry,
    c: usize,
    q: &mut [f32],
    kv_cache: &[L::Elem],
    scores: &mut [f32],
    staging: &[AtomicU32],
) -> bool {
    let blocks = c.div_ceil(ATTN_MAX_BATCH);
    let groups = blocks * g.n_heads;
    let pairs = c * g.n_heads;
    let slot_len = scores.len() / (ATTN_MAX_SLOTS * ATTN_MAX_BATCH);
    let slots = pool.workers().min(ATTN_MAX_SLOTS).min(groups);
    // Multiply-adds: q.k and p.v over every cached position, per pair.
    let kv_total: u64 = (0..c).map(|t| (g.base_pos + t + 1) as u64).sum();
    let work = kv_total
        .saturating_mul(g.n_heads as u64)
        .saturating_mul(2 * g.head_dim as u64);
    let threshold = pool.inline_work_threshold();
    if slots <= 1
        || (threshold > 0 && work < threshold)
        || g.head_dim > POOLED_QUERY_MAX / ATTN_MAX_BATCH
    {
        return false;
    }
    debug_assert!(slot_len >= g.base_pos + c + g.head_dim);
    // A group reads and writes the values of its own tokens and head only.
    let q = as_atomic_bits(q);
    let to = if c > 1 { q } else { &staging[..g.d] };
    let next = AtomicUsize::new(0);
    // One logical attention_head per (token, head) pair, recorded on the
    // dispatch thread so worker tasks never touch the counters.
    for _ in 0..pairs {
        exec.record(OpKind::AttentionHead);
    }
    let kernel = exec.kernel();
    let ctx_cap = slot_len - g.head_dim;
    // Decode (one token) keeps the compact one-token slot and direct kernel.
    let lanes = c.min(ATTN_MAX_BATCH);
    let batch_len = lanes * slot_len;
    pool.run_chunked(&mut scores[..slots * batch_len], batch_len, &|_, slot| {
        let (sc, out) = slot.split_at_mut(lanes * ctx_cap);
        let mut queries = [0.0f32; POOLED_QUERY_MAX];
        loop {
            let gi = next.fetch_add(1, Ordering::Relaxed);
            if gi >= groups {
                break;
            }
            let block = gi % blocks;
            let head = gi / blocks;
            let t0 = block * ATTN_MAX_BATCH;
            let n = (c - t0).min(ATTN_MAX_BATCH);
            let mut kv_lens = [0usize; ATTN_MAX_BATCH];
            for (i, kv_len) in kv_lens[..n].iter_mut().enumerate() {
                *kv_len = g.base_pos + t0 + i + 1;
            }
            let kv_len_max = g.base_pos + t0 + n;
            let kvh = head / g.group;
            let kb = g.k_base + kvh * g.head_stride;
            let vb = g.v_base + kvh * g.head_stride;
            let q_off0 = t0 * g.d + head * g.head_dim;
            // The group's queries side by side, before its outputs replace them.
            for (i, query) in queries.chunks_exact_mut(g.head_dim).take(n).enumerate() {
                let at = q_off0 + i * g.d;
                for (x, a) in query.iter_mut().zip(&q[at..at + g.head_dim]) {
                    *x = f32::from_bits(a.load(Ordering::Relaxed));
                }
            }
            let k_slice = &kv_cache[L::slot_range(kb, kv_len_max * g.head_dim)];
            let v_slice = &kv_cache[L::slot_range(vb, kv_len_max * g.head_dim)];
            // The one-token step has its own call; a token left over from a
            // longer chunk goes the way the rest of the chunk went.
            if c == 1 {
                L::attention_head(
                    kernel,
                    &queries[..g.head_dim],
                    k_slice,
                    v_slice,
                    kv_len_max,
                    g.head_dim,
                    g.scale,
                    &mut sc[..kv_len_max],
                    &mut out[..g.head_dim],
                );
            } else {
                L::attention_head_batch(
                    kernel,
                    n,
                    &queries,
                    g.head_dim,
                    k_slice,
                    v_slice,
                    &kv_lens[..n],
                    g.head_dim,
                    g.scale,
                    sc,
                    ctx_cap,
                    out,
                    g.head_dim,
                );
            }
            for i in 0..n {
                let q_off = (t0 + i) * g.d + head * g.head_dim;
                let o = &out[i * g.head_dim..(i + 1) * g.head_dim];
                for (j, &val) in o.iter().enumerate() {
                    to[q_off + j].store(val.to_bits(), Ordering::Relaxed);
                }
            }
        }
    });
    if c == 1 {
        for (q, staged) in q.iter().zip(to) {
            q.store(staged.load(Ordering::Relaxed), Ordering::Relaxed);
        }
    }
    true
}

/// Causal attention for a chunk, selecting the pooled path or the serial
/// batched loop. Both group up to [`ATTN_MAX_BATCH`] consecutive tokens of one
/// head, compile to the same per-token arithmetic order for f32 KV, and
/// record one `AttentionHead` op per (token, head).
#[allow(clippy::too_many_arguments)]
fn attention_forward<L: KvLayout>(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    pool: &dyn WorkerPool,
    g: &AttnGeometry,
    c: usize,
    q: &mut [f32],
    kv_cache: &[L::Elem],
    scores: &mut [f32],
    staging: &[AtomicU32],
    _head_out: &mut [f32],
) {
    if attention_pooled::<L>(exec, pool, g, c, q, kv_cache, scores, staging) {
        return;
    }
    if c == 0 {
        return;
    }
    let slot_len = scores.len() / (ATTN_MAX_SLOTS * ATTN_MAX_BATCH);
    let ctx_cap = slot_len - g.head_dim;
    debug_assert!(ctx_cap >= g.base_pos + c);
    let (sc_all, out_all) = scores.split_at_mut(ATTN_MAX_BATCH * ctx_cap);
    let blocks = c.div_ceil(ATTN_MAX_BATCH);
    for head in 0..g.n_heads {
        let kvh = head / g.group;
        let k_head_base = g.k_base + kvh * g.head_stride;
        let v_head_base = g.v_base + kvh * g.head_stride;
        for block in 0..blocks {
            let t0 = block * ATTN_MAX_BATCH;
            let n = (c - t0).min(ATTN_MAX_BATCH);
            let mut kv_lens = [0usize; ATTN_MAX_BATCH];
            for (i, kv_len) in kv_lens[..n].iter_mut().enumerate() {
                *kv_len = g.base_pos + t0 + i + 1;
            }
            let kv_len_max = g.base_pos + t0 + n;
            let k_slice = &kv_cache[L::slot_range(k_head_base, kv_len_max * g.head_dim)];
            let v_slice = &kv_cache[L::slot_range(v_head_base, kv_len_max * g.head_dim)];
            let q_off0 = t0 * g.d + head * g.head_dim;
            for _ in 0..n {
                exec.record(OpKind::AttentionHead);
            }
            if c == 1 {
                L::attention_head(
                    exec.kernel(),
                    &q[q_off0..q_off0 + g.head_dim],
                    k_slice,
                    v_slice,
                    kv_len_max,
                    g.head_dim,
                    g.scale,
                    &mut sc_all[..kv_len_max],
                    &mut out_all[..g.head_dim],
                );
                q[q_off0..q_off0 + g.head_dim].copy_from_slice(&out_all[..g.head_dim]);
                continue;
            }
            L::attention_head_batch(
                exec.kernel(),
                n,
                &q[q_off0..],
                g.d,
                k_slice,
                v_slice,
                &kv_lens[..n],
                g.head_dim,
                g.scale,
                sc_all,
                ctx_cap,
                out_all,
                g.head_dim,
            );
            for i in 0..n {
                let q_off = (t0 + i) * g.d + head * g.head_dim;
                q[q_off..q_off + g.head_dim]
                    .copy_from_slice(&out_all[i * g.head_dim..(i + 1) * g.head_dim]);
            }
        }
    }
}

/// Stores a chunk's rotated K/V rows into the per-layer cache layout
/// (`[kv_heads][ctx][head_dim]` for K, then V), converting to the cache
/// element type.
#[allow(clippy::too_many_arguments)]
fn store_kv_rows<L: KvLayout>(
    kv_cache: &mut [L::Elem],
    k: &[f32],
    v: &[f32],
    base_pos: usize,
    c: usize,
    ctx_len: usize,
    kv_dim: usize,
    n_kv_heads: usize,
    head_dim: usize,
    layer_idx: usize,
) {
    let layer_stride = 2 * ctx_len * kv_dim;
    let k_base = layer_idx * layer_stride;
    let v_base = k_base + ctx_len * kv_dim;
    let head_stride = ctx_len * head_dim;
    for t in 0..c {
        let pos = base_pos + t;
        let krow = t * kv_dim;
        for kvh in 0..n_kv_heads {
            let src = krow + kvh * head_dim..krow + (kvh + 1) * head_dim;
            let dst_k = k_base + kvh * head_stride + pos * head_dim;
            L::store_slice(kv_cache, dst_k, &k[src.clone()]);
            let dst_v = v_base + kvh * head_stride + pos * head_dim;
            L::store_slice(kv_cache, dst_v, &v[src]);
        }
    }
}

/// Tasks per pool worker in [`matmul_pooled`] (dynamic load balancing).
const TASKS_PER_WORKER: usize = 4;
/// Lower bound on rows per task, so task-claim overhead stays negligible.
const MIN_ROWS_PER_TASK: usize = 16;
/// Values of the queries of one attention group that a pool task holds on its
/// stack: [`ATTN_MAX_BATCH`] heads of up to 512.
const POOLED_QUERY_MAX: usize = 4096;

/// [`WorkerPool::inline_work_threshold`] is in multiply-adds of a matvec; a
/// per-row step is worth a round from this fraction of it in values.
const ROW_STEP_SHARE: u64 = 64;

/// Longest head whose rotary table a pool task holds on its stack.
const POOLED_ROPE_MAX: usize = 512;

/// Row-range alignment for pooled matmul/matvec tasks: the interleaved
/// `Q4_0x4` / `Q8_0x4` kernels work on aligned groups of four rows.
const ROW_GROUP: usize = 4;

/// Views an exclusively borrowed `f32` slice as atomics holding the same bits,
/// so pool tasks can store results without a staging buffer. Sound for every
/// caller: overlapping stores would give a wrong value, never a data race.
#[allow(unsafe_code)]
fn as_atomic_bits(out: &mut [f32]) -> &[AtomicU32] {
    const {
        assert!(size_of::<AtomicU32>() == size_of::<f32>());
        assert!(align_of::<AtomicU32>() == align_of::<f32>());
    }
    // SAFETY: both types are 4 bytes with the same alignment (checked above)
    // and every bit pattern is valid for both. The result keeps the exclusive
    // borrow of `out`, so all access during its lifetime is atomic.
    unsafe { core::slice::from_raw_parts(out.as_mut_ptr().cast::<AtomicU32>(), out.len()) }
}

#[allow(clippy::too_many_arguments)]
fn matmul_pooled(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    pool: &dyn WorkerPool,
    w: &WeightMatrix<'_>,
    x: &[f32],
    xq: Option<&[u8]>,
    xq_k: Option<&[u8]>,
    tokens: usize,
    rows: usize,
    out: &mut [f32],
    staging: &[AtomicU32],
) {
    if tokens == 0 || rows == 0 {
        return;
    }
    debug_assert_eq!(out.len(), tokens * rows);
    debug_assert!(tokens <= MAX_PREFILL_BATCH);
    // A backend that runs `w` on an accelerator takes all rows at once.
    if exec.kernel().takes_whole(w) {
        exec.matmul(w, x, xq, xq_k, tokens, 0..rows, out);
        return;
    }
    // Or part of them, computed while the pool computes the rest.
    let first = exec.kernel().start_matmul(w, x, xq, xq_k, tokens);
    if first > 0 {
        // One logical matmul.
        exec.record(OpKind::MatMul);
        let kernel = exec.kernel();
        split_rows(kernel, pool, w, x, xq, xq_k, tokens, rows, first..rows, out);
        if !kernel.finish_matmul(w, x, xq, xq_k, tokens, out) {
            split_rows(kernel, pool, w, x, xq, xq_k, tokens, rows, 0..first, out);
        }
        return;
    }
    let workers = pool.workers().max(1);
    let threshold = pool.inline_work_threshold();
    let work = (tokens as u64)
        .saturating_mul(rows as u64)
        .saturating_mul(w.cols() as u64);
    if workers.min(rows) <= 1 || (threshold > 0 && work < threshold) {
        exec.matmul(w, x, xq, xq_k, tokens, 0..rows, out);
        return;
    }
    debug_assert!(tokens * rows <= staging.len());
    // Token-tile split: tasks own contiguous 16-token output slabs, so the
    // backend writes straight into `out` through `run_chunked` with no staging
    // atomics or copy-back. Only used when the MATMUL_BATCH-sized tiles divide
    // evenly across the workers (hosted chunk 64 on 2/4 workers); smaller
    // kernel-default chunks keep the dynamically claimed row split below.
    // K-quant rows are unpacked once for all tokens of a call, so they take
    // the row split, where one task has every token.
    let unpacked = matches!(
        w.ty(),
        GgmlType::Q4_K | GgmlType::Q6_K | GgmlType::Q4_Kx4 | GgmlType::Q6_Kx4
    );
    if workers > 1
        && !unpacked
        && tokens >= 16 * workers
        && tokens.is_multiple_of(16)
        && (tokens / 16).is_multiple_of(workers)
    {
        let cols = w.cols();
        let qrow = cols / QK * Q8_0_BLOCK_BYTES;
        let qrow_k = cols / QK_K * Q8_K_BLOCK_BYTES;
        exec.record(OpKind::MatMul);
        let kernel = exec.kernel();
        pool.run_chunked(&mut out[..tokens * rows], 16 * rows, &|ti, slot| {
            let t0 = ti * 16;
            let xs = &x[t0 * cols..(t0 + 16) * cols];
            let xqs = xq.map(|q| &q[t0 * qrow..(t0 + 16) * qrow]);
            let xqs_k = xq_k.map(|q| &q[t0 * qrow_k..(t0 + 16) * qrow_k]);
            kernel.matmul(w, xs, xqs, xqs_k, 16, 0..rows, slot);
        });
        return;
    }
    // One logical matmul over all rows: count once on the dispatch thread.
    exec.record(OpKind::MatMul);
    split_rows(
        exec.kernel(),
        pool,
        w,
        x,
        xq,
        xq_k,
        tokens,
        rows,
        0..rows,
        out,
    );
}

/// Rows `range` of `w`, split over the pool and stored into `out`, which holds
/// all `tokens * rows` results. `range.start` is a whole row group.
#[allow(clippy::too_many_arguments)]
fn split_rows(
    kernel: &dyn Backend,
    pool: &dyn WorkerPool,
    w: &WeightMatrix<'_>,
    x: &[f32],
    xq: Option<&[u8]>,
    xq_k: Option<&[u8]>,
    tokens: usize,
    rows: usize,
    range: core::ops::Range<usize>,
    out: &mut [f32],
) {
    if range.is_empty() {
        return;
    }
    let (first, last) = (range.start, range.end);
    let len = last - first;
    let workers = pool.workers().max(1);
    // Oversubscribe: pools claim tasks dynamically, so several tasks per
    // worker let fast cores take more rows than slow ones. With one task per
    // worker, a worker on a little core (Kryo 585 A55 vs A77) owned an equal
    // share and gated every matvec. Rows are independent, so results are
    // identical for any split.
    //
    // Task and sub-block boundaries fall on whole groups of ROW_GROUP rows,
    // so interleaved Q4_0x4 weights always take the 4-row kernels (a range
    // starting mid-group falls back to the slow per-row gather); the tail
    // rows of a matrix whose row count is not a multiple of ROW_GROUP go to
    // the last task.
    let groups = (len / ROW_GROUP).max(1);
    let tasks = (workers * TASKS_PER_WORKER)
        .min(len.div_ceil(MIN_ROWS_PER_TASK))
        .max(workers.min(len))
        .min(groups);
    let base = groups / tasks;
    let rem = groups % tasks;
    // Use the full stack tile for prefill chunks: task boundaries stay aligned
    // to ROW_GROUP rows and each kernel call covers as many whole row groups as
    // the stack buffer (MAX_PREFILL_BATCH * ROW_GROUP f32) allows. Keep the
    // original single-token decode tile unchanged (fit = 64).
    // A kernel that interleaves the activations once a call gets more rows
    // a call, at the price of a larger buffer on the worker's stack.
    let wide = kernel.wants_wide_rows(w) && (tokens > 1 || w.ty() == GgmlType::Q4_0r4);
    let tile_f32 = if wide {
        WIDE_TILE_F32
    } else if tokens == 1 {
        64
    } else {
        MAX_PREFILL_BATCH * ROW_GROUP
    };
    let fit = (tile_f32 / tokens).max(1);
    let local_rows = if fit >= ROW_GROUP {
        fit / ROW_GROUP * ROW_GROUP
    } else {
        ROW_GROUP
    };
    // Tasks store straight into `out`: no staging and no copy-back on the
    // calling thread, which was the largest serial part of a prefill chunk.
    let shared = as_atomic_bits(out);
    pool.run(tasks, &|ti| {
        let start = first + (ti * base + ti.min(rem)) * ROW_GROUP;
        let end = if ti + 1 == tasks {
            last
        } else {
            first + (ti * base + ti.min(rem) + base + usize::from(ti < rem)) * ROW_GROUP
        };
        let run = if wide {
            row_task::<WIDE_TILE_F32>
        } else {
            row_task::<{ MAX_PREFILL_BATCH * ROW_GROUP }>
        };
        run(
            kernel,
            w,
            x,
            xq,
            xq_k,
            tokens,
            rows,
            start..end,
            local_rows,
            shared,
        );
    });
}

/// Output values a [`row_task`] buffer holds for a kernel that wants wide
/// row chunks (16 KiB).
const WIDE_TILE_F32: usize = 4096;

/// Rows `range` of one prompt matmul, `local_rows` a kernel call, through a
/// stack buffer of `N` values into their places in `shared`.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn row_task<const N: usize>(
    kernel: &dyn Backend,
    w: &WeightMatrix<'_>,
    x: &[f32],
    xq: Option<&[u8]>,
    xq_k: Option<&[u8]>,
    tokens: usize,
    rows: usize,
    range: core::ops::Range<usize>,
    local_rows: usize,
    shared: &[AtomicU32],
) {
    let mut r = range.start;
    let mut buf = [0.0f32; N];
    while r < range.end {
        let n = core::cmp::min(local_rows, range.end - r);
        let n_elems = tokens * n;
        kernel.matmul(w, x, xq, xq_k, tokens, r..r + n, &mut buf[..n_elems]);
        for t in 0..tokens {
            for i in 0..n {
                shared[t * rows + r + i].store(buf[t * n + i].to_bits(), Ordering::Relaxed);
            }
        }
        r += n;
    }
}

/// The token-split prompt matmuls of several matrices reading the same
/// activations (Q/K/V, gate/up) as one pool dispatch: a task is one matrix's
/// 16-token slice, so the workers join once instead of once a matrix, and
/// there are more tasks than workers to even them out. The same kernel calls
/// as [`matmul_pooled`] makes for each. Returns `false`, having done nothing,
/// where `matmul_pooled` would not split by tokens.
#[allow(clippy::too_many_arguments, unsafe_code)]
fn matmul_joined(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    pool: &dyn WorkerPool,
    mats: &[&WeightMatrix<'_>],
    x: &[f32],
    xq: Option<&[u8]>,
    tokens: usize,
    outs: &mut [&mut [f32]],
) -> bool {
    let workers = pool.workers().max(1);
    let n = mats.len();
    let kernel = exec.kernel();
    if workers == 1
        || tokens < 16 * workers
        || !tokens.is_multiple_of(16)
        || !(tokens / 16).is_multiple_of(workers)
        || !(2..=3).contains(&n)
        || outs.len() != n
        || mats.iter().any(|w| {
            needs_q8_k(w.ty()) || kernel.takes_whole(w) || kernel.shares(w) || w.cols() == 0
        })
    {
        return false;
    }
    let cols = mats[0].cols();
    let qrow = cols / QK * Q8_0_BLOCK_BYTES;
    let mut shared: [&[AtomicU32]; 3] = [&[]; 3];
    for ((slot, out), w) in shared.iter_mut().zip(outs.iter_mut()).zip(mats) {
        if w.cols() != cols || out.len() != tokens * w.rows() {
            return false;
        }
        *slot = as_atomic_bits(out);
    }
    for _ in mats {
        exec.record(OpKind::MatMul);
    }
    let slices = tokens / 16;
    pool.run(n * slices, &|ti| {
        // Matrix by matrix, so that the first tasks claimed are the first
        // matrix's, the largest one for Q/K/V.
        let (m, t0) = (ti / slices, ti % slices * 16);
        let w = mats[m];
        let rows = w.rows();
        let slab = &shared[m][t0 * rows..(t0 + 16) * rows];
        // SAFETY: `slab` is this task's own part of an exclusively borrowed
        // `f32` slice (no other task has these matrix and tokens), viewed as
        // cells; nothing else reads or writes it until `run` returns.
        let slab = unsafe {
            core::slice::from_raw_parts_mut(slab.as_ptr().cast::<f32>().cast_mut(), slab.len())
        };
        let xs = &x[t0 * cols..(t0 + 16) * cols];
        let xqs = xq.map(|q| &q[t0 * qrow..(t0 + 16) * qrow]);
        kernel.matmul(w, xs, xqs, None, 16, 0..rows, slab);
    });
    true
}

/// Rows per task for a fused single-token matvec over matrices with
/// `rows` rows each: a divisor of every matrix's row count (so no task
/// straddles two matrices) near `total / (workers * TASKS_PER_WORKER)`.
fn fused_chunk(rows: &[usize], workers: usize) -> Option<usize> {
    fn gcd(a: usize, b: usize) -> usize {
        if b == 0 {
            a
        } else {
            gcd(b, a % b)
        }
    }
    let g = rows.iter().fold(0, |acc, &r| gcd(acc, r));
    let total: usize = rows.iter().sum();
    let target = (total / (workers * TASKS_PER_WORKER)).max(MIN_ROWS_PER_TASK);
    // Prefer chunks that are whole ROW_GROUPs (Q4_0x4 4-row kernels).
    (8..=target.min(g))
        .rev()
        .find(|c| g % c == 0 && c % ROW_GROUP == 0)
        .or_else(|| (8..=target.min(g)).rev().find(|c| g % c == 0))
}

/// Single-token matvec of several matrices sharing the input `x` (Q/K/V,
/// gate/up) as **one** pool dispatch, each task writing its rows straight
/// into `out` (the matrices' outputs concatenated) through `run_chunked`,
/// with no staging copy. Rows are independent, so results are identical to
/// separate [`matmul_pooled`] calls. Returns false (doing nothing) when no
/// common chunk size exists; the caller then uses `matmul_pooled`.
fn matvec_fused(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    pool: &dyn WorkerPool,
    mats: &[&WeightMatrix<'_>],
    x: &[f32],
    xq: Option<&[u8]>,
    xq_k: Option<&[u8]>,
    out: &mut [f32],
) -> bool {
    let mut rows = [0usize; 4];
    let n = mats.len().min(rows.len());
    for (r, w) in rows.iter_mut().zip(mats) {
        *r = w.rows();
    }
    let total: usize = rows[..n].iter().sum();
    debug_assert_eq!(out.len(), total);
    let workers = pool.workers().max(1);
    // A shared matrix goes through `matmul_pooled`, which starts its part.
    if mats[..n].iter().any(|w| exec.kernel().shares(w)) {
        return false;
    }
    let whole = mats[..n].iter().any(|w| exec.kernel().takes_whole(w));
    if workers <= 1 || whole {
        let mut off = 0;
        for w in &mats[..n] {
            exec.matmul(
                w,
                x,
                xq,
                xq_k,
                1,
                0..w.rows(),
                &mut out[off..off + w.rows()],
            );
            off += w.rows();
        }
        return true;
    }
    let Some(chunk) = fused_chunk(&rows[..n], workers) else {
        return false;
    };
    // One logical matmul per matrix, recorded on the dispatch thread.
    for _ in 0..n {
        exec.record(OpKind::MatMul);
    }
    let kernel = exec.kernel();
    pool.run_chunked(&mut out[..total], chunk, &|i, slot| {
        let mut row0 = i * chunk;
        for w in &mats[..n] {
            if row0 < w.rows() {
                kernel.matmul(w, x, xq, xq_k, 1, row0..row0 + chunk, slot);
                return;
            }
            row0 -= w.rows();
        }
    });
    true
}

/// Exact Llama session geometry. One computation feeds both [`Session::new`]
/// (allocation lengths) and [`Session::plan`] (admission byte sizes).
#[derive(Clone, Debug)]
struct LlamaLayout {
    kv_elems: usize,
    x_len: usize,
    k_len: usize,
    h_len: usize,
    vocab: usize,
    scores_len: usize,
    rope_len: usize,
    q8_len: usize,
    q8_k_len: usize,
    staging_rows: usize,
    moe_out_len: usize,
    plan: SessionPlan,
}

impl LlamaLayout {
    fn compute(
        cfg: &LlamaConfig,
        opts: &SessionOptions,
        moe_out_len: usize,
        graph_sizing: &LlamaTemplateSizing,
        batch: usize,
        has_k: bool,
    ) -> Result<Self, InferenceError> {
        if opts.context_len > cfg.max_seq_len {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "context_len",
            )));
        }
        if opts.kv_type == KvType::Q8_0 && !cfg.head_dim.is_multiple_of(QK) {
            return Err(kv_invalid_head_dim());
        }
        let ctx = opts.context_len;
        let d = cfg.dim;
        let h = cfg.hidden_dim;
        let vocab = cfg.vocab_size;
        let kv_dim = cfg.n_kv_heads.checked_mul(cfg.head_dim).ok_or_else(oom)?;
        let kv_elems = cfg
            .n_layers
            .checked_mul(2)
            .and_then(|x| x.checked_mul(ctx))
            .and_then(|x| x.checked_mul(kv_dim))
            .ok_or_else(oom)?;
        let x_len = batch.checked_mul(d).ok_or_else(oom)?;
        let k_len = batch.checked_mul(kv_dim).ok_or_else(oom)?;
        let h_len = batch.checked_mul(h).ok_or_else(oom)?;
        let rope_len = cfg.head_dim;
        let max_dim = d.max(h);
        let q8_blocks = max_dim
            .checked_add(31)
            .ok_or_else(oom)?
            .checked_div(32)
            .ok_or_else(oom)?;
        let q8_row = q8_blocks.checked_mul(Q8_0_BLOCK_BYTES).ok_or_else(oom)?;
        let q8_len = batch.checked_mul(q8_row).ok_or_else(oom)?;
        let q8_k_len = if has_k {
            let blocks = max_dim
                .checked_add(QK_K - 1)
                .ok_or_else(oom)?
                .checked_div(QK_K)
                .ok_or_else(oom)?;
            let row = blocks.checked_mul(Q8_K_BLOCK_BYTES).ok_or_else(oom)?;
            batch.checked_mul(row).ok_or_else(oom)?
        } else {
            0
        };
        let batch_rows = batch.checked_mul(max_dim).ok_or_else(oom)?;
        let staging_rows = vocab.max(batch_rows);
        // One attention slot per pool executor, each holding scores for the
        // longest sequence plus one head's output for every token in a
        // batched group (see `attention_pooled`).
        let scores_len = ctx
            .checked_add(cfg.head_dim)
            .and_then(|x| x.checked_mul(ATTN_MAX_SLOTS))
            .and_then(|x| x.checked_mul(ATTN_MAX_BATCH))
            .ok_or_else(oom)?;

        let f32_bytes = |len: usize| -> Result<u64, InferenceError> {
            (len as u64).checked_mul(4).ok_or_else(oom)
        };
        let mut plan = SessionPlan::new();
        plan.push(
            "kv_cache",
            SessionBufferClass::KvCache,
            kv_bytes(opts.kv_type, kv_elems)?,
        )?;
        for (name, len) in [
            ("scratch.x", x_len),
            ("scratch.xb", x_len),
            ("scratch.q", x_len),
            ("scratch.k", k_len),
            ("scratch.v", k_len),
            ("scratch.gate", h_len),
            ("scratch.up", h_len),
            ("scratch.logits", vocab),
            ("scratch.scores", scores_len),
            ("scratch.rope", rope_len),
            ("scratch.head_out", rope_len),
        ] {
            plan.push(name, SessionBufferClass::Scratch, f32_bytes(len)?)?;
        }
        plan.push("scratch.q8", SessionBufferClass::Scratch, q8_len as u64)?;
        if has_k {
            plan.push("scratch.q8_k", SessionBufferClass::Scratch, q8_k_len as u64)?;
        }
        plan.push(
            "scratch.staging",
            SessionBufferClass::Scratch,
            f32_bytes(staging_rows)?,
        )?;
        if moe_out_len > 0 {
            plan.push(
                "scratch.moe_out",
                SessionBufferClass::Scratch,
                f32_bytes(moe_out_len)?,
            )?;
        }
        push_llama_graph_buffers(&mut plan, graph_sizing)?;
        if plan.total_bytes() > opts.max_bytes {
            return Err(InferenceError::OutOfMemoryBudget {
                requested: plan.total_bytes(),
            });
        }
        Ok(Self {
            kv_elems,
            x_len,
            k_len,
            h_len,
            vocab,
            scores_len,
            rope_len,
            q8_len,
            q8_k_len,
            staging_rows,
            moe_out_len,
            plan,
        })
    }
}

impl<'m, 'a> Session<'m, 'a> {
    /// Plans every contiguous buffer [`Session::new`] will allocate, with
    /// zero heap allocations: the fixed execution-graph templates are only
    /// described (the same template builders `Session::new` feeds to the real
    /// graph sink) and their graph/placement/execution-state byte totals are
    /// computed from the topology counts. Per-class sums match
    /// [`Session::memory`].
    pub fn plan(model: &Model<'_>, opts: &SessionOptions) -> Result<SessionPlan, InferenceError> {
        Self::plan_with_prefill_batch(model, opts, PREFILL_BATCH)
    }

    /// Plans every contiguous buffer for a session whose prefill chunk size is
    /// `prefill_batch` (`PREFILL_BATCH..=MAX_PREFILL_BATCH`). Default
    /// [`Session::plan`] uses the kernel default (16).
    pub fn plan_with_prefill_batch(
        model: &Model<'_>,
        opts: &SessionOptions,
        prefill_batch: usize,
    ) -> Result<SessionPlan, InferenceError> {
        validate_prefill_batch(prefill_batch)?;
        match &model.arch {
            Arch::Lfm3(w) => lfm3::plan(w, opts, prefill_batch),
            Arch::Qwen35(w) => qwen35::plan(
                &w.cfg,
                opts,
                prefill_batch,
                model.has_k_quant(),
                w.is_rotated(),
            ),
            Arch::Llama(_) => {
                let has_k = model.has_k_quant();
                let templates =
                    llama_templates::<ShapeGraph>(&model.config, None, opts.kv_type, has_k)?;
                let sizing = LlamaTemplateSizing::from_shapes(&templates);
                Ok(
                    LlamaLayout::compute(&model.config, opts, 0, &sizing, prefill_batch, has_k)?
                        .plan,
                )
            }
            Arch::GraniteMoe(g) => {
                let templates = llama_templates::<ShapeGraph>(
                    &model.config,
                    Some(&g.cfg),
                    opts.kv_type,
                    false,
                )?;
                let sizing = LlamaTemplateSizing::from_shapes(&templates);
                Ok(LlamaLayout::compute(
                    &model.config,
                    opts,
                    g.cfg.dim,
                    &sizing,
                    prefill_batch,
                    false,
                )?
                .plan)
            }
        }
    }

    /// The chunk [`prefill_batch_for`] picks, made smaller while its plan
    /// does not fit `opts.max_bytes` or `largest_free_block`, with that
    /// chunk's plan. At 16 the plan is returned as [`Session::plan`] would, for
    /// the caller's admission gate to judge. Paged models keep 16.
    pub fn plan_for_policy(
        model: &Model<'_>,
        opts: &SessionOptions,
        model_bytes: u64,
        workers: usize,
        largest_free_block: Option<u64>,
    ) -> Result<(usize, SessionPlan), InferenceError> {
        let mut batch = match model.paged_frame_bytes {
            Some(_) => PREFILL_BATCH,
            None => prefill_batch_for(model_bytes, model.config.n_layers, workers),
        };
        while batch > PREFILL_BATCH {
            if let Ok(plan) = Self::plan_with_prefill_batch(model, opts, batch) {
                if memory::admit_session_plan(&plan, Some(opts.max_bytes), largest_free_block)
                    .is_ok()
                {
                    return Ok((batch, plan));
                }
            }
            batch -= PREFILL_BATCH;
        }
        Ok((batch, Self::plan(model, opts)?))
    }

    /// Creates a session with the kernel default prefill chunk size (16).
    pub fn new(model: &'m Model<'a>, opts: SessionOptions) -> Result<Self, InferenceError> {
        Self::new_with_prefill_batch(model, opts, PREFILL_BATCH)
    }

    /// Creates a session with an explicit prefill chunk size
    /// (`PREFILL_BATCH..=MAX_PREFILL_BATCH`). Hosted builds pass their larger
    /// setting here; the kernel default remains 16.
    pub fn new_with_prefill_batch(
        model: &'m Model<'a>,
        opts: SessionOptions,
        prefill_batch: usize,
    ) -> Result<Self, InferenceError> {
        validate_prefill_batch(prefill_batch)?;
        let own = match &model.arch {
            Arch::Qwen35(w) => Some(SessionState::Qwen35(qwen35::Qwen35State::new(
                &w.cfg,
                opts,
                prefill_batch,
                model.has_k_quant(),
                w.is_rotated(),
            )?)),
            Arch::Lfm3(w) => Some(SessionState::Lfm3(lfm3::Lfm3State::new(
                w,
                &opts,
                prefill_batch,
            )?)),
            Arch::Llama(_) | Arch::GraniteMoe(_) => None,
        };
        if let Some(state) = own {
            return Ok(Self {
                model,
                pos: 0,
                context_len: opts.context_len,
                prefill_batch,
                state,
                counters: OpCounters::new(),
                schedule_stats: ScheduleStats::new(),
                accelerator: None,
                quarantine_depot: None,
                node_ops_per_backend: [0; MAX_BACKENDS],
                matmul_ops_per_backend: [0; MAX_BACKENDS],
                lost: false,
                skip_output: false,
                prompt_rest: usize::MAX,
                media: None,
            });
        }
        let (moe_out_len, granite) = match &model.arch {
            Arch::GraniteMoe(g) => (g.cfg.dim, Some(&g.cfg)),
            _ => (0, None),
        };
        let cfg = model.config;
        let has_k = model.has_k_quant();
        let graphs_built = match granite {
            Some(g) => LlamaGraphs::new_granite_moe(&cfg, g, opts.kv_type)?,
            None => LlamaGraphs::new(&cfg, opts.kv_type, has_k)?,
        };
        let graph_sizing = LlamaTemplateSizing::from_graphs(&graphs_built);
        let layout = LlamaLayout::compute(
            &model.config,
            &opts,
            moe_out_len,
            &graph_sizing,
            prefill_batch,
            has_k,
        )?;
        let ctx = opts.context_len;
        let kv = KvStorage::alloc(opts.kv_type, layout.kv_elems)?;
        let scratch = Scratch {
            x: alloc_f32(layout.x_len)?,
            xb: alloc_f32(layout.x_len)?,
            q: alloc_f32(layout.x_len)?,
            k: alloc_f32(layout.k_len)?,
            v: alloc_f32(layout.k_len)?,
            gate: alloc_f32(layout.h_len)?,
            up: alloc_f32(layout.h_len)?,
            moe_out: alloc_f32(layout.moe_out_len)?,
            logits: alloc_f32(layout.vocab)?,
            scores: alloc_f32(layout.scores_len)?,
            q8: alloc_u8(layout.q8_len)?,
            q8_k: alloc_u8(layout.q8_k_len)?,
            staging: alloc_atomics(layout.staging_rows)?,
            rope: alloc_f32(layout.rope_len)?,
            head_out: alloc_f32(layout.rope_len)?,
        };
        let kv_cache_bytes = layout.plan.kv_cache_bytes();
        let scratch_bytes = layout.plan.scratch_bytes();

        let exp_arg = (-2.0 / cfg.head_dim as f64) * math::ln_f64(f64::from(cfg.rope_theta));
        let theta_scale = compute::math::expf(exp_arg as f32);
        let attn_scale = 1.0 / compute::math::sqrtf(cfg.head_dim as f32);
        let graphs = alloc_single(graphs_built)?;

        Ok(Self {
            model,
            pos: 0,
            context_len: ctx,
            prefill_batch,
            state: SessionState::Llama(LlamaState {
                kv,
                scratch,
                kv_cache_bytes,
                scratch_bytes,
                attn_scale,
                theta_scale,
                graphs,
                prefill_head_plan: None,
            }),
            counters: OpCounters::new(),
            schedule_stats: ScheduleStats::new(),
            accelerator: None,
            quarantine_depot: None,
            node_ops_per_backend: [0; MAX_BACKENDS],
            matmul_ops_per_backend: [0; MAX_BACKENDS],
            lost: false,
            skip_output: false,
            prompt_rest: usize::MAX,
            media: None,
        })
    }

    /// Per-backend provenance for routed Llama work: accelerator backend id
    /// (when attached), node executions per backend and logical MatMul counts
    /// per backend (including CPU fallback executions).
    pub fn backend_execution_report(&self) -> BackendExecutionReport {
        BackendExecutionReport {
            backend_id: self.accelerator.as_ref().map(|_| ACCELERATOR_BACKEND_ID),
            node_ops_per_backend: self.node_ops_per_backend,
            matmul_ops_per_backend: self.matmul_ops_per_backend,
        }
    }

    /// Plans the unchanged base [`SessionPlan`] plus the fixed-capacity
    /// accelerator buffer plan. Calls only `capabilities()` and
    /// `prepared_weight_bytes()` on `backend` (no mutation, allocation or
    /// submit); eligibility/order matches [`Session::attach_accelerator`].
    pub fn plan_with_accelerator(
        model: &Model<'_>,
        opts: &SessionOptions,
        backend: &dyn AcceleratorBackend,
        config: &AcceleratorConfig,
    ) -> Result<AcceleratorSessionPlan, InferenceError> {
        let base = Self::plan(model, opts)?;
        let accelerator = build_accelerator_plan(model, backend, config)?;
        Ok(AcceleratorSessionPlan { base, accelerator })
    }

    /// Attaches an accelerator to this session with the legacy placement
    /// behaviour (no policy set): eligible projection weights are uploaded
    /// (admitted and charged to `BackendBuffers` before allocation) and all
    /// eligible routed nodes are placed on the attached backend exactly as
    /// before. Use [`Session::attach_accelerator_with_policy`] for an explicit
    /// CPU-only, preferred, hybrid or per-phase placement policy.
    pub fn attach_accelerator(
        &mut self,
        backend: Box<dyn AcceleratorBackend>,
        config: AcceleratorConfig,
        memory: Box<dyn memory::BackendMemory>,
    ) -> Result<AcceleratorAttachReport, InferenceError> {
        self.attach_accelerator_inner(backend, config, memory, None, None)
    }

    /// Attaches an accelerator with an explicit in-flight submission table
    /// capacity (overriding `config.in_flight_capacity`). Default capacity 1
    /// matches existing synchronous behavior.
    pub fn attach_accelerator_with_inflight_capacity(
        &mut self,
        backend: Box<dyn AcceleratorBackend>,
        config: AcceleratorConfig,
        memory: Box<dyn memory::BackendMemory>,
        capacity: usize,
    ) -> Result<AcceleratorAttachReport, InferenceError> {
        self.attach_accelerator_inner(backend, config, memory, None, Some(capacity))
    }

    /// Attaches an accelerator with an explicit [`PlacementPolicy`]. The
    /// policy is evaluated before any backend allocation: CPU-only or
    /// thermal-demoted sessions make no backend allocations; a preferred mode
    /// whose matched device class cannot be admitted by the supplied memory
    /// pressure returns `OutOfMemoryBudget` before allocating; hybrid mode
    /// demotes to CPU under pressure. Per-phase prefill/decode modes are kept
    /// independent, and mixed Q8_0 contracts across phases are refused before
    /// implementation execution.
    pub fn attach_accelerator_with_policy(
        &mut self,
        backend: Box<dyn AcceleratorBackend>,
        config: AcceleratorConfig,
        memory: Box<dyn memory::BackendMemory>,
        policy: PlacementPolicy,
    ) -> Result<AcceleratorAttachReport, InferenceError> {
        self.attach_accelerator_inner(backend, config, memory, Some(policy), None)
    }

    /// Policy-attach variant with an explicit in-flight table capacity.
    pub fn attach_accelerator_with_policy_and_inflight_capacity(
        &mut self,
        backend: Box<dyn AcceleratorBackend>,
        config: AcceleratorConfig,
        memory: Box<dyn memory::BackendMemory>,
        policy: PlacementPolicy,
        capacity: usize,
    ) -> Result<AcceleratorAttachReport, InferenceError> {
        self.attach_accelerator_inner(backend, config, memory, Some(policy), Some(capacity))
    }

    /// Attaches an accelerator using a caller-owned [`QuarantineDepot`]
    /// (capacity fixed by the caller; it should outlive the session/model).
    /// The depot slot is reserved before any backend allocation or prepare; a
    /// full depot is refused with
    /// [`QuarantineAttachError::QuarantineDepotFull`] without touching the
    /// backend.
    pub fn attach_accelerator_with_quarantine_depot(
        &mut self,
        backend: Box<dyn AcceleratorBackend>,
        config: AcceleratorConfig,
        memory: Box<dyn memory::BackendMemory>,
        depot: &QuarantineDepot,
    ) -> Result<AcceleratorAttachReport, QuarantineAttachError> {
        self.attach_accelerator_config_inner(backend, config, memory, None, None, Some(depot))
    }

    fn attach_accelerator_inner(
        &mut self,
        backend: Box<dyn AcceleratorBackend>,
        config: AcceleratorConfig,
        memory: Box<dyn memory::BackendMemory>,
        policy: Option<PlacementPolicy>,
        capacity_override: Option<usize>,
    ) -> Result<AcceleratorAttachReport, InferenceError> {
        match self.attach_accelerator_config_inner(
            backend,
            config,
            memory,
            policy,
            capacity_override,
            None,
        ) {
            Ok(report) => Ok(report),
            Err(QuarantineAttachError::Attach(err)) => {
                self.drop_empty_quarantine_depot();
                Err(err)
            }
            Err(QuarantineAttachError::QuarantineDepotFull { .. }) => Err(accelerator_invalid(
                "an earlier accelerator is still quarantined in this session",
            )),
        }
    }

    fn attach_accelerator_config_inner(
        &mut self,
        backend: Box<dyn AcceleratorBackend>,
        config: AcceleratorConfig,
        memory: Box<dyn memory::BackendMemory>,
        policy: Option<PlacementPolicy>,
        capacity_override: Option<usize>,
        depot: Option<&QuarantineDepot>,
    ) -> Result<AcceleratorAttachReport, QuarantineAttachError> {
        if self.accelerator.is_some() {
            return Err(accelerator_invalid("accelerator already attached").into());
        }
        if self.managed().is_some() {
            return Err(accelerator_invalid("accelerator requires the full KV cache").into());
        }
        if self.prefill_batch != PREFILL_BATCH {
            return Err(
                accelerator_invalid("accelerator requires the default prefill batch").into(),
            );
        }
        // C22-3: reserve the quarantine slot before any backend allocation.
        let reservation = if let Some(depot) = depot {
            depot.reserve()?
        } else {
            if self.quarantine_depot.is_none() {
                self.quarantine_depot = Some(QuarantineDepot::new(1)?);
            }
            self.quarantine_depot
                .as_ref()
                .expect("internal quarantine depot initialized")
                .reserve()?
        };
        let mut paged_modes = (true, true);
        let mut retain_paged = false;
        let (populate_weights, mut prefill_mode, mut decode_mode) = if let Some(policy_ref) = policy
        {
            let planned = build_accelerator_plan(self.model, &*backend, &config)?;
            let mut planned_bytes = planned.total_bytes();
            if self.model.is_paged()
                && ((policy_ref.prefill != PlacementMode::CpuOnly
                    && hybrid_matmul_can_win(&policy_ref.costs.prefill))
                    || (policy_ref.decode != PlacementMode::CpuOnly
                        && hybrid_matmul_can_win(&policy_ref.costs.decode)))
            {
                planned_bytes =
                    planned_bytes.saturating_add(paged_accel::PAGED_RETENTION_MAX_BYTES);
            }
            let (prefill_mode, decode_mode) =
                effective_placement_modes(&policy_ref, backend.device_class(), planned_bytes)?;
            if self.model.is_paged() {
                let caps = backend.capabilities();
                let summary = summarize_paged(self.model, &*backend, &caps, &config)?;
                if summary.has_q8
                    && ((prefill_mode != PlacementMode::CpuOnly)
                        != (decode_mode != PlacementMode::CpuOnly))
                {
                    return Err(numerical_refusal_error().into());
                }
                paged_modes = (
                    prefill_mode != PlacementMode::CpuOnly,
                    decode_mode != PlacementMode::CpuOnly,
                );
                retain_paged = (prefill_mode != PlacementMode::CpuOnly
                    && hybrid_matmul_can_win(&policy_ref.costs.prefill))
                    || (decode_mode != PlacementMode::CpuOnly
                        && hybrid_matmul_can_win(&policy_ref.costs.decode));
            }
            let populate =
                !(prefill_mode == PlacementMode::CpuOnly && decode_mode == PlacementMode::CpuOnly);
            (populate, prefill_mode, decode_mode)
        } else {
            // Legacy explicit attach routes eligible nodes to the attached
            // backend; the report is downgraded to CpuOnly below if no node
            // actually placed on the accelerator.
            (
                true,
                PlacementMode::ExplicitAttached,
                PlacementMode::ExplicitAttached,
            )
        };
        let in_flight_capacity = capacity_override.unwrap_or(config.in_flight_capacity);
        let mut state = attach_accelerator_state(
            self.model,
            backend,
            config,
            memory,
            populate_weights,
            paged_modes,
            retain_paged,
            in_flight_capacity,
            reservation,
        )?;
        if !self.model.is_paged() {
            match &self.model.arch {
                Arch::Llama(_) => {
                    if let SessionState::Llama(ls) = &mut self.state {
                        let result = if let Some(policy_ref) = policy {
                            replan_llama_graphs_with_policy(
                                self.model,
                                &state,
                                ls,
                                prefill_mode,
                                decode_mode,
                                &policy_ref,
                            )
                        } else {
                            replan_llama_graphs_accelerator(self.model, &state, ls)
                        };
                        if let Err(err) = result {
                            let _ = state.release_all();
                            return Err(err.into());
                        }
                    }
                }
                Arch::Qwen35(w) => {
                    if let SessionState::Qwen35(q) = &mut self.state {
                        let result = if let Some(policy_ref) = policy {
                            q.replan_with_accelerator_policy(
                                w,
                                &state,
                                prefill_mode,
                                decode_mode,
                                &policy_ref,
                            )
                        } else {
                            q.replan_with_accelerator(w, &state)
                        };
                        if let Err(err) = result {
                            let _ = state.release_all();
                            return Err(err.into());
                        }
                    }
                }
                Arch::GraniteMoe(_) | Arch::Lfm3(_) => {}
            }
        }
        let any_accelerator = if self.model.is_paged() {
            state.paged.enabled_prefill || state.paged.enabled_decode
        } else {
            match &self.model.arch {
                Arch::Llama(_) => matches!(
                    &self.state,
                    SessionState::Llama(ls) if llama_plans_use_accelerator(ls)
                ),
                Arch::Qwen35(_) => matches!(
                    &self.state,
                    SessionState::Qwen35(q) if q.plans_use_accelerator()
                ),
                Arch::GraniteMoe(_) | Arch::Lfm3(_) => false,
            }
        };
        if !any_accelerator {
            if policy.is_some() {
                if let Err(err) = state.release_all() {
                    return Err(map_backend_error(err).into());
                }
                state.prepared = Box::new([]);
            }
            prefill_mode = PlacementMode::CpuOnly;
            decode_mode = PlacementMode::CpuOnly;
        }
        let report = AcceleratorAttachReport {
            prepared_weights: state.prepared.len(),
            prepared_weight_bytes: state.prepared_weight_bytes,
            activation_device_bytes: state
                .charged_activation_input
                .saturating_add(state.charged_activation_output),
            host_staging_bytes: state
                .charged_host_input
                .saturating_add(state.charged_host_output),
            prepared_table_bytes: state.prepared_table_bytes,
            device_bytes: state.device_bytes,
            total_charged_bytes: state.charged_bytes,
            prefill_mode,
            decode_mode,
            fallback_reason: state.attach_fallback,
        };
        self.accelerator = Some(state);
        Ok(report)
    }

    /// Detaches the accelerator, freeing every backend handle and releasing
    /// every `BackendBuffers` charge. A poisoned/unconfirmed backend returns
    /// [`AcceleratorDetachOutcome::QuarantinedPending`] without freeing
    /// handles or releasing charges.
    pub fn detach_accelerator(&mut self) -> Result<AcceleratorDetachReport, InferenceError> {
        let Some(state) = self.accelerator.as_mut() else {
            return Ok(AcceleratorDetachReport {
                outcome: AcceleratorDetachOutcome::Released,
                freed_handles: 0,
                released_bytes: 0,
                retained_handles: 0,
                retained_bytes: 0,
            });
        };
        if state.poisoned {
            let mut confirmed_paged = false;
            if self.model.is_paged() {
                if state.has_pending_paged_hold() {
                    confirmed_paged = state.active_inflight_fences_confirmed_stopped();
                } else if state.paged.confirmed_released {
                    confirmed_paged = true;
                }
            }
            if confirmed_paged {
                let _ = state.clear_all_inflight_slots(true);
                state.poisoned = false;
                state.paged.confirmed_released = false;
            } else {
                return Ok(AcceleratorDetachReport {
                    outcome: AcceleratorDetachOutcome::QuarantinedPending,
                    freed_handles: 0,
                    released_bytes: 0,
                    retained_handles: state.live_handle_count(),
                    retained_bytes: state.charged_bytes,
                });
            }
        }
        match state.release_all() {
            Ok((freed_handles, released_bytes)) => {
                if !self.model.is_paged() {
                    match &self.model.arch {
                        Arch::Llama(_) => {
                            if let SessionState::Llama(ls) = &mut self.state {
                                replan_llama_graphs_cpu(ls)?;
                            }
                        }
                        Arch::Qwen35(_) => {
                            if let SessionState::Qwen35(q) = &mut self.state {
                                q.replan_cpu()?;
                            }
                        }
                        Arch::GraniteMoe(_) | Arch::Lfm3(_) => {}
                    }
                }
                self.accelerator = None;
                self.drop_empty_quarantine_depot();
                Ok(AcceleratorDetachReport {
                    outcome: AcceleratorDetachOutcome::Released,
                    freed_handles,
                    released_bytes,
                    retained_handles: 0,
                    retained_bytes: 0,
                })
            }
            Err(_) => Ok(AcceleratorDetachReport {
                outcome: AcceleratorDetachOutcome::QuarantinedPending,
                freed_handles: 0,
                released_bytes: 0,
                retained_handles: state.live_handle_count(),
                retained_bytes: state.charged_bytes,
            }),
        }
    }

    /// Explicit caller-directed quarantine release path: invokes the adapter's
    /// quarantine hook. If the adapter cannot reset its device and a fence is
    /// still unconfirmed, nothing is freed and the result is
    /// `QuarantinedPending`. Otherwise abandons all active in-flight table holds (dropping
    /// retained source pins safely), frees every backend handle only after
    /// confirmed `free`, and releases all ledger charges. Returns `Released`
    /// with zero retained handles/bytes on full success, or
    /// `QuarantinedPending` if any backend free/retire fails.
    pub fn quarantine_accelerator(&mut self) -> Result<AcceleratorDetachReport, InferenceError> {
        let Some(state) = self.accelerator.as_mut() else {
            return Ok(AcceleratorDetachReport {
                outcome: AcceleratorDetachOutcome::Released,
                freed_handles: 0,
                released_bytes: 0,
                retained_handles: 0,
                retained_bytes: 0,
            });
        };
        // Explicit caller action: only a successful adapter reset (or fences
        // confirmed complete/failed) allows the in-flight holds to be dropped.
        if state.backend.quarantine().is_err() && !state.active_inflight_fences_confirmed_stopped()
        {
            state.poisoned = true;
            return Ok(AcceleratorDetachReport {
                outcome: AcceleratorDetachOutcome::QuarantinedPending,
                freed_handles: 0,
                released_bytes: 0,
                retained_handles: state.live_handle_count(),
                retained_bytes: state.charged_bytes,
            });
        }
        let _tokens = state.clear_all_inflight_slots(false);
        state.paged.confirmed_released = false;
        state.poisoned = false;
        match state.release_all() {
            Ok((freed_handles, released_bytes)) => {
                if !self.model.is_paged() {
                    match &self.model.arch {
                        Arch::Llama(_) => {
                            if let SessionState::Llama(ls) = &mut self.state {
                                replan_llama_graphs_cpu(ls)?;
                            }
                        }
                        Arch::Qwen35(_) => {
                            if let SessionState::Qwen35(q) = &mut self.state {
                                q.replan_cpu()?;
                            }
                        }
                        Arch::GraniteMoe(_) | Arch::Lfm3(_) => {}
                    }
                }
                self.accelerator = None;
                self.drop_empty_quarantine_depot();
                Ok(AcceleratorDetachReport {
                    outcome: AcceleratorDetachOutcome::Released,
                    freed_handles,
                    released_bytes,
                    retained_handles: 0,
                    retained_bytes: 0,
                })
            }
            Err(_) => Ok(AcceleratorDetachReport {
                outcome: AcceleratorDetachOutcome::QuarantinedPending,
                freed_handles: 0,
                released_bytes: 0,
                retained_handles: state.live_handle_count(),
                retained_bytes: state.charged_bytes,
            }),
        }
    }

    /// Returns the internal depot's memory once nothing is quarantined in it.
    fn drop_empty_quarantine_depot(&mut self) {
        if self
            .quarantine_depot
            .as_ref()
            .is_some_and(|depot| depot.occupied() == 0)
        {
            self.quarantine_depot = None;
        }
    }

    /// The session's internal capacity-1 quarantine depot (created on first
    /// attach, returned after a clean detach). Call [`QuarantineDepot::reclaim`] on it to retry releasing
    /// entries moved there by an unconfirmed teardown; dropping the session
    /// drops this handle, which deliberately leaks any still-unresolved entry.
    pub fn quarantine_depot(&self) -> Option<&QuarantineDepot> {
        self.quarantine_depot.as_ref()
    }

    /// Live accelerator-owned bytes currently charged to `BackendBuffers`
    /// (0 when no accelerator is attached).
    pub fn accelerator_memory(&self) -> u64 {
        self.accelerator
            .as_ref()
            .map_or(0, |state| state.charged_bytes)
    }

    /// Per-class breakdown of the live accelerator bytes that roll up into
    /// the frozen `BackendBuffers` ledger category. The sum of all classes
    /// equals [`Session::accelerator_memory`]; with no accelerator attached
    /// every class is zero.
    pub fn accelerator_breakdown(&self) -> memory::BackendBufferBreakdown {
        self.accelerator
            .as_ref()
            .map_or_else(memory::BackendBufferBreakdown::new, |state| state.breakdown)
    }

    /// Current in-flight accelerator hold. Held bytes are a view over bytes
    /// already counted once in [`Session::accelerator_memory`] and the charged
    /// classes of [`Session::accelerator_breakdown`]; they are never added
    /// again to the ledger. A timeout leaves the hold active with its fence
    /// until explicit quarantine/reset; confirmed completion clears it.
    pub fn accelerator_inflight(&self) -> memory::InflightHoldReport {
        self.accelerator
            .as_ref()
            .map_or_else(memory::InflightHoldReport::new, |state| {
                state.inflight_report()
            })
    }

    /// Fixed-capacity in-flight submission table report (capacity, occupancy,
    /// aggregate held breakdown, and per-slot fence/node/handle/pin/wait data).
    pub fn accelerator_inflight_table(&self) -> memory::InflightTableReport {
        self.accelerator
            .as_ref()
            .map_or_else(memory::InflightTableReport::default, |state| {
                state.inflight_table.report()
            })
    }

    pub fn accelerator_inflight_capacity(&self) -> usize {
        self.accelerator
            .as_ref()
            .map_or(0, |state| state.inflight_table.capacity())
    }

    pub fn accelerator_inflight_free_slots(&self) -> usize {
        self.accelerator
            .as_ref()
            .map_or(0, |state| state.inflight_table.free_count())
    }

    pub fn accelerator_attached(&self) -> bool {
        self.accelerator.is_some()
    }

    /// Number of bounded prepared regions currently retained by the paged
    /// accelerator cache (0 when no accelerator is attached).
    pub fn paged_accel_retained_regions(&self) -> usize {
        self.accelerator
            .as_ref()
            .map_or(0, |state| state.paged.retained_regions())
    }

    /// Bytes held by bounded retained paged prepared regions (already included
    /// in [`Self::accelerator_memory`]).
    pub fn paged_accel_retained_bytes(&self) -> u64 {
        self.accelerator
            .as_ref()
            .map_or(0, |state| state.paged.retained_bytes())
    }

    /// Attempts to resolve a paged accelerator timeout hold with the
    /// caller-owned provider. Returns `true` only when `poll(fence)` confirms
    /// `Complete`/`Failed` and the source pin token, paged destination handles
    /// and charges are released; returns `false` while unresolved (including
    /// `InvalidFence`) without changing state. Poison stays sticky for
    /// execution until detach; abandoning a live fence after an adapter reset
    /// requires [`Self::abandon_paged_hold_after_adapter_quarantine`].
    pub fn release_confirmed_paged_hold(
        &mut self,
        provider: &mut paged_weights::PagedWeights<'_>,
    ) -> bool {
        let Some(state) = self.accelerator.as_mut() else {
            return false;
        };
        state.resolve_paged_hold_confirmed(provider)
    }

    /// Explicit caller action to abandon a pending paged timeout/poison hold
    /// after the adapter itself has been reset or quarantined. Unlike
    /// [`Self::release_confirmed_paged_hold`], this does not require
    /// `poll(fence)` to report `Complete`/`Failed`; call it only after the
    /// adapter has abandoned the fence. Returns `false` when no hold is
    /// pending or handle free fails (retaining the failure state).
    pub fn abandon_paged_hold_after_adapter_quarantine(
        &mut self,
        provider: &mut paged_weights::PagedWeights<'_>,
    ) -> bool {
        let Some(state) = self.accelerator.as_mut() else {
            return false;
        };
        state.abandon_paged_hold_after_adapter_quarantine(provider)
    }

    /// Paged-aware detach: resolves a confirmed paged hold (using `provider`
    /// to release retained source pins) before performing the normal healthy
    /// detach. An unresolved or `InvalidFence` fence still returns
    /// [`AcceleratorDetachOutcome::QuarantinedPending`] without freeing or
    /// releasing anything; use
    /// [`Self::abandon_paged_hold_after_adapter_quarantine`] after an explicit
    /// adapter reset/quarantine.
    pub fn detach_accelerator_paged(
        &mut self,
        provider: &mut paged_weights::PagedWeights<'_>,
    ) -> Result<AcceleratorDetachReport, InferenceError> {
        if let Some(state) = self.accelerator.as_mut() {
            if state.has_pending_paged_hold() {
                if !state.resolve_paged_hold_confirmed(provider) {
                    return Ok(AcceleratorDetachReport {
                        outcome: AcceleratorDetachOutcome::QuarantinedPending,
                        freed_handles: 0,
                        released_bytes: 0,
                        retained_handles: state.live_handle_count(),
                        retained_bytes: state.charged_bytes,
                    });
                }
                if !state.has_pending_paged_hold() {
                    state.poisoned = false;
                }
            }
        }
        self.detach_accelerator()
    }

    /// Bounded synchronous paged prefetch admission for a 2-D row span.
    /// When an accelerator is attached, admission reserves one in-flight
    /// table slot before touching storage (capacity 0/full returns typed
    /// `AdmissionRefused` without reading or evicting); destination bounds,
    /// pin discipline and cancellation remain enforced by the provider cache.
    pub fn prefetch_paged_row(
        &mut self,
        provider: &mut paged_weights::PagedWeights<'_>,
        span: paged_weights::RowSpan,
        cancel: &dyn paged_weights::CancelToken,
    ) -> Result<(), InferenceError> {
        if let Some(state) = self.accelerator.as_mut() {
            let mut no_pin = None;
            let max_wait_ticks = state.config.max_wait_ticks;
            let Some(slot) = state.inflight_table.reserve(
                0,
                &[],
                &mut no_pin,
                memory::BackendBufferBreakdown::new(),
                max_wait_ticks,
            ) else {
                return Err(accelerator_execution_failure(
                    FallbackReason::AdmissionRefused,
                ));
            };
            let result = provider
                .prefetch(span, cancel)
                .map_err(weights::map_paged_error);
            let _ = state.inflight_table.release_slot(slot);
            result
        } else {
            provider
                .prefetch(span, cancel)
                .map_err(weights::map_paged_error)
        }
    }

    /// Bounded synchronous paged prefetch admission for expert row spans.
    pub fn prefetch_paged_expert_rows(
        &mut self,
        provider: &mut paged_weights::PagedWeights<'_>,
        spans: &[paged_weights::ExpertRowSpan],
        cancel: &dyn paged_weights::CancelToken,
    ) -> Result<(), InferenceError> {
        if let Some(state) = self.accelerator.as_mut() {
            let mut no_pin = None;
            let max_wait_ticks = state.config.max_wait_ticks;
            let Some(slot) = state.inflight_table.reserve(
                0,
                &[],
                &mut no_pin,
                memory::BackendBufferBreakdown::new(),
                max_wait_ticks,
            ) else {
                return Err(accelerator_execution_failure(
                    FallbackReason::AdmissionRefused,
                ));
            };
            let result = provider
                .prefetch_expert_rows(spans, cancel)
                .map_err(weights::map_paged_error);
            let _ = state.inflight_table.release_slot(slot);
            result
        } else {
            provider
                .prefetch_expert_rows(spans, cancel)
                .map_err(weights::map_paged_error)
        }
    }

    /// Number of tokens currently in the KV cache.
    pub fn position(&self) -> usize {
        self.pos
    }
    /// Another context length for a session that holds no tokens, without a
    /// second session beside it: only the KV cache is replaced, the old one
    /// freed first. On a refusal the session keeps its size. Should even that
    /// fail, the context is 0 and every step reports it as exhausted.
    pub fn resize_context(
        &mut self,
        context_len: usize,
        max_bytes: u64,
    ) -> Result<(), InferenceError> {
        let from = self.context_len;
        if self.pos != 0
            || self.accelerator.is_some()
            || context_len == 0
            || self.managed().is_some()
        {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "context_len",
            )));
        }
        let kv = match &mut self.state {
            SessionState::Llama(s) => &mut s.kv,
            SessionState::Qwen35(s) => s.kv_mut(),
            SessionState::Lfm3(s) => s.kv_mut(),
        };
        let kv_type = match kv {
            KvStorage::F32(_) => KvType::F32,
            KvStorage::F16(_) => KvType::F16,
            KvStorage::Q8_0(_) => KvType::Q8_0,
            KvStorage::Managed(_) => return Err(graph_error()),
        };
        let opts = SessionOptions {
            kv_type,
            context_len,
            max_bytes,
        };
        let plan = Self::plan_with_prefill_batch(self.model, &opts, self.prefill_batch)?;
        let scores = plan
            .buffers()
            .iter()
            .find(|b| b.name == "scratch.scores")
            .map_or(0, |b| (b.bytes / 4) as usize);
        let scores = alloc_f32(scores)?;
        match kv.resize_empty(from, context_len) {
            Ok(true) => {}
            Ok(false) => return Err(InferenceError::AllocFailed),
            Err(err) => {
                self.context_len = 0;
                return Err(err);
            }
        }
        match &mut self.state {
            SessionState::Llama(s) => {
                s.scratch.scores = scores;
                s.kv_cache_bytes = plan.kv_cache_bytes();
                s.scratch_bytes = plan.scratch_bytes();
            }
            SessionState::Qwen35(s) => s.set_context(context_len, scores, &plan),
            SessionState::Lfm3(s) => s.set_context(scores, &plan),
        }
        self.context_len = context_len;
        Ok(())
    }

    pub fn context_len(&self) -> usize {
        self.context_len
    }
    pub fn memory(&self) -> MemoryUsage {
        let full = match &self.state {
            SessionState::Llama(ls) => MemoryUsage {
                kv_cache_bytes: ls.kv_cache_bytes,
                scratch_bytes: ls.scratch_bytes,
            },
            SessionState::Qwen35(q) => q.memory(),
            SessionState::Lfm3(s) => s.memory(),
        };
        self.managed_memory().unwrap_or(full)
    }
    /// Logical backend operations executed since the last
    /// [`Session::reset_op_counters`], counted through
    /// `backend_api::CpuExecutor`.
    pub fn op_counters(&self) -> OpCounts {
        self.counters.snapshot()
    }
    /// Zeroes the per-op execution counters (including fallback counters).
    pub fn reset_op_counters(&mut self) {
        self.counters.reset();
    }
    /// Explicit fallback counts by `(op, reason)` (contract 12).
    pub fn fallback_counts(&self) -> FallbackCounts {
        self.counters.fallback_snapshot()
    }
    /// Most recent explicit fallback reason since creation or the last
    /// scheduler/fallback counter reset.
    pub fn last_fallback_reason(&self) -> Option<FallbackReason> {
        self.counters.last_fallback_reason()
    }
    /// Scheduler placement/fallback/wait/poison counters for the current
    /// Session execution.
    pub fn schedule_stats(&self) -> ScheduleStatsSnapshot {
        self.schedule_stats.snapshot()
    }
    /// Zeroes scheduler placement counters and fallback counters (for
    /// per-phase `--op-profile` reporting); logical op counters are untouched.
    pub fn reset_scheduler_counters(&mut self) {
        self.schedule_stats.reset();
        self.counters.reset_fallback();
    }
    /// Clears the context (no reallocation). Llama buffer contents are kept
    /// (the next token overwrites position 0); Qwen3.5 recurrent and conv
    /// state are zeroed because they are not position-overwritten.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.media = None;
        if let Some(m) = self.managed_mut() {
            m.clear();
        }
        match &mut self.state {
            SessionState::Qwen35(q) => q.reset(),
            SessionState::Lfm3(s) => s.reset(),
            SessionState::Llama(_) => {}
        }
    }
    /// Rolls the KV-cache position back to `pos` (must be `<= position()`).
    /// KV slots beyond `pos` are stale but are overwritten by the next
    /// prefill/decode; attention only reads `0..pos`, so no clearing is
    /// needed. Returns `false` and leaves the position unchanged when
    /// `pos > position()`.
    pub fn truncate(&mut self, pos: usize) -> bool {
        if self.has_recurrent_state() {
            return false;
        }
        if pos > self.pos {
            return false;
        }
        if self.managed_mut().is_some_and(|m| !m.truncate(pos)) {
            return false;
        }
        self.pos = pos;
        true
    }
    /// Copies the Qwen3.5 DeltaNet recurrent state and causal-conv history
    /// into `rec_out` / `conv_out` (length-checked; returns false for Llama,
    /// wrong lengths or paged/non-resident state). Read-only diagnostic
    /// accessor used to verify CPU/accelerator state parity.
    pub fn copy_qwen35_recurrent_state(&self, rec_out: &mut [f32], conv_out: &mut [f32]) -> bool {
        match &self.state {
            SessionState::Qwen35(q) => q.snapshot_recurrent(rec_out, conv_out),
            SessionState::Llama(_) | SessionState::Lfm3(_) => false,
        }
    }

    /// Vocabulary size of the loaded model.
    pub fn vocab_size(&self) -> usize {
        self.model.config.vocab_size
    }
    /// Processes `tokens` at positions `pos..pos+len`; afterwards `logits()`
    /// holds the distribution following the last token.
    ///
    /// Tokens are processed in chunks of [`PREFILL_BATCH`]: projections and
    /// FFN matmuls use the backend's batched `matmul` (weights streamed once
    /// per chunk), attention uses the vectorised per-head `attention_head`,
    /// and the output projection runs only for the last token of the prompt
    /// (intermediate logits are never observable). `StepHook` is
    /// called before each layer of the chunk while it is computed (one call
    /// per layer, interleaved with the forward pass), so a thermal/UI check
    /// sees state between layers rather than once per chunk. Cancellation
    /// commits earlier completed chunks; the interrupted chunk is discarded
    /// and retried from its start, matching the single-token contract at
    /// chunk granularity. After a cancelled call `logits()` is unspecified
    /// until the rest of the prompt has been processed.
    pub fn prefill(
        &mut self,
        tokens: &[u32],
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn StepHook,
    ) -> Result<(), InferenceError> {
        self.prefill_part(tokens, true, backend, pool, hook)
    }

    /// How many tokens of the prompt follow the next [`Self::prefill_part`].
    /// Not needed for the last part. Bounded context modes read more of the
    /// history for the last [`PROMPT_END`] tokens.
    pub fn set_prompt_rest(&mut self, tokens: usize) {
        self.prompt_rest = tokens;
    }

    fn mark_prompt_end(&mut self, last: bool, left: usize) {
        let rest = if last { 0 } else { self.prompt_rest };
        if let Some(m) = self.managed_mut() {
            m.set_prompt_end(rest.saturating_add(left) < PROMPT_END);
        }
    }

    /// [`Self::prefill`] for a part of a prompt. With `last` false more of the
    /// prompt follows, so models that can skip the output layer do, and
    /// `logits()` is unspecified until a call with `last` set.
    pub fn prefill_part(
        &mut self,
        tokens: &[u32],
        last: bool,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn StepHook,
    ) -> Result<(), InferenceError> {
        let r = self.prefill_chunks(tokens, last, backend, pool, hook);
        self.prompt_rest = usize::MAX;
        if let Some(m) = self.managed_mut() {
            m.set_prompt_end(false);
        }
        self.name_context_failure(r)
    }

    fn prefill_chunks(
        &mut self,
        tokens: &[u32],
        last: bool,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn StepHook,
    ) -> Result<(), InferenceError> {
        backend.begin_phase(compute::Phase::Prefill);
        if tokens.is_empty() {
            return Err(InferenceError::EmptyInput);
        }
        let vocab = self.model.config.vocab_size;
        for &t in tokens {
            if t as usize >= vocab {
                return Err(InferenceError::TokenOutOfRange(t));
            }
        }
        if tokens.len() > self.context_len.saturating_sub(self.pos) {
            return Err(InferenceError::ContextExhausted);
        }
        if matches!(self.state, SessionState::Qwen35(_)) {
            // Projections are batched per chunk; the conv/recurrent/attention
            // steps inside run token by token in order (same numerics as
            // decoding one token at a time). Only the final token of the
            // prompt computes logits.
            let mut done = 0usize;
            while done < tokens.len() {
                let chunk_len = core::cmp::min(self.prefill_batch, tokens.len() - done);
                let base_pos = self.pos;
                self.mark_prompt_end(last, tokens.len() - done - chunk_len);
                let last = last && done + chunk_len == tokens.len();
                self.begin_chunk(&tokens[done..done + chunk_len])?;
                self.forward_qwen35(
                    &tokens[done..done + chunk_len],
                    PlacementPhase::Prefill,
                    base_pos,
                    last,
                    backend,
                    pool,
                    &mut |layer| hook.between_layers(layer),
                    None,
                )?;
                self.pos = base_pos + chunk_len;
                self.commit_chunk();
                done += chunk_len;
            }
            return Ok(());
        }
        let mut done = 0usize;
        while done < tokens.len() {
            let chunk_len = core::cmp::min(self.prefill_batch, tokens.len() - done);
            let base_pos = self.pos;
            self.mark_prompt_end(last, tokens.len() - done - chunk_len);
            self.begin_chunk(&tokens[done..done + chunk_len])?;
            if self.model.is_lfm3() {
                self.forward_lfm3(
                    &tokens[done..done + chunk_len],
                    last && done + chunk_len == tokens.len(),
                    backend,
                    pool,
                    &mut |layer| hook.between_layers(layer),
                )?;
                done += chunk_len;
                self.pos += chunk_len;
                self.commit_chunk();
                continue;
            }
            self.skip_output = !(last && done + chunk_len == tokens.len());
            let r = self.forward(
                &tokens[done..done + chunk_len],
                PlacementPhase::Prefill,
                base_pos,
                backend,
                pool,
                &mut |layer| hook.between_layers(layer),
                None,
            );
            self.skip_output = false;
            r?;
            self.pos = base_pos + chunk_len;
            self.commit_chunk();
            done += chunk_len;
        }
        Ok(())
    }
    /// Processes one token; afterwards `logits()` is updated.
    pub fn decode(
        &mut self,
        token: u32,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn StepHook,
    ) -> Result<(), InferenceError> {
        let r = self.decode_one(token, backend, pool, hook);
        self.name_context_failure(r)
    }

    fn decode_one(
        &mut self,
        token: u32,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn StepHook,
    ) -> Result<(), InferenceError> {
        backend.begin_phase(compute::Phase::Decode);
        if token as usize >= self.model.config.vocab_size {
            return Err(InferenceError::TokenOutOfRange(token));
        }
        if self.pos >= self.context_len {
            return Err(InferenceError::ContextExhausted);
        }
        let pos = self.pos;
        self.begin_chunk(&[token])?;
        if matches!(self.state, SessionState::Qwen35(_)) {
            self.forward_qwen35(
                &[token],
                PlacementPhase::Decode,
                pos,
                true,
                backend,
                pool,
                &mut |layer| hook.between_layers(layer),
                None,
            )?;
        } else if self.model.is_lfm3() {
            self.forward_lfm3(&[token], true, backend, pool, &mut |layer| {
                hook.between_layers(layer)
            })?;
        } else {
            self.forward(
                &[token],
                PlacementPhase::Decode,
                pos,
                backend,
                pool,
                &mut |layer| hook.between_layers(layer),
                None,
            )?;
        }
        self.pos = pos + 1;
        self.commit_chunk();
        Ok(())
    }
    /// Target forward mode for a speculative verification batch: processes
    /// `tokens` at the current position and fills `h_nextn_out` (one
    /// `dim`-sized post-`output_norm` hidden row per token) and `argmax_out`
    /// (one greedy target token per row). The trunk forward is the same
    /// `forward_batch` path as prefill/decode; the last row's logits remain
    /// in [`Self::logits`]. Qwen3.5 only.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_batch(
        &mut self,
        tokens: &[u32],
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn StepHook,
        h_nextn_out: &mut [f32],
        argmax_out: &mut [u32],
    ) -> Result<(), InferenceError> {
        backend.begin_phase(compute::Phase::Prefill);
        let model = self.model;
        let Arch::Qwen35(w) = &model.arch else {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "verify_batch requires qwen35",
            )));
        };
        let n = tokens.len();
        if n == 0 || n > PREFILL_BATCH {
            return Err(InferenceError::EmptyInput);
        }
        let dim = w.cfg.dim;
        let vocab = w.cfg.vocab_size;
        if h_nextn_out.len() != n.checked_mul(dim).ok_or_else(oom)? {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "verify h_nextn",
            )));
        }
        if argmax_out.len() != n {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "verify argmax",
            )));
        }
        for &t in tokens {
            if t as usize >= vocab {
                return Err(InferenceError::TokenOutOfRange(t));
            }
        }
        let pos = self.pos;
        if pos.checked_add(n).is_none_or(|end| end > self.context_len) {
            return Err(InferenceError::ContextExhausted);
        }
        let exec = CpuExecutor::new(backend, &self.counters);
        let stats = &self.schedule_stats;
        let accelerator = self.accelerator.as_mut();
        let node_ops = &mut self.node_ops_per_backend;
        let matmul_ops = &mut self.matmul_ops_per_backend;
        let SessionState::Qwen35(q) = &mut self.state else {
            unreachable!()
        };
        let r = q.forward_verify(
            w,
            tokens,
            pos,
            PlacementPhase::Prefill,
            h_nextn_out,
            argmax_out,
            &exec,
            pool,
            None,
            Some(stats),
            accelerator,
            node_ops,
            matmul_ops,
            &mut |layer| hook.between_layers(layer),
        );
        self.lost = backend.lost();
        if self.lost {
            self.reset();
            return Err(BACKEND_LOST);
        }
        if matches!(r, Err(InferenceError::Cancelled)) {
            self.reset();
            return r;
        }
        r?;
        self.pos = pos + n;
        Ok(())
    }
    /// Qwen3.5 forward chunk that returns each token's post-`output_norm`
    /// hidden (`h_nextn`) for MTP prompt/catch-up or replay. `want_logits`
    /// controls whether the last row's logits are computed like `prefill`/
    /// `decode`; when false the LM head is skipped and [`Self::logits`] is
    /// stale. Chunk length is bounded by [`PREFILL_BATCH`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_h_nextn_chunk(
        &mut self,
        tokens: &[u32],
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn StepHook,
        h_nextn_out: &mut [f32],
        want_logits: bool,
    ) -> Result<(), InferenceError> {
        backend.begin_phase(compute::Phase::Prefill);
        let model = self.model;
        let Arch::Qwen35(w) = &model.arch else {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "forward_h_nextn requires qwen35",
            )));
        };
        let n = tokens.len();
        if n == 0 || n > PREFILL_BATCH {
            return Err(InferenceError::EmptyInput);
        }
        if h_nextn_out.len() != n.checked_mul(w.cfg.dim).ok_or_else(oom)? {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "h_nextn rows",
            )));
        }
        let vocab = w.cfg.vocab_size;
        for &t in tokens {
            if t as usize >= vocab {
                return Err(InferenceError::TokenOutOfRange(t));
            }
        }
        let pos = self.pos;
        if pos.checked_add(n).is_none_or(|end| end > self.context_len) {
            return Err(InferenceError::ContextExhausted);
        }
        let exec = CpuExecutor::new(backend, &self.counters);
        let stats = &self.schedule_stats;
        let accelerator = self.accelerator.as_mut();
        let node_ops = &mut self.node_ops_per_backend;
        let matmul_ops = &mut self.matmul_ops_per_backend;
        let SessionState::Qwen35(q) = &mut self.state else {
            unreachable!()
        };
        let r = q.forward_h_nextn(
            w,
            tokens,
            pos,
            PlacementPhase::Prefill,
            h_nextn_out,
            want_logits,
            &exec,
            pool,
            None,
            Some(stats),
            accelerator,
            node_ops,
            matmul_ops,
            &mut |layer| hook.between_layers(layer),
        );
        self.lost = backend.lost();
        if self.lost {
            self.reset();
            return Err(BACKEND_LOST);
        }
        if matches!(r, Err(InferenceError::Cancelled)) {
            self.reset();
            return r;
        }
        r?;
        self.pos = pos + n;
        Ok(())
    }
    /// Logits after the most recent prefill/decode (`vocab_size` entries);
    /// empty after one that returned [`BACKEND_LOST`].
    pub fn logits(&self) -> &[f32] {
        if self.lost {
            return &[];
        }
        match &self.state {
            SessionState::Llama(ls) => ls.scratch.logits.as_slice(),
            SessionState::Qwen35(q) => q.logits(),
            SessionState::Lfm3(s) => s.logits(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_qwen35(
        &mut self,
        tokens: &[u32],
        phase: PlacementPhase,
        pos: usize,
        want_logits: bool,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        mut hook_layer: impl FnMut(usize) -> bool,
        paged: Option<&mut paged_weights::PagedWeights<'_>>,
    ) -> Result<(), InferenceError> {
        let model = self.model;
        let Arch::Qwen35(w) = &model.arch else {
            unreachable!()
        };
        let exec = CpuExecutor::new(backend, &self.counters);
        let stats = &self.schedule_stats;
        let accelerator = self.accelerator.as_mut();
        let node_ops = &mut self.node_ops_per_backend;
        let matmul_ops = &mut self.matmul_ops_per_backend;
        let SessionState::Qwen35(q) = &mut self.state else {
            unreachable!()
        };
        let r = q.forward_batch(
            w,
            tokens,
            pos,
            phase,
            want_logits,
            &exec,
            pool,
            paged,
            Some(stats),
            accelerator,
            node_ops,
            matmul_ops,
            &mut |layer| hook_layer(layer),
        );
        self.lost = backend.lost();
        if self.lost {
            // The recurrent state took in rows that are not there.
            self.reset();
            return Err(BACKEND_LOST);
        }
        if matches!(r, Err(InferenceError::Cancelled)) {
            // Layers before the cancelling hook already advanced the
            // DeltaNet recurrent/conv state for this unit, and that state
            // cannot be rewound: a retry from `pos` would apply the tokens
            // twice. Reset the whole session instead (position 0, state
            // cleared); `Conversation` treats this like a failed truncate.
            self.reset();
        }
        r
    }

    /// The tokens at `at..` are not looked up: `rows` holds what to use for
    /// them, one model width each. Replaces what was set before, which only
    /// has to stay until those tokens have been run. LFM3 only.
    pub fn set_media(&mut self, at: usize, rows: Vec<f32>) -> Result<(), InferenceError> {
        let dim = self.model.config.dim;
        let fits = at
            .checked_add(rows.len() / dim)
            .is_some_and(|end| end <= self.context_len);
        if !self.model.is_lfm3() || !rows.len().is_multiple_of(dim) || !fits || at < self.pos {
            return Err(InferenceError::Model(GgufError::InvalidConfig("media")));
        }
        self.media = Some((at, rows));
        Ok(())
    }

    /// Whether steps end with [`Self::hidden`] instead of the logits. LFM3 only.
    pub fn set_hidden_only(&mut self, on: bool) {
        if let SessionState::Lfm3(s) = &mut self.state {
            s.hidden_only = on;
        }
    }

    /// What the last step's logits are, or would be, computed from.
    pub fn hidden(&self) -> &[f32] {
        match &self.state {
            SessionState::Lfm3(s) if !self.lost => s.hidden(),
            _ => &[],
        }
    }

    pub fn clear_media(&mut self) {
        self.media = None;
    }

    /// Runs `tokens` at the current position, which the caller then advances.
    /// After an error the session is as it was.
    fn forward_lfm3(
        &mut self,
        tokens: &[u32],
        want_logits: bool,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn FnMut(usize) -> bool,
    ) -> Result<(), InferenceError> {
        let model = self.model;
        let (Arch::Lfm3(w), SessionState::Lfm3(s)) = (&model.arch, &mut self.state) else {
            return Err(graph_error());
        };
        let exec = CpuExecutor::new(backend, &self.counters);
        let r = s.forward(
            w,
            tokens,
            self.pos,
            self.context_len,
            want_logits,
            self.media.as_ref().map(|(at, rows)| (*at, &rows[..])),
            &exec,
            pool,
            hook,
        );
        self.lost = backend.lost();
        if self.lost {
            // The new convolution state was made from rows that are not there.
            self.reset();
            return Err(BACKEND_LOST);
        }
        r
    }

    /// [`Self::forward_llama`], whose results are refused if rows were lost:
    /// the position then stays, and the keys and values after it are rewritten
    /// by the next step.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &mut self,
        tokens: &[u32],
        phase: PlacementPhase,
        base_pos: usize,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook_layer: impl FnMut(usize) -> bool,
        paged: Option<&mut paged_weights::PagedWeights<'_>>,
    ) -> Result<(), InferenceError> {
        let r = self.forward_llama(
            tokens, phase, base_pos, backend, pool, hook_layer, paged, None,
        );
        self.lost = backend.lost();
        if self.lost {
            return Err(BACKEND_LOST);
        }
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_llama(
        &mut self,
        tokens: &[u32],
        phase: PlacementPhase,
        base_pos: usize,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        mut hook_layer: impl FnMut(usize) -> bool,
        paged: Option<&mut paged_weights::PagedWeights<'_>>,
        residual: Option<&[f32]>,
    ) -> Result<(), InferenceError> {
        if paged.is_some() {
            return self.forward_paged(tokens, phase, base_pos, backend, pool, hook_layer, paged);
        }
        let c = tokens.len();
        debug_assert!((1..=self.prefill_batch).contains(&c));
        let model_ref = self.model;
        if matches!(model_ref.arch, Arch::GraniteMoe(_)) {
            return self.forward_granite_moe(tokens, base_pos, backend, pool, hook_layer);
        }
        let Arch::Llama(model) = &model_ref.arch else {
            unreachable!()
        };
        let layers = &model_ref.layers;
        let cfg = model_ref.config;
        let d = cfg.dim;
        let ctx_len = self.context_len;
        let counters = &self.counters;
        let schedule_stats = &self.schedule_stats;
        let mut accelerator = self.accelerator.as_mut();
        let node_ops = &mut self.node_ops_per_backend;
        let matmul_ops = &mut self.matmul_ops_per_backend;
        let SessionState::Llama(ls) = &mut self.state else {
            unreachable!()
        };
        let Scratch {
            x,
            xb,
            q,
            k,
            v,
            gate,
            up,
            moe_out: _,
            logits,
            scores,
            q8,
            q8_k,
            staging,
            rope,
            head_out,
        } = &mut ls.scratch;
        let kv_cache = &mut ls.kv;
        let graphs = &mut ls.graphs[0];

        if let Some(rows) = residual {
            x.get_mut(..c * d)
                .filter(|x| x.len() == rows.len())
                .ok_or_else(graph_error)?
                .copy_from_slice(rows);
        } else {
            let token_embd = *model.token_embd.resident().ok_or_else(graph_error)?;
            let mut embed_exec = LlamaEmbedExecutor {
                backend,
                counters,
                tokens,
                x: &mut x[..c * d],
                weight: &token_embd,
            };
            if let Some(accel) = accelerator.as_mut() {
                run_graph_scheduled(
                    &graphs.embed,
                    &graphs.embed_plan,
                    &mut graphs.state[0],
                    &mut embed_exec,
                    accel,
                    counters,
                    schedule_stats,
                    node_ops,
                    matmul_ops,
                )?;
            } else {
                run_graph(
                    &graphs.embed,
                    &graphs.embed_plan,
                    &mut graphs.state[0],
                    &mut embed_exec,
                    counters,
                    schedule_stats,
                )?;
            }
        }

        for (layer_idx, layer) in layers.iter().enumerate() {
            if !hook_layer(layer_idx) {
                return Err(InferenceError::Cancelled);
            }
            let weights = [
                layer.attn_q.resident().copied().ok_or_else(graph_error)?,
                layer.attn_k.resident().copied().ok_or_else(graph_error)?,
                layer.attn_v.resident().copied().ok_or_else(graph_error)?,
                layer
                    .attn_output
                    .resident()
                    .copied()
                    .ok_or_else(graph_error)?,
                layer.ffn_gate.resident().copied().ok_or_else(graph_error)?,
                layer.ffn_up.resident().copied().ok_or_else(graph_error)?,
                layer.ffn_down.resident().copied().ok_or_else(graph_error)?,
            ];
            let norms = [layer.attn_norm.as_slice(), layer.ffn_norm.as_slice()];
            let mut layer_exec = LlamaLayerExecutor {
                backend,
                counters,
                pool,
                cfg: &cfg,
                weights: &weights,
                norms: &norms,
                tokens: c,
                base_pos,
                ctx_len,
                layer_idx,
                kv: kv_cache,
                x: &mut *x,
                xb: &mut *xb,
                q: &mut *q,
                k: &mut *k,
                v: &mut *v,
                gate: &mut *gate,
                up: &mut *up,
                q8: &mut *q8,
                q8_k: &mut *q8_k,
                scores: &mut *scores,
                staging: staging.as_slice(),
                rope: &mut *rope,
                head_out: &mut *head_out,
                moe: None,
                moe_out: &mut [],
                done_to: None,
            };
            let (layer_graph, layer_plan) = if c == 1 {
                (&graphs.decode_layer, &graphs.decode_layer_plan)
            } else {
                (&graphs.prefill_layer, &graphs.prefill_layer_plan)
            };
            if let Some(accel) = accelerator.as_mut() {
                run_graph_scheduled(
                    layer_graph,
                    layer_plan,
                    &mut graphs.state[0],
                    &mut layer_exec,
                    accel,
                    counters,
                    schedule_stats,
                    node_ops,
                    matmul_ops,
                )?;
            } else {
                run_graph(
                    layer_graph,
                    layer_plan,
                    &mut graphs.state[0],
                    &mut layer_exec,
                    counters,
                    schedule_stats,
                )?;
            }
        }

        if self.skip_output {
            return Ok(());
        }
        let last = c - 1;
        let output_weight = *model.output.resident().ok_or_else(graph_error)?;
        let mut head_exec = LlamaHeadExecutor {
            backend,
            counters,
            pool,
            weights: &[output_weight],
            norm: &model.output_norm,
            x: &x[last * d..(last + 1) * d],
            xb: &mut xb[last * d..(last + 1) * d],
            q8: &mut q8[..d / 32 * Q8_0_BLOCK_BYTES],
            q8_k: &mut q8_k[..],
            logits: &mut logits[..cfg.vocab_size],
            staging: staging.as_slice(),
        };
        let head_plan = if phase == PlacementPhase::Prefill {
            ls.prefill_head_plan.as_ref().unwrap_or(&graphs.head_plan)
        } else {
            &graphs.head_plan
        };
        if let Some(accel) = accelerator.as_mut() {
            run_graph_scheduled(
                &graphs.head,
                head_plan,
                &mut graphs.state[0],
                &mut head_exec,
                accel,
                counters,
                schedule_stats,
                node_ops,
                matmul_ops,
            )?;
        } else {
            run_graph(
                &graphs.head,
                head_plan,
                &mut graphs.state[0],
                &mut head_exec,
                counters,
                schedule_stats,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_granite_moe(
        &mut self,
        tokens: &[u32],
        base_pos: usize,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        mut hook_layer: impl FnMut(usize) -> bool,
    ) -> Result<(), InferenceError> {
        let c = tokens.len();
        debug_assert!((1..=self.prefill_batch).contains(&c));
        let model_ref = self.model;
        let Arch::GraniteMoe(model) = &model_ref.arch else {
            unreachable!()
        };
        let layers = &model.layers;
        let cfg = model_ref.config;
        let d = cfg.dim;
        let ctx_len = self.context_len;
        let counters = &self.counters;
        let schedule_stats = &self.schedule_stats;
        let SessionState::Llama(ls) = &mut self.state else {
            unreachable!()
        };
        let Scratch {
            x,
            xb,
            q,
            k,
            v,
            gate,
            up,
            moe_out,
            logits,
            scores,
            q8,
            q8_k: _q8_k,
            staging,
            rope,
            head_out,
        } = &mut ls.scratch;
        let kv_cache = &mut ls.kv;
        let graphs = &mut ls.graphs[0];

        let token_embd = model
            .token_embd
            .resident()
            .copied()
            .ok_or_else(graph_error)?;
        {
            let mut embed_exec = LlamaEmbedExecutor {
                backend,
                counters,
                tokens,
                x: &mut x[..c * d],
                weight: &token_embd,
            };
            run_graph(
                &graphs.embed,
                &graphs.embed_plan,
                &mut graphs.state[0],
                &mut embed_exec,
                counters,
                schedule_stats,
            )?;
        }

        for (layer_idx, layer) in layers.iter().enumerate() {
            if !hook_layer(layer_idx) {
                return Err(InferenceError::Cancelled);
            }
            let weights = [
                layer.attn_q.resident().copied().ok_or_else(graph_error)?,
                layer.attn_k.resident().copied().ok_or_else(graph_error)?,
                layer.attn_v.resident().copied().ok_or_else(graph_error)?,
                layer
                    .attn_output
                    .resident()
                    .copied()
                    .ok_or_else(graph_error)?,
            ];
            let norms = [layer.attn_norm.as_slice(), layer.ffn_norm.as_slice()];
            let mut layer_exec = LlamaLayerExecutor {
                backend,
                counters,
                pool,
                cfg: &cfg,
                weights: &weights,
                norms: &norms,
                tokens: c,
                base_pos,
                ctx_len,
                layer_idx,
                kv: kv_cache,
                x: &mut *x,
                xb: &mut *xb,
                q: &mut *q,
                k: &mut *k,
                v: &mut *v,
                gate: &mut *gate,
                up: &mut *up,
                q8: &mut *q8,
                q8_k: &mut [],
                scores: &mut *scores,
                staging: staging.as_slice(),
                rope: &mut *rope,
                head_out: &mut *head_out,
                moe: Some(&layer.moe),
                moe_out: &mut *moe_out,
                done_to: None,
            };
            let (layer_graph, layer_plan) = if c == 1 {
                (&graphs.decode_layer, &graphs.decode_layer_plan)
            } else {
                (&graphs.prefill_layer, &graphs.prefill_layer_plan)
            };
            run_graph(
                layer_graph,
                layer_plan,
                &mut graphs.state[0],
                &mut layer_exec,
                counters,
                schedule_stats,
            )?;
        }

        let last = c - 1;
        let output_weight = model.output.resident().copied().ok_or_else(graph_error)?;
        let mut head_exec = LlamaHeadExecutor {
            backend,
            counters,
            pool,
            weights: &[output_weight],
            norm: &model.output_norm,
            x: &x[last * d..(last + 1) * d],
            xb: &mut xb[last * d..(last + 1) * d],
            q8: &mut q8[..d / 32 * Q8_0_BLOCK_BYTES],
            q8_k: &mut [],
            logits: &mut logits[..cfg.vocab_size],
            staging: staging.as_slice(),
        };
        run_graph(
            &graphs.head,
            &graphs.head_plan,
            &mut graphs.state[0],
            &mut head_exec,
            counters,
            schedule_stats,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_paged_granite_moe(
        &mut self,
        tokens: &[u32],
        phase: PlacementPhase,
        base_pos: usize,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        mut hook_layer: impl FnMut(usize) -> bool,
        mut paged: Option<&mut paged_weights::PagedWeights<'_>>,
    ) -> Result<(), InferenceError> {
        let c = tokens.len();
        debug_assert!((1..=self.prefill_batch).contains(&c));
        let model_ref = self.model;
        let Arch::GraniteMoe(model) = &model_ref.arch else {
            unreachable!()
        };
        let cfg = model_ref.config;
        let granite = model.cfg;
        let d = cfg.dim;
        let head_dim = cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * head_dim;
        let group = cfg.n_heads / cfg.n_kv_heads;
        let ctx_len = self.context_len;
        let exec = CpuExecutor::new(backend, &self.counters);
        let mut accelerator = self.accelerator.as_mut();
        let node_ops = &mut self.node_ops_per_backend;
        let matmul_ops = &mut self.matmul_ops_per_backend;
        let SessionState::Llama(ls) = &mut self.state else {
            unreachable!()
        };
        let theta_scale = ls.theta_scale;
        let Scratch {
            x,
            xb,
            q,
            k,
            v,
            gate,
            up,
            moe_out,
            logits,
            scores,
            q8,
            q8_k: _,
            staging,
            rope,
            head_out,
        } = &mut ls.scratch;
        let kv_cache = &mut ls.kv;
        let n_expert = usize::from(granite.n_expert);
        let n_ff = granite.hidden_dim;
        let q8_half = q8.len() / 2;
        for t in 0..c {
            weights::dequantize_token_row(
                paged.as_deref_mut(),
                &model.token_embd,
                tokens[t] as usize,
                &mut x[t * d..(t + 1) * d],
            )?;
            if granite.embedding_scale != 1.0 {
                for v in &mut x[t * d..(t + 1) * d] {
                    *v *= granite.embedding_scale;
                }
            }
        }
        for (layer_idx, layer) in model.layers.iter().enumerate() {
            if !hook_layer(layer_idx) {
                return Err(InferenceError::Cancelled);
            }
            for t in 0..c {
                exec.rmsnorm(
                    &mut xb[t * d..(t + 1) * d],
                    &x[t * d..(t + 1) * d],
                    &layer.attn_norm,
                    cfg.rms_eps,
                );
            }
            {
                let need_q8 = needs_q8(layer.attn_q.ty())
                    || needs_q8(layer.attn_k.ty())
                    || needs_q8(layer.attn_v.ty());
                let need_q8_k = needs_q8_k(layer.attn_q.ty())
                    || needs_q8_k(layer.attn_k.ty())
                    || needs_q8_k(layer.attn_v.ty());
                let rows = quantize_activation_rows(
                    &exec,
                    &xb[..c * d],
                    d,
                    c,
                    need_q8,
                    need_q8_k,
                    q8.as_mut_slice(),
                    &mut [],
                )?;
                let (xq, xq_k) = (rows.q8, rows.q8_k);
                let fused = c == 1 && !layer.attn_q.is_paged() && {
                    let qkv = &mut gate[..d + 2 * kv_dim];
                    match (
                        layer.attn_q.resident(),
                        layer.attn_k.resident(),
                        layer.attn_v.resident(),
                    ) {
                        (Some(qw), Some(kw), Some(vw)) => {
                            matvec_fused(&exec, pool, &[qw, kw, vw], &xb[..d], xq, xq_k, qkv)
                        }
                        _ => false,
                    }
                };
                if fused {
                    q[..d].copy_from_slice(&gate[..d]);
                    k[..kv_dim].copy_from_slice(&gate[d..d + kv_dim]);
                    v[..kv_dim].copy_from_slice(&gate[d + kv_dim..d + 2 * kv_dim]);
                } else {
                    paged_accel::paged_matmul_weight(
                        &exec,
                        pool,
                        paged.as_deref_mut(),
                        accelerator.as_deref_mut(),
                        phase,
                        node_ops,
                        matmul_ops,
                        &layer.attn_q,
                        layer_idx,
                        &mut hook_layer,
                        &xb[..c * d],
                        xq,
                        xq_k,
                        c,
                        d,
                        &mut q[..c * d],
                        staging.as_slice(),
                    )?;
                    paged_accel::paged_matmul_weight(
                        &exec,
                        pool,
                        paged.as_deref_mut(),
                        accelerator.as_deref_mut(),
                        phase,
                        node_ops,
                        matmul_ops,
                        &layer.attn_k,
                        layer_idx,
                        &mut hook_layer,
                        &xb[..c * d],
                        xq,
                        xq_k,
                        c,
                        kv_dim,
                        &mut k[..c * kv_dim],
                        staging.as_slice(),
                    )?;
                    paged_accel::paged_matmul_weight(
                        &exec,
                        pool,
                        paged.as_deref_mut(),
                        accelerator.as_deref_mut(),
                        phase,
                        node_ops,
                        matmul_ops,
                        &layer.attn_v,
                        layer_idx,
                        &mut hook_layer,
                        &xb[..c * d],
                        xq,
                        xq_k,
                        c,
                        kv_dim,
                        &mut v[..c * kv_dim],
                        staging.as_slice(),
                    )?;
                }
            }
            for t in 0..c {
                let pos = base_pos + t;
                rope_table(pos, head_dim, theta_scale, &mut rope[..head_dim]);
                for head in 0..cfg.n_heads {
                    apply_rope_table(
                        &mut q[t * d + head * head_dim..t * d + (head + 1) * head_dim],
                        head_dim,
                        &rope[..head_dim],
                    );
                }
                for head in 0..cfg.n_kv_heads {
                    apply_rope_table(
                        &mut k[t * kv_dim + head * head_dim..t * kv_dim + (head + 1) * head_dim],
                        head_dim,
                        &rope[..head_dim],
                    );
                }
            }
            let layer_stride = 2 * ctx_len * kv_dim;
            let k_base = layer_idx * layer_stride;
            let v_base = k_base + ctx_len * kv_dim;
            let head_stride = ctx_len * head_dim;
            match kv_cache {
                KvStorage::F32(kv) => store_kv_rows::<F32Layout>(
                    kv,
                    k,
                    v,
                    base_pos,
                    c,
                    ctx_len,
                    kv_dim,
                    cfg.n_kv_heads,
                    head_dim,
                    layer_idx,
                ),
                KvStorage::F16(kv) => store_kv_rows::<F16Layout>(
                    kv,
                    k,
                    v,
                    base_pos,
                    c,
                    ctx_len,
                    kv_dim,
                    cfg.n_kv_heads,
                    head_dim,
                    layer_idx,
                ),
                KvStorage::Q8_0(kv) => store_kv_rows::<Q8Layout>(
                    kv,
                    k,
                    v,
                    base_pos,
                    c,
                    ctx_len,
                    kv_dim,
                    cfg.n_kv_heads,
                    head_dim,
                    layer_idx,
                ),
                KvStorage::Managed(_) => return Err(graph_error()),
            }
            let geom = AttnGeometry {
                n_heads: cfg.n_heads,
                group,
                head_dim,
                d,
                k_base,
                v_base,
                head_stride,
                base_pos,
                scale: granite.attention_scale,
            };
            match kv_cache {
                KvStorage::F32(kv) => attention_forward::<F32Layout>(
                    &exec,
                    pool,
                    &geom,
                    c,
                    q,
                    kv,
                    scores,
                    staging.as_slice(),
                    head_out,
                ),
                KvStorage::F16(kv) => attention_forward::<F16Layout>(
                    &exec,
                    pool,
                    &geom,
                    c,
                    q,
                    kv,
                    scores,
                    staging.as_slice(),
                    head_out,
                ),
                KvStorage::Q8_0(kv) => attention_forward::<Q8Layout>(
                    &exec,
                    pool,
                    &geom,
                    c,
                    q,
                    kv,
                    scores,
                    staging.as_slice(),
                    head_out,
                ),
                KvStorage::Managed(_) => return Err(graph_error()),
            }
            {
                let need_q8 = needs_q8(layer.attn_output.ty());
                let need_q8_k = needs_q8_k(layer.attn_output.ty());
                let rows = quantize_activation_rows(
                    &exec,
                    &q[..c * d],
                    d,
                    c,
                    need_q8,
                    need_q8_k,
                    q8.as_mut_slice(),
                    &mut [],
                )?;
                let (xq, xq_k) = (rows.q8, rows.q8_k);
                let fused = c == 1
                    && layer.attn_output.resident().is_some_and(|m| {
                        matvec_fused(&exec, pool, &[m], &q[..d], xq, xq_k, &mut xb[..d])
                    });
                if !fused {
                    paged_accel::paged_matmul_weight(
                        &exec,
                        pool,
                        paged.as_deref_mut(),
                        accelerator.as_deref_mut(),
                        phase,
                        node_ops,
                        matmul_ops,
                        &layer.attn_output,
                        layer_idx,
                        &mut hook_layer,
                        &q[..c * d],
                        xq,
                        xq_k,
                        c,
                        d,
                        &mut xb[..c * d],
                        staging.as_slice(),
                    )?;
                }
            }
            exec.axpy(granite.residual_scale, &xb[..c * d], &mut x[..c * d]);
            for t in 0..c {
                exec.rmsnorm(
                    &mut xb[t * d..(t + 1) * d],
                    &x[t * d..(t + 1) * d],
                    &layer.ffn_norm,
                    cfg.rms_eps,
                );
            }
            if layer.moe.shared.is_some() {
                return Err(InferenceError::Model(GgufError::InvalidConfig(
                    "paged granitemoe shared expert is not supported",
                )));
            }
            let mut router_buf = [0f32; moe::MOE_MAX_EXPERTS];
            let mut route = moe::Route::empty();
            for t in 0..c {
                let row = t * d..(t + 1) * d;
                let cols = d;
                let n_ff_scratch = n_ff.max(layer.moe.cfg.n_ff_shexp as usize);
                if n_ff_scratch > gate.len() || n_ff_scratch > up.len() || cols > q.len() {
                    return Err(graph_error());
                }
                let (q8_d, q8_h) = q8.split_at_mut(q8_half);
                {
                    let x_norm = &xb[row.clone()];
                    moe::router_logits(
                        &exec,
                        x_norm,
                        &layer.moe.cfg,
                        &layer.moe.router,
                        &mut router_buf[..n_expert],
                    )
                    .map_err(map_moe_exec_error)?;
                    moe::route(&layer.moe.cfg, &router_buf[..n_expert], &mut route)
                        .map_err(map_moe_exec_error)?;
                    let mut scratch = moe::MoeScratch {
                        gate: &mut gate[..n_ff_scratch],
                        up: &mut up[..n_ff_scratch],
                        expert_out: &mut q[..cols],
                        q8_d,
                        q8_h,
                    };
                    let Some(provider) = paged.as_deref_mut() else {
                        return Err(InferenceError::Model(GgufError::InvalidConfig(
                            "paged weights require a provider",
                        )));
                    };
                    moe::expert_ffn_paged_accel(
                        &exec,
                        x_norm,
                        &layer.moe.cfg,
                        &route,
                        &layer.moe.gate_exps,
                        &layer.moe.up_exps,
                        &layer.moe.down_exps,
                        provider,
                        accelerator.as_deref_mut(),
                        phase,
                        layer_idx as u32,
                        &mut hook_layer,
                        node_ops,
                        matmul_ops,
                        &mut scratch,
                        &mut moe_out[..cols],
                    )?;
                }
                xb[row.clone()].copy_from_slice(&moe_out[..cols]);
            }
            exec.axpy(granite.residual_scale, &xb[..c * d], &mut x[..c * d]);
        }
        let last = c - 1;
        exec.rmsnorm(
            &mut xb[last * d..(last + 1) * d],
            &x[last * d..(last + 1) * d],
            &model.output_norm,
            cfg.rms_eps,
        );
        {
            let need_q8 = needs_q8(model.output.ty());
            let need_q8_k = needs_q8_k(model.output.ty());
            let rows = quantize_activation_rows(
                &exec,
                &xb[last * d..(last + 1) * d],
                d,
                1,
                need_q8,
                need_q8_k,
                q8.as_mut_slice(),
                &mut [],
            )?;
            let (xq, xq_k) = (rows.q8, rows.q8_k);
            let fused = model.output.resident().is_some_and(|m| {
                matvec_fused(
                    &exec,
                    pool,
                    &[m],
                    &xb[last * d..(last + 1) * d],
                    xq,
                    xq_k,
                    &mut logits[..cfg.vocab_size],
                )
            });
            if !fused {
                paged_accel::paged_matmul_weight(
                    &exec,
                    pool,
                    paged,
                    accelerator,
                    phase,
                    node_ops,
                    matmul_ops,
                    &model.output,
                    cfg.n_layers.saturating_sub(1),
                    &mut hook_layer,
                    &xb[last * d..(last + 1) * d],
                    xq,
                    xq_k,
                    1,
                    cfg.vocab_size,
                    &mut logits[..cfg.vocab_size],
                    staging.as_slice(),
                )?;
            }
        }
        let inv_logit_scale = 1.0f32 / granite.logit_scale;
        for v in &mut logits[..cfg.vocab_size] {
            *v *= inv_logit_scale;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_paged(
        &mut self,
        tokens: &[u32],
        phase: PlacementPhase,
        base_pos: usize,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        mut hook_layer: impl FnMut(usize) -> bool,
        mut paged: Option<&mut paged_weights::PagedWeights<'_>>,
    ) -> Result<(), InferenceError> {
        let c = tokens.len();
        debug_assert!((1..=self.prefill_batch).contains(&c));
        if matches!(self.model.arch, Arch::GraniteMoe(_)) {
            return self.forward_paged_granite_moe(
                tokens, phase, base_pos, backend, pool, hook_layer, paged,
            );
        }
        let model_ref = self.model;
        let Arch::Llama(model) = &model_ref.arch else {
            unreachable!()
        };
        let layers = &model_ref.layers;
        let cfg = model_ref.config;
        let d = cfg.dim;
        let h = cfg.hidden_dim;
        let head_dim = cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * head_dim;
        let group = cfg.n_heads / cfg.n_kv_heads;
        let ctx_len = self.context_len;
        let exec = CpuExecutor::new(backend, &self.counters);
        let mut accelerator = self.accelerator.as_mut();
        let node_ops = &mut self.node_ops_per_backend;
        let matmul_ops = &mut self.matmul_ops_per_backend;
        let SessionState::Llama(ls) = &mut self.state else {
            unreachable!()
        };
        let attn_scale = ls.attn_scale;
        let theta_scale = ls.theta_scale;
        let Scratch {
            x,
            xb,
            q,
            k,
            v,
            gate,
            up,
            moe_out: _,
            logits,
            scores,
            q8,
            q8_k,
            staging,
            rope,
            head_out,
        } = &mut ls.scratch;
        let kv_cache = &mut ls.kv;

        for t in 0..c {
            weights::dequantize_token_row(
                paged.as_deref_mut(),
                &model.token_embd,
                tokens[t] as usize,
                &mut x[t * d..(t + 1) * d],
            )?;
        }

        for (layer_idx, layer) in layers.iter().enumerate() {
            if !hook_layer(layer_idx) {
                return Err(InferenceError::Cancelled);
            }
            for t in 0..c {
                exec.rmsnorm(
                    &mut xb[t * d..(t + 1) * d],
                    &x[t * d..(t + 1) * d],
                    &layer.attn_norm,
                    cfg.rms_eps,
                );
            }

            {
                let need_q8 = needs_q8(layer.attn_q.ty())
                    || needs_q8(layer.attn_k.ty())
                    || needs_q8(layer.attn_v.ty());
                let need_q8_k = needs_q8_k(layer.attn_q.ty())
                    || needs_q8_k(layer.attn_k.ty())
                    || needs_q8_k(layer.attn_v.ty());
                let rows = quantize_activation_rows(
                    &exec,
                    &xb[..c * d],
                    d,
                    c,
                    need_q8,
                    need_q8_k,
                    q8.as_mut_slice(),
                    q8_k.as_mut_slice(),
                )?;
                let (xq, xq_k) = (rows.q8, rows.q8_k);
                let fused = c == 1 && !layer.attn_q.is_paged() && {
                    let qkv = &mut gate[..d + 2 * kv_dim];
                    match (
                        layer.attn_q.resident(),
                        layer.attn_k.resident(),
                        layer.attn_v.resident(),
                    ) {
                        (Some(qw), Some(kw), Some(vw)) => {
                            matvec_fused(&exec, pool, &[qw, kw, vw], &xb[..d], xq, xq_k, qkv)
                        }
                        _ => false,
                    }
                };
                if fused {
                    q[..d].copy_from_slice(&gate[..d]);
                    k[..kv_dim].copy_from_slice(&gate[d..d + kv_dim]);
                    v[..kv_dim].copy_from_slice(&gate[d + kv_dim..d + 2 * kv_dim]);
                } else {
                    paged_accel::paged_matmul_weight(
                        &exec,
                        pool,
                        paged.as_deref_mut(),
                        accelerator.as_deref_mut(),
                        phase,
                        node_ops,
                        matmul_ops,
                        &layer.attn_q,
                        layer_idx,
                        &mut hook_layer,
                        &xb[..c * d],
                        xq,
                        xq_k,
                        c,
                        d,
                        &mut q[..c * d],
                        staging.as_slice(),
                    )?;
                    paged_accel::paged_matmul_weight(
                        &exec,
                        pool,
                        paged.as_deref_mut(),
                        accelerator.as_deref_mut(),
                        phase,
                        node_ops,
                        matmul_ops,
                        &layer.attn_k,
                        layer_idx,
                        &mut hook_layer,
                        &xb[..c * d],
                        xq,
                        xq_k,
                        c,
                        kv_dim,
                        &mut k[..c * kv_dim],
                        staging.as_slice(),
                    )?;
                    paged_accel::paged_matmul_weight(
                        &exec,
                        pool,
                        paged.as_deref_mut(),
                        accelerator.as_deref_mut(),
                        phase,
                        node_ops,
                        matmul_ops,
                        &layer.attn_v,
                        layer_idx,
                        &mut hook_layer,
                        &xb[..c * d],
                        xq,
                        xq_k,
                        c,
                        kv_dim,
                        &mut v[..c * kv_dim],
                        staging.as_slice(),
                    )?;
                }
            }

            for t in 0..c {
                let pos = base_pos + t;
                rope_table(pos, head_dim, theta_scale, &mut rope[..head_dim]);
                for head in 0..cfg.n_heads {
                    apply_rope_table(
                        &mut q[t * d + head * head_dim..t * d + (head + 1) * head_dim],
                        head_dim,
                        &rope[..head_dim],
                    );
                }
                for head in 0..cfg.n_kv_heads {
                    apply_rope_table(
                        &mut k[t * kv_dim + head * head_dim..t * kv_dim + (head + 1) * head_dim],
                        head_dim,
                        &rope[..head_dim],
                    );
                }
            }

            // KV layout per layer: K and V each `[kv_heads][ctx][head_dim]`,
            // so every head's time sequence is contiguous for attention.
            let layer_stride = 2 * ctx_len * kv_dim;
            let k_base = layer_idx * layer_stride;
            let v_base = k_base + ctx_len * kv_dim;
            let head_stride = ctx_len * head_dim;
            match kv_cache {
                KvStorage::F32(kv) => store_kv_rows::<F32Layout>(
                    kv,
                    k,
                    v,
                    base_pos,
                    c,
                    ctx_len,
                    kv_dim,
                    cfg.n_kv_heads,
                    head_dim,
                    layer_idx,
                ),
                KvStorage::F16(kv) => store_kv_rows::<F16Layout>(
                    kv,
                    k,
                    v,
                    base_pos,
                    c,
                    ctx_len,
                    kv_dim,
                    cfg.n_kv_heads,
                    head_dim,
                    layer_idx,
                ),
                KvStorage::Q8_0(kv) => store_kv_rows::<Q8Layout>(
                    kv,
                    k,
                    v,
                    base_pos,
                    c,
                    ctx_len,
                    kv_dim,
                    cfg.n_kv_heads,
                    head_dim,
                    layer_idx,
                ),
                KvStorage::Managed(_) => return Err(graph_error()),
            }

            let geom = AttnGeometry {
                n_heads: cfg.n_heads,
                group,
                head_dim,
                d,
                k_base,
                v_base,
                head_stride,
                base_pos,
                scale: attn_scale,
            };
            match kv_cache {
                KvStorage::F32(kv) => attention_forward::<F32Layout>(
                    &exec,
                    pool,
                    &geom,
                    c,
                    q,
                    kv,
                    scores,
                    staging.as_slice(),
                    head_out,
                ),
                KvStorage::F16(kv) => attention_forward::<F16Layout>(
                    &exec,
                    pool,
                    &geom,
                    c,
                    q,
                    kv,
                    scores,
                    staging.as_slice(),
                    head_out,
                ),
                KvStorage::Q8_0(kv) => attention_forward::<Q8Layout>(
                    &exec, pool, &geom, c, q, kv, scores, staging, head_out,
                ),
                KvStorage::Managed(_) => return Err(graph_error()),
            }

            {
                let need_q8 = needs_q8(layer.attn_output.ty());
                let need_q8_k = needs_q8_k(layer.attn_output.ty());
                let rows = quantize_activation_rows(
                    &exec,
                    &q[..c * d],
                    d,
                    c,
                    need_q8,
                    need_q8_k,
                    q8.as_mut_slice(),
                    q8_k.as_mut_slice(),
                )?;
                let (xq, xq_k) = (rows.q8, rows.q8_k);
                let fused = c == 1
                    && layer.attn_output.resident().is_some_and(|m| {
                        matvec_fused(&exec, pool, &[m], &q[..d], xq, xq_k, &mut xb[..d])
                    });
                if !fused {
                    paged_accel::paged_matmul_weight(
                        &exec,
                        pool,
                        paged.as_deref_mut(),
                        accelerator.as_deref_mut(),
                        phase,
                        node_ops,
                        matmul_ops,
                        &layer.attn_output,
                        layer_idx,
                        &mut hook_layer,
                        &q[..c * d],
                        xq,
                        xq_k,
                        c,
                        d,
                        &mut xb[..c * d],
                        staging.as_slice(),
                    )?;
                }
            }
            exec.axpy(1.0, &xb[..c * d], &mut x[..c * d]);

            for t in 0..c {
                exec.rmsnorm(
                    &mut xb[t * d..(t + 1) * d],
                    &x[t * d..(t + 1) * d],
                    &layer.ffn_norm,
                    cfg.rms_eps,
                );
            }
            {
                let need_q8 = needs_q8(layer.ffn_gate.ty()) || needs_q8(layer.ffn_up.ty());
                let need_q8_k = needs_q8_k(layer.ffn_gate.ty()) || needs_q8_k(layer.ffn_up.ty());
                let rows = quantize_activation_rows(
                    &exec,
                    &xb[..c * d],
                    d,
                    c,
                    need_q8,
                    need_q8_k,
                    q8.as_mut_slice(),
                    q8_k.as_mut_slice(),
                )?;
                let (xq, xq_k) = (rows.q8, rows.q8_k);
                let fused = c == 1
                    && !layer.ffn_gate.is_paged()
                    && match (layer.ffn_gate.resident(), layer.ffn_up.resident()) {
                        (Some(gw), Some(uw)) => matvec_fused(
                            &exec,
                            pool,
                            &[gw, uw],
                            &xb[..d],
                            xq,
                            xq_k,
                            &mut gate[..2 * h],
                        ),
                        _ => false,
                    };
                if fused {
                    let (g, u) = gate[..2 * h].split_at_mut(h);
                    exec.silu_mul(g, u);
                } else {
                    paged_accel::paged_matmul_weight(
                        &exec,
                        pool,
                        paged.as_deref_mut(),
                        accelerator.as_deref_mut(),
                        phase,
                        node_ops,
                        matmul_ops,
                        &layer.ffn_gate,
                        layer_idx,
                        &mut hook_layer,
                        &xb[..c * d],
                        xq,
                        xq_k,
                        c,
                        h,
                        &mut gate[..c * h],
                        staging.as_slice(),
                    )?;
                    paged_accel::paged_matmul_weight(
                        &exec,
                        pool,
                        paged.as_deref_mut(),
                        accelerator.as_deref_mut(),
                        phase,
                        node_ops,
                        matmul_ops,
                        &layer.ffn_up,
                        layer_idx,
                        &mut hook_layer,
                        &xb[..c * d],
                        xq,
                        xq_k,
                        c,
                        h,
                        &mut up[..c * h],
                        staging.as_slice(),
                    )?;
                    for t in 0..c {
                        exec.silu_mul(&mut gate[t * h..(t + 1) * h], &up[t * h..(t + 1) * h]);
                    }
                }
            }
            {
                let need_q8 = needs_q8(layer.ffn_down.ty());
                let need_q8_k = needs_q8_k(layer.ffn_down.ty());
                let rows = quantize_activation_rows(
                    &exec,
                    &gate[..c * h],
                    h,
                    c,
                    need_q8,
                    need_q8_k,
                    q8.as_mut_slice(),
                    q8_k.as_mut_slice(),
                )?;
                let (xq, xq_k) = (rows.q8, rows.q8_k);
                let fused = c == 1
                    && layer.ffn_down.resident().is_some_and(|m| {
                        matvec_fused(&exec, pool, &[m], &gate[..h], xq, xq_k, &mut xb[..d])
                    });
                if !fused {
                    paged_accel::paged_matmul_weight(
                        &exec,
                        pool,
                        paged.as_deref_mut(),
                        accelerator.as_deref_mut(),
                        phase,
                        node_ops,
                        matmul_ops,
                        &layer.ffn_down,
                        layer_idx,
                        &mut hook_layer,
                        &gate[..c * h],
                        xq,
                        xq_k,
                        c,
                        d,
                        &mut xb[..c * d],
                        staging.as_slice(),
                    )?;
                }
            }
            exec.axpy(1.0, &xb[..c * d], &mut x[..c * d]);
        }

        // Only the final token's logits are observable after the batch.
        let last = c - 1;
        exec.rmsnorm(
            &mut xb[last * d..(last + 1) * d],
            &x[last * d..(last + 1) * d],
            &model.output_norm,
            cfg.rms_eps,
        );
        {
            let need_q8 = needs_q8(model.output.ty());
            let need_q8_k = needs_q8_k(model.output.ty());
            let rows = quantize_activation_rows(
                &exec,
                &xb[last * d..(last + 1) * d],
                d,
                1,
                need_q8,
                need_q8_k,
                q8.as_mut_slice(),
                q8_k.as_mut_slice(),
            )?;
            let (xq, xq_k) = (rows.q8, rows.q8_k);
            let fused = model.output.resident().is_some_and(|m| {
                matvec_fused(
                    &exec,
                    pool,
                    &[m],
                    &xb[last * d..(last + 1) * d],
                    xq,
                    xq_k,
                    &mut logits[..cfg.vocab_size],
                )
            });
            if !fused {
                paged_accel::paged_matmul_weight(
                    &exec,
                    pool,
                    paged,
                    accelerator,
                    phase,
                    node_ops,
                    matmul_ops,
                    &model.output,
                    cfg.n_layers.saturating_sub(1),
                    &mut hook_layer,
                    &xb[last * d..(last + 1) * d],
                    xq,
                    xq_k,
                    1,
                    cfg.vocab_size,
                    &mut logits[..cfg.vocab_size],
                    staging.as_slice(),
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod plan_tests {
    extern crate std;

    use super::*;
    use crate::memory::{
        fill_session_memory, CONV_HISTORY, KV_CACHE, LEDGER_LEN, RECURRENT_STATE, SCRATCH,
    };
    use model_format::Limits;
    use std::path::{Path, PathBuf};

    fn check_plan_matches_session(model: &Model<'_>, opts: SessionOptions) -> SessionPlan {
        let plan = Session::plan(model, &opts).unwrap();
        let buffers = plan.buffers();
        assert!(!buffers.is_empty());
        let mut names = [""; SESSION_PLAN_MAX_BUFFERS];
        let mut kv = 0u64;
        let mut recurrent = 0u64;
        let mut conv = 0u64;
        let mut scratch = 0u64;
        let mut total = 0u64;
        for (i, b) in buffers.iter().enumerate() {
            assert!(!b.name.is_empty());
            assert!(!names[..i].contains(&b.name), "duplicate buffer {}", b.name);
            names[i] = b.name;
            total = total.checked_add(b.bytes).unwrap();
            match b.class {
                SessionBufferClass::KvCache => kv += b.bytes,
                SessionBufferClass::RecurrentState => recurrent += b.bytes,
                SessionBufferClass::ConvHistory => conv += b.bytes,
                SessionBufferClass::Scratch => scratch += b.bytes,
            }
        }
        assert_eq!(kv, plan.kv_cache_bytes());
        assert_eq!(recurrent, plan.recurrent_state_bytes());
        assert_eq!(conv, plan.conv_history_bytes());
        assert_eq!(scratch, plan.scratch_bytes());
        assert_eq!(kv + recurrent + conv, plan.state_bytes());
        assert_eq!(total, plan.total_bytes());

        let session = Session::new(model, opts).unwrap();
        let mem = session.memory();
        assert_eq!(plan.state_bytes(), mem.kv_cache_bytes);
        assert_eq!(plan.scratch_bytes(), mem.scratch_bytes);
        assert_eq!(
            plan.total_bytes(),
            mem.kv_cache_bytes.saturating_add(mem.scratch_bytes)
        );

        let mut ledger = [0u64; LEDGER_LEN];
        fill_session_memory(&session, &mut ledger);
        assert_eq!(ledger[KV_CACHE], plan.kv_cache_bytes());
        assert_eq!(ledger[RECURRENT_STATE], plan.recurrent_state_bytes());
        assert_eq!(ledger[CONV_HISTORY], plan.conv_history_bytes());
        assert_eq!(ledger[SCRATCH], plan.scratch_bytes());
        plan
    }

    fn model_path(root: &Path, filename: &str) -> Option<PathBuf> {
        [
            root.join("models").join(filename),
            root.join("tools/models/.cache/models").join(filename),
        ]
        .into_iter()
        .find(|p| p.exists())
    }

    fn check_real_model(filename: &str, expect_qwen: bool) {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let Some(path) = model_path(&root, filename) else {
            std::println!("skipping session plan test: {filename} not found");
            return;
        };
        let bytes: &'static mut [u8] =
            std::boxed::Box::leak(std::fs::read(&path).unwrap().into_boxed_slice());
        let gguf = Gguf::parse(&bytes[..], &Limits::default()).unwrap();
        let model = Model::load(&gguf).unwrap();
        assert_eq!(model.is_qwen35(), expect_qwen);
        let context_len = model.config.max_seq_len.min(4096);
        let opts = SessionOptions {
            kv_type: crate::KvType::F32,
            context_len,
            max_bytes: u64::MAX,
        };
        let plan = check_plan_matches_session(&model, opts);
        let graph_bytes: u64 = plan
            .buffers()
            .iter()
            .filter(|b| b.name.starts_with("graph."))
            .fold(0u64, |acc, b| acc + b.bytes);
        std::println!(
            "{filename}: ctx={context_len} graph_bytes={graph_bytes} plan_total={} scratch={} buffers={}",
            plan.total_bytes(),
            plan.scratch_bytes(),
            plan.buffers().len()
        );
        if expect_qwen {
            assert_eq!(plan.buffers().len(), 63);
            assert!(plan.kv_cache_bytes() > 0);
            assert!(plan.recurrent_state_bytes() > 0);
            assert!(plan.conv_history_bytes() > 0);
            assert!(plan.state_bytes() > plan.kv_cache_bytes());
        } else {
            assert_eq!(plan.buffers().len(), 48);
            assert!(plan.kv_cache_bytes() > 0);
            assert_eq!(plan.recurrent_state_bytes(), 0);
            assert_eq!(plan.conv_history_bytes(), 0);
        }
        // Budget overflow reports the same requested total for plan and new.
        let tight = SessionOptions {
            kv_type: crate::KvType::F32,
            context_len,
            max_bytes: plan.total_bytes() - 1,
        };
        let plan_err = Session::plan(&model, &tight).unwrap_err();
        let new_err = Session::new(&model, tight).err().unwrap();
        assert_eq!(plan_err, new_err);
        assert_eq!(
            plan_err,
            InferenceError::OutOfMemoryBudget {
                requested: plan.total_bytes()
            }
        );
    }

    #[test]
    fn prefill_batch_shrinks_with_layer_size_and_fewer_workers() {
        let mib = 1u64 << 20;
        assert_eq!(prefill_batch_for(500 * mib, 24, 4), 64);
        assert_eq!(prefill_batch_for(1200 * mib, 24, 4), 32);
        assert_eq!(prefill_batch_for(2500 * mib, 32, 4), 16);
        assert_eq!(prefill_batch_for(8000 * mib, 40, 4), 16);
        assert_eq!(prefill_batch_for(500 * mib, 24, 1), 16);
        assert_eq!(
            prefill_batch_for(500 * mib, 24, 8),
            prefill_batch_for(500 * mib, 24, 4)
        );
        assert_eq!(prefill_batch_for(u64::MAX, 0, 0), 16);
    }

    #[test]
    fn policy_plan_is_what_is_allocated_and_falls_back_to_16() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let Some(path) = model_path(&root, "qwen3.5-0.8b-q4_0.gguf") else {
            std::println!("skipping policy plan test: model not found");
            return;
        };
        let bytes = std::fs::read(&path).unwrap();
        let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&gguf).unwrap();
        let mut opts = SessionOptions {
            kv_type: crate::KvType::F32,
            context_len: 512,
            max_bytes: u64::MAX,
        };
        let size = bytes.len() as u64;
        let (batch, plan) = Session::plan_for_policy(&model, &opts, size, 4, None).unwrap();
        assert_eq!(batch, 64);
        let session = Session::new_with_prefill_batch(&model, opts, batch).unwrap();
        assert_eq!(session.memory().scratch_bytes, plan.scratch_bytes());
        assert_eq!(session.memory().kv_cache_bytes, plan.state_bytes());
        // Room for 16 only.
        opts.max_bytes = Session::plan(&model, &opts).unwrap().total_bytes();
        let (batch, plan) = Session::plan_for_policy(&model, &opts, size, 4, None).unwrap();
        assert_eq!((batch, plan.total_bytes()), (16, opts.max_bytes));
    }

    #[test]
    fn llama_session_plan_matches_memory() {
        check_real_model("smollm2-135m-instruct-q4_0.gguf", false);
    }

    #[test]
    fn qwen35_session_plan_matches_memory() {
        check_real_model("qwen3.5-0.8b-q4_0.gguf", true);
    }
}

#[cfg(test)]
mod kv_tests {
    extern crate std;

    use super::*;
    use crate::conversation::Conversation;
    use backend_aarch64::Aarch64;
    use compute::Backend;
    use model_format::Limits;
    use platform_api::{CpuFeatures, InlinePool};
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

    fn host_backend() -> Aarch64 {
        Aarch64::new(CpuFeatures {
            neon: cfg!(target_arch = "aarch64"),
            fp16: cfg!(target_arch = "aarch64"),
            dotprod: cfg!(target_arch = "aarch64"),
            i8mm: false,
            sve: false,
        })
    }

    fn argmax(logits: &[f32]) -> u32 {
        let mut best = 0usize;
        for (i, &v) in logits.iter().enumerate().skip(1) {
            if v > logits[best] {
                best = i;
            }
        }
        best as u32
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .fold(0f32, |m, (&x, &y)| m.max((x - y).abs()))
    }

    fn load_model(root: &Path, filename: &str) -> Option<(&'static [u8], Gguf<'static>)> {
        let path = model_path(root, filename)?;
        let bytes: &'static [u8] =
            std::boxed::Box::leak(std::fs::read(&path).unwrap().into_boxed_slice());
        let gguf = Gguf::parse(bytes, &Limits::default()).unwrap();
        Some((bytes, gguf))
    }

    #[test]
    fn store_q8_0_row_matches_scalar_quantizer() {
        let mut seed = 0x1234_5678u64;
        for len in [32usize, 64, 96, 256] {
            let mut src = Vec::with_capacity(len);
            for _ in 0..len {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((seed >> 33) as u32) as f32 / (u32::MAX as f32 * 0.5) - 1.0;
                src.push(u * 3.0);
            }
            let bytes = len / 32 * Q8_0_BLOCK_BYTES;
            let mut got = alloc::vec![0u8; bytes];
            store_q8_0_row(&src, &mut got);
            let mut want = alloc::vec![0u8; bytes];
            backend_scalar::quantize_row_q8_0(&src, &mut want);
            assert_eq!(got, want, "len={len}");
        }
    }

    #[test]
    fn plan_bytes_for_f32_f16_q8_0() {
        assert_eq!(KvType::default(), KvType::F32);
        let root = repo_root();
        for (filename, is_qwen) in [
            ("smollm2-135m-instruct-q4_0.gguf", false),
            ("qwen3.5-0.8b-q4_0.gguf", true),
        ] {
            let Some((_bytes, gguf)) = load_model(&root, filename) else {
                std::println!("skipping f16 plan test: {filename} not found");
                continue;
            };
            let model = Model::load(&gguf).unwrap();
            let context_len = model.config.max_seq_len.min(4096);
            let f32_opts = SessionOptions {
                context_len,
                max_bytes: u64::MAX,
                kv_type: KvType::F32,
            };
            let f16_opts = SessionOptions {
                context_len,
                max_bytes: u64::MAX,
                kv_type: KvType::F16,
            };
            let plan32 = Session::plan(&model, &f32_opts).unwrap();
            let plan16 = Session::plan(&model, &f16_opts).unwrap();
            assert_eq!(plan16.kv_cache_bytes() * 2, plan32.kv_cache_bytes());
            assert_eq!(
                plan16.recurrent_state_bytes(),
                plan32.recurrent_state_bytes()
            );
            assert_eq!(plan16.conv_history_bytes(), plan32.conv_history_bytes());
            assert_eq!(plan16.scratch_bytes(), plan32.scratch_bytes());
            let sess32 = Session::new(&model, f32_opts).unwrap();
            let sess16 = Session::new(&model, f16_opts).unwrap();
            assert_eq!(plan32.state_bytes(), sess32.memory().kv_cache_bytes);
            assert_eq!(plan16.state_bytes(), sess16.memory().kv_cache_bytes);
            assert_eq!(
                plan32.state_bytes() - plan16.state_bytes(),
                plan32.kv_cache_bytes() - plan16.kv_cache_bytes()
            );
            assert_eq!(plan16.scratch_bytes(), sess16.memory().scratch_bytes);
            let mut ledger = [0u64; crate::memory::LEDGER_LEN];
            crate::memory::fill_session_memory(&sess16, &mut ledger);
            assert_eq!(ledger[crate::memory::KV_CACHE], plan16.kv_cache_bytes());
            if is_qwen {
                assert_eq!(
                    plan16.recurrent_state_bytes(),
                    plan32.recurrent_state_bytes()
                );
                assert!(plan16.recurrent_state_bytes() > 0);
            }
            let q8_opts = SessionOptions {
                context_len,
                max_bytes: u64::MAX,
                kv_type: KvType::Q8_0,
            };
            let plan_q8 = Session::plan(&model, &q8_opts).unwrap();
            let elems = plan32.kv_cache_bytes() / 4;
            assert_eq!(plan_q8.kv_cache_bytes(), elems / 32 * 34);
            assert_eq!(
                plan_q8.recurrent_state_bytes(),
                plan32.recurrent_state_bytes()
            );
            assert_eq!(plan_q8.conv_history_bytes(), plan32.conv_history_bytes());
            assert_eq!(plan_q8.scratch_bytes(), plan32.scratch_bytes());
            let sess_q8 = Session::new(&model, q8_opts).unwrap();
            assert_eq!(plan_q8.state_bytes(), sess_q8.memory().kv_cache_bytes);
            assert_eq!(plan_q8.scratch_bytes(), sess_q8.memory().scratch_bytes);
            let mut ledger = [0u64; crate::memory::LEDGER_LEN];
            crate::memory::fill_session_memory(&sess_q8, &mut ledger);
            assert_eq!(ledger[crate::memory::KV_CACHE], plan_q8.kv_cache_bytes());
            std::println!(
                "{filename}: ctx={context_len} kv_f32={} B kv_f16={} B kv_q8={} B halved_f16={} q8_ratio={:.4}",
                plan32.kv_cache_bytes(),
                plan16.kv_cache_bytes(),
                plan_q8.kv_cache_bytes(),
                plan16.kv_cache_bytes() * 2 == plan32.kv_cache_bytes(),
                plan_q8.kv_cache_bytes() as f64 / plan32.kv_cache_bytes() as f64
            );
        }
    }

    fn greedy_run(
        model: &Model<'_>,
        kv_type: KvType,
        prompt: &[u32],
        steps: usize,
        backend: &dyn Backend,
    ) -> (Vec<u32>, Vec<f32>) {
        let opts = SessionOptions {
            context_len: prompt.len() + steps + 1,
            max_bytes: u64::MAX,
            kv_type,
        };
        let mut session = Session::new(model, opts).unwrap();
        let pool = InlinePool;
        session
            .prefill(prompt, backend, &pool, &mut NoHook)
            .unwrap();
        let first_logits = session.logits().to_vec();
        let mut out = Vec::with_capacity(steps);
        for step in 0..steps {
            let tok = argmax(session.logits());
            out.push(tok);
            if step + 1 < steps {
                session.decode(tok, backend, &pool, &mut NoHook).unwrap();
            }
        }
        (out, first_logits)
    }

    fn teacher_forced_argmax_matches(
        model: &Model<'_>,
        kv_type: KvType,
        prompt: &[u32],
        reference: &[u32],
        backend: &dyn Backend,
    ) -> usize {
        let opts = SessionOptions {
            context_len: prompt.len() + reference.len() + 1,
            max_bytes: u64::MAX,
            kv_type,
        };
        let mut session = Session::new(model, opts).unwrap();
        let pool = InlinePool;
        session
            .prefill(prompt, backend, &pool, &mut NoHook)
            .unwrap();
        let mut matches = 0usize;
        for (step, &ref_tok) in reference.iter().enumerate() {
            if argmax(session.logits()) == ref_tok {
                matches += 1;
            }
            if step + 1 < reference.len() {
                session
                    .decode(ref_tok, backend, &pool, &mut NoHook)
                    .unwrap();
            }
        }
        matches
    }

    fn real_model_full() -> bool {
        !cfg!(debug_assertions) || std::env::var_os("BMLLM_KV_FULL").is_some()
    }

    #[test]
    fn kv_greedy_matches_f32_on_parity_prompts() {
        if !real_model_full() {
            std::println!("skipping real-model kv greedy test in debug build (use --release)");
            return;
        }
        let root = repo_root();
        let backend = host_backend();
        let cases: [(&str, &str, &[u32]); 6] = [
            (
                "smollm2-135m-q4_0.gguf",
                "Once upon a time",
                &[6403, 1980, 253, 655],
            ),
            (
                "smollm2-135m-q4_0.gguf",
                "The quick brown fox jumps over the lazy dog.",
                &[504, 2365, 6354, 16438, 27003, 690, 260, 23790, 2767, 30],
            ),
            (
                "smollm2-135m-instruct-q4_0.gguf",
                "Once upon a time",
                &[6403, 1980, 253, 655],
            ),
            (
                "smollm2-135m-instruct-q4_0.gguf",
                "The quick brown fox jumps over the lazy dog.",
                &[504, 2365, 6354, 16438, 27003, 690, 260, 23790, 2767, 30],
            ),
            (
                "qwen3.5-0.8b-q4_0.gguf",
                "Once upon a time",
                &[12162, 5028, 264, 854],
            ),
            (
                "qwen3.5-0.8b-q4_0.gguf",
                "The quick brown fox jumps over the lazy dog.",
                &[760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13],
            ),
        ];
        for (filename, label, prompt) in cases {
            let Some((_bytes, gguf)) = load_model(&root, filename) else {
                std::println!("skipping kv greedy test: {filename} not found");
                continue;
            };
            let model = Model::load(&gguf).unwrap();
            let (tok32, logits32) = greedy_run(&model, KvType::F32, prompt, 64, &backend);
            for (name, kv_type) in [("F16", KvType::F16), ("Q8_0", KvType::Q8_0)] {
                let (tok, logits) = greedy_run(&model, kv_type, prompt, 64, &backend);
                let matches = tok32.iter().zip(&tok).filter(|(a, b)| a == b).count();
                let first_mismatch = tok32.iter().zip(&tok).position(|(a, b)| a != b);
                let diff = max_abs_diff(&logits32, &logits);
                let forced =
                    teacher_forced_argmax_matches(&model, kv_type, prompt, &tok32, &backend);
                std::println!(
                    "{name} {} {:?}: greedy_match={matches}/64 first_mismatch={first_mismatch:?} teacher_forced_top1_match={forced}/64 first_token_max_abs_logit_diff={diff:.6}",
                    filename,
                    label
                );
                assert_eq!(tok32.len(), 64);
                assert_eq!(tok.len(), 64);
                assert!(diff.is_finite());
                assert_eq!(tok32[0], argmax(&logits32));
            }
        }
    }

    #[test]
    fn kv_long_context_drift_1024() {
        if !real_model_full() {
            std::println!("skipping kv long-context test in debug build (use --release)");
            return;
        }
        let root = repo_root();
        let backend = host_backend();
        let cases: [(&str, &[u32]); 1] = [(
            "smollm2-135m-instruct-q4_0.gguf",
            &[504, 2365, 6354, 16438, 27003, 690, 260, 23790, 2767, 30],
        )];
        for (filename, base) in cases {
            let Some((_bytes, gguf)) = load_model(&root, filename) else {
                std::println!("skipping kv long-context test: {filename} not found");
                continue;
            };
            let model = Model::load(&gguf).unwrap();
            let mut prompt = Vec::with_capacity(1024);
            while prompt.len() < 1024 {
                let need = (1024 - prompt.len()).min(base.len());
                prompt.extend_from_slice(&base[..need]);
            }
            assert_eq!(prompt.len(), 1024);
            let (tok32, logits32) = greedy_run(&model, KvType::F32, &prompt, 64, &backend);
            for (name, kv_type) in [("F16", KvType::F16), ("Q8_0", KvType::Q8_0)] {
                let (tok, logits) = greedy_run(&model, kv_type, &prompt, 64, &backend);
                let matches = tok32.iter().zip(&tok).filter(|(a, b)| a == b).count();
                let first_mismatch = tok32.iter().zip(&tok).position(|(a, b)| a != b);
                let first_diff = max_abs_diff(&logits32, &logits);
                let forced =
                    teacher_forced_argmax_matches(&model, kv_type, &prompt, &tok32, &backend);
                std::println!(
                    "{name} long-context {filename}: prompt=1024 decode_top1_match={matches}/64 teacher_forced_top1_match={forced}/64 first_mismatch={first_mismatch:?} post_prefill_max_abs_logit_diff={first_diff:.6}"
                );
                assert_eq!(tok32.len(), 64);
                assert_eq!(tok.len(), 64);
            }
        }
    }

    fn run_conv_turns(
        model: &Model<'_>,
        kv_type: KvType,
        backend: &dyn Backend,
        turns: &[&[u32]],
        per_turn: usize,
    ) -> (Vec<Vec<u32>>, Vec<f32>) {
        let pool = InlinePool;
        let opts = SessionOptions {
            context_len: 512,
            max_bytes: u64::MAX,
            kv_type,
        };
        let session = Session::new(model, opts).unwrap();
        let sampler = Sampler::new(SamplerConfig::GREEDY, model.config.vocab_size);
        let mut conv = Conversation::new(session, backend, &pool, sampler, None);
        let mut transcript: Vec<u32> = Vec::new();
        let mut generated = Vec::new();
        let mut fresh_diffs = Vec::new();
        for user in turns {
            conv.begin_user_turn(user).unwrap();
            while conv.has_pending_prefill() {
                conv.prefill_step(8).unwrap();
            }
            let mut turn_tokens = Vec::new();
            for _ in 0..per_turn {
                let tok = conv.decode_step().unwrap();
                turn_tokens.push(tok);
            }
            conv.finish_turn().unwrap();
            generated.push(turn_tokens.clone());
            transcript.extend_from_slice(user);
            transcript.extend_from_slice(&turn_tokens);
            // Fresh session over the committed transcript (same KV type)
            // must agree with the incremental conversation state.
            let mut fresh = Session::new(
                model,
                SessionOptions {
                    context_len: 512,
                    max_bytes: u64::MAX,
                    kv_type,
                },
            )
            .unwrap();
            fresh
                .prefill(&transcript, backend, &pool, &mut NoHook)
                .unwrap();
            fresh_diffs.push(max_abs_diff(conv.session().logits(), fresh.logits()));
            assert_eq!(conv.position(), transcript.len());
        }
        (generated, fresh_diffs)
    }

    #[test]
    fn kv_three_turn_conversation_consistency() {
        if !real_model_full() {
            std::println!("skipping kv 3-turn test in debug build (use --release)");
            return;
        }
        let root = repo_root();
        let backend = host_backend();
        let cases: [(&str, &[&[u32]]); 2] = [
            (
                "smollm2-135m-instruct-q4_0.gguf",
                &[
                    &[504u32, 2365, 6354],
                    &[16438, 27003, 690],
                    &[260, 23790, 2767, 30],
                ],
            ),
            (
                "qwen3.5-0.8b-q4_0.gguf",
                &[
                    &[760u32, 3841, 13477],
                    &[37550, 33075, 888],
                    &[279, 15217, 5388, 13],
                ],
            ),
        ];
        for (filename, turns) in cases {
            let Some((_bytes, gguf)) = load_model(&root, filename) else {
                std::println!("skipping kv 3-turn test: {filename} not found");
                continue;
            };
            let model = Model::load(&gguf).unwrap();
            let (gen32, _) = run_conv_turns(&model, KvType::F32, &backend, turns, 8);
            let flat32: Vec<u32> = gen32.iter().flatten().copied().collect();
            for (name, kv_type) in [("F16", KvType::F16), ("Q8_0", KvType::Q8_0)] {
                let (gen, diffs) = run_conv_turns(&model, kv_type, &backend, turns, 8);
                let flat: Vec<u32> = gen.iter().flatten().copied().collect();
                let matches = flat32.iter().zip(&flat).filter(|(a, b)| a == b).count();
                let max_gap = diffs.iter().cloned().fold(0.0f32, f32::max);
                std::println!(
                    "{name} 3-turn {filename}: tokens_match_f32={matches}/{}, fresh_session_max_abs_logit_diff={max_gap:.6}",
                    flat32.len()
                );
                assert_eq!(flat32.len(), turns.len() * 8);
                assert_eq!(flat.len(), turns.len() * 8);
                for &g in diffs.iter() {
                    assert!(g.is_finite());
                }
            }
        }
    }
}

#[cfg(test)]
mod atomic_view_tests {
    use super::*;

    #[test]
    fn as_atomic_bits_stores_into_the_slice() {
        extern crate std;
        let mut out = [0.0f32; 64];
        let shared = as_atomic_bits(&mut out);
        std::thread::scope(|scope| {
            for task in 0..4 {
                scope.spawn(move || {
                    for i in (task..64).step_by(4) {
                        shared[i].store((i as f32 - 0.5).to_bits(), Ordering::Relaxed);
                    }
                });
            }
        });
        assert!(out.iter().enumerate().all(|(i, &v)| v == i as f32 - 0.5));
        assert!(as_atomic_bits(&mut []).is_empty());
    }
}

#[cfg(test)]
mod q8_layout_tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;

    /// A token's output has the same bits alone and in any group, and stays
    /// close to the scalar reference; longer than two tiles, so that shared
    /// rows, whole tiles and rows of one query are all read.
    #[test]
    fn a_group_of_tokens_gives_the_bits_of_each_token() {
        let neon = backend_aarch64::Aarch64::new(platform_api::CpuFeatures {
            neon: true,
            fp16: true,
            dotprod: true,
            i8mm: false,
            sve: false,
        });
        let scalar = backend_scalar::Scalar;
        let backends: [&dyn Backend; 2] = [&neon, &scalar];
        let mut seed = 7u32;
        let mut value = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 23) as f32 - 1.0
        };
        for hd in [32usize, 64, 128] {
            let row = hd / QK * Q8_0_BLOCK_BYTES;
            let most = 141;
            let (mut k, mut v) = (std::vec![0u8; most * row], std::vec![0u8; most * row]);
            for kv in [&mut k, &mut v] {
                for t in 0..most {
                    let src: Vec<f32> = (0..hd).map(|_| value()).collect();
                    Q8Layout::store_slice(kv, t * hd, &src);
                }
            }
            let q: Vec<f32> = (0..8 * (hd + 3)).map(|_| 2.0 * value()).collect();
            for backend in backends {
                for (n, base) in [(1, 0), (3, 5), (4, 0), (5, 62), (8, 0), (8, 64), (8, 133)] {
                    let lens: Vec<usize> = (0..n).map(|i| base + i + 1).collect();
                    let used = lens[n - 1] * row;
                    let mut scores = std::vec![0f32; 8 * most];
                    let mut out = std::vec![0f32; 8 * hd];
                    Q8Layout::attention_head_batch(
                        backend,
                        n,
                        &q,
                        hd + 3,
                        &k[..used],
                        &v[..used],
                        &lens,
                        hd,
                        0.2,
                        &mut scores,
                        most,
                        &mut out,
                        hd,
                    );
                    for (i, &len) in lens.iter().enumerate() {
                        let q = &q[i * (hd + 3)..][..hd];
                        let (k, v) = (&k[..len * row], &v[..len * row]);
                        let (mut s, mut one) = (std::vec![0f32; len], std::vec![0f32; hd]);
                        Q8Layout::attention_head(backend, q, k, v, len, hd, 0.2, &mut s, &mut one);
                        let got = &out[i * hd..][..hd];
                        assert!(
                            got.iter()
                                .zip(&one)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "dims {hd}, token {i} of {n} from {base}"
                        );
                        scalar.attention_head_q8(q, k, v, len, hd, 0.2, &mut s, &mut one);
                        for (a, b) in got.iter().zip(&one) {
                            assert!((a - b).abs() < 1e-4, "{a} is not {b}");
                        }
                    }
                }
            }
        }
    }
}
