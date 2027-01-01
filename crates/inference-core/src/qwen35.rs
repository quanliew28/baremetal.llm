//! Qwen3.5 dense hybrid decoder (Gated DeltaNet + gated full attention).
//!
//! Scalar reference implementation. Weights are viewed zero-copy from the
//! GGUF buffer; all session state (attention KV cache, DeltaNet recurrent
//! state, causal-conv history and single-token scratch) is allocated up front
//! by [`Qwen35State::new`] with checked arithmetic and fallible allocation.
//!
//! The MTP / nextn layer (`block_count - nextn_predict_layers`) is ignored:
//! `Qwen35Config::n_layers` already counts only the trunk layers.

use alloc::boxed::Box;
use alloc::vec::Vec;
use backend_api::{Capabilities, CpuExecutor, FallbackPolicy, OpCounters, OpKind};
use compute::hadamard::{rotate_row, Rotation, Signs};
use compute::math::sqrtf;
use compute::{Backend, GgmlType, WeightMatrix, Q8_0_BLOCK_BYTES, Q8_K_BLOCK_BYTES, QK_K};
use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use exec_graph::{
    execute_planned, Alignment, AttentionHeadOp, AxpyOp, BackendId, BackendProfile,
    BackendResidency, BackendRunError, ConvSiluOp, DType, DeltaNetStepOp, EmbeddingOp, ExecError,
    ExecutionState, GatedSiluOp, Graph, GraphShape, HeadRmsNormOp, KvDType, KvStoreOp, L2NormOp,
    MatMulMode, MatMulOp, Node, NodeExecutor, NodeFlags, NodeIndex, NodeOp, PartialRopeOp,
    PlacementPlan, QuantizeRowQ8_0Op, QuantizeRowQ8_KOp, RmsNormOp, ScheduleLimits, ScheduleStats,
    ScheduledBackends, Scheduler, Shape, SigmoidMulOp, SiluMulOp, TensorId, TensorRole, TensorSpec,
    ThermalSnapshot, MAX_BACKENDS,
};
use model_format::hadamard::Hadamard;
use model_format::{Gguf, GgufError, Qwen35Config};
use platform_api::WorkerPool;

use crate::weights::{dequantize_token_row, map_paged_error, WeightRef};
use crate::{
    alloc_f32, alloc_u8, hybrid_node_measured, layer_matrix, layer_norm, layer_tensor_name,
    numerical_refusal_error, placement_phase_costs, placement_profiles, AcceleratedNodeExecutor,
    AcceleratorState, F32Layout, FallbackReason, GraphProducer, InferenceError, KvLayout,
    KvStorage, MemoryUsage, PlacementMode, PlacementPhase, PlacementPolicy, Q8Layout, RealGraph,
    SessionBufferClass, SessionOptions, SessionPlan, ShapeGraph, TemplateSizing,
};
use crate::{as_atomic_bits, ATTN_MAX_BATCH};

fn oom() -> InferenceError {
    InferenceError::OutOfMemoryBudget {
        requested: u64::MAX,
    }
}

fn mul(a: usize, b: usize) -> Result<usize, InferenceError> {
    a.checked_mul(b).ok_or_else(oom)
}

fn add(a: usize, b: usize) -> Result<usize, InferenceError> {
    a.checked_add(b).ok_or_else(oom)
}

/// Copies a flat F32 tensor whose GGML dimensions must match `dims` exactly.
fn load_f32_flat(g: &Gguf<'_>, name: &str, dims: &[u64]) -> Result<Vec<f32>, InferenceError> {
    let t = g
        .tensor(name)
        .ok_or(InferenceError::Model(GgufError::MissingTensor))?;
    if t.ty != GgmlType::F32 {
        return Err(InferenceError::Model(GgufError::UnsupportedTensorType {
            ggml_type: t.ty.id(),
        }));
    }
    if t.n_dims as usize != dims.len() {
        return Err(InferenceError::Model(GgufError::BadTensorShape));
    }
    let mut elems = 1u64;
    for (i, &want) in dims.iter().enumerate() {
        if t.dims[i] != want {
            return Err(InferenceError::Model(GgufError::BadTensorShape));
        }
        elems = elems
            .checked_mul(want)
            .ok_or(InferenceError::Model(GgufError::BadTensorShape))?;
    }
    let n = usize::try_from(elems).map_err(|_| InferenceError::Model(GgufError::BadTensorShape))?;
    let bytes = n
        .checked_mul(4)
        .ok_or(InferenceError::Model(GgufError::BadTensorShape))?;
    if t.data.len() != bytes {
        return Err(InferenceError::Model(GgufError::BadTensorShape));
    }
    let mut v = alloc_f32(n)?;
    compute::copy_f32_le(t.data, &mut v);
    Ok(v)
}

fn layer_f32_flat(
    g: &Gguf<'_>,
    layer: usize,
    suffix: &str,
    dims: &[u64],
) -> Result<Vec<f32>, InferenceError> {
    let mut buf = [0u8; 64];
    let end = layer_tensor_name(&mut buf, layer, suffix)
        .ok_or(InferenceError::Model(GgufError::MissingTensor))?;
    let name = core::str::from_utf8(&buf[..end])
        .map_err(|_| InferenceError::Model(GgufError::MissingTensor))?;
    load_f32_flat(g, name, dims)
}

#[derive(Debug)]
pub(crate) struct DeltaNetWeights<'a> {
    /// `attn_qkv_gate`: `[2*key_dim + 2*inner, dim]`, split `[qkv_mixed | z]`.
    /// Holds `attn_qkv` (`[2*key_dim + inner, dim]`) when `gate_part` is set.
    qkv_gate: WeightRef<'a>,
    /// `attn_gate` (`[inner, dim]`) for files that store the pair split.
    gate_part: Option<WeightRef<'a>>,
    /// `ssm_conv1d.weight`: `[conv_kernel, conv_channels]`, channel-major.
    conv: Vec<f32>,
    /// `ssm_a`: `[v_heads]`.
    ssm_a: Vec<f32>,
    /// `ssm_dt.bias`: `[v_heads]`.
    dt_bias: Vec<f32>,
    /// `ssm_beta_alpha`: `[2*v_heads, dim]`, rows `[beta | alpha]`.
    /// Holds `ssm_beta` (`[v_heads, dim]`) when `alpha_part` is set.
    beta_alpha: WeightRef<'a>,
    /// `ssm_alpha` (`[v_heads, dim]`) for files that store the pair split.
    alpha_part: Option<WeightRef<'a>>,
    /// `ssm_norm`: `[state_size]`.
    ssm_norm: Vec<f32>,
    /// `ssm_out`: `[dim, inner]`.
    ssm_out: WeightRef<'a>,
    /// Index into the recurrent-state arrays.
    slot: usize,
}

#[derive(Debug)]
pub(crate) struct AttnWeights<'a> {
    /// `attn_q`: `[n_heads * 2 * head_dim, dim]`, per-head `[q | gate]`.
    q: WeightRef<'a>,
    /// `attn_k`: `[n_kv_heads * head_dim, dim]`.
    k: WeightRef<'a>,
    /// `attn_v`: `[n_kv_heads * head_dim, dim]`.
    v: WeightRef<'a>,
    /// `attn_q_norm`: `[head_dim]`.
    q_norm: Vec<f32>,
    /// `attn_k_norm`: `[head_dim]`.
    k_norm: Vec<f32>,
    /// `attn_output`: `[dim, n_heads * head_dim]`.
    out: WeightRef<'a>,
    /// Index into the attention KV-cache layers.
    slot: usize,
}

#[derive(Debug)]
pub(crate) enum LayerKind<'a> {
    Recurrent(DeltaNetWeights<'a>),
    Attention(AttnWeights<'a>),
}

#[derive(Debug)]
pub(crate) struct Layer<'a> {
    attn_norm: Vec<f32>,
    post_attention_norm: Vec<f32>,
    ffn_gate: WeightRef<'a>,
    ffn_up: WeightRef<'a>,
    ffn_down: WeightRef<'a>,
    kind: LayerKind<'a>,
    /// Rotation of each quantized matmul input ([`SITE_INPUT`] and so on), as
    /// an index into [`Qwen35Weights::hadamard`].
    rotated: [Option<usize>; 4],
}

/// Quantize steps of one layer: the mixer input, the mixer output projection
/// input, the FFN input and the `ffn_down` input.
const SITE_INPUT: usize = 0;
const SITE_MIX: usize = 1;
const SITE_FFN: usize = 2;
const SITE_DOWN: usize = 3;

/// Qwen3.5 trunk weights viewed zero-copy from a GGUF buffer (resident) or
/// as header descriptors resolved through the caller's paged provider.
#[derive(Debug)]
pub(crate) struct Qwen35Weights<'a> {
    pub(crate) cfg: Qwen35Config,
    token_embd: WeightRef<'a>,
    output: WeightRef<'a>,
    output_norm: Vec<f32>,
    layers: Vec<Layer<'a>>,
    /// Optional MTP/nextn block loaded when the model declares one. Shared
    /// trunk embedding/output views are kept in sync by the visitor below.
    pub(crate) mtp: Option<crate::mtp::MtpWeights<'a>>,
    /// `prism.hadamard.*` rotation of the quantized matmul inputs.
    hadamard: Option<Hadamard>,
    /// Rotation index of the output head input.
    head_rotated: Option<usize>,
}

impl Qwen35Weights<'_> {
    /// Rotation and number of the full-attention layers.
    pub(crate) fn manager_geometry(
        &self,
    ) -> Result<(context_memory::rope::RopeSpec, usize), context_memory::ContextError> {
        let c = &self.cfg;
        let layers = self.layers.iter();
        let slots = layers
            .filter(|l| matches!(l.kind, LayerKind::Attention(_)))
            .count();
        let rope = context_memory::rope::RopeSpec::geometric(
            context_memory::rope::PairLayout::Halves,
            c.rope_dims,
            f64::from(rope_theta_scale(c.rope_theta, c.rope_dims)),
            &[],
        )?;
        Ok((rope, slots))
    }
}

/// The one rotation shared by all quantized weights a quantize step feeds.
/// F32/F16 weights read the unrotated input, so a rotated one is refused.
/// Counts every rotated weight it accepts in `applied`.
fn shared_rotation(
    meta: &Hadamard,
    consumers: &[(&str, &WeightRef<'_>)],
    applied: &mut usize,
) -> Result<Option<usize>, InferenceError> {
    let refuse = |what| Err(InferenceError::Model(GgufError::InvalidConfig(what)));
    let mut shared: Option<Option<usize>> = None;
    for (name, w) in consumers {
        let index = meta.index_of(name);
        if w.ty().activation_kind().is_none() {
            if index.is_some() {
                return refuse("prism.hadamard: rotated weight is not quantized");
            }
            continue;
        }
        if index.is_some_and(|i| !meta.rotation_at(i).is_some_and(|r| r.fits(w.cols()))) {
            return refuse("prism.hadamard: rotation does not fit the weight");
        }
        match shared {
            None => shared = Some(index),
            Some(first) => {
                let of = |i: Option<usize>| i.and_then(|i| meta.rotation_at(i));
                if of(first) != of(index) {
                    return refuse("prism.hadamard: weights sharing an input differ in rotation");
                }
            }
        }
        *applied += usize::from(index.is_some());
    }
    Ok(shared.flatten())
}

/// `src` as its quantize step must see it: rotated into `buf`, or unchanged.
fn rotated_row<'s>(
    rotation: Option<&Rotation<'_>>,
    src: &'s [f32],
    buf: &'s mut [f32],
) -> Option<&'s [f32]> {
    let Some(rotation) = rotation else {
        return Some(src);
    };
    let dst = buf.get_mut(..src.len())?;
    rotate_row(src, dst, rotation).then_some(dst)
}

/// Rounds the rows of `x` to `Q8_K` (or `Q8_0`) rows of `qrow` bytes, sharing
/// a chunk's rows out over the pool. Rows are independent.
pub(crate) fn quantize_rows_pooled<B: Backend + ?Sized>(
    exec: &CpuExecutor<'_, B>,
    pool: &dyn WorkerPool,
    x: &[f32],
    cols: usize,
    qrow: usize,
    k: bool,
    out: &mut [u8],
) {
    /// Below this many rows a round of the pool costs more than it saves.
    const MIN_ROWS: usize = 8;
    let n = x.len() / cols;
    let per = if n < MIN_ROWS {
        n
    } else {
        n.div_ceil(pool.workers().max(1))
    };
    if per == 0 {
        return;
    }
    let op = if k {
        OpKind::QuantizeRowQ8_K
    } else {
        OpKind::QuantizeRowQ8_0
    };
    for _ in 0..n {
        exec.record(op);
    }
    let kernel = exec.kernel();
    let rows = |x: &[f32], out: &mut [u8]| {
        for (x, out) in x.chunks_exact(cols).zip(out.chunks_exact_mut(qrow)) {
            if k {
                kernel.quantize_row_q8_k(x, out);
            } else {
                kernel.quantize_row_q8_0(x, out);
            }
        }
    };
    let whole = n / per * per;
    let (head, tail) = out[..n * qrow].split_at_mut(whole * qrow);
    if per == n {
        rows(x, head);
        return;
    }
    pool.run_chunked_bytes(head, per * qrow, &|i, out| {
        rows(&x[i * per * cols..(i + 1) * per * cols], out);
    });
    rows(&x[whole * cols..n * cols], tail);
}

/// [`crate::quantize_activation_rows`] of the rotated rows.
#[allow(clippy::too_many_arguments)]
fn quantize_rotated_rows<'q>(
    rotation: Option<&Rotation<'_>>,
    buf: &mut [f32],
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    x: &[f32],
    cols: usize,
    n: usize,
    need_q8: bool,
    need_q8_k: bool,
    q8: &'q mut [u8],
    q8_k: &'q mut [u8],
) -> Result<crate::QuantizedRows<'q>, InferenceError> {
    if rotation.is_none() {
        return crate::quantize_activation_rows(exec, x, cols, n, need_q8, need_q8_k, q8, q8_k);
    }
    let q_row = if need_q8 {
        cols / compute::QK * Q8_0_BLOCK_BYTES
    } else {
        0
    };
    let k_row = if need_q8_k {
        cols / QK_K * Q8_K_BLOCK_BYTES
    } else {
        0
    };
    for t in 0..n {
        let src = x
            .get(t * cols..(t + 1) * cols)
            .ok_or_else(qwen_graph_error)?;
        let src = rotated_row(rotation, src, buf).ok_or_else(qwen_graph_error)?;
        crate::quantize_activation_rows(
            exec,
            src,
            cols,
            1,
            need_q8,
            need_q8_k,
            q8.get_mut(t * q_row..).ok_or_else(qwen_graph_error)?,
            q8_k.get_mut(t * k_row..).ok_or_else(qwen_graph_error)?,
        )?;
    }
    Ok(crate::QuantizedRows {
        q8: need_q8.then(|| &q8[..n * q_row]),
        q8_k: need_q8_k.then(|| &q8_k[..n * k_row]),
    })
}

fn visit_matrix_mut<'a>(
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

fn visit_matrix_ref<'a>(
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

impl<'a> Qwen35Weights<'a> {
    /// Attaches the model's rotation. Refuses it unless every rotated weight
    /// is one the trunk really multiplies by, so no rotation is ever ignored.
    fn bind_hadamard(&mut self, meta: Option<Hadamard>) -> Result<(), InferenceError> {
        let Some(meta) = meta else {
            return Ok(());
        };
        let mut applied = 0usize;
        for (i, l) in self.layers.iter_mut().enumerate() {
            let mut site = |consumers: &[(&str, &WeightRef<'_>)]| {
                let mut bufs = [[0u8; 64]; 4];
                let mut named = [("", &l.ffn_down); 4];
                if consumers.len() > named.len() {
                    return Err(qwen_graph_error());
                }
                for ((slot, buf), (suffix, w)) in named.iter_mut().zip(&mut bufs).zip(consumers) {
                    let end = layer_tensor_name(buf, i, suffix).ok_or_else(qwen_graph_error)?;
                    let name = core::str::from_utf8(&buf[..end]).map_err(|_| qwen_graph_error())?;
                    *slot = (name, *w);
                }
                shared_rotation(&meta, &named[..consumers.len()], &mut applied)
            };
            let (input, mix) = match &l.kind {
                LayerKind::Recurrent(r) => {
                    let (qkv, ba) = match (&r.gate_part, &r.alpha_part) {
                        (Some(_), Some(_)) => ("attn_qkv.weight", "ssm_beta.weight"),
                        (Some(_), None) => ("attn_qkv.weight", "ssm_beta_alpha.weight"),
                        (None, Some(_)) => ("attn_qkv_gate.weight", "ssm_beta.weight"),
                        (None, None) => ("attn_qkv_gate.weight", "ssm_beta_alpha.weight"),
                    };
                    let gate = r.gate_part.as_ref().map(|w| ("attn_gate.weight", w));
                    let alpha = r.alpha_part.as_ref().map(|w| ("ssm_alpha.weight", w));
                    let mut consumers = [(qkv, &r.qkv_gate); 4];
                    let mut len = 1;
                    for c in [Some((ba, &r.beta_alpha)), gate, alpha]
                        .into_iter()
                        .flatten()
                    {
                        consumers[len] = c;
                        len += 1;
                    }
                    (
                        site(&consumers[..len])?,
                        site(&[("ssm_out.weight", &r.ssm_out)])?,
                    )
                }
                LayerKind::Attention(a) => (
                    site(&[
                        ("attn_q.weight", &a.q),
                        ("attn_k.weight", &a.k),
                        ("attn_v.weight", &a.v),
                    ])?,
                    site(&[("attn_output.weight", &a.out)])?,
                ),
            };
            let ffn = site(&[
                ("ffn_gate.weight", &l.ffn_gate),
                ("ffn_up.weight", &l.ffn_up),
            ])?;
            let down = site(&[("ffn_down.weight", &l.ffn_down)])?;
            l.rotated = [input, mix, ffn, down];
        }
        self.head_rotated =
            shared_rotation(&meta, &[("output.weight", &self.output)], &mut applied)?;
        if applied != meta.len() || (self.head_rotated.is_some() && self.mtp.is_some()) {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "prism.hadamard: a rotated weight is not supported by the engine",
            )));
        }
        self.hadamard = Some(meta);
        Ok(())
    }

    /// Heap bytes this model owns as `(small-tensor f32 copies, layer
    /// descriptors and rotation tables)`. A paged provider reports the copies
    /// itself. MTP weights are not included.
    pub(crate) fn heap_bytes(&self) -> (u64, u64) {
        let mut floats = self.output_norm.len();
        for layer in &self.layers {
            floats += layer.attn_norm.len() + layer.post_attention_norm.len();
            floats += match &layer.kind {
                LayerKind::Recurrent(r) => {
                    r.conv.len() + r.ssm_a.len() + r.dt_bias.len() + r.ssm_norm.len()
                }
                LayerKind::Attention(a) => a.q_norm.len() + a.k_norm.len(),
            };
        }
        let mut tables = self.layers.capacity() * core::mem::size_of::<Layer<'_>>();
        if let Some(meta) = &self.hadamard {
            // One sign table per input width, shared by its weights.
            let mut seen = [0usize; 8];
            for (i, name) in meta.names().enumerate() {
                // `String`, width and head permutation per entry.
                tables += name.len() + 64;
                let signs = match meta.rotation_at(i).map(|r| r.signs) {
                    Some(Signs::Pre(d) | Signs::Post(d)) => d.len(),
                    _ => 0,
                };
                if signs > 0 && !seen.contains(&signs) {
                    tables += signs;
                    if let Some(slot) = seen.iter_mut().find(|s| **s == 0) {
                        *slot = signs;
                    }
                }
            }
        }
        (4 * floats as u64, tables as u64)
    }

    /// True when quantized activations must be rotated (see [`Hadamard`]).
    pub(crate) fn is_rotated(&self) -> bool {
        self.hadamard.is_some()
    }

    fn rotation(&self, index: Option<usize>) -> Option<Rotation<'_>> {
        self.hadamard.as_ref()?.rotation_at(index?)
    }

    fn layer_rotations(&self, layer: &Layer<'_>) -> [Option<Rotation<'_>>; 4] {
        layer.rotated.map(|index| self.rotation(index))
    }

    pub(crate) fn for_each_matrix_mut(
        &mut self,
        f: &mut dyn FnMut(&mut WeightMatrix<'a>) -> Result<(), InferenceError>,
    ) -> Result<(), InferenceError> {
        visit_matrix_mut(&mut self.token_embd, f)?;
        visit_matrix_mut(&mut self.output, f)?;
        for l in &mut self.layers {
            visit_matrix_mut(&mut l.ffn_gate, f)?;
            visit_matrix_mut(&mut l.ffn_up, f)?;
            visit_matrix_mut(&mut l.ffn_down, f)?;
            match &mut l.kind {
                LayerKind::Recurrent(r) => {
                    visit_matrix_mut(&mut r.qkv_gate, f)?;
                    visit_matrix_mut(&mut r.beta_alpha, f)?;
                    for part in [&mut r.gate_part, &mut r.alpha_part].into_iter().flatten() {
                        visit_matrix_mut(part, f)?;
                    }
                    visit_matrix_mut(&mut r.ssm_out, f)?;
                }
                LayerKind::Attention(a) => {
                    visit_matrix_mut(&mut a.q, f)?;
                    visit_matrix_mut(&mut a.k, f)?;
                    visit_matrix_mut(&mut a.v, f)?;
                    visit_matrix_mut(&mut a.out, f)?;
                }
            }
        }
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.sync_shared(self.token_embd, self.output);
            mtp.for_each_own_matrix_mut(f)?;
        }
        Ok(())
    }

    /// Read-only counterpart of [`Self::for_each_matrix_mut`] over resident
    /// trunk matrices (token embedding, output, every layer projection and
    /// MTP-owned matrices).
    pub(crate) fn for_each_matrix(
        &self,
        f: &mut dyn FnMut(&WeightMatrix<'a>) -> Result<(), InferenceError>,
    ) -> Result<(), InferenceError> {
        visit_matrix_ref(&self.token_embd, f)?;
        visit_matrix_ref(&self.output, f)?;
        for l in &self.layers {
            visit_matrix_ref(&l.ffn_gate, f)?;
            visit_matrix_ref(&l.ffn_up, f)?;
            visit_matrix_ref(&l.ffn_down, f)?;
            match &l.kind {
                LayerKind::Recurrent(r) => {
                    visit_matrix_ref(&r.qkv_gate, f)?;
                    visit_matrix_ref(&r.beta_alpha, f)?;
                    for part in [&r.gate_part, &r.alpha_part].into_iter().flatten() {
                        visit_matrix_ref(part, f)?;
                    }
                    visit_matrix_ref(&r.ssm_out, f)?;
                }
                LayerKind::Attention(a) => {
                    visit_matrix_ref(&a.q, f)?;
                    visit_matrix_ref(&a.k, f)?;
                    visit_matrix_ref(&a.v, f)?;
                    visit_matrix_ref(&a.out, f)?;
                }
            }
        }
        if let Some(mtp) = self.mtp.as_ref() {
            mtp.for_each_own_matrix(f)?;
        }
        Ok(())
    }

    /// The sets of this architecture's layer matrices that share an input.
    pub(crate) fn for_each_shared_input(&self, set: &mut dyn FnMut(&[&WeightRef<'a>])) {
        for l in &self.layers {
            set(&[&l.ffn_gate, &l.ffn_up]);
            match &l.kind {
                // The split form multiplies the same input by two matrices.
                LayerKind::Recurrent(r) => {
                    let mut same = [&r.qkv_gate; 4];
                    let mut n = 0;
                    for w in [
                        Some(&r.qkv_gate),
                        r.gate_part.as_ref(),
                        Some(&r.beta_alpha),
                        r.alpha_part.as_ref(),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        same[n] = w;
                        n += 1;
                    }
                    set(&same[..n]);
                }
                LayerKind::Attention(a) => set(&[&a.q, &a.k, &a.v]),
            }
        }
    }

    /// The output head, when its bytes are resident.
    pub(crate) fn output_head(&self) -> Option<&WeightMatrix<'a>> {
        self.output.resident()
    }

    /// Read-only visitor over projection matrices (all trunk layer matrices
    /// and the output head, excluding `token_embd`). This is the
    /// prepared-weight set for accelerator lifecycle/planning. MTP-owned
    /// matrices are deliberately excluded: MTP runs on the CPU path and is
    /// never routed through the accelerator, so preparing them would only
    /// waste device memory.
    pub(crate) fn for_each_projection_matrix(
        &self,
        f: &mut dyn FnMut(&WeightMatrix<'a>) -> Result<(), InferenceError>,
    ) -> Result<(), InferenceError> {
        // A rotated model offers only `TQ1_0` matrices, which consume the
        // already-rotated `Q8_K` rows; anything else may read unrotated f32.
        let rotated = self.is_rotated();
        let f = &mut |m: &WeightMatrix<'a>| {
            if rotated && m.ty() != GgmlType::TQ1_0 {
                return Ok(());
            }
            f(m)
        };
        visit_matrix_ref(&self.output, f)?;
        for l in &self.layers {
            visit_matrix_ref(&l.ffn_gate, f)?;
            visit_matrix_ref(&l.ffn_up, f)?;
            visit_matrix_ref(&l.ffn_down, f)?;
            match &l.kind {
                LayerKind::Recurrent(r) => {
                    // Split pairs always run on the CPU: nothing to prepare.
                    if r.gate_part.is_none() {
                        visit_matrix_ref(&r.qkv_gate, f)?;
                    }
                    if r.alpha_part.is_none() {
                        visit_matrix_ref(&r.beta_alpha, f)?;
                    }
                    visit_matrix_ref(&r.ssm_out, f)?;
                }
                LayerKind::Attention(a) => {
                    visit_matrix_ref(&a.q, f)?;
                    visit_matrix_ref(&a.k, f)?;
                    visit_matrix_ref(&a.v, f)?;
                    visit_matrix_ref(&a.out, f)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn for_each_projection_shape(&self, f: &mut dyn FnMut(usize, usize, GgmlType)) {
        let visit = |w: &WeightRef<'_>, f: &mut dyn FnMut(usize, usize, GgmlType)| {
            f(w.rows(), w.cols(), w.ty());
        };
        if self.is_rotated() {
            return;
        }
        visit(&self.output, f);
        for l in &self.layers {
            visit(&l.ffn_gate, f);
            visit(&l.ffn_up, f);
            visit(&l.ffn_down, f);
            match &l.kind {
                LayerKind::Recurrent(r) => {
                    if r.gate_part.is_none() {
                        visit(&r.qkv_gate, f);
                    }
                    if r.alpha_part.is_none() {
                        visit(&r.beta_alpha, f);
                    }
                    visit(&r.ssm_out, f);
                }
                LayerKind::Attention(a) => {
                    visit(&a.q, f);
                    visit(&a.k, f);
                    visit(&a.v, f);
                    visit(&a.out, f);
                }
            }
        }
    }

    /// Validates every trunk tensor's name, shape, type and loads the small
    /// F32 tensors. Returns the weights and the referenced weight byte count.
    pub(crate) fn load(g: &Gguf<'a>, cfg: &Qwen35Config) -> Result<(Self, u64), InferenceError> {
        let d = cfg.dim;
        let h = cfg.hidden_dim;
        let vocab = cfg.vocab_size;
        let state = cfg.ssm.state_size;
        let groups = cfg.ssm.groups;
        let v_heads = cfg.ssm.v_heads;
        let inner = cfg.ssm.inner;
        let kernel = cfg.ssm.conv_kernel;
        let key_dim = mul(groups, state)?;
        let conv_channels = add(mul(2, key_dim)?, inner)?;
        let qkvz_rows = add(conv_channels, inner)?;
        let attn_head_dim = cfg.head_dim;
        let attn_heads_dim = mul(cfg.n_heads, attn_head_dim)?;
        let attn_q_rows = mul(attn_heads_dim, 2)?;
        let kv_dim = mul(cfg.n_kv_heads, attn_head_dim)?;

        let token_embd = WeightRef::Resident(crate::load_matrix(g, "token_embd.weight", vocab, d)?);
        let output = if cfg.tied_embeddings {
            token_embd
        } else {
            WeightRef::Resident(crate::load_matrix(g, "output.weight", vocab, d)?)
        };
        let output_norm = crate::load_norm(g, "output_norm.weight", d)?;
        let mut weight_bytes = token_embd.len_bytes();
        if !cfg.tied_embeddings {
            weight_bytes = weight_bytes.saturating_add(output.len_bytes());
        }
        weight_bytes = weight_bytes.saturating_add((output_norm.len() as u64) * 4);

        let mut layers = Vec::new();
        layers
            .try_reserve_exact(cfg.n_layers)
            .map_err(|_| InferenceError::AllocFailed)?;
        let mut rec_slot = 0usize;
        let mut attn_slot = 0usize;
        for i in 0..cfg.n_layers {
            let attn_norm = layer_norm(g, i, "attn_norm.weight", d)?;
            let post_attention_norm = layer_norm(g, i, "post_attention_norm.weight", d)?;
            let ffn_gate = WeightRef::Resident(layer_matrix(g, i, "ffn_gate.weight", h, d)?);
            let ffn_up = WeightRef::Resident(layer_matrix(g, i, "ffn_up.weight", h, d)?);
            let ffn_down = WeightRef::Resident(layer_matrix(g, i, "ffn_down.weight", d, h)?);
            weight_bytes = weight_bytes
                .saturating_add(((attn_norm.len() + post_attention_norm.len()) as u64) * 4);
            for w in [&ffn_gate, &ffn_up, &ffn_down] {
                weight_bytes = weight_bytes.saturating_add(w.len_bytes());
            }
            let kind = if cfg.recurrent[i] {
                let has = |suffix: &str| {
                    let mut buf = [0u8; 64];
                    layer_tensor_name(&mut buf, i, suffix)
                        .and_then(|end| core::str::from_utf8(&buf[..end]).ok())
                        .is_some_and(|name| g.tensor(name).is_some())
                };
                let split_gate = model_format::qwen35_split_form(
                    has,
                    "attn_qkv_gate.weight",
                    "attn_qkv.weight",
                    "attn_gate.weight",
                )
                .map_err(InferenceError::Model)?;
                let split_alpha = model_format::qwen35_split_form(
                    has,
                    "ssm_beta_alpha.weight",
                    "ssm_beta.weight",
                    "ssm_alpha.weight",
                )
                .map_err(InferenceError::Model)?;
                let matrix =
                    |suffix, rows| layer_matrix(g, i, suffix, rows, d).map(WeightRef::Resident);
                let (qkv_gate, gate_part) = if split_gate {
                    (
                        matrix("attn_qkv.weight", conv_channels)?,
                        Some(matrix("attn_gate.weight", inner)?),
                    )
                } else {
                    (matrix("attn_qkv_gate.weight", qkvz_rows)?, None)
                };
                let conv = layer_f32_flat(
                    g,
                    i,
                    "ssm_conv1d.weight",
                    &[kernel as u64, conv_channels as u64],
                )?;
                let ssm_a = layer_norm(g, i, "ssm_a", v_heads)?;
                let dt_bias = layer_norm(g, i, "ssm_dt.bias", v_heads)?;
                let (beta_alpha, alpha_part) = if split_alpha {
                    (
                        matrix("ssm_beta.weight", v_heads)?,
                        Some(matrix("ssm_alpha.weight", v_heads)?),
                    )
                } else {
                    (matrix("ssm_beta_alpha.weight", mul(v_heads, 2)?)?, None)
                };
                let ssm_norm = layer_norm(g, i, "ssm_norm.weight", state)?;
                let ssm_out = WeightRef::Resident(layer_matrix(g, i, "ssm_out.weight", d, inner)?);
                weight_bytes = weight_bytes.saturating_add(qkv_gate.len_bytes());
                weight_bytes = weight_bytes.saturating_add((conv.len() as u64) * 4);
                weight_bytes = weight_bytes.saturating_add((ssm_a.len() as u64) * 4);
                weight_bytes = weight_bytes.saturating_add((dt_bias.len() as u64) * 4);
                weight_bytes = weight_bytes.saturating_add(beta_alpha.len_bytes());
                for part in [&gate_part, &alpha_part].into_iter().flatten() {
                    weight_bytes = weight_bytes.saturating_add(part.len_bytes());
                }
                weight_bytes = weight_bytes.saturating_add((ssm_norm.len() as u64) * 4);
                weight_bytes = weight_bytes.saturating_add(ssm_out.len_bytes());
                let slot = rec_slot;
                rec_slot += 1;
                LayerKind::Recurrent(DeltaNetWeights {
                    qkv_gate,
                    gate_part,
                    conv,
                    ssm_a,
                    dt_bias,
                    beta_alpha,
                    alpha_part,
                    ssm_norm,
                    ssm_out,
                    slot,
                })
            } else {
                let q = WeightRef::Resident(layer_matrix(g, i, "attn_q.weight", attn_q_rows, d)?);
                let k = WeightRef::Resident(layer_matrix(g, i, "attn_k.weight", kv_dim, d)?);
                let v = WeightRef::Resident(layer_matrix(g, i, "attn_v.weight", kv_dim, d)?);
                let q_norm = layer_norm(g, i, "attn_q_norm.weight", attn_head_dim)?;
                let k_norm = layer_norm(g, i, "attn_k_norm.weight", attn_head_dim)?;
                let out = WeightRef::Resident(layer_matrix(
                    g,
                    i,
                    "attn_output.weight",
                    d,
                    attn_heads_dim,
                )?);
                for w in [&q, &k, &v, &out] {
                    weight_bytes = weight_bytes.saturating_add(w.len_bytes());
                }
                weight_bytes =
                    weight_bytes.saturating_add(((q_norm.len() + k_norm.len()) as u64) * 4);
                let slot = attn_slot;
                attn_slot += 1;
                LayerKind::Attention(AttnWeights {
                    q,
                    k,
                    v,
                    q_norm,
                    k_norm,
                    out,
                    slot,
                })
            };
            layers.push(Layer {
                attn_norm,
                post_attention_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                kind,
                rotated: [None; 4],
            });
        }

        // A file may declare nextn layers and ship none of their tensors: it
        // then loads without MTP. A partly present block is still an error.
        let mtp = if has_nextn_tensors(g, cfg) {
            let mtp = crate::mtp::MtpWeights::load_shared(g, cfg, token_embd, output)?;
            weight_bytes = weight_bytes.saturating_add(mtp.weight_bytes());
            Some(mtp)
        } else {
            None
        };
        let mut weights = Self {
            cfg: *cfg,
            token_embd,
            output,
            output_norm,
            layers,
            mtp,
            hadamard: None,
            head_rotated: None,
        };
        weights.bind_hadamard(model_format::hadamard::from_gguf(g)?)?;
        Ok((weights, weight_bytes))
    }

    /// True when this model was loaded through [`crate::Model::load_paged`]
    /// (header descriptors only; matrix bytes come from the provider).
    pub(crate) fn is_paged(&self) -> bool {
        self.token_embd.is_paged()
    }

    /// `(has_q8_0_activated_weights, has_k_quant_weights)` over trunk matrices
    /// (token embedding, output head and layer projections). MTP-only weights
    /// are excluded because trunk scratch is sized from trunk projections; MTP
    /// with K weights is refused at MTP state construction.
    pub(crate) fn activation_flags(&self) -> (bool, bool) {
        let mut q8 = false;
        let mut q8_k = false;
        let mut note = |ty: GgmlType| {
            q8 |= ty.is_q8_activated();
            q8_k |= ty.is_q8_k_activated();
        };
        note(self.token_embd.ty());
        note(self.output.ty());
        for l in &self.layers {
            note(l.ffn_gate.ty());
            note(l.ffn_up.ty());
            note(l.ffn_down.ty());
            match &l.kind {
                LayerKind::Recurrent(r) => {
                    note(r.qkv_gate.ty());
                    note(r.beta_alpha.ty());
                    for part in [&r.gate_part, &r.alpha_part].into_iter().flatten() {
                        note(part.ty());
                    }
                    note(r.ssm_out.ty());
                }
                LayerKind::Attention(a) => {
                    note(a.q.ty());
                    note(a.k.ty());
                    note(a.v.ty());
                    note(a.out.ty());
                }
            }
        }
        (q8, q8_k)
    }
}

/// True when any tensor of any declared nextn block is in the file.
fn has_nextn_tensors(g: &Gguf<'_>, cfg: &Qwen35Config) -> bool {
    (cfg.n_layers..cfg.n_layers_all).any(|layer| {
        let mut buf = [0u8; 64];
        layer_tensor_name(&mut buf, layer, "").is_some_and(|end| {
            g.tensors()
                .iter()
                .any(|t| t.name.as_bytes().starts_with(&buf[..end]))
        })
    })
}

/// Reads a flat F32 small tensor (such as `ssm_conv1d.weight`) once from the
/// paged provider, validating its GGML dims and element count.
fn paged_small_f32(
    provider: &mut paged_weights::PagedWeights<'_>,
    name: &str,
    dims: &[u64],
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
        if d.n_dims as usize != dims.len() {
            return Err(InferenceError::Model(GgufError::BadTensorShape));
        }
        let mut elems = 1u64;
        for (i, &want) in dims.iter().enumerate() {
            if d.dims[i] != want {
                return Err(InferenceError::Model(GgufError::BadTensorShape));
            }
            elems = elems
                .checked_mul(want)
                .ok_or(InferenceError::Model(GgufError::BadTensorShape))?;
        }
        let bytes = elems
            .checked_mul(4)
            .ok_or(InferenceError::Model(GgufError::BadTensorShape))?;
        if d.len != bytes {
            return Err(InferenceError::Model(GgufError::BadTensorShape));
        }
        id
    };
    let n = dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
        .ok_or(InferenceError::Model(GgufError::BadTensorShape))?;
    let v = provider.read_small_f32(id).map_err(map_paged_error)?;
    if v.len() != n {
        return Err(InferenceError::Model(GgufError::BadTensorShape));
    }
    Ok(v)
}

fn paged_layer_small_f32(
    provider: &mut paged_weights::PagedWeights<'_>,
    layer: usize,
    suffix: &str,
    dims: &[u64],
) -> Result<Vec<f32>, InferenceError> {
    let mut buf = [0u8; 64];
    let end = layer_tensor_name(&mut buf, layer, suffix)
        .ok_or(InferenceError::Model(GgufError::MissingTensor))?;
    let name = core::str::from_utf8(&buf[..end])
        .map_err(|_| InferenceError::Model(GgufError::MissingTensor))?;
    paged_small_f32(provider, name, dims)
}

impl Qwen35Weights<'static> {
    /// Header-only Qwen3.5 load: resolves every large matrix to a
    /// [`WeightRef::Paged`] descriptor and reads the small norms/conv/SSM
    /// vectors once through the provider (decision D3).
    pub(crate) fn load_paged(
        provider: &mut paged_weights::PagedWeights<'_>,
        cfg: &Qwen35Config,
    ) -> Result<(Self, u64), InferenceError> {
        let d = cfg.dim;
        let h = cfg.hidden_dim;
        let vocab = cfg.vocab_size;
        let state = cfg.ssm.state_size;
        let groups = cfg.ssm.groups;
        let v_heads = cfg.ssm.v_heads;
        let inner = cfg.ssm.inner;
        let kernel = cfg.ssm.conv_kernel;
        let key_dim = mul(groups, state)?;
        let conv_channels = add(mul(2, key_dim)?, inner)?;
        let qkvz_rows = add(conv_channels, inner)?;
        let attn_head_dim = cfg.head_dim;
        let attn_heads_dim = mul(cfg.n_heads, attn_head_dim)?;
        let attn_q_rows = mul(attn_heads_dim, 2)?;
        let kv_dim = mul(cfg.n_kv_heads, attn_head_dim)?;

        let token_embd = crate::paged_matrix(provider, "token_embd.weight", vocab, d)?;
        let output = if cfg.tied_embeddings {
            token_embd
        } else {
            crate::paged_matrix(provider, "output.weight", vocab, d)?
        };
        let output_norm = crate::paged_norm(provider, "output_norm.weight", d)?;
        let mut weight_bytes = token_embd.len_bytes();
        if !cfg.tied_embeddings {
            weight_bytes = weight_bytes.saturating_add(output.len_bytes());
        }
        weight_bytes = weight_bytes.saturating_add((output_norm.len() as u64) * 4);

        let mut layers = Vec::new();
        layers
            .try_reserve_exact(cfg.n_layers)
            .map_err(|_| InferenceError::AllocFailed)?;
        let mut rec_slot = 0usize;
        let mut attn_slot = 0usize;
        for i in 0..cfg.n_layers {
            let attn_norm = crate::paged_layer_norm(provider, i, "attn_norm.weight", d)?;
            let post_attention_norm =
                crate::paged_layer_norm(provider, i, "post_attention_norm.weight", d)?;
            let ffn_gate = crate::paged_layer_matrix(provider, i, "ffn_gate.weight", h, d)?;
            let ffn_up = crate::paged_layer_matrix(provider, i, "ffn_up.weight", h, d)?;
            let ffn_down = crate::paged_layer_matrix(provider, i, "ffn_down.weight", d, h)?;
            weight_bytes = weight_bytes
                .saturating_add(((attn_norm.len() + post_attention_norm.len()) as u64) * 4);
            for w in [&ffn_gate, &ffn_up, &ffn_down] {
                weight_bytes = weight_bytes.saturating_add(w.len_bytes());
            }
            let kind = if cfg.recurrent[i] {
                let has = |suffix: &str| {
                    let mut buf = [0u8; 64];
                    layer_tensor_name(&mut buf, i, suffix)
                        .and_then(|end| core::str::from_utf8(&buf[..end]).ok())
                        .is_some_and(|name| provider.header().tensor_id(name).is_some())
                };
                let split_gate = model_format::qwen35_split_form(
                    has,
                    "attn_qkv_gate.weight",
                    "attn_qkv.weight",
                    "attn_gate.weight",
                )
                .map_err(InferenceError::Model)?;
                let split_alpha = model_format::qwen35_split_form(
                    has,
                    "ssm_beta_alpha.weight",
                    "ssm_beta.weight",
                    "ssm_alpha.weight",
                )
                .map_err(InferenceError::Model)?;
                let (qkv_gate, gate_part) = if split_gate {
                    let qkv = crate::paged_layer_matrix(
                        provider,
                        i,
                        "attn_qkv.weight",
                        conv_channels,
                        d,
                    )?;
                    let gate =
                        crate::paged_layer_matrix(provider, i, "attn_gate.weight", inner, d)?;
                    (qkv, Some(gate))
                } else {
                    let merged = crate::paged_layer_matrix(
                        provider,
                        i,
                        "attn_qkv_gate.weight",
                        qkvz_rows,
                        d,
                    )?;
                    (merged, None)
                };
                let conv = paged_layer_small_f32(
                    provider,
                    i,
                    "ssm_conv1d.weight",
                    &[kernel as u64, conv_channels as u64],
                )?;
                let ssm_a = crate::paged_layer_norm(provider, i, "ssm_a", v_heads)?;
                let dt_bias = crate::paged_layer_norm(provider, i, "ssm_dt.bias", v_heads)?;
                let (beta_alpha, alpha_part) = if split_alpha {
                    let beta =
                        crate::paged_layer_matrix(provider, i, "ssm_beta.weight", v_heads, d)?;
                    let alpha =
                        crate::paged_layer_matrix(provider, i, "ssm_alpha.weight", v_heads, d)?;
                    (beta, Some(alpha))
                } else {
                    let merged = crate::paged_layer_matrix(
                        provider,
                        i,
                        "ssm_beta_alpha.weight",
                        mul(v_heads, 2)?,
                        d,
                    )?;
                    (merged, None)
                };
                let ssm_norm = crate::paged_layer_norm(provider, i, "ssm_norm.weight", state)?;
                let ssm_out = crate::paged_layer_matrix(provider, i, "ssm_out.weight", d, inner)?;
                weight_bytes = weight_bytes.saturating_add(qkv_gate.len_bytes());
                weight_bytes = weight_bytes.saturating_add((conv.len() as u64) * 4);
                weight_bytes = weight_bytes.saturating_add((ssm_a.len() as u64) * 4);
                weight_bytes = weight_bytes.saturating_add((dt_bias.len() as u64) * 4);
                weight_bytes = weight_bytes.saturating_add(beta_alpha.len_bytes());
                for part in [&gate_part, &alpha_part].into_iter().flatten() {
                    weight_bytes = weight_bytes.saturating_add(part.len_bytes());
                }
                weight_bytes = weight_bytes.saturating_add((ssm_norm.len() as u64) * 4);
                weight_bytes = weight_bytes.saturating_add(ssm_out.len_bytes());
                let slot = rec_slot;
                rec_slot += 1;
                LayerKind::Recurrent(DeltaNetWeights {
                    qkv_gate,
                    gate_part,
                    conv,
                    ssm_a,
                    dt_bias,
                    beta_alpha,
                    alpha_part,
                    ssm_norm,
                    ssm_out,
                    slot,
                })
            } else {
                let q = crate::paged_layer_matrix(provider, i, "attn_q.weight", attn_q_rows, d)?;
                let k = crate::paged_layer_matrix(provider, i, "attn_k.weight", kv_dim, d)?;
                let v = crate::paged_layer_matrix(provider, i, "attn_v.weight", kv_dim, d)?;
                let q_norm =
                    crate::paged_layer_norm(provider, i, "attn_q_norm.weight", attn_head_dim)?;
                let k_norm =
                    crate::paged_layer_norm(provider, i, "attn_k_norm.weight", attn_head_dim)?;
                let out = crate::paged_layer_matrix(
                    provider,
                    i,
                    "attn_output.weight",
                    d,
                    attn_heads_dim,
                )?;
                for w in [&q, &k, &v, &out] {
                    weight_bytes = weight_bytes.saturating_add(w.len_bytes());
                }
                weight_bytes =
                    weight_bytes.saturating_add(((q_norm.len() + k_norm.len()) as u64) * 4);
                let slot = attn_slot;
                attn_slot += 1;
                LayerKind::Attention(AttnWeights {
                    q,
                    k,
                    v,
                    q_norm,
                    k_norm,
                    out,
                    slot,
                })
            };
            layers.push(Layer {
                attn_norm,
                post_attention_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                kind,
                rotated: [None; 4],
            });
        }

        if cfg.n_layers_all > cfg.n_layers {
            weight_bytes = weight_bytes
                .saturating_add(paged_layer_tensor_bytes(provider.header(), cfg.n_layers));
        }
        let meta = provider
            .header()
            .hadamard()
            .map_err(crate::weights::map_paged_error)?;
        let mut weights = Self {
            cfg: *cfg,
            token_embd,
            output,
            output_norm,
            layers,
            mtp: None,
            hadamard: None,
            head_rotated: None,
        };
        weights.bind_hadamard(meta)?;
        Ok((weights, weight_bytes))
    }
}

/// Sums the logical tensor bytes of one layer in a header-only paged model
/// (used for the MTP block's weight reporting; the paged driver does not
/// materialize MTP weights in step 3a).
fn paged_layer_tensor_bytes(header: &paged_weights::HeaderModel, layer: usize) -> u64 {
    let mut buf = [0u8; 64];
    let Some(end) = layer_tensor_name(&mut buf, layer, "") else {
        return 0;
    };
    let prefix = &buf[..end];
    let mut sum = 0u64;
    for d in header.descriptors() {
        if d.name.as_bytes().starts_with(prefix) {
            sum = sum.saturating_add(d.len);
        }
    }
    sum
}

/// Tokens per batched forward chunk (prefill); decode uses row 0. Matches
/// the llama path's `PREFILL_BATCH` so `matmul_pooled` tiles stay bounded.
pub(crate) const BATCH: usize = crate::PREFILL_BATCH;

/// Target output mode for `forward_batch_output`. The plain mode is the
/// existing prefill/decode path (logits only for the last row); verify mode
/// returns the post-`output_norm` hidden row and greedy argmax for every row
/// of a speculative verification batch without altering the plain path.
enum BatchOutput<'o> {
    Plain {
        want_logits: bool,
    },
    Verify {
        h_nextn: &'o mut [f32],
        argmax: &'o mut [u32],
    },
    Hidden {
        h_nextn: &'o mut [f32],
        want_logits: bool,
    },
    /// A part of the layers (`Session::run_shard`): `rows` come from the part
    /// before this one, in place of the tokens' own; without logits,
    /// [`State::rows`] are for the next.
    Shard {
        rows: Option<&'o [f32]>,
        want_logits: bool,
    },
}

/// Session scratch. `x`, `xb`, `proj`, `ba`, `k`, `v`, `gate`, `up`, `mix`
/// and `q8` hold `BATCH` token rows; the rest is single-token.
#[derive(Debug)]
struct Scratch {
    x: Vec<f32>,
    xb: Vec<f32>,
    proj: Vec<f32>,
    conv: Vec<f32>,
    ba: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    /// Per-token inputs of `ssm_out` / `attn_output` (`BATCH` rows).
    mix: Vec<f32>,
    logits: Vec<f32>,
    scores: Vec<f32>,
    head_out: Vec<f32>,
    rope: Vec<f32>,
    delta: Vec<f32>,
    q8: Vec<u8>,
    q8_k: Vec<u8>,
    /// One rotated activation row; empty for models without rotation.
    rotated: Vec<f32>,
    staging: Vec<AtomicU32>,
}

fn qwen_graph_error() -> InferenceError {
    InferenceError::Model(GgufError::InvalidConfig("execution graph"))
}

fn map_qwen_graph_build_error(error: exec_graph::BuildError) -> InferenceError {
    match error {
        exec_graph::BuildError::AllocFailed => InferenceError::AllocFailed,
        _ => qwen_graph_error(),
    }
}

fn map_qwen_schedule_error(error: exec_graph::ScheduleError) -> InferenceError {
    match error {
        exec_graph::ScheduleError::AllocFailed => InferenceError::AllocFailed,
        _ => qwen_graph_error(),
    }
}

// Tensor ids within the prebuilt Qwen3.5 graphs (each graph numbers from 0).
const QEX: TensorId = TensorId(0);
const QHX: TensorId = TensorId(0);
const QHXB: TensorId = TensorId(1);
const QPXB: TensorId = TensorId(0);
const QPQ8: TensorId = TensorId(1);
const QPLOGITS: TensorId = TensorId(2);
const QRX: TensorId = TensorId(0);
const QRXB: TensorId = TensorId(1);
const QRQ8: TensorId = TensorId(2);
const QRPROJ: TensorId = TensorId(3);
const QRBA: TensorId = TensorId(4);
const QRCONV: TensorId = TensorId(5);
const QRREC: TensorId = TensorId(6);
const QRMIX: TensorId = TensorId(7);
const QRGATE: TensorId = TensorId(8);
const QRUP: TensorId = TensorId(9);
const QRSTAGING: TensorId = TensorId(10);
const QAX: TensorId = TensorId(0);
const QAXB: TensorId = TensorId(1);
const QAQ8: TensorId = TensorId(2);
const QAPROJ: TensorId = TensorId(3);
const QAK: TensorId = TensorId(4);
const QAV: TensorId = TensorId(5);
const QAKV: TensorId = TensorId(6);
const QAMIX: TensorId = TensorId(7);
const QAGATE: TensorId = TensorId(8);
const QAUP: TensorId = TensorId(9);

fn qwen_graph_tensor(
    id: TensorId,
    dtype: DType,
    layout: exec_graph::Layout,
    role: TensorRole,
) -> TensorSpec {
    TensorSpec {
        id,
        dtype,
        layout,
        shape: Shape::vector(1),
        role,
        residency: exec_graph::Residency::HostBorrowed,
        bytes: 0,
        align: Alignment::F32,
        mem_category: None,
        liveness: None,
    }
}

fn qwen_graph_node(
    op: NodeOp,
    inputs: &[TensorId],
    outputs: &[TensorId],
    flags: NodeFlags,
) -> Result<Node, InferenceError> {
    Node::new(op, inputs, outputs, 0, flags).map_err(map_qwen_graph_build_error)
}

fn qwen_graph_plan(graph: &Graph) -> Result<PlacementPlan, InferenceError> {
    let profile = BackendProfile::cpu_reference("cpu");
    let profiles = [profile];
    let scheduler = Scheduler::new(
        &profiles,
        ThermalSnapshot::UNKNOWN,
        FallbackPolicy::DISABLED,
    )
    .map_err(map_qwen_schedule_error)?;
    scheduler.plan(graph).map_err(map_qwen_schedule_error)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QwenAccelGraphKind {
    Embed,
    RecurrentLayer,
    AttentionLayer,
    HeadNorm,
    HeadProj,
}

fn layer_weight_ref<'a>(layer: &'a Layer<'a>, slot: usize) -> Option<&'a WeightRef<'a>> {
    match &layer.kind {
        LayerKind::Recurrent(r) => match slot {
            // Split pairs have no single matrix: the node stays on the CPU.
            0 => r.gate_part.is_none().then_some(&r.qkv_gate),
            1 => r.alpha_part.is_none().then_some(&r.beta_alpha),
            2 => Some(&r.ssm_out),
            3 => Some(&layer.ffn_gate),
            4 => Some(&layer.ffn_up),
            5 => Some(&layer.ffn_down),
            _ => None,
        },
        LayerKind::Attention(a) => match slot {
            0 => Some(&a.q),
            1 => Some(&a.k),
            2 => Some(&a.v),
            3 => Some(&a.out),
            4 => Some(&layer.ffn_gate),
            5 => Some(&layer.ffn_up),
            6 => Some(&layer.ffn_down),
            _ => None,
        },
    }
}

/// Produces `[head | tail]` rows per token for a projection stored as two
/// matrices. `run(false, ..)` multiplies the head, `run(true, ..)` the tail,
/// each writing `tokens` contiguous rows. One token is written in place;
/// batches put the tail in `scratch` (`tokens * tail_rows` values) and then
/// interleave, back to front so no head row is overwritten before it moves.
fn split_projection<E>(
    tokens: usize,
    head_rows: usize,
    tail_rows: usize,
    out: &mut [f32],
    scratch: &mut [f32],
    mut run: impl FnMut(bool, &mut [f32]) -> Result<(), E>,
) -> Result<(), E> {
    if tokens == 1 {
        let (head, tail) = out.split_at_mut(head_rows);
        run(false, head)?;
        return run(true, tail);
    }
    run(false, &mut out[..tokens * head_rows])?;
    run(true, &mut scratch[..tokens * tail_rows])?;
    let rows = head_rows + tail_rows;
    for t in (0..tokens).rev() {
        out.copy_within(t * head_rows..(t + 1) * head_rows, t * rows);
        out[t * rows + head_rows..(t + 1) * rows]
            .copy_from_slice(&scratch[t * tail_rows..(t + 1) * tail_rows]);
    }
    Ok(())
}

/// Placement guard for Qwen3.5 accelerator routing. Only
/// `NodeOp::MatMul` projection nodes are eligible; `DeltaNetStep`,
/// `ConvSilu`/`GatedSilu`/`L2Norm`, attention/KV and every recurrent-state
/// operation are rejected here so recurrent/conv state never reaches an
/// accelerator.
fn qwen_accel_node_eligible(
    w: &Qwen35Weights<'_>,
    state: &AcceleratorState,
    caps: &Capabilities,
    node: &Node,
    kind: QwenAccelGraphKind,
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
    if usize::from(op.weight_count) != 1 || op.mode != MatMulMode::MatMulPooled || op.cols == 0 {
        return Err(FallbackReason::UnsupportedOp);
    }
    let tokens = BATCH;
    if tokens > caps.max_batch_tokens as usize {
        return Err(FallbackReason::ExceedsLimit);
    }
    let cols = op.cols as usize;
    if cols > caps.max_dim as usize {
        return Err(FallbackReason::ExceedsLimit);
    }
    let rows = op.rows[0] as usize;
    if rows == 0 || rows > caps.max_dim as usize {
        return Err(FallbackReason::ExceedsLimit);
    }
    let slot = usize::from(op.weights[0]);
    let check_matrix = |matrix: &WeightMatrix<'_>| -> Result<(), FallbackReason> {
        if matrix.rows() != rows || matrix.cols() != cols {
            return Err(FallbackReason::ExceedsLimit);
        }
        if matrix.ty() != GgmlType::TQ1_0 {
            // Accelerators may read the f32 input, which is not rotated.
            if w.is_rotated() {
                return Err(FallbackReason::UnsupportedOp);
            }
            crate::weight_contract_reason(caps, &state.config, matrix)?;
        }
        if crate::prepared_slot_for(state, matrix).is_none() {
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
        QwenAccelGraphKind::Embed | QwenAccelGraphKind::HeadNorm => {
            Err(FallbackReason::UnsupportedOp)
        }
        QwenAccelGraphKind::RecurrentLayer | QwenAccelGraphKind::AttentionLayer => {
            let want_recurrent = kind == QwenAccelGraphKind::RecurrentLayer;
            let max_slot = if want_recurrent { 6 } else { 7 };
            if slot >= max_slot {
                return Err(FallbackReason::UnsupportedOp);
            }
            for layer in &w.layers {
                let matching = matches!(&layer.kind, LayerKind::Recurrent(_)) == want_recurrent;
                if !matching {
                    continue;
                }
                let Some(weight_ref) = layer_weight_ref(layer, slot) else {
                    return Err(FallbackReason::UnsupportedOp);
                };
                let matrix =
                    qwen_resident(weight_ref).map_err(|_| FallbackReason::UnsupportedDType)?;
                check_matrix(&matrix)?;
            }
            Ok(())
        }
        QwenAccelGraphKind::HeadProj => {
            if slot != 0 {
                return Err(FallbackReason::UnsupportedOp);
            }
            let matrix = qwen_resident(&w.output).map_err(|_| FallbackReason::UnsupportedDType)?;
            check_matrix(&matrix)
        }
    }
}

fn plan_qwen_graph_with_accelerator(
    w: &Qwen35Weights<'_>,
    state: &AcceleratorState,
    graph: &Graph,
    kind: QwenAccelGraphKind,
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
    .map_err(map_qwen_schedule_error)?
    .with_primary(1)
    .map_err(map_qwen_schedule_error)?;
    let mut hook =
        |_node_index: NodeIndex, node: &Node, backend: BackendId| -> Result<(), FallbackReason> {
            match backend {
                0 => Ok(()),
                1 => qwen_accel_node_eligible(w, state, &caps, node, kind),
                _ => Err(FallbackReason::UnsupportedOp),
            }
        };
    scheduler
        .plan_with_eligibility(graph, &mut hook)
        .map_err(map_qwen_schedule_error)
}

fn plan_qwen_graph_with_policy(
    w: &Qwen35Weights<'_>,
    state: &AcceleratorState,
    graph: &Graph,
    kind: QwenAccelGraphKind,
    phase: PlacementPhase,
    mode: PlacementMode,
    policy: &PlacementPolicy,
) -> Result<PlacementPlan, InferenceError> {
    if mode == PlacementMode::CpuOnly {
        return qwen_graph_plan(graph);
    }
    let caps = state.backend.capabilities();
    let phase_costs = placement_phase_costs(policy, phase);
    let profiles = placement_profiles(caps, phase_costs);
    let scheduler = Scheduler::new(&profiles, policy.thermal.snapshot, FallbackPolicy::DISABLED)
        .map_err(map_qwen_schedule_error)?;
    let scheduler = if mode == PlacementMode::HybridAutomatic {
        scheduler
    } else {
        scheduler
            .with_primary(crate::ACCELERATOR_BACKEND_ID)
            .map_err(map_qwen_schedule_error)?
    };
    let mut hook =
        |_node_index: NodeIndex, node: &Node, backend: BackendId| -> Result<(), FallbackReason> {
            match backend {
                0 => Ok(()),
                1 => {
                    qwen_accel_node_eligible(w, state, &caps, node, kind)?;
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
        .map_err(map_qwen_schedule_error)
}

fn build_qwen_plan_set(
    w: &Qwen35Weights<'_>,
    state: &AcceleratorState,
    graphs: &QwenGraphs,
    phase: PlacementPhase,
    mode: PlacementMode,
    policy: &PlacementPolicy,
) -> Result<QwenPlanSet, InferenceError> {
    let embed_plan = qwen_graph_plan(&graphs.embed)?;
    let recurrent_layer_plan = plan_qwen_graph_with_policy(
        w,
        state,
        &graphs.recurrent_layer,
        QwenAccelGraphKind::RecurrentLayer,
        phase,
        mode,
        policy,
    )?;
    let attention_layer_plan = plan_qwen_graph_with_policy(
        w,
        state,
        &graphs.attention_layer,
        QwenAccelGraphKind::AttentionLayer,
        phase,
        mode,
        policy,
    )?;
    let head_norm_plan = qwen_graph_plan(&graphs.head_norm)?;
    let head_proj_plan = plan_qwen_graph_with_policy(
        w,
        state,
        &graphs.head_proj,
        QwenAccelGraphKind::HeadProj,
        phase,
        mode,
        policy,
    )?;
    Ok(QwenPlanSet {
        embed_plan,
        recurrent_layer_plan,
        attention_layer_plan,
        head_norm_plan,
        head_proj_plan,
    })
}

fn qwen_node_has_q8_weight(w: &Qwen35Weights<'_>, node: &Node, kind: QwenAccelGraphKind) -> bool {
    let NodeOp::MatMul(op) = node.op else {
        return false;
    };
    let count = usize::from(op.weight_count).min(op.weights.len());
    match kind {
        QwenAccelGraphKind::Embed | QwenAccelGraphKind::HeadNorm => false,
        QwenAccelGraphKind::RecurrentLayer | QwenAccelGraphKind::AttentionLayer => {
            let want_recurrent = kind == QwenAccelGraphKind::RecurrentLayer;
            (0..count).any(|i| {
                let slot = usize::from(op.weights[i]);
                w.layers.iter().any(|layer| {
                    matches!(&layer.kind, LayerKind::Recurrent(_)) == want_recurrent
                        && layer_weight_ref(layer, slot)
                            .is_some_and(|weight| weight.ty() == GgmlType::Q8_0)
                })
            })
        }
        QwenAccelGraphKind::HeadProj => w.output.ty() == GgmlType::Q8_0,
    }
}

fn qwen_plan_has_accel_q8(
    w: &Qwen35Weights<'_>,
    graph: &Graph,
    plan: &PlacementPlan,
    kind: QwenAccelGraphKind,
) -> bool {
    graph.nodes().iter().enumerate().any(|(idx, node)| {
        plan.get(idx as NodeIndex).is_some_and(|placement| {
            placement.backend != 0 && qwen_node_has_q8_weight(w, node, kind)
        })
    })
}

fn qwen_set_has_accel_q8(w: &Qwen35Weights<'_>, graphs: &QwenGraphs, plans: &QwenPlanSet) -> bool {
    qwen_plan_has_accel_q8(
        w,
        &graphs.recurrent_layer,
        &plans.recurrent_layer_plan,
        QwenAccelGraphKind::RecurrentLayer,
    ) || qwen_plan_has_accel_q8(
        w,
        &graphs.attention_layer,
        &plans.attention_layer_plan,
        QwenAccelGraphKind::AttentionLayer,
    ) || qwen_plan_has_accel_q8(
        w,
        &graphs.head_proj,
        &plans.head_proj_plan,
        QwenAccelGraphKind::HeadProj,
    )
}

fn qwen_u32(v: usize) -> Result<u32, InferenceError> {
    u32::try_from(v).map_err(|_| qwen_graph_error())
}

fn qwen_u16(v: usize) -> Result<u16, InferenceError> {
    u16::try_from(v).map_err(|_| qwen_graph_error())
}

fn qwen_resident<'a>(w: &WeightRef<'a>) -> Result<WeightMatrix<'a>, InferenceError> {
    w.resident()
        .copied()
        .ok_or(InferenceError::Model(GgufError::InvalidConfig(
            "paged weights require a provider",
        )))
}

fn qwen_graph_dtype(ty: KvDType) -> DType {
    match ty {
        KvDType::F32 => DType::F32,
        KvDType::F16 => DType::F16,
        KvDType::Q8_0 => DType::Q8_0,
    }
}

fn build_qwen_embed_graph<P: GraphProducer>(
    cfg: &Qwen35Config,
) -> Result<P::Graph, InferenceError> {
    let cols = qwen_u32(cfg.dim)?;
    let tensors = [qwen_graph_tensor(
        QEX,
        DType::F32,
        exec_graph::Layout::RowMajor,
        TensorRole::Output,
    )];
    let node = qwen_graph_node(
        NodeOp::Embedding(EmbeddingOp { cols }),
        &[],
        &[QEX],
        NodeFlags::NONE,
    )?;
    P::finish(&tensors, &[node])
}

#[allow(clippy::vec_init_then_push)]
fn qwen_quant_tensor(id: TensorId, has_k: bool) -> TensorSpec {
    if has_k {
        qwen_graph_tensor(
            id,
            DType::Q8_K,
            exec_graph::Layout::Q8_KBlockedRow,
            TensorRole::Scratch,
        )
    } else {
        qwen_graph_tensor(
            id,
            DType::Q8_0,
            exec_graph::Layout::Q8_0BlockedRow,
            TensorRole::Scratch,
        )
    }
}

fn qwen_quantize_node(
    cols: u32,
    required_by: [u16; 4],
    required_by_count: u8,
    has_k: bool,
    input: TensorId,
    output: TensorId,
) -> Result<Node, InferenceError> {
    if has_k {
        qwen_graph_node(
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
        qwen_graph_node(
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

fn build_qwen_recurrent_graph<P: GraphProducer>(
    cfg: &Qwen35Config,
    has_k: bool,
) -> Result<P::Graph, InferenceError> {
    let d = qwen_u32(cfg.dim)?;
    let h = qwen_u32(cfg.hidden_dim)?;
    let state = qwen_u16(cfg.ssm.state_size)?;
    let groups = qwen_u16(cfg.ssm.groups)?;
    let v_heads = qwen_u16(cfg.ssm.v_heads)?;
    let inner = qwen_u32(cfg.ssm.inner)?;
    let key_dim = cfg.ssm.groups * cfg.ssm.state_size;
    let conv_channels = 2 * key_dim + cfg.ssm.inner;
    let qkvz_rows = conv_channels + cfg.ssm.inner;
    let eps_bits = cfg.rms_eps.to_bits();
    let tensors = [
        qwen_graph_tensor(
            QRX,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::State,
        ),
        qwen_graph_tensor(
            QRXB,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::Scratch,
        ),
        qwen_quant_tensor(QRQ8, has_k),
        qwen_graph_tensor(
            QRPROJ,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::Scratch,
        ),
        qwen_graph_tensor(
            QRBA,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::Scratch,
        ),
        qwen_graph_tensor(
            QRCONV,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::State,
        ),
        qwen_graph_tensor(
            QRREC,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::State,
        ),
        qwen_graph_tensor(
            QRMIX,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::Scratch,
        ),
        qwen_graph_tensor(
            QRGATE,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::Scratch,
        ),
        qwen_graph_tensor(
            QRUP,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::Scratch,
        ),
        qwen_graph_tensor(
            QRSTAGING,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::State,
        ),
    ];
    let mut nodes = crate::TemplateNodes::<20>::new();
    nodes.push(qwen_graph_node(
        NodeOp::RmsNorm(RmsNormOp {
            cols: d,
            eps_bits,
            weight: 0,
        }),
        &[QRX],
        &[QRXB],
        NodeFlags::NONE,
    )?)?;
    nodes.push(qwen_quantize_node(d, [0, 1, 0, 0], 2, has_k, QRXB, QRQ8)?)?;
    nodes.push(Node::matmul(
        MatMulOp::single(0, qwen_u32(qkvz_rows)?, d, MatMulMode::MatMulPooled),
        QRXB,
        QRQ8,
        QRPROJ,
        0,
    ))?;
    nodes.push(Node::matmul(
        MatMulOp::single(
            1,
            qwen_u32(2 * cfg.ssm.v_heads)?,
            d,
            MatMulMode::MatMulPooled,
        ),
        QRXB,
        QRQ8,
        QRBA,
        0,
    ))?;
    nodes.push(qwen_graph_node(
        NodeOp::ConvSilu(ConvSiluOp {
            channels: qwen_u32(conv_channels)?,
            kernel: cfg.ssm.conv_kernel as u8,
            weight: 3,
        }),
        &[QRPROJ, QRCONV],
        &[QRPROJ, QRCONV],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(qwen_graph_node(
        NodeOp::L2Norm(L2NormOp {
            groups,
            state_size: state,
            eps_bits,
        }),
        &[QRPROJ],
        &[QRPROJ],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(qwen_graph_node(
        NodeOp::DeltaNetStep(DeltaNetStepOp {
            groups,
            v_heads,
            state_size: state,
            inner,
            dt_bias: 4,
            ssm_a: 5,
        }),
        &[QRPROJ, QRBA, QRREC, QRSTAGING],
        &[QRREC, QRSTAGING, QRMIX],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(qwen_graph_node(
        NodeOp::HeadRmsNorm(HeadRmsNormOp {
            head_size: state,
            heads: v_heads,
            row_stride: inner,
            head_stride: u32::from(state),
            eps_bits,
            weight: 2,
        }),
        &[QRMIX],
        &[QRMIX],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(qwen_graph_node(
        NodeOp::GatedSilu(GatedSiluOp {
            head_size: state,
            heads: v_heads,
            z_offset: qwen_u32(conv_channels)?,
            z_row_stride: qwen_u32(qkvz_rows)?,
        }),
        &[QRMIX, QRPROJ],
        &[QRMIX],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(qwen_quantize_node(
        inner,
        [2, 0, 0, 0],
        1,
        has_k,
        QRMIX,
        QRQ8,
    )?)?;
    nodes.push(Node::matmul(
        MatMulOp::single(2, d, qwen_u32(cfg.ssm.inner)?, MatMulMode::MatMulPooled),
        QRMIX,
        QRQ8,
        QRXB,
        0,
    ))?;
    nodes.push(qwen_graph_node(
        NodeOp::Axpy(AxpyOp {
            alpha_bits: 1.0f32.to_bits(),
            cols: d,
        }),
        &[QRXB, QRX],
        &[QRX],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(qwen_graph_node(
        NodeOp::RmsNorm(RmsNormOp {
            cols: d,
            eps_bits,
            weight: 1,
        }),
        &[QRX],
        &[QRXB],
        NodeFlags::NONE,
    )?)?;
    nodes.push(qwen_quantize_node(d, [3, 4, 0, 0], 2, has_k, QRXB, QRQ8)?)?;
    nodes.push(Node::matmul(
        MatMulOp::single(3, h, d, MatMulMode::MatMulPooled),
        QRXB,
        QRQ8,
        QRGATE,
        0,
    ))?;
    nodes.push(Node::matmul(
        MatMulOp::single(4, h, d, MatMulMode::MatMulPooled),
        QRXB,
        QRQ8,
        QRUP,
        0,
    ))?;
    nodes.push(qwen_graph_node(
        NodeOp::SiluMul(SiluMulOp { cols: h }),
        &[QRGATE, QRUP],
        &[QRGATE],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(qwen_quantize_node(h, [5, 0, 0, 0], 1, has_k, QRGATE, QRQ8)?)?;
    nodes.push(Node::matmul(
        MatMulOp::single(5, d, h, MatMulMode::MatMulPooled),
        QRGATE,
        QRQ8,
        QRXB,
        0,
    ))?;
    nodes.push(qwen_graph_node(
        NodeOp::Axpy(AxpyOp {
            alpha_bits: 1.0f32.to_bits(),
            cols: d,
        }),
        &[QRXB, QRX],
        &[QRX],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    P::finish(&tensors, nodes.as_slice())
}

#[allow(clippy::vec_init_then_push)]
fn build_qwen_attention_graph<P: GraphProducer>(
    cfg: &Qwen35Config,
    kv_type: crate::KvType,
    has_k: bool,
) -> Result<P::Graph, InferenceError> {
    let d = qwen_u32(cfg.dim)?;
    let h = qwen_u32(cfg.hidden_dim)?;
    let head_dim = qwen_u16(cfg.head_dim)?;
    let n_heads = qwen_u16(cfg.n_heads)?;
    let n_kv_heads = qwen_u16(cfg.n_kv_heads)?;
    let attn_heads_dim = cfg.n_heads * cfg.head_dim;
    let q_full_rows = 2 * attn_heads_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let rope_dims = qwen_u16(cfg.rope_dims)?;
    let eps_bits = cfg.rms_eps.to_bits();
    let exp_arg = (-2.0 / cfg.rope_dims as f64) * crate::math::ln_f64(f64::from(cfg.rope_theta));
    let theta_scale_bits = compute::math::expf(exp_arg as f32).to_bits();
    let scale_bits = (1.0 / sqrtf(cfg.head_dim as f32)).to_bits();
    let kv_dtype = match kv_type {
        crate::KvType::F32 => KvDType::F32,
        crate::KvType::F16 => KvDType::F16,
        crate::KvType::Q8_0 => KvDType::Q8_0,
    };
    let tensors = [
        qwen_graph_tensor(
            QAX,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::State,
        ),
        qwen_graph_tensor(
            QAXB,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::Scratch,
        ),
        qwen_quant_tensor(QAQ8, has_k),
        qwen_graph_tensor(
            QAPROJ,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::Scratch,
        ),
        qwen_graph_tensor(
            QAK,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::Scratch,
        ),
        qwen_graph_tensor(
            QAV,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::Scratch,
        ),
        qwen_graph_tensor(
            QAKV,
            qwen_graph_dtype(kv_dtype),
            exec_graph::Layout::KvHeadMajor,
            TensorRole::State,
        ),
        qwen_graph_tensor(
            QAMIX,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::Scratch,
        ),
        qwen_graph_tensor(
            QAGATE,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::Scratch,
        ),
        qwen_graph_tensor(
            QAUP,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::Scratch,
        ),
    ];
    let mut nodes = crate::TemplateNodes::<22>::new();
    nodes.push(qwen_graph_node(
        NodeOp::RmsNorm(RmsNormOp {
            cols: d,
            eps_bits,
            weight: 0,
        }),
        &[QAX],
        &[QAXB],
        NodeFlags::NONE,
    )?)?;
    nodes.push(qwen_quantize_node(d, [0, 1, 2, 0], 3, has_k, QAXB, QAQ8)?)?;
    nodes.push(Node::matmul(
        MatMulOp::single(0, qwen_u32(q_full_rows)?, d, MatMulMode::MatMulPooled),
        QAXB,
        QAQ8,
        QAPROJ,
        0,
    ))?;
    nodes.push(Node::matmul(
        MatMulOp::single(1, qwen_u32(kv_dim)?, d, MatMulMode::MatMulPooled),
        QAXB,
        QAQ8,
        QAK,
        0,
    ))?;
    nodes.push(Node::matmul(
        MatMulOp::single(2, qwen_u32(kv_dim)?, d, MatMulMode::MatMulPooled),
        QAXB,
        QAQ8,
        QAV,
        0,
    ))?;
    nodes.push(qwen_graph_node(
        NodeOp::HeadRmsNorm(HeadRmsNormOp {
            head_size: head_dim,
            heads: n_heads,
            row_stride: qwen_u32(q_full_rows)?,
            head_stride: qwen_u32(2 * cfg.head_dim)?,
            eps_bits,
            weight: 2,
        }),
        &[QAPROJ],
        &[QAPROJ],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(qwen_graph_node(
        NodeOp::HeadRmsNorm(HeadRmsNormOp {
            head_size: head_dim,
            heads: n_kv_heads,
            row_stride: qwen_u32(kv_dim)?,
            head_stride: qwen_u32(cfg.head_dim)?,
            eps_bits,
            weight: 3,
        }),
        &[QAK],
        &[QAK],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(qwen_graph_node(
        NodeOp::PartialRope(PartialRopeOp {
            head_dim,
            rotary_dim: rope_dims,
            heads: n_heads,
            kv_heads: n_kv_heads,
            theta_scale_bits,
        }),
        &[QAPROJ, QAK],
        &[QAPROJ, QAK],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(qwen_graph_node(
        NodeOp::KvStore(KvStoreOp {
            kv_dtype,
            kv_heads: n_kv_heads,
            head_dim,
        }),
        &[QAK, QAV, QAKV],
        &[QAKV],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(qwen_graph_node(
        NodeOp::AttentionHead(AttentionHeadOp {
            kv_dtype,
            heads: n_heads,
            kv_heads: n_kv_heads,
            head_dim,
            scale_bits,
        }),
        &[QAPROJ, QAKV],
        &[QAMIX],
        NodeFlags::NONE,
    )?)?;
    nodes.push(qwen_graph_node(
        NodeOp::SigmoidMul(SigmoidMulOp {
            head_size: head_dim,
            heads: n_heads,
        }),
        &[QAMIX, QAPROJ],
        &[QAMIX],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(qwen_quantize_node(
        qwen_u32(attn_heads_dim)?,
        [3, 0, 0, 0],
        1,
        has_k,
        QAMIX,
        QAQ8,
    )?)?;
    nodes.push(Node::matmul(
        MatMulOp::single(3, d, qwen_u32(attn_heads_dim)?, MatMulMode::MatMulPooled),
        QAMIX,
        QAQ8,
        QAXB,
        0,
    ))?;
    nodes.push(qwen_graph_node(
        NodeOp::Axpy(AxpyOp {
            alpha_bits: 1.0f32.to_bits(),
            cols: d,
        }),
        &[QAXB, QAX],
        &[QAX],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(qwen_graph_node(
        NodeOp::RmsNorm(RmsNormOp {
            cols: d,
            eps_bits,
            weight: 1,
        }),
        &[QAX],
        &[QAXB],
        NodeFlags::NONE,
    )?)?;
    nodes.push(qwen_quantize_node(d, [4, 5, 0, 0], 2, has_k, QAXB, QAQ8)?)?;
    nodes.push(Node::matmul(
        MatMulOp::single(4, h, d, MatMulMode::MatMulPooled),
        QAXB,
        QAQ8,
        QAGATE,
        0,
    ))?;
    nodes.push(Node::matmul(
        MatMulOp::single(5, h, d, MatMulMode::MatMulPooled),
        QAXB,
        QAQ8,
        QAUP,
        0,
    ))?;
    nodes.push(qwen_graph_node(
        NodeOp::SiluMul(SiluMulOp { cols: h }),
        &[QAGATE, QAUP],
        &[QAGATE],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    nodes.push(qwen_quantize_node(h, [6, 0, 0, 0], 1, has_k, QAGATE, QAQ8)?)?;
    nodes.push(Node::matmul(
        MatMulOp::single(6, d, h, MatMulMode::MatMulPooled),
        QAGATE,
        QAQ8,
        QAXB,
        0,
    ))?;
    nodes.push(qwen_graph_node(
        NodeOp::Axpy(AxpyOp {
            alpha_bits: 1.0f32.to_bits(),
            cols: d,
        }),
        &[QAXB, QAX],
        &[QAX],
        NodeFlags::WRITES_IN_PLACE,
    )?)?;
    P::finish(&tensors, nodes.as_slice())
}

fn build_qwen_head_norm_graph<P: GraphProducer>(
    cfg: &Qwen35Config,
) -> Result<P::Graph, InferenceError> {
    let d = qwen_u32(cfg.dim)?;
    let tensors = [
        qwen_graph_tensor(
            QHX,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::Input,
        ),
        qwen_graph_tensor(
            QHXB,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::Scratch,
        ),
    ];
    let node = qwen_graph_node(
        NodeOp::RmsNorm(RmsNormOp {
            cols: d,
            eps_bits: cfg.rms_eps.to_bits(),
            weight: 0,
        }),
        &[QHX],
        &[QHXB],
        NodeFlags::NONE,
    )?;
    P::finish(&tensors, &[node])
}

fn build_qwen_head_proj_graph<P: GraphProducer>(
    cfg: &Qwen35Config,
    has_k: bool,
) -> Result<P::Graph, InferenceError> {
    let d = qwen_u32(cfg.dim)?;
    let vocab = qwen_u32(cfg.vocab_size)?;
    let tensors = [
        qwen_graph_tensor(
            QPXB,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::Input,
        ),
        qwen_quant_tensor(QPQ8, has_k),
        qwen_graph_tensor(
            QPLOGITS,
            DType::F32,
            exec_graph::Layout::RowMajor,
            TensorRole::Output,
        ),
    ];
    let nodes = [
        qwen_quantize_node(d, [0, 0, 0, 0], 1, has_k, QPXB, QPQ8)?,
        Node::matmul(
            MatMulOp::single(0, vocab, d, MatMulMode::MatMulPooled),
            QPXB,
            QPQ8,
            QPLOGITS,
            0,
        ),
    ];
    P::finish(&tensors, &nodes)
}

/// The five Qwen3.5 execution-graph templates in the exact order
/// `Session::new` plans them. Both the real graph sink and the counting sink
/// go through [`qwen_templates`], the single source of truth for template
/// construction and parameterisation.
struct QwenTemplates<G> {
    embed: G,
    recurrent_layer: G,
    attention_layer: G,
    head_norm: G,
    head_proj: G,
}

fn qwen_templates<P: GraphProducer>(
    cfg: &Qwen35Config,
    kv_type: crate::KvType,
    has_k: bool,
) -> Result<QwenTemplates<P::Graph>, InferenceError> {
    Ok(QwenTemplates {
        embed: build_qwen_embed_graph::<P>(cfg)?,
        recurrent_layer: build_qwen_recurrent_graph::<P>(cfg, has_k)?,
        attention_layer: build_qwen_attention_graph::<P>(cfg, kv_type, has_k)?,
        head_norm: build_qwen_head_norm_graph::<P>(cfg)?,
        head_proj: build_qwen_head_proj_graph::<P>(cfg, has_k)?,
    })
}

/// Prebuilt Qwen3.5 graphs (built once per Session, never per token) and the
/// shared fixed-size execution state. The resident forward executes every
/// graph through `execute_planned`; the paged direct path is PENDING.
#[derive(Debug)]
struct QwenPlanSet {
    embed_plan: PlacementPlan,
    recurrent_layer_plan: PlacementPlan,
    attention_layer_plan: PlacementPlan,
    head_norm_plan: PlacementPlan,
    head_proj_plan: PlacementPlan,
}

#[derive(Debug)]
struct QwenGraphs {
    embed: Graph,
    recurrent_layer: Graph,
    attention_layer: Graph,
    head_norm: Graph,
    head_proj: Graph,
    embed_plan: PlacementPlan,
    recurrent_layer_plan: PlacementPlan,
    attention_layer_plan: PlacementPlan,
    head_norm_plan: PlacementPlan,
    head_proj_plan: PlacementPlan,
    state: Vec<ExecutionState>,
}

const QWEN_EMBED_NAMES: crate::GraphBufferNames = crate::GraphBufferNames {
    tensors: "graph.embed.tensors",
    nodes: "graph.embed.nodes",
    edges: "graph.embed.edges",
    in_offsets: "graph.embed.in_offsets",
    out_offsets: "graph.embed.out_offsets",
    out_targets: "graph.embed.out_targets",
    layer_starts: "graph.embed.layer_starts",
    placement: "graph.embed.placement",
};
const QWEN_RECURRENT_NAMES: crate::GraphBufferNames = crate::GraphBufferNames {
    tensors: "graph.recurrent_layer.tensors",
    nodes: "graph.recurrent_layer.nodes",
    edges: "graph.recurrent_layer.edges",
    in_offsets: "graph.recurrent_layer.in_offsets",
    out_offsets: "graph.recurrent_layer.out_offsets",
    out_targets: "graph.recurrent_layer.out_targets",
    layer_starts: "graph.recurrent_layer.layer_starts",
    placement: "graph.recurrent_layer.placement",
};
const QWEN_ATTENTION_NAMES: crate::GraphBufferNames = crate::GraphBufferNames {
    tensors: "graph.attention_layer.tensors",
    nodes: "graph.attention_layer.nodes",
    edges: "graph.attention_layer.edges",
    in_offsets: "graph.attention_layer.in_offsets",
    out_offsets: "graph.attention_layer.out_offsets",
    out_targets: "graph.attention_layer.out_targets",
    layer_starts: "graph.attention_layer.layer_starts",
    placement: "graph.attention_layer.placement",
};
const QWEN_HEAD_NORM_NAMES: crate::GraphBufferNames = crate::GraphBufferNames {
    tensors: "graph.head_norm.tensors",
    nodes: "graph.head_norm.nodes",
    edges: "graph.head_norm.edges",
    in_offsets: "graph.head_norm.in_offsets",
    out_offsets: "graph.head_norm.out_offsets",
    out_targets: "graph.head_norm.out_targets",
    layer_starts: "graph.head_norm.layer_starts",
    placement: "graph.head_norm.placement",
};
const QWEN_HEAD_PROJ_NAMES: crate::GraphBufferNames = crate::GraphBufferNames {
    tensors: "graph.head_proj.tensors",
    nodes: "graph.head_proj.nodes",
    edges: "graph.head_proj.edges",
    in_offsets: "graph.head_proj.in_offsets",
    out_offsets: "graph.head_proj.out_offsets",
    out_targets: "graph.head_proj.out_targets",
    layer_starts: "graph.head_proj.layer_starts",
    placement: "graph.head_proj.placement",
};

impl QwenGraphs {
    fn from_templates(templates: QwenTemplates<Graph>) -> Result<Self, InferenceError> {
        let QwenTemplates {
            embed,
            recurrent_layer,
            attention_layer,
            head_norm,
            head_proj,
        } = templates;
        let embed_plan = qwen_graph_plan(&embed)?;
        let recurrent_layer_plan = qwen_graph_plan(&recurrent_layer)?;
        let attention_layer_plan = qwen_graph_plan(&attention_layer)?;
        let head_norm_plan = qwen_graph_plan(&head_norm)?;
        let head_proj_plan = qwen_graph_plan(&head_proj)?;
        Ok(Self {
            embed,
            recurrent_layer,
            attention_layer,
            head_norm,
            head_proj,
            embed_plan,
            recurrent_layer_plan,
            attention_layer_plan,
            head_norm_plan,
            head_proj_plan,
            state: crate::alloc_single(ExecutionState::new())?,
        })
    }

    fn new(
        cfg: &Qwen35Config,
        kv_type: crate::KvType,
        has_k: bool,
    ) -> Result<Self, InferenceError> {
        Self::from_templates(qwen_templates::<RealGraph>(cfg, kv_type, has_k)?)
    }
}

/// Sizing of the five Qwen3.5 prebuilt graph templates, derived either from
/// the materialised graphs (`Session::new`) or the allocation-free template
/// shapes (`Session::plan`).
#[derive(Clone, Copy)]
struct QwenTemplateSizing {
    embed: TemplateSizing,
    recurrent_layer: TemplateSizing,
    attention_layer: TemplateSizing,
    head_norm: TemplateSizing,
    head_proj: TemplateSizing,
}

impl QwenTemplateSizing {
    fn from_graphs(graphs: &QwenGraphs) -> Self {
        Self {
            embed: TemplateSizing::from_graph(&graphs.embed, &graphs.embed_plan),
            recurrent_layer: TemplateSizing::from_graph(
                &graphs.recurrent_layer,
                &graphs.recurrent_layer_plan,
            ),
            attention_layer: TemplateSizing::from_graph(
                &graphs.attention_layer,
                &graphs.attention_layer_plan,
            ),
            head_norm: TemplateSizing::from_graph(&graphs.head_norm, &graphs.head_norm_plan),
            head_proj: TemplateSizing::from_graph(&graphs.head_proj, &graphs.head_proj_plan),
        }
    }

    fn from_shapes(templates: &QwenTemplates<GraphShape>) -> Self {
        Self {
            embed: TemplateSizing::from_shape(&templates.embed),
            recurrent_layer: TemplateSizing::from_shape(&templates.recurrent_layer),
            attention_layer: TemplateSizing::from_shape(&templates.attention_layer),
            head_norm: TemplateSizing::from_shape(&templates.head_norm),
            head_proj: TemplateSizing::from_shape(&templates.head_proj),
        }
    }
}

/// Per-session Qwen3.5 state: attention KV cache, DeltaNet recurrent state,
/// causal-conv history and single-token scratch.
#[derive(Debug)]
pub(crate) struct Qwen35State {
    kv: KvStorage,
    rec_state: Vec<f32>,
    conv_state: Vec<f32>,
    scratch: Scratch,
    context_len: usize,
    batch: usize,
    kv_cache_bytes: u64,
    scratch_bytes: u64,
    graphs: Vec<QwenGraphs>,
    /// Optional phase-specific prefill plans when a placement policy is set;
    /// `graphs` plan fields hold the decode (or default/legacy) plans.
    prefill_plans: Option<Box<QwenPlanSet>>,
}

/// Exact Qwen3.5 session geometry. One computation feeds both
/// [`Qwen35State::new`] (allocation lengths) and [`plan`] (admission sizes).
struct Layout {
    kv_elems: usize,
    rec_elems: usize,
    conv_elems: usize,
    x_len: usize,
    proj_len: usize,
    conv_len: usize,
    ba_len: usize,
    q_len: usize,
    kv_buf_len: usize,
    gate_len: usize,
    up_len: usize,
    mix_len: usize,
    vocab: usize,
    scores_len: usize,
    head_out_len: usize,
    rope_len: usize,
    delta_len: usize,
    q8_len: usize,
    q8_k_len: usize,
    rotated_len: usize,
    staging_len: usize,
    plan: SessionPlan,
}

impl Layout {
    fn compute(
        cfg: &Qwen35Config,
        opts: &SessionOptions,
        graph_sizing: &QwenTemplateSizing,
        batch: usize,
        has_k: bool,
        rotated: bool,
    ) -> Result<Self, InferenceError> {
        if opts.context_len > cfg.max_seq_len {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "context_len",
            )));
        }
        if opts.kv_type == crate::KvType::Q8_0 && !cfg.head_dim.is_multiple_of(compute::QK) {
            return Err(crate::kv_invalid_head_dim());
        }
        let ctx = opts.context_len;
        let d = cfg.dim;
        let h = cfg.hidden_dim;
        let vocab = cfg.vocab_size;
        let state = cfg.ssm.state_size;
        let groups = cfg.ssm.groups;
        let v_heads = cfg.ssm.v_heads;
        let inner = cfg.ssm.inner;
        let conv_prev = cfg
            .ssm
            .conv_kernel
            .checked_sub(1)
            .ok_or(InferenceError::Model(GgufError::InvalidConfig(
                "conv_kernel",
            )))?;
        let key_dim = mul(groups, state)?;
        let conv_channels = add(mul(2, key_dim)?, inner)?;
        let qkvz_rows = add(conv_channels, inner)?;
        let attn_head_dim = cfg.head_dim;
        let attn_heads_dim = mul(cfg.n_heads, attn_head_dim)?;
        let attn_q_rows = mul(attn_heads_dim, 2)?;
        let kv_dim = mul(cfg.n_kv_heads, attn_head_dim)?;

        let mut rec_layers = 0usize;
        let mut attn_layers = 0usize;
        for &r in cfg.recurrent.iter().take(cfg.n_layers) {
            if r {
                rec_layers += 1;
            } else {
                attn_layers += 1;
            }
        }

        // Persistent per-token state.
        let kv_elems = mul(mul(mul(attn_layers, 2)?, ctx)?, kv_dim)?;
        let rec_elems = mul(mul(rec_layers, v_heads)?, mul(state, state)?)?;
        let conv_elems = mul(mul(rec_layers, conv_channels)?, conv_prev)?;

        // Scratch; zero length for buffers unused by this model. Per-token
        // rows are scaled by `batch` below.
        let x_len = d;
        // `proj` holds [qkv_mixed | z] rows (DeltaNet) or [q | gate] rows
        // (attention): size for whichever layer kinds the model has.
        let proj_len = {
            let r = if rec_layers > 0 { qkvz_rows } else { 0 };
            let a = if attn_layers > 0 { attn_q_rows } else { 0 };
            r.max(a)
        };
        let conv_len = if rec_layers > 0 { conv_channels } else { 0 };
        let ba_len = if rec_layers > 0 { mul(v_heads, 2)? } else { 0 };
        let q_len = if attn_layers > 0 { attn_heads_dim } else { 0 };
        let kv_buf_len = if attn_layers > 0 { kv_dim } else { 0 };
        let attn_gate_len = if attn_layers > 0 { attn_heads_dim } else { 0 };
        let _ = attn_gate_len;
        let mix_len = {
            let a = if attn_layers > 0 { attn_heads_dim } else { 0 };
            let r = if rec_layers > 0 { inner } else { 0 };
            a.max(r)
        };
        // `ATTN_MAX_BATCH` tokens of `ctx + head_dim` per pooled attention
        // worker (prefill runs groups of tokens of one head in parallel, see
        // `attention_chunk`).
        let scores_len = if attn_layers > 0 {
            mul(
                ctx.checked_add(attn_head_dim).ok_or_else(oom)?,
                crate::ATTN_MAX_SLOTS * ATTN_MAX_BATCH,
            )?
        } else {
            0
        };
        let head_out_len = {
            let a = if attn_layers > 0 { attn_head_dim } else { 0 };
            let r = if rec_layers > 0 { state } else { 0 };
            a.max(r)
        };
        let rope_len = if attn_layers > 0 { cfg.rope_dims } else { 0 };
        let delta_len = if rec_layers > 0 { state } else { 0 };
        let max_cols = d
            .max(h)
            .max(inner)
            .max(if attn_layers > 0 { attn_heads_dim } else { 0 });
        let q8_len = mul(mul(max_cols.div_ceil(32), Q8_0_BLOCK_BYTES)?, batch)?;
        let q8_k_len = if has_k {
            mul(mul(max_cols.div_ceil(QK_K), Q8_K_BLOCK_BYTES)?, batch)?
        } else {
            0
        };
        let rotated_len = if rotated { max_cols } else { 0 };
        let staging_len = vocab
            .max(mul(qkvz_rows, batch)?)
            .max(mul(h, batch)?)
            .max(mul(d, batch)?)
            .max(mul(attn_q_rows, batch)?)
            .max(mul(mul(v_heads, 2)?, batch)?);
        let x_len = mul(x_len, batch)?;
        let proj_len = mul(proj_len, batch)?;
        let ba_len = mul(ba_len, batch)?;
        let kv_buf_len = mul(kv_buf_len, batch)?;
        let gate_len = mul(h, batch)?;
        let up_len = mul(h, batch)?;
        let mix_len = mul(mix_len, batch)?;

        let f32_bytes = |len: usize| -> Result<u64, InferenceError> {
            (len as u64).checked_mul(4).ok_or_else(oom)
        };
        let mut plan = SessionPlan::new();
        // The recurrent state cannot be made smaller, so it gets the first
        // choice of the free blocks. `Qwen35State::new` allocates in this order.
        plan.push(
            "recurrent_state",
            SessionBufferClass::RecurrentState,
            f32_bytes(rec_elems)?,
        )?;
        plan.push(
            "kv_cache",
            SessionBufferClass::KvCache,
            crate::kv_bytes(opts.kv_type, kv_elems)?,
        )?;
        plan.push(
            "conv_history",
            SessionBufferClass::ConvHistory,
            f32_bytes(conv_elems)?,
        )?;
        for (name, len) in [
            ("scratch.x", x_len),
            ("scratch.xb", x_len),
            ("scratch.proj", proj_len),
            ("scratch.conv", conv_len),
            ("scratch.ba", ba_len),
            ("scratch.q", q_len),
            ("scratch.k", kv_buf_len),
            ("scratch.v", kv_buf_len),
            ("scratch.gate", gate_len),
            ("scratch.up", up_len),
            ("scratch.mix", mix_len),
            ("scratch.logits", vocab),
            ("scratch.scores", scores_len),
            ("scratch.head_out", head_out_len),
            ("scratch.rope", rope_len),
            ("scratch.delta", delta_len),
        ] {
            plan.push(name, SessionBufferClass::Scratch, f32_bytes(len)?)?;
        }
        plan.push("scratch.q8", SessionBufferClass::Scratch, q8_len as u64)?;
        if has_k {
            plan.push("scratch.q8_k", SessionBufferClass::Scratch, q8_k_len as u64)?;
        }
        if rotated {
            plan.push(
                "scratch.rotated",
                SessionBufferClass::Scratch,
                f32_bytes(rotated_len)?,
            )?;
        }
        plan.push(
            "scratch.staging",
            SessionBufferClass::Scratch,
            f32_bytes(staging_len)?,
        )?;
        crate::push_graph_buffers(&mut plan, &QWEN_EMBED_NAMES, graph_sizing.embed)?;
        crate::push_graph_buffers(
            &mut plan,
            &QWEN_RECURRENT_NAMES,
            graph_sizing.recurrent_layer,
        )?;
        crate::push_graph_buffers(
            &mut plan,
            &QWEN_ATTENTION_NAMES,
            graph_sizing.attention_layer,
        )?;
        crate::push_graph_buffers(&mut plan, &QWEN_HEAD_NORM_NAMES, graph_sizing.head_norm)?;
        crate::push_graph_buffers(&mut plan, &QWEN_HEAD_PROJ_NAMES, graph_sizing.head_proj)?;
        plan.push(
            "graph.exec_state",
            SessionBufferClass::Scratch,
            ExecutionState::HEAP_BYTES,
        )?;
        plan.push(
            "graph.container",
            SessionBufferClass::Scratch,
            core::mem::size_of::<QwenGraphs>() as u64,
        )?;
        if plan.total_bytes() > opts.max_bytes {
            return Err(InferenceError::OutOfMemoryBudget {
                requested: plan.total_bytes(),
            });
        }
        Ok(Self {
            kv_elems,
            rec_elems,
            conv_elems,
            x_len,
            proj_len,
            conv_len,
            ba_len,
            q_len,
            kv_buf_len,
            gate_len,
            up_len,
            mix_len,
            vocab,
            scores_len,
            head_out_len,
            rope_len,
            delta_len,
            q8_len,
            q8_k_len,
            rotated_len,
            staging_len,
            plan,
        })
    }
}

/// Plans every Qwen3.5 session buffer with zero heap allocations: the fixed
/// execution-graph templates are only described through the shared template
/// builders and their byte totals come from the topology counts.
pub(crate) fn plan(
    cfg: &Qwen35Config,
    opts: &SessionOptions,
    batch: usize,
    has_k: bool,
    rotated: bool,
) -> Result<SessionPlan, InferenceError> {
    let templates = qwen_templates::<ShapeGraph>(cfg, opts.kv_type, has_k)?;
    let sizing = QwenTemplateSizing::from_shapes(&templates);
    Ok(Layout::compute(cfg, opts, &sizing, batch, has_k, rotated)?.plan)
}

struct QwenSingleBackend<'a, E> {
    inner: &'a mut E,
}

impl<E: NodeExecutor> ScheduledBackends for QwenSingleBackend<'_, E> {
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

fn run_qwen_graph<E: NodeExecutor>(
    graph: &Graph,
    plan: &PlacementPlan,
    state: &mut ExecutionState,
    executor: &mut E,
    counters: &OpCounters,
    stats: Option<&ScheduleStats>,
) -> Result<(), InferenceError> {
    let mut backends = QwenSingleBackend { inner: executor };
    match execute_planned(
        graph,
        state,
        plan,
        ScheduleLimits::SYNC,
        None,
        &mut backends,
        FallbackPolicy::DISABLED,
        Some(counters),
        stats,
    ) {
        Ok(_) => Ok(()),
        Err(_) => Err(qwen_graph_error()),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_qwen_graph_scheduled<E: AcceleratedNodeExecutor>(
    graph: &Graph,
    plan: &PlacementPlan,
    state: &mut ExecutionState,
    executor: &mut E,
    counters: &OpCounters,
    stats: Option<&ScheduleStats>,
    accelerator: &mut Option<&mut AcceleratorState>,
    node_ops: &mut [u64; MAX_BACKENDS],
    matmul_ops: &mut [u64; MAX_BACKENDS],
) -> Result<(), InferenceError> {
    match accelerator.as_mut() {
        Some(accel) => {
            let dummy = ScheduleStats::new();
            let stats_ref = stats.unwrap_or(&dummy);
            crate::run_graph_scheduled(
                graph, plan, state, executor, accel, counters, stats_ref, node_ops, matmul_ops,
            )
        }
        None => run_qwen_graph(graph, plan, state, executor, counters, stats),
    }
}

/// Whether `work` multiply-adds of one decoded token are worth a round of the
/// pool. A pool without a threshold (bare metal) takes every round.
fn worth_a_round(pool: &dyn WorkerPool, work: usize) -> bool {
    let threshold = pool.inline_work_threshold();
    threshold == 0 || work as u64 >= threshold
}

/// RMSNorm of each row of `x` into `out`, a row a task.
pub(crate) fn rmsnorm_rows(
    pool: &dyn WorkerPool,
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    out: &mut [f32],
    x: &[f32],
    weight: &[f32],
    eps: f32,
) {
    let cols = weight.len();
    let tokens = out.len() / cols;
    if pool.workers() > 1 && tokens > 1 {
        for _ in 0..tokens {
            exec.record(OpKind::RmsNorm);
        }
        let kernel = exec.kernel();
        pool.run_chunked(out, cols, &|t, out| {
            kernel.rmsnorm(out, &x[t * cols..(t + 1) * cols], weight, eps);
        });
    } else {
        for (out, x) in out.chunks_exact_mut(cols).zip(x.chunks_exact(cols)) {
            exec.rmsnorm(out, x, weight, eps);
        }
    }
}

/// `y += alpha * x` over rows of `cols`, a row a task.
pub(crate) fn axpy_rows(
    pool: &dyn WorkerPool,
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    alpha: f32,
    x: &[f32],
    y: &mut [f32],
    cols: usize,
) {
    let tokens = y.len() / cols;
    if pool.workers() > 1 && tokens > 1 {
        for _ in 0..tokens {
            exec.record(OpKind::Axpy);
        }
        let kernel = exec.kernel();
        pool.run_chunked(y, cols, &|t, y| {
            kernel.axpy(alpha, &x[t * cols..(t + 1) * cols], y);
        });
    } else {
        for (y, x) in y.chunks_exact_mut(cols).zip(x.chunks_exact(cols)) {
            exec.axpy(alpha, x, y);
        }
    }
}

/// `mix *= silu(z)` with the backend's vector [`Backend::silu_mul`], which
/// gives the same bits as the scalar `z / (1 + expf(-z))` times `mix`.
fn gate_row(kernel: &dyn Backend, mix: &mut [f32], z: &[f32]) {
    let mut buf = [0.0f32; 256];
    for (mix, z) in mix.chunks_mut(buf.len()).zip(z.chunks(buf.len())) {
        let buf = &mut buf[..z.len()];
        buf.copy_from_slice(z);
        kernel.silu_mul(buf, mix);
        mix.copy_from_slice(buf);
    }
}

/// `gate = silu(gate) * up` over rows of `cols`: a row a task, or a single
/// row in pieces.
pub(crate) fn silu_mul_rows(
    pool: &dyn WorkerPool,
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    gate: &mut [f32],
    up: &[f32],
    cols: usize,
) {
    let tokens = gate.len() / cols;
    let kernel = exec.kernel();
    if pool.workers() > 1 && tokens > 1 {
        for _ in 0..tokens {
            exec.record(OpKind::SiluMul);
        }
        pool.run_chunked(gate, cols, &|t, dst| {
            kernel.silu_mul(dst, &up[t * cols..(t + 1) * cols]);
        });
    } else if pool.workers() > 1 && tokens == 1 && worth_a_round(pool, cols) {
        // A multiple of 4 long, so that each value is computed in the same
        // vector lane or scalar tail as in one call over the row.
        let piece = cols.div_ceil(2 * pool.workers()).next_multiple_of(4);
        let whole = cols - cols % piece;
        exec.record(OpKind::SiluMul);
        pool.run_chunked(&mut gate[..whole], piece, &|i, dst| {
            kernel.silu_mul(dst, &up[i * piece..(i + 1) * piece]);
        });
        if whole < cols {
            kernel.silu_mul(&mut gate[whole..], &up[whole..]);
        }
    } else {
        for (gate, up) in gate.chunks_exact_mut(cols).zip(up.chunks_exact(cols)) {
            exec.silu_mul(gate, up);
        }
    }
}

fn qwen_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + expf(-x))
}

// The paged Qwen3.5 path below keeps the pre-graph direct dispatch (PENDING
// for exec-graph migration). The resident path uses these node executors.

struct QwenEmbedExecutor<'a, 'w> {
    backend: &'a dyn Backend,
    counters: &'a OpCounters,
    tokens: &'a [u32],
    x: &'a mut [f32],
    weight: &'a WeightMatrix<'w>,
}

impl NodeExecutor for QwenEmbedExecutor<'_, '_> {
    fn execute(
        &mut self,
        _graph: &Graph,
        _node_index: NodeIndex,
        node: &Node,
    ) -> Result<(), ExecError> {
        let NodeOp::Embedding(op) = node.op else {
            return Err(ExecError::UnsupportedNode);
        };
        let cols = op.cols as usize;
        if cols == 0 || cols != self.weight.cols() {
            return Err(ExecError::InvalidBinding);
        }
        let need = self.tokens.len().saturating_mul(cols);
        if self.x.len() < need {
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
}

impl AcceleratedNodeExecutor for QwenEmbedExecutor<'_, '_> {
    fn execute_accelerated_node(
        &mut self,
        _node: &Node,
        _accel: &mut AcceleratorState,
    ) -> Result<(), BackendRunError> {
        Err(BackendRunError::UnsupportedOp)
    }
}

struct QwenHeadNormExecutor<'a> {
    backend: &'a dyn Backend,
    counters: &'a OpCounters,
    tokens: usize,
    dim: usize,
    eps: f32,
    x: &'a [f32],
    xb: &'a mut [f32],
    norm: &'a [f32],
}

impl NodeExecutor for QwenHeadNormExecutor<'_> {
    fn execute(
        &mut self,
        _graph: &Graph,
        _node_index: NodeIndex,
        node: &Node,
    ) -> Result<(), ExecError> {
        let NodeOp::RmsNorm(op) = node.op else {
            return Err(ExecError::UnsupportedNode);
        };
        let cols = op.cols as usize;
        if cols == 0
            || cols != self.dim
            || self.norm.len() != cols
            || self.x.len() < self.tokens.saturating_mul(cols)
            || self.xb.len() < self.tokens.saturating_mul(cols)
        {
            return Err(ExecError::InvalidBinding);
        }
        let eps = f32::from_bits(op.eps_bits);
        let _ = self.eps;
        let exec = CpuExecutor::new(self.backend, self.counters);
        for t in 0..self.tokens {
            let r = t * cols..(t + 1) * cols;
            exec.rmsnorm(&mut self.xb[r.clone()], &self.x[r.clone()], self.norm, eps);
            #[cfg(test)]
            trace::emit("result_norm", None, &self.xb[r], cols);
        }
        Ok(())
    }
}

impl AcceleratedNodeExecutor for QwenHeadNormExecutor<'_> {
    fn execute_accelerated_node(
        &mut self,
        _node: &Node,
        _accel: &mut AcceleratorState,
    ) -> Result<(), BackendRunError> {
        Err(BackendRunError::UnsupportedOp)
    }
}

struct QwenHeadProjExecutor<'a, 'w> {
    backend: &'a dyn Backend,
    counters: &'a OpCounters,
    pool: &'a dyn WorkerPool,
    weights: &'a [WeightMatrix<'w>],
    tokens: usize,
    x: &'a [f32],
    q8: &'a mut [u8],
    q8_k: &'a mut [u8],
    rotation: Option<Rotation<'a>>,
    rotated: &'a mut [f32],
    logits: &'a mut [f32],
    staging: &'a [AtomicU32],
}

impl NodeExecutor for QwenHeadProjExecutor<'_, '_> {
    fn execute(
        &mut self,
        _graph: &Graph,
        _node_index: NodeIndex,
        node: &Node,
    ) -> Result<(), ExecError> {
        let exec = CpuExecutor::new(self.backend, self.counters);
        match node.op {
            NodeOp::QuantizeRowQ8_0(op) => {
                let cols = op.cols as usize;
                let count = usize::from(op.required_by_count).min(4);
                let needed = op.required_by[..count].iter().any(|&slot| {
                    self.weights
                        .get(usize::from(slot))
                        .is_some_and(|w| crate::needs_q8(w.ty()))
                });
                if !needed {
                    return Ok(());
                }
                if cols == 0 || !cols.is_multiple_of(compute::QK) {
                    return Err(ExecError::InvalidBinding);
                }
                let qrow = cols / compute::QK * Q8_0_BLOCK_BYTES;
                let total = self.tokens.saturating_mul(qrow);
                if self.x.len() < self.tokens.saturating_mul(cols) || self.q8.len() < total {
                    return Err(ExecError::InvalidBinding);
                }
                for t in 0..self.tokens {
                    let r = t * cols..(t + 1) * cols;
                    let qr = t * qrow..(t + 1) * qrow;
                    let src = rotated_row(self.rotation.as_ref(), &self.x[r], self.rotated)
                        .ok_or(ExecError::InvalidBinding)?;
                    exec.quantize_row_q8_0(src, &mut self.q8[qr]);
                }
                Ok(())
            }
            NodeOp::QuantizeRowQ8_K(op) => {
                let cols = op.cols as usize;
                let count = usize::from(op.required_by_count).min(4);
                let needed = op.required_by[..count].iter().any(|&slot| {
                    self.weights
                        .get(usize::from(slot))
                        .is_some_and(|w| crate::needs_q8_k(w.ty()))
                });
                if !needed {
                    return Ok(());
                }
                if cols == 0 || !cols.is_multiple_of(QK_K) {
                    return Err(ExecError::InvalidBinding);
                }
                let qrow = cols / QK_K * Q8_K_BLOCK_BYTES;
                let total = self.tokens.saturating_mul(qrow);
                if self.x.len() < self.tokens.saturating_mul(cols) || self.q8_k.len() < total {
                    return Err(ExecError::InvalidBinding);
                }
                for t in 0..self.tokens {
                    let r = t * cols..(t + 1) * cols;
                    let qr = t * qrow..(t + 1) * qrow;
                    let src = rotated_row(self.rotation.as_ref(), &self.x[r], self.rotated)
                        .ok_or(ExecError::InvalidBinding)?;
                    exec.quantize_row_q8_k(src, &mut self.q8_k[qr]);
                }
                Ok(())
            }
            NodeOp::MatMul(op) => {
                let count = usize::from(op.weight_count);
                if count != 1
                    || op.mode != MatMulMode::MatMulPooled
                    || op.cols == 0
                    || self.weights.is_empty()
                {
                    return Err(ExecError::InvalidBinding);
                }
                let slot = usize::from(op.weights[0]);
                let Some(w) = self.weights.get(slot) else {
                    return Err(ExecError::InvalidBinding);
                };
                let cols = op.cols as usize;
                let rows = op.rows[0] as usize;
                if w.rows() != rows || w.cols() != cols || self.logits.len() < rows {
                    return Err(ExecError::InvalidBinding);
                }
                if self.x.len() < self.tokens.saturating_mul(cols) {
                    return Err(ExecError::InvalidBinding);
                }
                let qrow = cols / compute::QK * Q8_0_BLOCK_BYTES;
                let qrow_k = cols / QK_K * Q8_K_BLOCK_BYTES;
                let xq: Option<&[u8]> = if crate::needs_q8(w.ty()) {
                    Some(
                        self.q8
                            .get(..self.tokens.saturating_mul(qrow))
                            .ok_or(ExecError::InvalidBinding)?,
                    )
                } else {
                    None
                };
                let xq_k: Option<&[u8]> = if crate::needs_q8_k(w.ty()) {
                    Some(
                        self.q8_k
                            .get(..self.tokens.saturating_mul(qrow_k))
                            .ok_or(ExecError::InvalidBinding)?,
                    )
                } else {
                    None
                };
                crate::matmul_pooled(
                    &exec,
                    self.pool,
                    w,
                    self.x,
                    xq,
                    xq_k,
                    self.tokens,
                    rows,
                    &mut self.logits[..rows],
                    self.staging,
                );
                Ok(())
            }
            _ => Err(ExecError::UnsupportedNode),
        }
    }
}

impl AcceleratedNodeExecutor for QwenHeadProjExecutor<'_, '_> {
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
        let count = usize::from(op.weight_count);
        if count != 1
            || op.mode != MatMulMode::MatMulPooled
            || op.cols == 0
            || self.tokens != 1
            || self.weights.is_empty()
        {
            return Err(BackendRunError::SubmissionRejected);
        }
        let slot = usize::from(op.weights[0]);
        let Some(w) = self.weights.get(slot).copied() else {
            return Err(BackendRunError::ExceedsLimit);
        };
        let cols = op.cols as usize;
        let rows = op.rows[0] as usize;
        if w.rows() != rows || w.cols() != cols || self.logits.len() < rows {
            return Err(BackendRunError::ExceedsLimit);
        }
        let x_len = self.tokens.saturating_mul(cols);
        if self.x.len() < x_len {
            return Err(BackendRunError::SubmissionRejected);
        }
        accel.execute_prepared_matmul(
            &w,
            self.tokens,
            cols,
            &self.x[..x_len],
            self.q8_k,
            &mut self.logits[..rows],
        )?;
        CpuExecutor::new(self.backend, self.counters).record(OpKind::MatMul);
        Ok(())
    }
}

struct QwenRecurrentExecutor<'a, 'w> {
    backend: &'a dyn Backend,
    counters: &'a OpCounters,
    pool: &'a dyn WorkerPool,
    cfg: &'a Qwen35Config,
    weights: &'a [WeightMatrix<'w>],
    /// Second halves of weight slots 0 and 1 when stored as split pairs.
    tails: &'a [Option<WeightMatrix<'w>>; 2],
    vecs: &'a [&'a [f32]],
    tokens: usize,
    layer_idx: usize,
    x: &'a mut [f32],
    xb: &'a mut [f32],
    proj: &'a mut [f32],
    ba: &'a mut [f32],
    conv_state: &'a mut [f32],
    rec_state: &'a mut [f32],
    staging: &'a [AtomicU32],
    mix: &'a mut [f32],
    gate: &'a mut [f32],
    up: &'a mut [f32],
    q8: &'a mut [u8],
    q8_k: &'a mut [u8],
    /// Per quantize site, see [`SITE_INPUT`].
    rotations: [Option<Rotation<'a>>; 4],
    rotated: &'a mut [f32],
    delta: &'a mut [f32],
    head_out: &'a mut [f32],
    axpy_count: u8,
}

impl QwenRecurrentExecutor<'_, '_> {
    #[allow(clippy::too_many_arguments)]
    fn exec_rmsnorm(&mut self, op: RmsNormOp) -> Result<(), ExecError> {
        let _ = self.layer_idx;
        let cols = op.cols as usize;
        if cols != self.cfg.dim || cols == 0 {
            return Err(ExecError::InvalidBinding);
        }
        let weight = *self
            .vecs
            .get(usize::from(op.weight))
            .ok_or(ExecError::InvalidBinding)?;
        if weight.len() != cols {
            return Err(ExecError::InvalidBinding);
        }
        let need = self.tokens.saturating_mul(cols);
        if self.x.len() < need || self.xb.len() < need {
            return Err(ExecError::InvalidBinding);
        }
        let eps = f32::from_bits(op.eps_bits);
        let exec = CpuExecutor::new(self.backend, self.counters);
        rmsnorm_rows(
            self.pool,
            &exec,
            &mut self.xb[..need],
            &self.x[..need],
            weight,
            eps,
        );
        #[cfg(test)]
        {
            if op.weight == 0 {
                trace::emit("attn_norm", Some(self.layer_idx), &self.xb[..need], cols);
            } else if op.weight == 1 {
                trace::emit("attn_residual", Some(self.layer_idx), &self.x[..need], cols);
            }
        }
        Ok(())
    }

    fn exec_quantize(&mut self, op: QuantizeRowQ8_0Op, input: TensorId) -> Result<(), ExecError> {
        let cols = op.cols as usize;
        let count = usize::from(op.required_by_count).min(4);
        let needed = op.required_by[..count].iter().any(|&slot| {
            let slot = usize::from(slot);
            self.weights
                .get(slot)
                .into_iter()
                .chain(self.tails.get(slot).and_then(Option::as_ref))
                .any(|w| crate::needs_q8(w.ty()))
        });
        if !needed {
            return Ok(());
        }
        if cols == 0 || !cols.is_multiple_of(compute::QK) {
            return Err(ExecError::InvalidBinding);
        }
        let qrow = cols / compute::QK * Q8_0_BLOCK_BYTES;
        let need = self.tokens.saturating_mul(cols);
        if self.q8.len() < self.tokens.saturating_mul(qrow) {
            return Err(ExecError::InvalidBinding);
        }
        let exec = CpuExecutor::new(self.backend, self.counters);
        let src = match input {
            QRXB => &*self.xb,
            QRMIX => &*self.mix,
            QRGATE => &*self.gate,
            _ => return Err(ExecError::InvalidBinding),
        };
        let src = src
            .get(..self.tokens.saturating_mul(cols))
            .ok_or(ExecError::InvalidBinding)?;
        let site = match input {
            QRXB if op.required_by[0] == 3 => SITE_FFN,
            QRXB => SITE_INPUT,
            QRMIX => SITE_MIX,
            _ => SITE_DOWN,
        };
        if self.rotations[site].is_none() {
            quantize_rows_pooled(&exec, self.pool, src, cols, qrow, false, self.q8);
            return Ok(());
        }
        for t in 0..self.tokens {
            let src = &src[t * cols..(t + 1) * cols];
            let src = rotated_row(self.rotations[site].as_ref(), src, self.rotated)
                .ok_or(ExecError::InvalidBinding)?;
            exec.quantize_row_q8_0(src, &mut self.q8[t * qrow..(t + 1) * qrow]);
        }
        let _ = need;
        Ok(())
    }

    fn exec_quantize_k(&mut self, op: QuantizeRowQ8_KOp, input: TensorId) -> Result<(), ExecError> {
        let cols = op.cols as usize;
        let count = usize::from(op.required_by_count).min(4);
        let needed = op.required_by[..count].iter().any(|&slot| {
            let slot = usize::from(slot);
            self.weights
                .get(slot)
                .into_iter()
                .chain(self.tails.get(slot).and_then(Option::as_ref))
                .any(|w| crate::needs_q8_k(w.ty()))
        });
        if !needed {
            return Ok(());
        }
        if cols == 0 || !cols.is_multiple_of(QK_K) {
            return Err(ExecError::InvalidBinding);
        }
        let qrow = cols / QK_K * Q8_K_BLOCK_BYTES;
        if self.q8_k.len() < self.tokens.saturating_mul(qrow) {
            return Err(ExecError::InvalidBinding);
        }
        let exec = CpuExecutor::new(self.backend, self.counters);
        let src = match input {
            QRXB => &*self.xb,
            QRMIX => &*self.mix,
            QRGATE => &*self.gate,
            _ => return Err(ExecError::InvalidBinding),
        };
        let src = src
            .get(..self.tokens.saturating_mul(cols))
            .ok_or(ExecError::InvalidBinding)?;
        let site = match input {
            QRXB if op.required_by[0] == 3 => SITE_FFN,
            QRXB => SITE_INPUT,
            QRMIX => SITE_MIX,
            _ => SITE_DOWN,
        };
        if self.rotations[site].is_none() {
            quantize_rows_pooled(&exec, self.pool, src, cols, qrow, true, self.q8_k);
            return Ok(());
        }
        for t in 0..self.tokens {
            let src = &src[t * cols..(t + 1) * cols];
            let src = rotated_row(self.rotations[site].as_ref(), src, self.rotated)
                .ok_or(ExecError::InvalidBinding)?;
            exec.quantize_row_q8_k(src, &mut self.q8_k[t * qrow..(t + 1) * qrow]);
        }
        Ok(())
    }

    /// [`Self::exec_matmul`] for a projection stored as `head` and `tail`.
    fn exec_split_matmul(
        &mut self,
        head: &WeightMatrix<'_>,
        tail: &WeightMatrix<'_>,
        input: TensorId,
        output: TensorId,
        cols: usize,
        rows: usize,
    ) -> Result<(), ExecError> {
        if input != QRXB
            || head.cols() != cols
            || tail.cols() != cols
            || head.rows().checked_add(tail.rows()) != Some(rows)
        {
            return Err(ExecError::InvalidBinding);
        }
        let tokens = self.tokens;
        let x = self
            .xb
            .get(..tokens.saturating_mul(cols))
            .ok_or(ExecError::InvalidBinding)?;
        let q8 = self
            .q8
            .get(..tokens.saturating_mul(cols / compute::QK * Q8_0_BLOCK_BYTES));
        let q8_k = self
            .q8_k
            .get(..tokens.saturating_mul(cols / QK_K * Q8_K_BLOCK_BYTES));
        let (out, label) = if output == QRPROJ {
            (&mut *self.proj, "linear_attn_qkvz")
        } else {
            (&mut *self.ba, "beta_alpha")
        };
        let out = out
            .get_mut(..tokens.saturating_mul(rows))
            .ok_or(ExecError::InvalidBinding)?;
        if tokens > 1 && self.mix.len() < tokens.saturating_mul(tail.rows()) {
            return Err(ExecError::InvalidBinding);
        }
        let exec = CpuExecutor::new(self.backend, self.counters);
        let (pool, staging) = (self.pool, self.staging);
        // `mix` holds no live data until this layer's recurrence writes it.
        split_projection(
            tokens,
            head.rows(),
            tail.rows(),
            out,
            self.mix,
            |second, part| {
                let w = if second { tail } else { head };
                let xq = if crate::needs_q8(w.ty()) {
                    Some(q8.ok_or(ExecError::InvalidBinding)?)
                } else {
                    None
                };
                let xq_k = if crate::needs_q8_k(w.ty()) {
                    Some(q8_k.ok_or(ExecError::InvalidBinding)?)
                } else {
                    None
                };
                crate::matmul_pooled(&exec, pool, w, x, xq, xq_k, tokens, w.rows(), part, staging);
                Ok::<(), ExecError>(())
            },
        )?;
        #[cfg(test)]
        trace::emit(label, Some(self.layer_idx), out, rows);
        #[cfg(not(test))]
        let _ = label;
        Ok(())
    }

    fn exec_matmul(
        &mut self,
        op: MatMulOp,
        input: TensorId,
        output: TensorId,
    ) -> Result<(), ExecError> {
        let count = usize::from(op.weight_count);
        if count != 1 || op.mode != MatMulMode::MatMulPooled || op.cols == 0 {
            return Err(ExecError::InvalidBinding);
        }
        let slot = usize::from(op.weights[0]);
        let Some(w) = self.weights.get(slot).copied() else {
            return Err(ExecError::InvalidBinding);
        };
        let cols = op.cols as usize;
        let rows = op.rows[0] as usize;
        if matches!(output, QRPROJ | QRBA) {
            if let Some(tail) = self.tails.get(slot).copied().flatten() {
                return self.exec_split_matmul(&w, &tail, input, output, cols, rows);
            }
        }
        if w.rows() != rows || w.cols() != cols {
            return Err(ExecError::InvalidBinding);
        }
        let x_len = self.tokens.saturating_mul(cols);
        let out_len = self.tokens.saturating_mul(rows);
        let qrow = cols / compute::QK * Q8_0_BLOCK_BYTES;
        let qrow_k = cols / QK_K * Q8_K_BLOCK_BYTES;
        let xq_needed = crate::needs_q8(w.ty());
        let xq_k_needed = crate::needs_q8_k(w.ty());
        if xq_needed && self.q8.len() < self.tokens.saturating_mul(qrow) {
            return Err(ExecError::InvalidBinding);
        }
        if xq_k_needed && self.q8_k.len() < self.tokens.saturating_mul(qrow_k) {
            return Err(ExecError::InvalidBinding);
        }
        let exec = CpuExecutor::new(self.backend, self.counters);
        match output {
            QRPROJ => {
                if input != QRXB {
                    return Err(ExecError::InvalidBinding);
                }
                let x = self.xb.get(..x_len).ok_or(ExecError::InvalidBinding)?;
                let xq = if xq_needed {
                    Some(
                        self.q8
                            .get(..self.tokens * qrow)
                            .ok_or(ExecError::InvalidBinding)?,
                    )
                } else {
                    None
                };
                let xq_k = if xq_k_needed {
                    Some(
                        self.q8_k
                            .get(..self.tokens * qrow_k)
                            .ok_or(ExecError::InvalidBinding)?,
                    )
                } else {
                    None
                };
                let out = &mut self.proj[..out_len];
                crate::matmul_pooled(
                    &exec,
                    self.pool,
                    &w,
                    x,
                    xq,
                    xq_k,
                    self.tokens,
                    rows,
                    out,
                    self.staging,
                );
                #[cfg(test)]
                trace::emit(
                    "linear_attn_qkvz",
                    Some(self.layer_idx),
                    &self.proj[..out_len],
                    rows,
                );
            }
            QRBA => {
                if input != QRXB {
                    return Err(ExecError::InvalidBinding);
                }
                let x = self.xb.get(..x_len).ok_or(ExecError::InvalidBinding)?;
                let xq = if xq_needed {
                    Some(
                        self.q8
                            .get(..self.tokens * qrow)
                            .ok_or(ExecError::InvalidBinding)?,
                    )
                } else {
                    None
                };
                let xq_k = if xq_k_needed {
                    Some(
                        self.q8_k
                            .get(..self.tokens * qrow_k)
                            .ok_or(ExecError::InvalidBinding)?,
                    )
                } else {
                    None
                };
                let out = &mut self.ba[..out_len];
                crate::matmul_pooled(
                    &exec,
                    self.pool,
                    &w,
                    x,
                    xq,
                    xq_k,
                    self.tokens,
                    rows,
                    out,
                    self.staging,
                );
                #[cfg(test)]
                trace::emit(
                    "beta_alpha",
                    Some(self.layer_idx),
                    &self.ba[..out_len],
                    rows,
                );
            }
            QRXB => {
                let x = match input {
                    QRMIX => self.mix.get(..x_len).ok_or(ExecError::InvalidBinding)?,
                    QRGATE => self.gate.get(..x_len).ok_or(ExecError::InvalidBinding)?,
                    _ => return Err(ExecError::InvalidBinding),
                };
                let xq = if xq_needed {
                    Some(
                        self.q8
                            .get(..self.tokens * qrow)
                            .ok_or(ExecError::InvalidBinding)?,
                    )
                } else {
                    None
                };
                let xq_k = if xq_k_needed {
                    Some(
                        self.q8_k
                            .get(..self.tokens * qrow_k)
                            .ok_or(ExecError::InvalidBinding)?,
                    )
                } else {
                    None
                };
                let out = &mut self.xb[..out_len];
                crate::matmul_pooled(
                    &exec,
                    self.pool,
                    &w,
                    x,
                    xq,
                    xq_k,
                    self.tokens,
                    rows,
                    out,
                    self.staging,
                );
            }
            QRGATE => {
                if input != QRXB {
                    return Err(ExecError::InvalidBinding);
                }
                let x = self.xb.get(..x_len).ok_or(ExecError::InvalidBinding)?;
                let xq = if xq_needed {
                    Some(
                        self.q8
                            .get(..self.tokens * qrow)
                            .ok_or(ExecError::InvalidBinding)?,
                    )
                } else {
                    None
                };
                let xq_k = if xq_k_needed {
                    Some(
                        self.q8_k
                            .get(..self.tokens * qrow_k)
                            .ok_or(ExecError::InvalidBinding)?,
                    )
                } else {
                    None
                };
                let out = &mut self.gate[..out_len];
                crate::matmul_pooled(
                    &exec,
                    self.pool,
                    &w,
                    x,
                    xq,
                    xq_k,
                    self.tokens,
                    rows,
                    out,
                    self.staging,
                );
            }
            QRUP => {
                if input != QRXB {
                    return Err(ExecError::InvalidBinding);
                }
                let x = self.xb.get(..x_len).ok_or(ExecError::InvalidBinding)?;
                let xq = if xq_needed {
                    Some(
                        self.q8
                            .get(..self.tokens * qrow)
                            .ok_or(ExecError::InvalidBinding)?,
                    )
                } else {
                    None
                };
                let xq_k = if xq_k_needed {
                    Some(
                        self.q8_k
                            .get(..self.tokens * qrow_k)
                            .ok_or(ExecError::InvalidBinding)?,
                    )
                } else {
                    None
                };
                let out = &mut self.up[..out_len];
                crate::matmul_pooled(
                    &exec,
                    self.pool,
                    &w,
                    x,
                    xq,
                    xq_k,
                    self.tokens,
                    rows,
                    out,
                    self.staging,
                );
            }
            _ => return Err(ExecError::InvalidBinding),
        }
        Ok(())
    }

    fn exec_conv_silu(&mut self, op: ConvSiluOp) -> Result<(), ExecError> {
        let channels = op.channels as usize;
        let kernel = usize::from(op.kernel);
        if channels == 0 || kernel == 0 {
            return Err(ExecError::InvalidBinding);
        }
        let conv_weights = *self
            .vecs
            .get(usize::from(op.weight))
            .ok_or(ExecError::InvalidBinding)?;
        if conv_weights.len() != channels * kernel {
            return Err(ExecError::InvalidBinding);
        }
        let conv_prev = kernel - 1;
        let key_dim = self.cfg.ssm.groups * self.cfg.ssm.state_size;
        let conv_channels = 2 * key_dim + self.cfg.ssm.inner;
        if channels != conv_channels {
            return Err(ExecError::InvalidBinding);
        }
        let rows = conv_channels + self.cfg.ssm.inner;
        if self.proj.len() < self.tokens.saturating_mul(rows)
            || self.conv_state.len() < channels * conv_prev
        {
            return Err(ExecError::InvalidBinding);
        }
        let exec = CpuExecutor::new(self.backend, self.counters);
        let n = self.tokens;
        let workers = self.pool.workers();
        let target_tasks = workers.saturating_mul(4).min(channels);
        let mut chunk_ch = channels.div_ceil(target_tasks.max(1)).max(1);
        const MAX_CONV_CHUNK: usize = 512;
        if chunk_ch > MAX_CONV_CHUNK {
            chunk_ch = MAX_CONV_CHUNK;
        }
        while chunk_ch > 1 && !channels.is_multiple_of(chunk_ch) {
            chunk_ch -= 1;
        }
        let tasks = channels / chunk_ch;
        if workers > 1
            && (n > 1 || worth_a_round(self.pool, channels * kernel))
            && conv_prev > 0
            && tasks > 1
        {
            let backend = self.backend;
            let pool = self.pool;
            // Each task reads and writes only its own channels of every row.
            let proj = as_atomic_bits(self.proj);
            let conv_state = &mut self.conv_state[..channels * conv_prev];
            pool.run_chunked(conv_state, chunk_ch * conv_prev, &|task, chunk| {
                let c_start = task * chunk_ch;
                let w = &conv_weights[c_start * kernel..(c_start + chunk_ch) * kernel];
                let mut buf = [0.0f32; MAX_CONV_CHUNK];
                for t in 0..n {
                    let at = &proj[t * rows + c_start..t * rows + c_start + chunk_ch];
                    for (b, a) in buf.iter_mut().zip(at) {
                        *b = f32::from_bits(a.load(Ordering::Relaxed));
                    }
                    backend.conv_silu(&mut buf[..chunk_ch], chunk, w, chunk_ch);
                    for (a, b) in at.iter().zip(&buf) {
                        a.store(b.to_bits(), Ordering::Relaxed);
                    }
                }
            });
            for _ in 0..n {
                exec.conv_silu();
            }
            return Ok(());
        }
        for t in 0..self.tokens {
            let row = &mut self.proj[t * rows..(t + 1) * rows];
            self.backend.conv_silu(
                &mut row[..channels],
                self.conv_state,
                conv_weights,
                channels,
            );
            exec.conv_silu();
        }
        Ok(())
    }

    fn exec_l2_norm(&mut self, op: L2NormOp) -> Result<(), ExecError> {
        let groups = usize::from(op.groups);
        let state = usize::from(op.state_size);
        if groups == 0 || state == 0 {
            return Err(ExecError::InvalidBinding);
        }
        let key_dim = groups * state;
        let rows = 2 * key_dim + 2 * self.cfg.ssm.inner;
        let n = self.tokens;
        let need = n.saturating_mul(rows);
        if self.proj.len() < need {
            return Err(ExecError::InvalidBinding);
        }
        let eps = f32::from_bits(op.eps_bits);
        let exec = CpuExecutor::new(self.backend, self.counters);
        if self.pool.workers() > 1 && n > 1 {
            for _ in 0..n * 2 * groups {
                exec.record(OpKind::L2Norm);
            }
            let pool = self.pool;
            pool.run_chunked(&mut self.proj[..need], rows, &|_t, row| {
                for h in 0..groups {
                    l2_norm_in_place(&mut row[h * state..(h + 1) * state], eps);
                }
                for h in 0..groups {
                    let base = key_dim + h * state;
                    l2_norm_in_place(&mut row[base..base + state], eps);
                }
            });
        } else {
            for t in 0..n {
                let row = &mut self.proj[t * rows..(t + 1) * rows];
                for h in 0..groups {
                    l2_norm_in_place(&mut row[h * state..(h + 1) * state], eps);
                    exec.l2_norm();
                }
                for h in 0..groups {
                    let base = key_dim + h * state;
                    l2_norm_in_place(&mut row[base..base + state], eps);
                    exec.l2_norm();
                }
            }
        }
        Ok(())
    }

    fn exec_delta_net_step(&mut self, op: DeltaNetStepOp) -> Result<(), ExecError> {
        let state = usize::from(op.state_size);
        let groups = usize::from(op.groups);
        let v_heads = usize::from(op.v_heads);
        let inner = op.inner as usize;
        if state == 0 || groups == 0 || v_heads == 0 || inner == 0 {
            return Err(ExecError::InvalidBinding);
        }
        let dt_bias = *self
            .vecs
            .get(usize::from(op.dt_bias))
            .ok_or(ExecError::InvalidBinding)?;
        let ssm_a = *self
            .vecs
            .get(usize::from(op.ssm_a))
            .ok_or(ExecError::InvalidBinding)?;
        if dt_bias.len() < v_heads || ssm_a.len() < v_heads {
            return Err(ExecError::InvalidBinding);
        }
        if inner != v_heads * state {
            return Err(ExecError::InvalidBinding);
        }
        let key_dim = groups * state;
        let conv_channels = 2 * key_dim + inner;
        let rows = conv_channels + inner;
        let n = self.tokens;
        if self.proj.len() < n.saturating_mul(rows)
            || self.ba.len() < n.saturating_mul(2 * v_heads)
            || self.rec_state.len() < v_heads * state * state
            || self.mix.len() < n.saturating_mul(inner)
        {
            return Err(ExecError::InvalidBinding);
        }
        let workers = self.pool.workers().min(v_heads);
        let slots = (1..=workers)
            .rev()
            .find(|s| v_heads.is_multiple_of(*s))
            .unwrap_or(1);
        let pooled = slots > 1
            && (n > 1 || worth_a_round(self.pool, 4 * v_heads * state * state))
            && state <= POOLED_DELTA_MAX_STATE;
        let exec = CpuExecutor::new(self.backend, self.counters);
        if !pooled {
            if self.delta.len() < state || self.head_out.len() < state {
                return Err(ExecError::InvalidBinding);
            }
            for t in 0..n {
                let row = &self.proj[t * rows..(t + 1) * rows];
                let ba_row = &self.ba[t * 2 * v_heads..(t + 1) * 2 * v_heads];
                for h in 0..v_heads {
                    let g = h % groups;
                    let beta = qwen_sigmoid(ba_row[h]);
                    let alpha = ba_row[v_heads + h];
                    let gate = softplus(alpha + dt_bias[h]) * ssm_a[h];
                    let v_off = 2 * key_dim + h * state;
                    let s_start = h * state * state;
                    let s_end = s_start + state * state;
                    let s_h = &mut self.rec_state[s_start..s_end];
                    let q_start = g * state;
                    let k_start = key_dim + g * state;
                    exec.delta_net_step(
                        s_h,
                        &row[q_start..q_start + state],
                        &row[k_start..k_start + state],
                        &row[v_off..v_off + state],
                        beta,
                        gate,
                        &mut self.delta[..state],
                        &mut self.head_out[..state],
                    );
                    let so = t * inner + h * state;
                    self.mix[so..so + state].copy_from_slice(&self.head_out[..state]);
                }
            }
            return Ok(());
        }
        for _ in 0..n * v_heads {
            exec.record(OpKind::DeltaNetStep);
        }
        let kernel = exec.kernel();
        let proj_ro: &[f32] = self.proj;
        let ba_ro: &[f32] = self.ba;
        // Head `h` alone writes its `state` values of every token's row.
        let mix = as_atomic_bits(self.mix);
        let rec_state: &mut [f32] = self.rec_state;
        self.pool.run_chunked(
            &mut rec_state[..v_heads * state * state],
            state * state,
            &|h, s_h| {
                let mut delta_buf = [0.0f32; POOLED_DELTA_MAX_STATE];
                let mut out_buf = [0.0f32; POOLED_DELTA_MAX_STATE];
                let g = h % groups;
                for t in 0..n {
                    let row = &proj_ro[t * rows..(t + 1) * rows];
                    let ba_row = &ba_ro[t * 2 * v_heads..(t + 1) * 2 * v_heads];
                    let beta = qwen_sigmoid(ba_row[h]);
                    let alpha = ba_row[v_heads + h];
                    let gate = softplus(alpha + dt_bias[h]) * ssm_a[h];
                    let v_off = 2 * key_dim + h * state;
                    kernel.delta_net_step(
                        s_h,
                        &row[g * state..(g + 1) * state],
                        &row[key_dim + g * state..key_dim + (g + 1) * state],
                        &row[v_off..v_off + state],
                        beta,
                        gate,
                        &mut delta_buf[..state],
                        &mut out_buf[..state],
                    );
                    let so = t * inner + h * state;
                    for (i, &val) in out_buf[..state].iter().enumerate() {
                        mix[so + i].store(val.to_bits(), Ordering::Relaxed);
                    }
                }
            },
        );
        Ok(())
    }

    fn exec_head_rmsnorm(&mut self, op: HeadRmsNormOp, input: TensorId) -> Result<(), ExecError> {
        let head_size = usize::from(op.head_size);
        let heads = usize::from(op.heads);
        let row_stride = op.row_stride as usize;
        let head_stride = op.head_stride as usize;
        if head_size == 0 || heads == 0 || row_stride == 0 || head_stride < head_size {
            return Err(ExecError::InvalidBinding);
        }
        let weight = *self
            .vecs
            .get(usize::from(op.weight))
            .ok_or(ExecError::InvalidBinding)?;
        if weight.len() != head_size {
            return Err(ExecError::InvalidBinding);
        }
        let n = self.tokens;
        let need = n.saturating_mul(row_stride);
        if self.head_out.len() < head_size {
            return Err(ExecError::InvalidBinding);
        }
        let eps = f32::from_bits(op.eps_bits);
        let exec = CpuExecutor::new(self.backend, self.counters);
        let buf: &mut [f32] = match input {
            QRPROJ => self.proj.get_mut(..need).ok_or(ExecError::InvalidBinding)?,
            QRMIX => self.mix.get_mut(..need).ok_or(ExecError::InvalidBinding)?,
            _ => return Err(ExecError::InvalidBinding),
        };
        if self.pool.workers() > 1 && n > 1 && head_size <= 512 {
            let kernel = self.backend;
            for _ in 0..n * heads {
                exec.record(OpKind::RmsNorm);
            }
            let pool = self.pool;
            pool.run_chunked(buf, row_stride, &|_t, chunk| {
                let mut scratch = [0.0f32; 512];
                for h in 0..heads {
                    let off = h * head_stride;
                    kernel.rmsnorm(
                        &mut scratch[..head_size],
                        &chunk[off..off + head_size],
                        weight,
                        eps,
                    );
                    chunk[off..off + head_size].copy_from_slice(&scratch[..head_size]);
                }
            });
        } else {
            let scratch = &mut self.head_out[..head_size];
            for t in 0..n {
                let row = t * row_stride;
                for h in 0..heads {
                    let off = row + h * head_stride;
                    exec.rmsnorm(scratch, &buf[off..off + head_size], weight, eps);
                    buf[off..off + head_size].copy_from_slice(scratch);
                }
            }
        }
        Ok(())
    }

    fn exec_gated_silu(&mut self, op: GatedSiluOp) -> Result<(), ExecError> {
        let head_size = usize::from(op.head_size);
        let heads = usize::from(op.heads);
        let z_offset = op.z_offset as usize;
        let z_row_stride = op.z_row_stride as usize;
        if head_size == 0 || heads == 0 || z_row_stride == 0 {
            return Err(ExecError::InvalidBinding);
        }
        let inner = head_size
            .checked_mul(heads)
            .ok_or(ExecError::InvalidBinding)?;
        let n = self.tokens;
        let need_mix = n.saturating_mul(inner);
        let need_proj = n.saturating_mul(z_row_stride);
        if self.mix.len() < need_mix
            || self.proj.len() < need_proj
            || z_offset + inner > z_row_stride
        {
            return Err(ExecError::InvalidBinding);
        }
        let exec = CpuExecutor::new(self.backend, self.counters);
        if self.pool.workers() > 1 && n > 1 {
            for _ in 0..n * heads {
                exec.record(OpKind::GatedSilu);
            }
            let proj = &self.proj[..need_proj];
            let pool = self.pool;
            let kernel = exec.kernel();
            pool.run_chunked(&mut self.mix[..need_mix], inner, &|t, mix_row| {
                let z = &proj[t * z_row_stride + z_offset..][..inner];
                gate_row(kernel, mix_row, z);
            });
        } else {
            for t in 0..n {
                let z = &self.proj[t * z_row_stride + z_offset..][..inner];
                gate_row(exec.kernel(), &mut self.mix[t * inner..(t + 1) * inner], z);
                for _ in 0..heads {
                    exec.gated_silu();
                }
            }
        }
        #[cfg(test)]
        trace::emit(
            "final_output",
            Some(self.layer_idx),
            &self.mix[..need_mix],
            inner,
        );
        Ok(())
    }

    fn exec_axpy(&mut self, op: AxpyOp) -> Result<(), ExecError> {
        let cols = op.cols as usize;
        let len = self.tokens.saturating_mul(cols);
        if cols == 0 || self.xb.len() < len || self.x.len() < len {
            return Err(ExecError::InvalidBinding);
        }
        let alpha = f32::from_bits(op.alpha_bits);
        let exec = CpuExecutor::new(self.backend, self.counters);
        axpy_rows(
            self.pool,
            &exec,
            alpha,
            &self.xb[..len],
            &mut self.x[..len],
            cols,
        );
        self.axpy_count = self.axpy_count.saturating_add(1);
        #[cfg(test)]
        if self.axpy_count == 2 {
            trace::emit("l_out", Some(self.layer_idx), &self.x[..len], cols);
        }
        Ok(())
    }

    fn exec_silu_mul(&mut self, op: SiluMulOp) -> Result<(), ExecError> {
        let cols = op.cols as usize;
        let len = self.tokens.saturating_mul(cols);
        if cols == 0 || self.gate.len() < len || self.up.len() < len {
            return Err(ExecError::InvalidBinding);
        }
        let exec = CpuExecutor::new(self.backend, self.counters);
        silu_mul_rows(
            self.pool,
            &exec,
            &mut self.gate[..len],
            &self.up[..len],
            cols,
        );
        Ok(())
    }
}

impl NodeExecutor for QwenRecurrentExecutor<'_, '_> {
    fn execute(
        &mut self,
        _graph: &Graph,
        _node_index: NodeIndex,
        node: &Node,
    ) -> Result<(), ExecError> {
        match node.op {
            NodeOp::RmsNorm(op) => self.exec_rmsnorm(op),
            NodeOp::QuantizeRowQ8_0(op) => {
                let input = node.inputs[0].ok_or(ExecError::InvalidBinding)?;
                self.exec_quantize(op, input)
            }
            NodeOp::QuantizeRowQ8_K(op) => {
                let input = node.inputs[0].ok_or(ExecError::InvalidBinding)?;
                self.exec_quantize_k(op, input)
            }
            NodeOp::MatMul(op) => {
                let input = node.inputs[0].ok_or(ExecError::InvalidBinding)?;
                let output = node.outputs[0].ok_or(ExecError::InvalidBinding)?;
                self.exec_matmul(op, input, output)
            }
            NodeOp::ConvSilu(op) => self.exec_conv_silu(op),
            NodeOp::L2Norm(op) => self.exec_l2_norm(op),
            NodeOp::DeltaNetStep(op) => self.exec_delta_net_step(op),
            NodeOp::HeadRmsNorm(op) => {
                let input = node.inputs[0].ok_or(ExecError::InvalidBinding)?;
                self.exec_head_rmsnorm(op, input)
            }
            NodeOp::GatedSilu(op) => self.exec_gated_silu(op),
            NodeOp::Axpy(op) => self.exec_axpy(op),
            NodeOp::SiluMul(op) => self.exec_silu_mul(op),
            _ => Err(ExecError::UnsupportedNode),
        }
    }
}

impl AcceleratedNodeExecutor for QwenRecurrentExecutor<'_, '_> {
    fn node_has_q8_contract(&self, node: &Node) -> bool {
        let NodeOp::MatMul(op) = node.op else {
            return false;
        };
        if usize::from(op.weight_count) != 1 {
            return false;
        }
        self.weights
            .get(usize::from(op.weights[0]))
            .is_some_and(|w| w.ty() == GgmlType::Q8_0)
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
        if count != 1 || op.mode != MatMulMode::MatMulPooled || op.cols == 0 {
            return Err(BackendRunError::SubmissionRejected);
        }
        let slot = usize::from(op.weights[0]);
        let Some(w) = self.weights.get(slot).copied() else {
            return Err(BackendRunError::ExceedsLimit);
        };
        let cols = op.cols as usize;
        let rows = op.rows[0] as usize;
        if w.rows() != rows || w.cols() != cols {
            return Err(BackendRunError::ExceedsLimit);
        }
        let tokens = self.tokens;
        let input_id = node.inputs[0].ok_or(BackendRunError::SubmissionRejected)?;
        let output_id = node.outputs[0].ok_or(BackendRunError::SubmissionRejected)?;
        let x_len = tokens
            .checked_mul(cols)
            .ok_or(BackendRunError::ExceedsLimit)?;
        let out_len = tokens
            .checked_mul(rows)
            .ok_or(BackendRunError::ExceedsLimit)?;
        match output_id {
            QRPROJ => {
                if input_id != QRXB || self.xb.len() < x_len || self.proj.len() < out_len {
                    return Err(BackendRunError::SubmissionRejected);
                }
                accel.execute_prepared_matmul(
                    &w,
                    tokens,
                    cols,
                    &self.xb[..x_len],
                    self.q8_k,
                    &mut self.proj[..out_len],
                )?;
            }
            QRBA => {
                if input_id != QRXB || self.xb.len() < x_len || self.ba.len() < out_len {
                    return Err(BackendRunError::SubmissionRejected);
                }
                accel.execute_prepared_matmul(
                    &w,
                    tokens,
                    cols,
                    &self.xb[..x_len],
                    self.q8_k,
                    &mut self.ba[..out_len],
                )?;
            }
            QRXB => {
                if self.xb.len() < out_len {
                    return Err(BackendRunError::SubmissionRejected);
                }
                match input_id {
                    QRMIX => {
                        if self.mix.len() < x_len {
                            return Err(BackendRunError::SubmissionRejected);
                        }
                        accel.execute_prepared_matmul(
                            &w,
                            tokens,
                            cols,
                            &self.mix[..x_len],
                            self.q8_k,
                            &mut self.xb[..out_len],
                        )?;
                    }
                    QRGATE => {
                        if self.gate.len() < x_len {
                            return Err(BackendRunError::SubmissionRejected);
                        }
                        accel.execute_prepared_matmul(
                            &w,
                            tokens,
                            cols,
                            &self.gate[..x_len],
                            self.q8_k,
                            &mut self.xb[..out_len],
                        )?;
                    }
                    _ => return Err(BackendRunError::SubmissionRejected),
                }
            }
            QRGATE => {
                if input_id != QRXB || self.xb.len() < x_len || self.gate.len() < out_len {
                    return Err(BackendRunError::SubmissionRejected);
                }
                accel.execute_prepared_matmul(
                    &w,
                    tokens,
                    cols,
                    &self.xb[..x_len],
                    self.q8_k,
                    &mut self.gate[..out_len],
                )?;
            }
            QRUP => {
                if input_id != QRXB || self.xb.len() < x_len || self.up.len() < out_len {
                    return Err(BackendRunError::SubmissionRejected);
                }
                accel.execute_prepared_matmul(
                    &w,
                    tokens,
                    cols,
                    &self.xb[..x_len],
                    self.q8_k,
                    &mut self.up[..out_len],
                )?;
            }
            _ => return Err(BackendRunError::SubmissionRejected),
        }
        CpuExecutor::new(self.backend, self.counters).record(OpKind::MatMul);
        Ok(())
    }
}

struct QwenAttentionExecutor<'a, 'w> {
    backend: &'a dyn Backend,
    counters: &'a OpCounters,
    pool: &'a dyn WorkerPool,
    cfg: &'a Qwen35Config,
    weights: &'a [WeightMatrix<'w>],
    vecs: &'a [&'a [f32]],
    tokens: usize,
    base_pos: usize,
    context_len: usize,
    kv_slot: usize,
    layer_idx: usize,
    kv: &'a mut KvStorage,
    x: &'a mut [f32],
    xb: &'a mut [f32],
    proj: &'a mut [f32],
    k: &'a mut [f32],
    v: &'a mut [f32],
    mix: &'a mut [f32],
    gate: &'a mut [f32],
    up: &'a mut [f32],
    q8: &'a mut [u8],
    q8_k: &'a mut [u8],
    /// Per quantize site, see [`SITE_INPUT`].
    rotations: [Option<Rotation<'a>>; 4],
    rotated: &'a mut [f32],
    scores: &'a mut [f32],
    staging: &'a [AtomicU32],
    rope: &'a mut [f32],
    head_out: &'a mut [f32],
    axpy_count: u8,
}

impl QwenAttentionExecutor<'_, '_> {
    fn exec_rmsnorm(&mut self, op: RmsNormOp) -> Result<(), ExecError> {
        let _ = self.layer_idx;
        let cols = op.cols as usize;
        if cols != self.cfg.dim || cols == 0 {
            return Err(ExecError::InvalidBinding);
        }
        let weight = *self
            .vecs
            .get(usize::from(op.weight))
            .ok_or(ExecError::InvalidBinding)?;
        if weight.len() != cols {
            return Err(ExecError::InvalidBinding);
        }
        let need = self.tokens.saturating_mul(cols);
        if self.x.len() < need || self.xb.len() < need {
            return Err(ExecError::InvalidBinding);
        }
        let eps = f32::from_bits(op.eps_bits);
        let exec = CpuExecutor::new(self.backend, self.counters);
        rmsnorm_rows(
            self.pool,
            &exec,
            &mut self.xb[..need],
            &self.x[..need],
            weight,
            eps,
        );
        #[cfg(test)]
        {
            if op.weight == 0 {
                trace::emit("attn_norm", Some(self.layer_idx), &self.xb[..need], cols);
            } else if op.weight == 1 {
                trace::emit("attn_residual", Some(self.layer_idx), &self.x[..need], cols);
            }
        }
        Ok(())
    }

    fn exec_quantize(&mut self, op: QuantizeRowQ8_0Op, input: TensorId) -> Result<(), ExecError> {
        let cols = op.cols as usize;
        let count = usize::from(op.required_by_count).min(4);
        let needed = op.required_by[..count].iter().any(|&slot| {
            self.weights
                .get(usize::from(slot))
                .is_some_and(|w| crate::needs_q8(w.ty()))
        });
        if !needed {
            return Ok(());
        }
        if cols == 0 || !cols.is_multiple_of(compute::QK) {
            return Err(ExecError::InvalidBinding);
        }
        let qrow = cols / compute::QK * Q8_0_BLOCK_BYTES;
        if self.q8.len() < self.tokens.saturating_mul(qrow) {
            return Err(ExecError::InvalidBinding);
        }
        let exec = CpuExecutor::new(self.backend, self.counters);
        let src = match input {
            QAXB => &*self.xb,
            QAMIX => &*self.mix,
            QAGATE => &*self.gate,
            _ => return Err(ExecError::InvalidBinding),
        };
        let src = src
            .get(..self.tokens.saturating_mul(cols))
            .ok_or(ExecError::InvalidBinding)?;
        let site = match input {
            QAXB if op.required_by[0] == 4 => SITE_FFN,
            QAXB => SITE_INPUT,
            QAMIX => SITE_MIX,
            _ => SITE_DOWN,
        };
        if self.rotations[site].is_none() {
            quantize_rows_pooled(&exec, self.pool, src, cols, qrow, false, self.q8);
            return Ok(());
        }
        for t in 0..self.tokens {
            let src = &src[t * cols..(t + 1) * cols];
            let src = rotated_row(self.rotations[site].as_ref(), src, self.rotated)
                .ok_or(ExecError::InvalidBinding)?;
            exec.quantize_row_q8_0(src, &mut self.q8[t * qrow..(t + 1) * qrow]);
        }
        Ok(())
    }

    fn exec_quantize_k(&mut self, op: QuantizeRowQ8_KOp, input: TensorId) -> Result<(), ExecError> {
        let cols = op.cols as usize;
        let count = usize::from(op.required_by_count).min(4);
        let needed = op.required_by[..count].iter().any(|&slot| {
            self.weights
                .get(usize::from(slot))
                .is_some_and(|w| crate::needs_q8_k(w.ty()))
        });
        if !needed {
            return Ok(());
        }
        if cols == 0 || !cols.is_multiple_of(QK_K) {
            return Err(ExecError::InvalidBinding);
        }
        let qrow = cols / QK_K * Q8_K_BLOCK_BYTES;
        if self.q8_k.len() < self.tokens.saturating_mul(qrow) {
            return Err(ExecError::InvalidBinding);
        }
        let exec = CpuExecutor::new(self.backend, self.counters);
        let src = match input {
            QAXB => &*self.xb,
            QAMIX => &*self.mix,
            QAGATE => &*self.gate,
            _ => return Err(ExecError::InvalidBinding),
        };
        let src = src
            .get(..self.tokens.saturating_mul(cols))
            .ok_or(ExecError::InvalidBinding)?;
        let site = match input {
            QAXB if op.required_by[0] == 4 => SITE_FFN,
            QAXB => SITE_INPUT,
            QAMIX => SITE_MIX,
            _ => SITE_DOWN,
        };
        if self.rotations[site].is_none() {
            quantize_rows_pooled(&exec, self.pool, src, cols, qrow, true, self.q8_k);
            return Ok(());
        }
        for t in 0..self.tokens {
            let src = &src[t * cols..(t + 1) * cols];
            let src = rotated_row(self.rotations[site].as_ref(), src, self.rotated)
                .ok_or(ExecError::InvalidBinding)?;
            exec.quantize_row_q8_k(src, &mut self.q8_k[t * qrow..(t + 1) * qrow]);
        }
        Ok(())
    }

    fn exec_matmul(
        &mut self,
        op: MatMulOp,
        input: TensorId,
        output: TensorId,
    ) -> Result<(), ExecError> {
        let count = usize::from(op.weight_count);
        if count != 1 || op.mode != MatMulMode::MatMulPooled || op.cols == 0 {
            return Err(ExecError::InvalidBinding);
        }
        let slot = usize::from(op.weights[0]);
        let Some(w) = self.weights.get(slot).copied() else {
            return Err(ExecError::InvalidBinding);
        };
        let cols = op.cols as usize;
        let rows = op.rows[0] as usize;
        if w.rows() != rows || w.cols() != cols {
            return Err(ExecError::InvalidBinding);
        }
        let x_len = self.tokens.saturating_mul(cols);
        let out_len = self.tokens.saturating_mul(rows);
        let qrow = cols / compute::QK * Q8_0_BLOCK_BYTES;
        let qrow_k = cols / QK_K * Q8_K_BLOCK_BYTES;
        let xq_needed = crate::needs_q8(w.ty());
        let xq_k_needed = crate::needs_q8_k(w.ty());
        if xq_needed && self.q8.len() < self.tokens.saturating_mul(qrow) {
            return Err(ExecError::InvalidBinding);
        }
        if xq_k_needed && self.q8_k.len() < self.tokens.saturating_mul(qrow_k) {
            return Err(ExecError::InvalidBinding);
        }
        let exec = CpuExecutor::new(self.backend, self.counters);
        let xq = if xq_needed {
            Some(
                self.q8
                    .get(..self.tokens * qrow)
                    .ok_or(ExecError::InvalidBinding)?,
            )
        } else {
            None
        };
        let xq_k = if xq_k_needed {
            Some(
                self.q8_k
                    .get(..self.tokens * qrow_k)
                    .ok_or(ExecError::InvalidBinding)?,
            )
        } else {
            None
        };
        match output {
            QAPROJ => {
                if input != QAXB {
                    return Err(ExecError::InvalidBinding);
                }
                let x = self.xb.get(..x_len).ok_or(ExecError::InvalidBinding)?;
                crate::matmul_pooled(
                    &exec,
                    self.pool,
                    &w,
                    x,
                    xq,
                    xq_k,
                    self.tokens,
                    rows,
                    &mut self.proj[..out_len],
                    self.staging,
                );
            }
            QAK => {
                if input != QAXB {
                    return Err(ExecError::InvalidBinding);
                }
                let x = self.xb.get(..x_len).ok_or(ExecError::InvalidBinding)?;
                crate::matmul_pooled(
                    &exec,
                    self.pool,
                    &w,
                    x,
                    xq,
                    xq_k,
                    self.tokens,
                    rows,
                    &mut self.k[..out_len],
                    self.staging,
                );
            }
            QAV => {
                if input != QAXB {
                    return Err(ExecError::InvalidBinding);
                }
                let x = self.xb.get(..x_len).ok_or(ExecError::InvalidBinding)?;
                crate::matmul_pooled(
                    &exec,
                    self.pool,
                    &w,
                    x,
                    xq,
                    xq_k,
                    self.tokens,
                    rows,
                    &mut self.v[..out_len],
                    self.staging,
                );
            }
            QAGATE => {
                if input != QAXB {
                    return Err(ExecError::InvalidBinding);
                }
                let x = self.xb.get(..x_len).ok_or(ExecError::InvalidBinding)?;
                crate::matmul_pooled(
                    &exec,
                    self.pool,
                    &w,
                    x,
                    xq,
                    xq_k,
                    self.tokens,
                    rows,
                    &mut self.gate[..out_len],
                    self.staging,
                );
            }
            QAUP => {
                if input != QAXB {
                    return Err(ExecError::InvalidBinding);
                }
                let x = self.xb.get(..x_len).ok_or(ExecError::InvalidBinding)?;
                crate::matmul_pooled(
                    &exec,
                    self.pool,
                    &w,
                    x,
                    xq,
                    xq_k,
                    self.tokens,
                    rows,
                    &mut self.up[..out_len],
                    self.staging,
                );
            }
            QAXB => {
                let x = match input {
                    QAMIX => self.mix.get(..x_len).ok_or(ExecError::InvalidBinding)?,
                    QAGATE => self.gate.get(..x_len).ok_or(ExecError::InvalidBinding)?,
                    _ => return Err(ExecError::InvalidBinding),
                };
                crate::matmul_pooled(
                    &exec,
                    self.pool,
                    &w,
                    x,
                    xq,
                    xq_k,
                    self.tokens,
                    rows,
                    &mut self.xb[..out_len],
                    self.staging,
                );
            }
            _ => return Err(ExecError::InvalidBinding),
        }
        Ok(())
    }

    fn exec_head_rmsnorm(&mut self, op: HeadRmsNormOp, input: TensorId) -> Result<(), ExecError> {
        let head_size = usize::from(op.head_size);
        let heads = usize::from(op.heads);
        let row_stride = op.row_stride as usize;
        let head_stride = op.head_stride as usize;
        if head_size == 0 || heads == 0 || row_stride == 0 || head_stride < head_size {
            return Err(ExecError::InvalidBinding);
        }
        let weight = *self
            .vecs
            .get(usize::from(op.weight))
            .ok_or(ExecError::InvalidBinding)?;
        if weight.len() != head_size {
            return Err(ExecError::InvalidBinding);
        }
        let n = self.tokens;
        let need = n.saturating_mul(row_stride);
        if self.head_out.len() < head_size {
            return Err(ExecError::InvalidBinding);
        }
        let eps = f32::from_bits(op.eps_bits);
        let exec = CpuExecutor::new(self.backend, self.counters);
        let buf: &mut [f32] = match input {
            QAPROJ => self.proj.get_mut(..need).ok_or(ExecError::InvalidBinding)?,
            QAK => self.k.get_mut(..need).ok_or(ExecError::InvalidBinding)?,
            _ => return Err(ExecError::InvalidBinding),
        };
        if self.pool.workers() > 1 && n > 1 && head_size <= 512 {
            let kernel = self.backend;
            for _ in 0..n * heads {
                exec.record(OpKind::RmsNorm);
            }
            let pool = self.pool;
            pool.run_chunked(buf, row_stride, &|_t, chunk| {
                let mut scratch = [0.0f32; 512];
                for h in 0..heads {
                    let off = h * head_stride;
                    kernel.rmsnorm(
                        &mut scratch[..head_size],
                        &chunk[off..off + head_size],
                        weight,
                        eps,
                    );
                    chunk[off..off + head_size].copy_from_slice(&scratch[..head_size]);
                }
            });
        } else {
            let scratch = &mut self.head_out[..head_size];
            for t in 0..n {
                let row = t * row_stride;
                for h in 0..heads {
                    let off = row + h * head_stride;
                    exec.rmsnorm(scratch, &buf[off..off + head_size], weight, eps);
                    buf[off..off + head_size].copy_from_slice(scratch);
                }
            }
        }
        Ok(())
    }

    fn exec_partial_rope(&mut self, op: PartialRopeOp) -> Result<(), ExecError> {
        let head_dim = usize::from(op.head_dim);
        let rotary_dim = usize::from(op.rotary_dim);
        let heads = usize::from(op.heads);
        let kv_heads = usize::from(op.kv_heads);
        if head_dim == 0
            || rotary_dim == 0
            || rotary_dim > head_dim
            || !rotary_dim.is_multiple_of(2)
            || heads == 0
            || kv_heads == 0
            || self.rope.len() < rotary_dim
        {
            return Err(ExecError::InvalidBinding);
        }
        let q_full_rows = 2 * heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        if self.proj.len() < self.tokens.saturating_mul(q_full_rows)
            || self.k.len() < self.tokens.saturating_mul(kv_dim)
        {
            return Err(ExecError::InvalidBinding);
        }
        let theta_scale = f32::from_bits(op.theta_scale_bits);
        let exec = CpuExecutor::new(self.backend, self.counters);
        for t in 0..self.tokens {
            let pos = self.base_pos + t;
            let table = &mut self.rope[..rotary_dim];
            let exact = matches!(&*self.kv, KvStorage::Managed(m) if m.rope_table(self.kv_slot, pos, table));
            if !exact {
                rope_build_cache(pos, rotary_dim, theta_scale, table);
            }
            let q_row = t * q_full_rows;
            for h in 0..heads {
                let off = q_row + h * 2 * head_dim;
                apply_rope(
                    &mut self.proj[off..off + rotary_dim],
                    rotary_dim,
                    &self.rope[..rotary_dim],
                );
            }
            let k_row = t * kv_dim;
            for kvh in 0..kv_heads {
                let off = k_row + kvh * head_dim;
                apply_rope(
                    &mut self.k[off..off + rotary_dim],
                    rotary_dim,
                    &self.rope[..rotary_dim],
                );
            }
            exec.rope();
        }
        Ok(())
    }

    fn exec_kv_store(&mut self, op: KvStoreOp) -> Result<(), ExecError> {
        let heads = usize::from(op.kv_heads);
        let head_dim = usize::from(op.head_dim);
        if heads != self.cfg.n_kv_heads || head_dim != self.cfg.head_dim {
            return Err(ExecError::InvalidBinding);
        }
        let kv_dim = heads * head_dim;
        let ctx = self.context_len;
        let n = self.tokens;
        if self.k.len() < n.saturating_mul(kv_dim)
            || self.v.len() < n.saturating_mul(kv_dim)
            || self.base_pos + n > ctx
        {
            return Err(ExecError::InvalidBinding);
        }
        let layer_stride = 2 * ctx * kv_dim;
        let start = self.kv_slot * layer_stride;
        let exec = CpuExecutor::new(self.backend, self.counters);
        match self.kv {
            KvStorage::Managed(m) => {
                crate::managed::store(m, self.kv_slot, self.base_pos, n, self.k, self.v)?;
            }
            KvStorage::F32(kv) => {
                let range = F32Layout::slot_range(start, layer_stride);
                let slice = kv.get_mut(range).ok_or(ExecError::InvalidBinding)?;
                qwen_store_kv::<F32Layout>(
                    slice,
                    self.k,
                    self.v,
                    n,
                    self.base_pos,
                    ctx,
                    kv_dim,
                    heads,
                    head_dim,
                );
            }
            KvStorage::F16(kv) => {
                let range = crate::F16Layout::slot_range(start, layer_stride);
                let slice = kv.get_mut(range).ok_or(ExecError::InvalidBinding)?;
                qwen_store_kv::<crate::F16Layout>(
                    slice,
                    self.k,
                    self.v,
                    n,
                    self.base_pos,
                    ctx,
                    kv_dim,
                    heads,
                    head_dim,
                );
            }
            KvStorage::Q8_0(kv) => {
                let range = Q8Layout::slot_range(start, layer_stride);
                let slice = kv.get_mut(range).ok_or(ExecError::InvalidBinding)?;
                qwen_store_kv::<Q8Layout>(
                    slice,
                    self.k,
                    self.v,
                    n,
                    self.base_pos,
                    ctx,
                    kv_dim,
                    heads,
                    head_dim,
                );
            }
        }
        for _ in 0..n {
            exec.kv_store();
        }
        Ok(())
    }

    fn exec_attention(&mut self, op: AttentionHeadOp) -> Result<(), ExecError> {
        let head_dim = usize::from(op.head_dim);
        let heads = usize::from(op.heads);
        let kv_heads = usize::from(op.kv_heads);
        if head_dim != self.cfg.head_dim
            || heads != self.cfg.n_heads
            || kv_heads != self.cfg.n_kv_heads
        {
            return Err(ExecError::InvalidBinding);
        }
        let n = self.tokens;
        let kv_dim = kv_heads * head_dim;
        let ctx = self.context_len;
        let q_full_rows = 2 * heads * head_dim;
        let attn_heads_dim = heads * head_dim;
        if self.proj.len() < n.saturating_mul(q_full_rows)
            || self.mix.len() < n.saturating_mul(attn_heads_dim)
            || self.base_pos + n > ctx
        {
            return Err(ExecError::InvalidBinding);
        }
        let scale = f32::from_bits(op.scale_bits);
        let layer_stride = 2 * ctx * kv_dim;
        let start = self.kv_slot * layer_stride;
        let exec = CpuExecutor::new(self.backend, self.counters);
        let pool = self.pool;
        let base_pos = self.base_pos;
        let proj = &self.proj[..n * q_full_rows];
        let scores = &mut self.scores;
        let mix = &mut self.mix;
        match self.kv {
            KvStorage::Managed(m) => {
                for (to, from) in mix
                    .chunks_exact_mut(head_dim)
                    .zip(proj.chunks_exact(2 * head_dim))
                {
                    to.copy_from_slice(&from[..head_dim]);
                    exec.record(OpKind::AttentionHead);
                }
                crate::managed::attend(
                    m,
                    self.kv_slot,
                    base_pos,
                    n,
                    scale,
                    &mut mix[..n * attn_heads_dim],
                    self.backend,
                    pool,
                )?;
            }
            KvStorage::F32(kv) => {
                let range = F32Layout::slot_range(start, layer_stride);
                let slice = kv.get(range).ok_or(ExecError::InvalidBinding)?;
                qwen_attention_layer::<F32Layout>(
                    pool,
                    &exec,
                    slice,
                    proj,
                    mix,
                    scores,
                    n,
                    base_pos,
                    ctx,
                    heads,
                    kv_heads,
                    head_dim,
                    scale,
                    kv_dim,
                    q_full_rows,
                    attn_heads_dim,
                );
            }
            KvStorage::F16(kv) => {
                let range = crate::F16Layout::slot_range(start, layer_stride);
                let slice = kv.get(range).ok_or(ExecError::InvalidBinding)?;
                qwen_attention_layer::<crate::F16Layout>(
                    pool,
                    &exec,
                    slice,
                    proj,
                    mix,
                    scores,
                    n,
                    base_pos,
                    ctx,
                    heads,
                    kv_heads,
                    head_dim,
                    scale,
                    kv_dim,
                    q_full_rows,
                    attn_heads_dim,
                );
            }
            KvStorage::Q8_0(kv) => {
                let range = Q8Layout::slot_range(start, layer_stride);
                let slice = kv.get(range).ok_or(ExecError::InvalidBinding)?;
                qwen_attention_layer::<Q8Layout>(
                    pool,
                    &exec,
                    slice,
                    proj,
                    mix,
                    scores,
                    n,
                    base_pos,
                    ctx,
                    heads,
                    kv_heads,
                    head_dim,
                    scale,
                    kv_dim,
                    q_full_rows,
                    attn_heads_dim,
                );
            }
        }
        Ok(())
    }

    fn exec_sigmoid_mul(&mut self, op: SigmoidMulOp) -> Result<(), ExecError> {
        let head_size = usize::from(op.head_size);
        let heads = usize::from(op.heads);
        if head_size == 0 || heads == 0 {
            return Err(ExecError::InvalidBinding);
        }
        let n = self.tokens;
        let attn_heads_dim = head_size
            .checked_mul(heads)
            .ok_or(ExecError::InvalidBinding)?;
        let q_full_rows = 2 * attn_heads_dim;
        if self.mix.len() < n.saturating_mul(attn_heads_dim)
            || self.proj.len() < n.saturating_mul(q_full_rows)
        {
            return Err(ExecError::InvalidBinding);
        }
        let exec = CpuExecutor::new(self.backend, self.counters);
        if self.pool.workers() > 1 && n > 1 {
            for _ in 0..n * heads {
                exec.record(OpKind::SigmoidMul);
            }
            let proj = &self.proj[..n * q_full_rows];
            let pool = self.pool;
            pool.run_chunked(
                &mut self.mix[..n * attn_heads_dim],
                attn_heads_dim,
                &|t, mix_row| {
                    let proj_base = t * q_full_rows;
                    for h in 0..heads {
                        let so = h * head_size;
                        let gate_off = proj_base + h * 2 * head_size + head_size;
                        for i in 0..head_size {
                            let g = qwen_sigmoid(proj[gate_off + i]);
                            mix_row[so + i] *= g;
                        }
                    }
                },
            );
        } else {
            for t in 0..n {
                let mix_base = t * attn_heads_dim;
                let proj_base = t * q_full_rows;
                for h in 0..heads {
                    let so = mix_base + h * head_size;
                    let gate_off = proj_base + h * 2 * head_size + head_size;
                    for i in 0..head_size {
                        let g = qwen_sigmoid(self.proj[gate_off + i]);
                        self.mix[so + i] *= g;
                    }
                    exec.sigmoid_mul();
                }
            }
        }
        Ok(())
    }

    fn exec_axpy(&mut self, op: AxpyOp) -> Result<(), ExecError> {
        let cols = op.cols as usize;
        let len = self.tokens.saturating_mul(cols);
        if cols == 0 || self.xb.len() < len || self.x.len() < len {
            return Err(ExecError::InvalidBinding);
        }
        let alpha = f32::from_bits(op.alpha_bits);
        let exec = CpuExecutor::new(self.backend, self.counters);
        axpy_rows(
            self.pool,
            &exec,
            alpha,
            &self.xb[..len],
            &mut self.x[..len],
            cols,
        );
        self.axpy_count = self.axpy_count.saturating_add(1);
        #[cfg(test)]
        if self.axpy_count == 2 {
            trace::emit("l_out", Some(self.layer_idx), &self.x[..len], cols);
        }
        Ok(())
    }

    fn exec_silu_mul(&mut self, op: SiluMulOp) -> Result<(), ExecError> {
        let cols = op.cols as usize;
        let len = self.tokens.saturating_mul(cols);
        if cols == 0 || self.gate.len() < len || self.up.len() < len {
            return Err(ExecError::InvalidBinding);
        }
        let exec = CpuExecutor::new(self.backend, self.counters);
        silu_mul_rows(
            self.pool,
            &exec,
            &mut self.gate[..len],
            &self.up[..len],
            cols,
        );
        Ok(())
    }
}

impl NodeExecutor for QwenAttentionExecutor<'_, '_> {
    fn execute(
        &mut self,
        _graph: &Graph,
        _node_index: NodeIndex,
        node: &Node,
    ) -> Result<(), ExecError> {
        match node.op {
            NodeOp::RmsNorm(op) => self.exec_rmsnorm(op),
            NodeOp::QuantizeRowQ8_0(op) => {
                let input = node.inputs[0].ok_or(ExecError::InvalidBinding)?;
                self.exec_quantize(op, input)
            }
            NodeOp::QuantizeRowQ8_K(op) => {
                let input = node.inputs[0].ok_or(ExecError::InvalidBinding)?;
                self.exec_quantize_k(op, input)
            }
            NodeOp::MatMul(op) => {
                let input = node.inputs[0].ok_or(ExecError::InvalidBinding)?;
                let output = node.outputs[0].ok_or(ExecError::InvalidBinding)?;
                self.exec_matmul(op, input, output)
            }
            NodeOp::HeadRmsNorm(op) => {
                let input = node.inputs[0].ok_or(ExecError::InvalidBinding)?;
                self.exec_head_rmsnorm(op, input)
            }
            NodeOp::PartialRope(op) => self.exec_partial_rope(op),
            NodeOp::KvStore(op) => self.exec_kv_store(op),
            NodeOp::AttentionHead(op) => self.exec_attention(op),
            NodeOp::SigmoidMul(op) => self.exec_sigmoid_mul(op),
            NodeOp::Axpy(op) => self.exec_axpy(op),
            NodeOp::SiluMul(op) => self.exec_silu_mul(op),
            _ => Err(ExecError::UnsupportedNode),
        }
    }
}

impl AcceleratedNodeExecutor for QwenAttentionExecutor<'_, '_> {
    fn node_has_q8_contract(&self, node: &Node) -> bool {
        let NodeOp::MatMul(op) = node.op else {
            return false;
        };
        if usize::from(op.weight_count) != 1 {
            return false;
        }
        self.weights
            .get(usize::from(op.weights[0]))
            .is_some_and(|w| w.ty() == GgmlType::Q8_0)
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
        if count != 1 || op.mode != MatMulMode::MatMulPooled || op.cols == 0 {
            return Err(BackendRunError::SubmissionRejected);
        }
        let slot = usize::from(op.weights[0]);
        let Some(w) = self.weights.get(slot).copied() else {
            return Err(BackendRunError::ExceedsLimit);
        };
        let cols = op.cols as usize;
        let rows = op.rows[0] as usize;
        if w.rows() != rows || w.cols() != cols {
            return Err(BackendRunError::ExceedsLimit);
        }
        let tokens = self.tokens;
        let input_id = node.inputs[0].ok_or(BackendRunError::SubmissionRejected)?;
        let output_id = node.outputs[0].ok_or(BackendRunError::SubmissionRejected)?;
        let x_len = tokens
            .checked_mul(cols)
            .ok_or(BackendRunError::ExceedsLimit)?;
        let out_len = tokens
            .checked_mul(rows)
            .ok_or(BackendRunError::ExceedsLimit)?;
        match output_id {
            QAPROJ => {
                if input_id != QAXB || self.xb.len() < x_len || self.proj.len() < out_len {
                    return Err(BackendRunError::SubmissionRejected);
                }
                accel.execute_prepared_matmul(
                    &w,
                    tokens,
                    cols,
                    &self.xb[..x_len],
                    self.q8_k,
                    &mut self.proj[..out_len],
                )?;
            }
            QAK => {
                if input_id != QAXB || self.xb.len() < x_len || self.k.len() < out_len {
                    return Err(BackendRunError::SubmissionRejected);
                }
                accel.execute_prepared_matmul(
                    &w,
                    tokens,
                    cols,
                    &self.xb[..x_len],
                    self.q8_k,
                    &mut self.k[..out_len],
                )?;
            }
            QAV => {
                if input_id != QAXB || self.xb.len() < x_len || self.v.len() < out_len {
                    return Err(BackendRunError::SubmissionRejected);
                }
                accel.execute_prepared_matmul(
                    &w,
                    tokens,
                    cols,
                    &self.xb[..x_len],
                    self.q8_k,
                    &mut self.v[..out_len],
                )?;
            }
            QAGATE => {
                if input_id != QAXB || self.xb.len() < x_len || self.gate.len() < out_len {
                    return Err(BackendRunError::SubmissionRejected);
                }
                accel.execute_prepared_matmul(
                    &w,
                    tokens,
                    cols,
                    &self.xb[..x_len],
                    self.q8_k,
                    &mut self.gate[..out_len],
                )?;
            }
            QAUP => {
                if input_id != QAXB || self.xb.len() < x_len || self.up.len() < out_len {
                    return Err(BackendRunError::SubmissionRejected);
                }
                accel.execute_prepared_matmul(
                    &w,
                    tokens,
                    cols,
                    &self.xb[..x_len],
                    self.q8_k,
                    &mut self.up[..out_len],
                )?;
            }
            QAXB => {
                if self.xb.len() < out_len {
                    return Err(BackendRunError::SubmissionRejected);
                }
                match input_id {
                    QAMIX => {
                        if self.mix.len() < x_len {
                            return Err(BackendRunError::SubmissionRejected);
                        }
                        accel.execute_prepared_matmul(
                            &w,
                            tokens,
                            cols,
                            &self.mix[..x_len],
                            self.q8_k,
                            &mut self.xb[..out_len],
                        )?;
                    }
                    QAGATE => {
                        if self.gate.len() < x_len {
                            return Err(BackendRunError::SubmissionRejected);
                        }
                        accel.execute_prepared_matmul(
                            &w,
                            tokens,
                            cols,
                            &self.gate[..x_len],
                            self.q8_k,
                            &mut self.xb[..out_len],
                        )?;
                    }
                    _ => return Err(BackendRunError::SubmissionRejected),
                }
            }
            _ => return Err(BackendRunError::SubmissionRejected),
        }
        CpuExecutor::new(self.backend, self.counters).record(OpKind::MatMul);
        Ok(())
    }
}

/// Workers that take attention groups of `n` tokens and `heads` heads.
fn attention_slots(pool: &dyn WorkerPool, n: usize, heads: usize) -> usize {
    pool.workers()
        .min(crate::ATTN_MAX_SLOTS)
        .min(n.div_ceil(ATTN_MAX_BATCH) * heads)
}

/// Attention of every (token, head) pair of a chunk, on the pool. A task is up
/// to [`ATTN_MAX_BATCH`] consecutive tokens of one head, which share each read
/// of the cache; the batched kernel gives every token the bits it has alone.
/// `proj` holds each head's query in the first half of its `[q | gate]`; the
/// outputs go to `out`, `heads * hd` a token. `scores` has a slot of
/// `ATTN_MAX_BATCH * (ctx + hd)` for each of `slots` workers.
#[allow(clippy::too_many_arguments)]
fn attention_groups<L: KvLayout>(
    pool: &dyn WorkerPool,
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    kv: &[L::Elem],
    proj: &[f32],
    scores: &mut [f32],
    out: &mut [f32],
    n: usize,
    base_pos: usize,
    ctx: usize,
    heads: usize,
    kv_heads: usize,
    hd: usize,
    scale: f32,
    q_stride: usize,
    slots: usize,
) {
    const LANES: usize = ATTN_MAX_BATCH;
    // Logical ops are recorded on this thread, so that tasks never touch the
    // counters.
    for _ in 0..n * heads {
        exec.record(OpKind::AttentionHead);
    }
    let blocks = n.div_ceil(LANES);
    let slot_len = LANES * (ctx + hd);
    let kernel = exec.kernel();
    let next = AtomicUsize::new(0);
    // A task writes only its own tokens and head.
    let out = as_atomic_bits(out);
    pool.run_chunked(&mut scores[..slots * slot_len], slot_len, &|_, slot| {
        let (sc, o) = slot.split_at_mut(LANES * ctx);
        loop {
            let g = next.fetch_add(1, Ordering::Relaxed);
            if g >= blocks * heads {
                break;
            }
            let (t0, h) = (g % blocks * LANES, g / blocks);
            let lanes = (n - t0).min(LANES);
            let kv_lens: [usize; LANES] = core::array::from_fn(|i| base_pos + t0 + i + 1);
            let len = kv_lens[lanes - 1] * hd;
            let kb = h / (heads / kv_heads) * ctx * hd;
            let vb = ctx * kv_heads * hd + kb;
            // The one-token step has its own call, as in the Llama path.
            if n == 1 {
                let q_off = t0 * q_stride + h * 2 * hd;
                L::attention_head(
                    kernel,
                    &proj[q_off..q_off + hd],
                    &kv[L::slot_range(kb, len)],
                    &kv[L::slot_range(vb, len)],
                    kv_lens[0],
                    hd,
                    scale,
                    &mut sc[..kv_lens[0]],
                    &mut o[..hd],
                );
            } else {
                L::attention_head_batch(
                    kernel,
                    lanes,
                    &proj[t0 * q_stride + h * 2 * hd..],
                    q_stride,
                    &kv[L::slot_range(kb, len)],
                    &kv[L::slot_range(vb, len)],
                    &kv_lens[..lanes],
                    hd,
                    scale,
                    sc,
                    ctx,
                    o,
                    hd,
                );
            }
            for i in 0..lanes {
                let so = (t0 + i) * heads * hd + h * hd;
                for (j, &val) in o[i * hd..(i + 1) * hd].iter().enumerate() {
                    out[so + j].store(val.to_bits(), Ordering::Relaxed);
                }
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn qwen_attention_layer<L: KvLayout>(
    pool: &dyn WorkerPool,
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    kv: &[L::Elem],
    proj: &[f32],
    mix: &mut [f32],
    scores: &mut [f32],
    n: usize,
    base_pos: usize,
    ctx: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
    kv_dim: usize,
    q_full_rows: usize,
    attn_heads_dim: usize,
) {
    let slot_len = ATTN_MAX_BATCH * (ctx + head_dim);
    let slots = attention_slots(pool, n, heads);
    let kv_total: u64 = (0..n).map(|t| (base_pos + t + 1) as u64).sum();
    let work = kv_total
        .saturating_mul(heads as u64)
        .saturating_mul(2 * head_dim as u64);
    let threshold = pool.inline_work_threshold();
    let pooled =
        slots > 1 && !(threshold > 0 && work < threshold) && scores.len() >= slots * slot_len;
    if !pooled {
        let group = heads / kv_heads;
        for t in 0..n {
            let pos = base_pos + t;
            let kv_len = pos + 1;
            for h in 0..heads {
                let kvh = h / group;
                let kb = kvh * ctx * head_dim;
                let vb = ctx * kv_dim + kvh * ctx * head_dim;
                let q_off = t * q_full_rows + h * 2 * head_dim;
                let so = t * attn_heads_dim + h * head_dim;
                let k_slice = &kv[L::slot_range(kb, kv_len * head_dim)];
                let v_slice = &kv[L::slot_range(vb, kv_len * head_dim)];
                exec.record(OpKind::AttentionHead);
                L::attention_head(
                    exec.kernel(),
                    &proj[q_off..q_off + head_dim],
                    k_slice,
                    v_slice,
                    kv_len,
                    head_dim,
                    scale,
                    &mut scores[..kv_len],
                    &mut mix[so..so + head_dim],
                );
            }
        }
        return;
    }
    attention_groups::<L>(
        pool,
        exec,
        kv,
        proj,
        scores,
        &mut mix[..n * attn_heads_dim],
        n,
        base_pos,
        ctx,
        heads,
        kv_heads,
        head_dim,
        scale,
        q_full_rows,
        slots,
    );
}

#[allow(clippy::too_many_arguments)]
fn qwen_store_kv<L: KvLayout>(
    kv: &mut [L::Elem],
    k: &[f32],
    v: &[f32],
    n: usize,
    base_pos: usize,
    ctx: usize,
    kv_dim: usize,
    kv_heads: usize,
    head_dim: usize,
) {
    let head_stride = ctx * head_dim;
    let v_base = ctx * kv_dim;
    for t in 0..n {
        let pos = base_pos + t;
        let krow = t * kv_dim;
        let vrow = t * kv_dim;
        for kvh in 0..kv_heads {
            let off = kvh * head_dim;
            let dst_k = kvh * head_stride + pos * head_dim;
            L::store_slice(kv, dst_k, &k[krow + off..krow + off + head_dim]);
            let dst_v = v_base + kvh * head_stride + pos * head_dim;
            L::store_slice(kv, dst_v, &v[vrow + off..vrow + off + head_dim]);
        }
    }
}

impl Qwen35State {
    pub(crate) fn replan_with_accelerator(
        &mut self,
        w: &Qwen35Weights<'_>,
        state: &AcceleratorState,
    ) -> Result<(), InferenceError> {
        self.prefill_plans = None;
        let graphs = self.graphs.first_mut().ok_or_else(qwen_graph_error)?;
        let embed =
            plan_qwen_graph_with_accelerator(w, state, &graphs.embed, QwenAccelGraphKind::Embed)?;
        let recurrent_layer = plan_qwen_graph_with_accelerator(
            w,
            state,
            &graphs.recurrent_layer,
            QwenAccelGraphKind::RecurrentLayer,
        )?;
        let attention_layer = plan_qwen_graph_with_accelerator(
            w,
            state,
            &graphs.attention_layer,
            QwenAccelGraphKind::AttentionLayer,
        )?;
        let head_norm = plan_qwen_graph_with_accelerator(
            w,
            state,
            &graphs.head_norm,
            QwenAccelGraphKind::HeadNorm,
        )?;
        let head_proj = plan_qwen_graph_with_accelerator(
            w,
            state,
            &graphs.head_proj,
            QwenAccelGraphKind::HeadProj,
        )?;
        graphs.embed_plan = embed;
        graphs.recurrent_layer_plan = recurrent_layer;
        graphs.attention_layer_plan = attention_layer;
        graphs.head_norm_plan = head_norm;
        graphs.head_proj_plan = head_proj;
        Ok(())
    }

    pub(crate) fn replan_with_accelerator_policy(
        &mut self,
        w: &Qwen35Weights<'_>,
        state: &AcceleratorState,
        prefill_mode: PlacementMode,
        decode_mode: PlacementMode,
        policy: &PlacementPolicy,
    ) -> Result<(), InferenceError> {
        let Self {
            graphs,
            prefill_plans,
            ..
        } = self;
        let graphs = graphs.first_mut().ok_or_else(qwen_graph_error)?;
        let decode_set = build_qwen_plan_set(
            w,
            state,
            graphs,
            PlacementPhase::Decode,
            decode_mode,
            policy,
        )?;
        let prefill_set = build_qwen_plan_set(
            w,
            state,
            graphs,
            PlacementPhase::Prefill,
            prefill_mode,
            policy,
        )?;
        let decode_q8 = qwen_set_has_accel_q8(w, graphs, &decode_set);
        let prefill_q8 = qwen_set_has_accel_q8(w, graphs, &prefill_set);
        if decode_q8 != prefill_q8 {
            return Err(numerical_refusal_error());
        }
        graphs.embed_plan = decode_set.embed_plan;
        graphs.recurrent_layer_plan = decode_set.recurrent_layer_plan;
        graphs.attention_layer_plan = decode_set.attention_layer_plan;
        graphs.head_norm_plan = decode_set.head_norm_plan;
        graphs.head_proj_plan = decode_set.head_proj_plan;
        *prefill_plans = Some(Box::new(prefill_set));
        Ok(())
    }

    pub(crate) fn plans_use_accelerator(&self) -> bool {
        let Some(graphs) = self.graphs.first() else {
            return false;
        };
        let uses = |plan: &PlacementPlan| {
            plan.placements()
                .iter()
                .any(|placement| placement.backend == crate::ACCELERATOR_BACKEND_ID)
        };
        uses(&graphs.embed_plan)
            || uses(&graphs.recurrent_layer_plan)
            || uses(&graphs.attention_layer_plan)
            || uses(&graphs.head_norm_plan)
            || uses(&graphs.head_proj_plan)
            || self.prefill_plans.as_deref().is_some_and(|plans| {
                uses(&plans.embed_plan)
                    || uses(&plans.recurrent_layer_plan)
                    || uses(&plans.attention_layer_plan)
                    || uses(&plans.head_norm_plan)
                    || uses(&plans.head_proj_plan)
            })
    }

    pub(crate) fn replan_cpu(&mut self) -> Result<(), InferenceError> {
        let Self {
            graphs,
            prefill_plans,
            ..
        } = self;
        let graphs = graphs.first_mut().ok_or_else(qwen_graph_error)?;
        let embed = qwen_graph_plan(&graphs.embed)?;
        let recurrent_layer = qwen_graph_plan(&graphs.recurrent_layer)?;
        let attention_layer = qwen_graph_plan(&graphs.attention_layer)?;
        let head_norm = qwen_graph_plan(&graphs.head_norm)?;
        let head_proj = qwen_graph_plan(&graphs.head_proj)?;
        graphs.embed_plan = embed;
        graphs.recurrent_layer_plan = recurrent_layer;
        graphs.attention_layer_plan = attention_layer;
        graphs.head_norm_plan = head_norm;
        graphs.head_proj_plan = head_proj;
        *prefill_plans = None;
        Ok(())
    }

    pub(crate) fn new(
        cfg: &Qwen35Config,
        opts: SessionOptions,
        batch: usize,
        has_k: bool,
        rotated: bool,
    ) -> Result<Self, InferenceError> {
        let graphs_built = QwenGraphs::new(cfg, opts.kv_type, has_k)?;
        let graph_sizing = QwenTemplateSizing::from_graphs(&graphs_built);
        let layout = Layout::compute(cfg, &opts, &graph_sizing, batch, has_k, rotated)?;
        let rec_state = alloc_f32(layout.rec_elems)?;
        let kv = KvStorage::alloc(opts.kv_type, layout.kv_elems)?;
        let conv_state = alloc_f32(layout.conv_elems)?;
        let scratch = Scratch {
            x: alloc_f32(layout.x_len)?,
            xb: alloc_f32(layout.x_len)?,
            proj: alloc_f32(layout.proj_len)?,
            conv: alloc_f32(layout.conv_len)?,
            ba: alloc_f32(layout.ba_len)?,
            q: alloc_f32(layout.q_len)?,
            k: alloc_f32(layout.kv_buf_len)?,
            v: alloc_f32(layout.kv_buf_len)?,
            gate: alloc_f32(layout.gate_len)?,
            up: alloc_f32(layout.up_len)?,
            mix: alloc_f32(layout.mix_len)?,
            logits: alloc_f32(layout.vocab)?,
            scores: alloc_f32(layout.scores_len)?,
            head_out: alloc_f32(layout.head_out_len)?,
            rope: alloc_f32(layout.rope_len)?,
            delta: alloc_f32(layout.delta_len)?,
            q8: alloc_u8(layout.q8_len)?,
            q8_k: alloc_u8(layout.q8_k_len)?,
            rotated: alloc_f32(layout.rotated_len)?,
            staging: crate::alloc_atomics(layout.staging_len)?,
        };
        let scratch_bytes = layout.plan.scratch_bytes();
        let kv_cache_bytes = layout.plan.state_bytes();
        let graphs = crate::alloc_single(graphs_built)?;
        Ok(Self {
            kv,
            rec_state,
            conv_state,
            scratch,
            context_len: opts.context_len,
            batch,
            kv_cache_bytes,
            scratch_bytes,
            graphs,
            prefill_plans: None,
        })
    }

    pub(crate) fn kv_mut(&mut self) -> &mut KvStorage {
        &mut self.kv
    }

    /// The rest of [`crate::Session::resize_context`], once the cache is replaced.
    pub(crate) fn set_context(&mut self, context_len: usize, scores: Vec<f32>, plan: &SessionPlan) {
        self.context_len = context_len;
        self.scratch.scores = scores;
        self.kv_cache_bytes = plan.state_bytes();
        self.scratch_bytes = plan.scratch_bytes();
    }

    /// The length a managed session may reach.
    pub(crate) fn set_logical_context(&mut self, context_len: usize) {
        self.context_len = context_len;
    }

    /// State besides the attention cache.
    pub(crate) fn recurrent_bytes(&self) -> u64 {
        let (_, rec, conv, _) = self.memory_parts();
        rec + conv
    }

    pub(crate) fn memory(&self) -> MemoryUsage {
        MemoryUsage {
            kv_cache_bytes: self.kv_cache_bytes,
            scratch_bytes: self.scratch_bytes,
        }
    }

    pub(crate) fn kv(&self) -> &KvStorage {
        &self.kv
    }

    /// Exact bytes of the per-session state buffers:
    /// `(attention_kv, recurrent_state, conv_history, scratch)`.
    pub(crate) fn memory_parts(&self) -> (u64, u64, u64, u64) {
        (
            self.kv.bytes(),
            (self.rec_state.len() as u64) * 4,
            (self.conv_state.len() as u64) * 4,
            self.scratch_bytes,
        )
    }

    /// Zeroes recurrent state and causal-conv history (position is owned by
    /// the enclosing `Session`).
    pub(crate) fn reset(&mut self) {
        self.rec_state.fill(0.0);
        self.conv_state.fill(0.0);
    }

    /// Copies the DeltaNet recurrent state and causal-conv history into
    /// `rec_out` / `conv_out` (length-checked; no allocation). Attention KV
    /// is position-addressed and is not part of the snapshot.
    pub(crate) fn snapshot_recurrent(&self, rec_out: &mut [f32], conv_out: &mut [f32]) -> bool {
        if rec_out.len() != self.rec_state.len() || conv_out.len() != self.conv_state.len() {
            return false;
        }
        rec_out.copy_from_slice(&self.rec_state);
        conv_out.copy_from_slice(&self.conv_state);
        true
    }

    /// Restores a snapshot produced by [`Self::snapshot_recurrent`].
    /// Returns `false` without modifying state when the lengths do not match.
    pub(crate) fn restore_recurrent(&mut self, rec: &[f32], conv: &[f32]) -> bool {
        if rec.len() != self.rec_state.len() || conv.len() != self.conv_state.len() {
            return false;
        }
        self.rec_state.copy_from_slice(rec);
        self.conv_state.copy_from_slice(conv);
        true
    }

    /// What the last layer gave for the last batch: its first `len` numbers.
    pub(crate) fn rows(&self, len: usize) -> &[f32] {
        &self.scratch.x[..len]
    }

    /// [`Self::forward_batch`] over a part of the layers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_shard(
        &mut self,
        w: &Qwen35Weights<'_>,
        tokens: &[u32],
        rows: Option<&[f32]>,
        base_pos: usize,
        phase: PlacementPhase,
        want_logits: bool,
        exec: &CpuExecutor<'_, dyn Backend + '_>,
        pool: &dyn WorkerPool,
        stats: Option<&ScheduleStats>,
        node_ops: &mut [u64; MAX_BACKENDS],
        matmul_ops: &mut [u64; MAX_BACKENDS],
        hook: &mut dyn FnMut(usize) -> bool,
    ) -> Result<(), InferenceError> {
        self.forward_graph_output(
            w,
            tokens,
            base_pos,
            phase,
            BatchOutput::Shard { rows, want_logits },
            exec,
            pool,
            stats,
            None,
            node_ops,
            matmul_ops,
            hook,
        )
    }

    pub(crate) fn logits(&self) -> &[f32] {
        self.scratch.logits.as_slice()
    }

    /// Recurrent state, convolution state and logits, to save and restore
    /// without a second copy.
    pub(crate) fn saved_state(&mut self) -> [&mut [f32]; 3] {
        [
            &mut self.rec_state,
            &mut self.conv_state,
            &mut self.scratch.logits,
        ]
    }

    /// Runs `tokens` (1..=[`BATCH`] consecutive positions starting at
    /// `base_pos`) through the trunk. Weight projections are batched over the
    /// chunk with [`crate::matmul_pooled`] (per-row numerics identical to the
    /// single-token matvec); the causal conv, DeltaNet recurrence and
    /// attention run token by token in order, so the recurrent state sees
    /// exactly the same sequence as token-by-token decoding. When
    /// `want_logits` is set, `logits` is filled for the last token only.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_batch(
        &mut self,
        w: &Qwen35Weights<'_>,
        tokens: &[u32],
        base_pos: usize,
        phase: PlacementPhase,
        want_logits: bool,
        exec: &CpuExecutor<'_, dyn Backend + '_>,
        pool: &dyn WorkerPool,
        provider: Option<&mut paged_weights::PagedWeights<'_>>,
        stats: Option<&ScheduleStats>,
        accelerator: Option<&mut AcceleratorState>,
        node_ops: &mut [u64; MAX_BACKENDS],
        matmul_ops: &mut [u64; MAX_BACKENDS],
        hook: &mut dyn FnMut(usize) -> bool,
    ) -> Result<(), InferenceError> {
        self.forward_batch_output(
            w,
            tokens,
            base_pos,
            phase,
            BatchOutput::Plain { want_logits },
            exec,
            pool,
            provider,
            stats,
            accelerator,
            node_ops,
            matmul_ops,
            hook,
        )
    }

    /// Verification-batch target forward: runs the same trunk code as
    /// `forward_batch` (pooled attention_chunk/delta_net_chunk) and returns,
    /// for each row, `h_nextn = RMSNorm(trunk_hidden, output_norm)` and the
    /// greedy argmax token; the last row's logits remain in `logits`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_verify(
        &mut self,
        w: &Qwen35Weights<'_>,
        tokens: &[u32],
        base_pos: usize,
        phase: PlacementPhase,
        h_nextn: &mut [f32],
        argmax: &mut [u32],
        exec: &CpuExecutor<'_, dyn Backend + '_>,
        pool: &dyn WorkerPool,
        provider: Option<&mut paged_weights::PagedWeights<'_>>,
        stats: Option<&ScheduleStats>,
        accelerator: Option<&mut AcceleratorState>,
        node_ops: &mut [u64; MAX_BACKENDS],
        matmul_ops: &mut [u64; MAX_BACKENDS],
        hook: &mut dyn FnMut(usize) -> bool,
    ) -> Result<(), InferenceError> {
        let n = tokens.len();
        if n == 0 || n > crate::PREFILL_BATCH {
            return Err(InferenceError::EmptyInput);
        }
        if h_nextn.len() != n.checked_mul(w.cfg.dim).ok_or_else(oom)? {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "verify h_nextn",
            )));
        }
        if argmax.len() != n {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "verify argmax",
            )));
        }
        self.forward_batch_output(
            w,
            tokens,
            base_pos,
            phase,
            BatchOutput::Verify { h_nextn, argmax },
            exec,
            pool,
            provider,
            stats,
            accelerator,
            node_ops,
            matmul_ops,
            hook,
        )
    }

    /// Like `forward_batch`, additionally returning each row's `h_nextn`
    /// (`output_norm` hidden before the LM head). When `want_logits` is set,
    /// the last row's logits are computed exactly as plain `forward_batch`
    /// does; when false the LM head is skipped entirely (the logits buffer is
    /// left stale, used by speculative replay which already has the token).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_h_nextn(
        &mut self,
        w: &Qwen35Weights<'_>,
        tokens: &[u32],
        base_pos: usize,
        phase: PlacementPhase,
        h_nextn: &mut [f32],
        want_logits: bool,
        exec: &CpuExecutor<'_, dyn Backend + '_>,
        pool: &dyn WorkerPool,
        provider: Option<&mut paged_weights::PagedWeights<'_>>,
        stats: Option<&ScheduleStats>,
        accelerator: Option<&mut AcceleratorState>,
        node_ops: &mut [u64; MAX_BACKENDS],
        matmul_ops: &mut [u64; MAX_BACKENDS],
        hook: &mut dyn FnMut(usize) -> bool,
    ) -> Result<(), InferenceError> {
        let n = tokens.len();
        if n == 0 || n > crate::PREFILL_BATCH {
            return Err(InferenceError::EmptyInput);
        }
        if h_nextn.len() != n.checked_mul(w.cfg.dim).ok_or_else(oom)? {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "h_nextn rows",
            )));
        }
        self.forward_batch_output(
            w,
            tokens,
            base_pos,
            phase,
            BatchOutput::Hidden {
                h_nextn,
                want_logits,
            },
            exec,
            pool,
            provider,
            stats,
            accelerator,
            node_ops,
            matmul_ops,
            hook,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_batch_output(
        &mut self,
        w: &Qwen35Weights<'_>,
        tokens: &[u32],
        base_pos: usize,
        phase: PlacementPhase,
        mode: BatchOutput<'_>,
        exec: &CpuExecutor<'_, dyn Backend + '_>,
        pool: &dyn WorkerPool,
        provider: Option<&mut paged_weights::PagedWeights<'_>>,
        stats: Option<&ScheduleStats>,
        accelerator: Option<&mut AcceleratorState>,
        node_ops: &mut [u64; MAX_BACKENDS],
        matmul_ops: &mut [u64; MAX_BACKENDS],
        hook: &mut dyn FnMut(usize) -> bool,
    ) -> Result<(), InferenceError> {
        if provider.is_some() {
            // Paged Qwen3.5 stays on the pre-graph direct dispatch path
            // (matmul_weight row tiles); exec-graph migration is PENDING.
            return self.forward_paged_output(
                w,
                tokens,
                base_pos,
                phase,
                mode,
                exec,
                pool,
                provider,
                accelerator,
                node_ops,
                matmul_ops,
                hook,
            );
        }
        self.forward_graph_output(
            w,
            tokens,
            base_pos,
            phase,
            mode,
            exec,
            pool,
            stats,
            accelerator,
            node_ops,
            matmul_ops,
            hook,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_graph_output(
        &mut self,
        w: &Qwen35Weights<'_>,
        tokens: &[u32],
        base_pos: usize,
        phase: PlacementPhase,
        mode: BatchOutput<'_>,
        exec: &CpuExecutor<'_, dyn Backend + '_>,
        pool: &dyn WorkerPool,
        stats: Option<&ScheduleStats>,
        accelerator: Option<&mut AcceleratorState>,
        node_ops: &mut [u64; MAX_BACKENDS],
        matmul_ops: &mut [u64; MAX_BACKENDS],
        hook: &mut dyn FnMut(usize) -> bool,
    ) -> Result<(), InferenceError> {
        let mut accelerator = accelerator;
        let cfg = w.cfg;
        let d = cfg.dim;
        let n = tokens.len();
        if n == 0 || n > self.batch {
            return Err(InferenceError::EmptyInput);
        }
        if base_pos
            .checked_add(n)
            .is_none_or(|end| end > self.context_len)
        {
            return Err(InferenceError::ContextExhausted);
        }
        for &t in tokens {
            if t as usize >= cfg.vocab_size {
                return Err(InferenceError::TokenOutOfRange(t));
            }
        }
        if w.is_paged() {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "paged weights require a provider",
            )));
        }
        let backend = exec.kernel();
        let counters = exec.counters();
        let ctx = self.context_len;
        let Self {
            kv,
            rec_state,
            conv_state,
            scratch,
            graphs,
            prefill_plans,
            ..
        } = self;
        let Scratch {
            x,
            xb,
            proj,
            conv: _conv,
            ba,
            q: _q,
            k,
            v,
            gate,
            up,
            mix,
            logits,
            scores,
            head_out,
            rope,
            delta,
            q8,
            q8_k,
            rotated,
            staging,
        } = scratch;
        let graphs = &mut graphs[0];
        let (
            embed_plan,
            recurrent_layer_plan,
            attention_layer_plan,
            head_norm_plan,
            head_proj_plan,
        ) = match (phase, prefill_plans.as_deref()) {
            (PlacementPhase::Prefill, Some(prefill)) => (
                &prefill.embed_plan,
                &prefill.recurrent_layer_plan,
                &prefill.attention_layer_plan,
                &prefill.head_norm_plan,
                &prefill.head_proj_plan,
            ),
            _ => (
                &graphs.embed_plan,
                &graphs.recurrent_layer_plan,
                &graphs.attention_layer_plan,
                &graphs.head_norm_plan,
                &graphs.head_proj_plan,
            ),
        };
        let staging_slice = staging.as_slice();

        if let BatchOutput::Shard {
            rows: Some(rows), ..
        } = &mode
        {
            x.get_mut(..n * d)
                .filter(|x| x.len() == rows.len())
                .ok_or_else(qwen_graph_error)?
                .copy_from_slice(rows);
        } else {
            let token_embd = qwen_resident(&w.token_embd)?;
            let mut embed_exec = QwenEmbedExecutor {
                backend,
                counters,
                tokens,
                x: x.as_mut_slice(),
                weight: &token_embd,
            };
            run_qwen_graph_scheduled(
                &graphs.embed,
                embed_plan,
                &mut graphs.state[0],
                &mut embed_exec,
                counters,
                stats,
                &mut accelerator,
                node_ops,
                matmul_ops,
            )?;
        }

        let state = cfg.ssm.state_size;
        let groups = cfg.ssm.groups;
        let v_heads = cfg.ssm.v_heads;
        let inner = cfg.ssm.inner;
        let key_dim = groups * state;
        let conv_channels = 2 * key_dim + inner;
        let conv_prev = cfg
            .ssm
            .conv_kernel
            .checked_sub(1)
            .ok_or(qwen_graph_error())?;
        for (layer_idx, layer) in w.layers.iter().enumerate() {
            if !hook(layer_idx) {
                return Err(InferenceError::Cancelled);
            }
            match &layer.kind {
                LayerKind::Recurrent(lw) => {
                    let weights = [
                        qwen_resident(&lw.qkv_gate)?,
                        qwen_resident(&lw.beta_alpha)?,
                        qwen_resident(&lw.ssm_out)?,
                        qwen_resident(&layer.ffn_gate)?,
                        qwen_resident(&layer.ffn_up)?,
                        qwen_resident(&layer.ffn_down)?,
                    ];
                    let tails = [
                        lw.gate_part.as_ref().map(qwen_resident).transpose()?,
                        lw.alpha_part.as_ref().map(qwen_resident).transpose()?,
                    ];
                    let vecs: [&[f32]; 6] = [
                        &layer.attn_norm,
                        &layer.post_attention_norm,
                        &lw.ssm_norm,
                        &lw.conv,
                        &lw.dt_bias,
                        &lw.ssm_a,
                    ];
                    let rec_per_layer = v_heads * state * state;
                    let rec_slice = rec_state
                        .get_mut(lw.slot * rec_per_layer..(lw.slot + 1) * rec_per_layer)
                        .ok_or_else(qwen_graph_error)?;
                    let conv_per_layer = conv_channels * conv_prev;
                    let conv_slice = conv_state
                        .get_mut(lw.slot * conv_per_layer..(lw.slot + 1) * conv_per_layer)
                        .ok_or_else(qwen_graph_error)?;
                    let mut layer_exec = QwenRecurrentExecutor {
                        backend,
                        counters,
                        pool,
                        cfg: &cfg,
                        weights: &weights,
                        tails: &tails,
                        vecs: &vecs,
                        tokens: n,
                        layer_idx,
                        x: x.as_mut_slice(),
                        xb: xb.as_mut_slice(),
                        proj: proj.as_mut_slice(),
                        ba: ba.as_mut_slice(),
                        conv_state: conv_slice,
                        rec_state: rec_slice,
                        staging: staging_slice,
                        mix: mix.as_mut_slice(),
                        gate: gate.as_mut_slice(),
                        up: up.as_mut_slice(),
                        q8: q8.as_mut_slice(),
                        q8_k: q8_k.as_mut_slice(),
                        rotations: w.layer_rotations(layer),
                        rotated: rotated.as_mut_slice(),
                        delta: delta.as_mut_slice(),
                        head_out: head_out.as_mut_slice(),
                        axpy_count: 0,
                    };
                    run_qwen_graph_scheduled(
                        &graphs.recurrent_layer,
                        recurrent_layer_plan,
                        &mut graphs.state[0],
                        &mut layer_exec,
                        counters,
                        stats,
                        &mut accelerator,
                        node_ops,
                        matmul_ops,
                    )?;
                }
                LayerKind::Attention(aw) => {
                    let weights = [
                        qwen_resident(&aw.q)?,
                        qwen_resident(&aw.k)?,
                        qwen_resident(&aw.v)?,
                        qwen_resident(&aw.out)?,
                        qwen_resident(&layer.ffn_gate)?,
                        qwen_resident(&layer.ffn_up)?,
                        qwen_resident(&layer.ffn_down)?,
                    ];
                    let vecs: [&[f32]; 4] = [
                        &layer.attn_norm,
                        &layer.post_attention_norm,
                        &aw.q_norm,
                        &aw.k_norm,
                    ];
                    let mut layer_exec = QwenAttentionExecutor {
                        backend,
                        counters,
                        pool,
                        cfg: &cfg,
                        weights: &weights,
                        vecs: &vecs,
                        tokens: n,
                        base_pos,
                        context_len: ctx,
                        kv_slot: aw.slot,
                        layer_idx,
                        kv,
                        x: x.as_mut_slice(),
                        xb: xb.as_mut_slice(),
                        proj: proj.as_mut_slice(),
                        k: k.as_mut_slice(),
                        v: v.as_mut_slice(),
                        mix: mix.as_mut_slice(),
                        gate: gate.as_mut_slice(),
                        up: up.as_mut_slice(),
                        q8: q8.as_mut_slice(),
                        q8_k: q8_k.as_mut_slice(),
                        rotations: w.layer_rotations(layer),
                        rotated: rotated.as_mut_slice(),
                        scores: scores.as_mut_slice(),
                        staging: staging_slice,
                        rope: rope.as_mut_slice(),
                        head_out: head_out.as_mut_slice(),
                        axpy_count: 0,
                    };
                    run_qwen_graph_scheduled(
                        &graphs.attention_layer,
                        attention_layer_plan,
                        &mut graphs.state[0],
                        &mut layer_exec,
                        counters,
                        stats,
                        &mut accelerator,
                        node_ops,
                        matmul_ops,
                    )?;
                }
            }
        }

        let output_weight = qwen_resident(&w.output)?;
        let qrow = d / 32 * Q8_0_BLOCK_BYTES;
        match mode {
            BatchOutput::Plain { want_logits } | BatchOutput::Shard { want_logits, .. } => {
                if !want_logits {
                    return Ok(());
                }
                let last = (n - 1) * d;
                {
                    let mut head_norm_exec = QwenHeadNormExecutor {
                        backend,
                        counters,
                        tokens: 1,
                        dim: d,
                        eps: cfg.rms_eps,
                        x: &x[last..last + d],
                        xb: &mut xb[..d],
                        norm: &w.output_norm,
                    };
                    run_qwen_graph_scheduled(
                        &graphs.head_norm,
                        head_norm_plan,
                        &mut graphs.state[0],
                        &mut head_norm_exec,
                        counters,
                        stats,
                        &mut accelerator,
                        node_ops,
                        matmul_ops,
                    )?;
                }
                {
                    let mut head_proj_exec = QwenHeadProjExecutor {
                        backend,
                        counters,
                        pool,
                        weights: &[output_weight],
                        tokens: 1,
                        x: &xb[..d],
                        q8: &mut q8[..qrow],
                        q8_k: q8_k.as_mut_slice(),
                        rotation: w.rotation(w.head_rotated),
                        rotated: rotated.as_mut_slice(),
                        logits: &mut logits[..cfg.vocab_size],
                        staging: staging_slice,
                    };
                    run_qwen_graph_scheduled(
                        &graphs.head_proj,
                        head_proj_plan,
                        &mut graphs.state[0],
                        &mut head_proj_exec,
                        counters,
                        stats,
                        &mut accelerator,
                        node_ops,
                        matmul_ops,
                    )?;
                }
            }
            BatchOutput::Verify { h_nextn, argmax } => {
                {
                    let mut head_norm_exec = QwenHeadNormExecutor {
                        backend,
                        counters,
                        tokens: n,
                        dim: d,
                        eps: cfg.rms_eps,
                        x: &x[..n * d],
                        xb: &mut xb[..n * d],
                        norm: &w.output_norm,
                    };
                    run_qwen_graph_scheduled(
                        &graphs.head_norm,
                        head_norm_plan,
                        &mut graphs.state[0],
                        &mut head_norm_exec,
                        counters,
                        stats,
                        &mut accelerator,
                        node_ops,
                        matmul_ops,
                    )?;
                }
                for (ti, argmax_slot) in argmax.iter_mut().take(n).enumerate() {
                    let row = ti * d..(ti + 1) * d;
                    h_nextn[row.clone()].copy_from_slice(&xb[row.clone()]);
                    {
                        let mut head_proj_exec = QwenHeadProjExecutor {
                            backend,
                            counters,
                            pool,
                            weights: &[output_weight],
                            tokens: 1,
                            x: &xb[row],
                            q8: &mut q8[..qrow],
                            q8_k: q8_k.as_mut_slice(),
                            rotation: w.rotation(w.head_rotated),
                            rotated: rotated.as_mut_slice(),
                            logits: &mut logits[..cfg.vocab_size],
                            staging: staging_slice,
                        };
                        run_qwen_graph_scheduled(
                            &graphs.head_proj,
                            head_proj_plan,
                            &mut graphs.state[0],
                            &mut head_proj_exec,
                            counters,
                            stats,
                            &mut accelerator,
                            node_ops,
                            matmul_ops,
                        )?;
                    }
                    *argmax_slot = crate::mtp::greedy_argmax(&logits[..cfg.vocab_size]);
                }
            }
            BatchOutput::Hidden {
                h_nextn,
                want_logits,
            } => {
                {
                    let mut head_norm_exec = QwenHeadNormExecutor {
                        backend,
                        counters,
                        tokens: n,
                        dim: d,
                        eps: cfg.rms_eps,
                        x: &x[..n * d],
                        xb: &mut xb[..n * d],
                        norm: &w.output_norm,
                    };
                    run_qwen_graph_scheduled(
                        &graphs.head_norm,
                        head_norm_plan,
                        &mut graphs.state[0],
                        &mut head_norm_exec,
                        counters,
                        stats,
                        &mut accelerator,
                        node_ops,
                        matmul_ops,
                    )?;
                }
                for ti in 0..n {
                    let row = ti * d..(ti + 1) * d;
                    h_nextn[row.clone()].copy_from_slice(&xb[row.clone()]);
                }
                if want_logits {
                    let last = (n - 1) * d;
                    let mut head_proj_exec = QwenHeadProjExecutor {
                        backend,
                        counters,
                        pool,
                        weights: &[output_weight],
                        tokens: 1,
                        x: &xb[last..last + d],
                        q8: &mut q8[..qrow],
                        q8_k: q8_k.as_mut_slice(),
                        rotation: w.rotation(w.head_rotated),
                        rotated: rotated.as_mut_slice(),
                        logits: &mut logits[..cfg.vocab_size],
                        staging: staging_slice,
                    };
                    run_qwen_graph_scheduled(
                        &graphs.head_proj,
                        head_proj_plan,
                        &mut graphs.state[0],
                        &mut head_proj_exec,
                        counters,
                        stats,
                        &mut accelerator,
                        node_ops,
                        matmul_ops,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_paged_output(
        &mut self,
        w: &Qwen35Weights<'_>,
        tokens: &[u32],
        base_pos: usize,
        phase: PlacementPhase,
        mode: BatchOutput<'_>,
        exec: &CpuExecutor<'_, dyn Backend + '_>,
        pool: &dyn WorkerPool,
        mut provider: Option<&mut paged_weights::PagedWeights<'_>>,
        mut accelerator: Option<&mut AcceleratorState>,
        node_ops: &mut [u64; MAX_BACKENDS],
        matmul_ops: &mut [u64; MAX_BACKENDS],
        hook: &mut dyn FnMut(usize) -> bool,
    ) -> Result<(), InferenceError> {
        let cfg = w.cfg;
        let d = cfg.dim;
        let h = cfg.hidden_dim;
        let n = tokens.len();
        if n == 0 || n > self.batch {
            return Err(InferenceError::EmptyInput);
        }
        if base_pos
            .checked_add(n)
            .is_none_or(|end| end > self.context_len)
        {
            return Err(InferenceError::ContextExhausted);
        }
        for &t in tokens {
            if t as usize >= cfg.vocab_size {
                return Err(InferenceError::TokenOutOfRange(t));
            }
        }
        let Scratch {
            x,
            xb,
            proj,
            conv,
            ba,
            q,
            k,
            v,
            gate,
            up,
            mix,
            logits,
            scores,
            head_out,
            rope,
            delta,
            q8,
            q8_k,
            rotated,
            staging,
        } = &mut self.scratch;
        let staging = staging.as_slice();
        let ctx = self.context_len;
        let theta_scale = rope_theta_scale(cfg.rope_theta, cfg.rope_dims);
        for (ti, &t) in tokens.iter().enumerate() {
            dequantize_token_row(
                provider.as_deref_mut(),
                &w.token_embd,
                t as usize,
                &mut x[ti * d..(ti + 1) * d],
            )?;
        }
        let state = cfg.ssm.state_size;
        let key_dim = cfg.ssm.groups * state;
        let conv_channels = 2 * key_dim + cfg.ssm.inner;
        let qkvz_rows = conv_channels + cfg.ssm.inner;
        let v_heads = cfg.ssm.v_heads;
        let inner = cfg.ssm.inner;
        let attn_heads_dim = cfg.n_heads * cfg.head_dim;
        let q_full_rows = 2 * attn_heads_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        // Accelerators may read the f32 input, which is not rotated.
        if w.is_rotated() {
            accelerator = None;
        }
        let head_rot = w.rotation(w.head_rotated);
        for (layer_idx, layer) in w.layers.iter().enumerate() {
            let layer_rot = w.layer_rotations(layer);
            if !hook(layer_idx) {
                return Err(InferenceError::Cancelled);
            }
            for ti in 0..n {
                let r = ti * d..(ti + 1) * d;
                exec.rmsnorm(&mut xb[r.clone()], &x[r], &layer.attn_norm, cfg.rms_eps);
            }
            #[cfg(test)]
            trace::emit("attn_norm", Some(layer_idx), &xb[..n * d], d);
            match &layer.kind {
                LayerKind::Recurrent(lw) => {
                    let rec_per_layer = v_heads * state * state;
                    let rec_slice =
                        &mut self.rec_state[lw.slot * rec_per_layer..(lw.slot + 1) * rec_per_layer];
                    let conv_prev = cfg.ssm.conv_kernel - 1;
                    let conv_per_layer = conv_channels * conv_prev;
                    let conv_slice = &mut self.conv_state
                        [lw.slot * conv_per_layer..(lw.slot + 1) * conv_per_layer];
                    let types = [
                        Some(&lw.qkv_gate),
                        lw.gate_part.as_ref(),
                        Some(&lw.beta_alpha),
                        lw.alpha_part.as_ref(),
                    ];
                    let need_q8 = types.iter().flatten().any(|w| crate::needs_q8(w.ty()));
                    let need_q8_k = types.iter().flatten().any(|w| crate::needs_q8_k(w.ty()));
                    let rows = quantize_rotated_rows(
                        layer_rot[SITE_INPUT].as_ref(),
                        rotated,
                        exec,
                        &xb[..n * d],
                        d,
                        n,
                        need_q8,
                        need_q8_k,
                        q8.as_mut_slice(),
                        q8_k.as_mut_slice(),
                    )?;
                    let (xq, xq_k) = (rows.q8, rows.q8_k);
                    if let Some(tail) = lw.gate_part.as_ref() {
                        // Split pairs run on the CPU, one matmul per half.
                        // `mix` is free until the recurrence below writes it.
                        let head = &lw.qkv_gate;
                        split_projection(
                            n,
                            head.rows(),
                            tail.rows(),
                            &mut proj[..n * qkvz_rows],
                            mix,
                            |second, part| {
                                let w = if second { tail } else { head };
                                crate::weights::matmul_weight(
                                    exec,
                                    pool,
                                    provider.as_deref_mut(),
                                    w,
                                    layer_idx,
                                    &mut *hook,
                                    &xb[..n * d],
                                    xq,
                                    xq_k,
                                    n,
                                    w.rows(),
                                    part,
                                    staging,
                                )
                            },
                        )?;
                    } else {
                        crate::paged_accel::paged_matmul_weight(
                            exec,
                            pool,
                            provider.as_deref_mut(),
                            accelerator.as_deref_mut(),
                            phase,
                            node_ops,
                            matmul_ops,
                            &lw.qkv_gate,
                            layer_idx,
                            &mut *hook,
                            &xb[..n * d],
                            xq,
                            xq_k,
                            n,
                            qkvz_rows,
                            &mut proj[..n * qkvz_rows],
                            staging,
                        )?;
                    }
                    if let Some(tail) = lw.alpha_part.as_ref() {
                        // Split pairs run on the CPU, one matmul per half.
                        // `mix` is free until the recurrence below writes it.
                        let head = &lw.beta_alpha;
                        split_projection(
                            n,
                            head.rows(),
                            tail.rows(),
                            &mut ba[..n * 2 * v_heads],
                            mix,
                            |second, part| {
                                let w = if second { tail } else { head };
                                crate::weights::matmul_weight(
                                    exec,
                                    pool,
                                    provider.as_deref_mut(),
                                    w,
                                    layer_idx,
                                    &mut *hook,
                                    &xb[..n * d],
                                    xq,
                                    xq_k,
                                    n,
                                    w.rows(),
                                    part,
                                    staging,
                                )
                            },
                        )?;
                    } else {
                        crate::paged_accel::paged_matmul_weight(
                            exec,
                            pool,
                            provider.as_deref_mut(),
                            accelerator.as_deref_mut(),
                            phase,
                            node_ops,
                            matmul_ops,
                            &lw.beta_alpha,
                            layer_idx,
                            &mut *hook,
                            &xb[..n * d],
                            xq,
                            xq_k,
                            n,
                            2 * v_heads,
                            &mut ba[..n * 2 * v_heads],
                            staging,
                        )?;
                    }
                    #[cfg(test)]
                    {
                        trace::emit(
                            "linear_attn_qkvz",
                            Some(layer_idx),
                            &proj[..n * qkvz_rows],
                            qkvz_rows,
                        );
                        trace::emit(
                            "beta_alpha",
                            Some(layer_idx),
                            &ba[..n * 2 * v_heads],
                            2 * v_heads,
                        );
                    }
                    delta_net_chunk(
                        &cfg,
                        lw,
                        exec,
                        pool,
                        &mut proj[..n * qkvz_rows],
                        &ba[..n * 2 * v_heads],
                        n,
                        conv,
                        head_out,
                        delta,
                        rec_slice,
                        conv_slice,
                        &mut mix[..n * inner],
                    );
                    #[cfg(test)]
                    trace::emit("final_output", Some(layer_idx), &mix[..n * inner], inner);
                    let need_q8 = crate::needs_q8(lw.ssm_out.ty());
                    let need_q8_k = crate::needs_q8_k(lw.ssm_out.ty());
                    let rows = quantize_rotated_rows(
                        layer_rot[SITE_MIX].as_ref(),
                        rotated,
                        exec,
                        &mix[..n * inner],
                        inner,
                        n,
                        need_q8,
                        need_q8_k,
                        q8.as_mut_slice(),
                        q8_k.as_mut_slice(),
                    )?;
                    let (xq, xq_k) = (rows.q8, rows.q8_k);
                    crate::paged_accel::paged_matmul_weight(
                        exec,
                        pool,
                        provider.as_deref_mut(),
                        accelerator.as_deref_mut(),
                        phase,
                        node_ops,
                        matmul_ops,
                        &lw.ssm_out,
                        layer_idx,
                        &mut *hook,
                        &mix[..n * inner],
                        xq,
                        xq_k,
                        n,
                        d,
                        &mut xb[..n * d],
                        staging,
                    )?;
                }
                LayerKind::Attention(aw) => {
                    let layer_stride = 2 * ctx * kv_dim;
                    let need_q8 = crate::needs_q8(aw.q.ty())
                        || crate::needs_q8(aw.k.ty())
                        || crate::needs_q8(aw.v.ty());
                    let need_q8_k = crate::needs_q8_k(aw.q.ty())
                        || crate::needs_q8_k(aw.k.ty())
                        || crate::needs_q8_k(aw.v.ty());
                    let rows = quantize_rotated_rows(
                        layer_rot[SITE_INPUT].as_ref(),
                        rotated,
                        exec,
                        &xb[..n * d],
                        d,
                        n,
                        need_q8,
                        need_q8_k,
                        q8.as_mut_slice(),
                        q8_k.as_mut_slice(),
                    )?;
                    let (xq, xq_k) = (rows.q8, rows.q8_k);
                    crate::paged_accel::paged_matmul_weight(
                        exec,
                        pool,
                        provider.as_deref_mut(),
                        accelerator.as_deref_mut(),
                        phase,
                        node_ops,
                        matmul_ops,
                        &aw.q,
                        layer_idx,
                        &mut *hook,
                        &xb[..n * d],
                        xq,
                        xq_k,
                        n,
                        q_full_rows,
                        &mut proj[..n * q_full_rows],
                        staging,
                    )?;
                    crate::paged_accel::paged_matmul_weight(
                        exec,
                        pool,
                        provider.as_deref_mut(),
                        accelerator.as_deref_mut(),
                        phase,
                        node_ops,
                        matmul_ops,
                        &aw.k,
                        layer_idx,
                        &mut *hook,
                        &xb[..n * d],
                        xq,
                        xq_k,
                        n,
                        kv_dim,
                        &mut k[..n * kv_dim],
                        staging,
                    )?;
                    crate::paged_accel::paged_matmul_weight(
                        exec,
                        pool,
                        provider.as_deref_mut(),
                        accelerator.as_deref_mut(),
                        phase,
                        node_ops,
                        matmul_ops,
                        &aw.v,
                        layer_idx,
                        &mut *hook,
                        &xb[..n * d],
                        xq,
                        xq_k,
                        n,
                        kv_dim,
                        &mut v[..n * kv_dim],
                        staging,
                    )?;
                    match &mut self.kv {
                        KvStorage::Managed(_) => return Err(crate::graph_error()),
                        KvStorage::F32(kv) => {
                            let kv_range =
                                F32Layout::slot_range(aw.slot * layer_stride, layer_stride);
                            let kv_slice = &mut kv[kv_range];
                            attention_chunk::<F32Layout>(
                                &cfg,
                                aw,
                                exec,
                                pool,
                                &mut proj[..n * q_full_rows],
                                &mut k[..n * kv_dim],
                                &v[..n * kv_dim],
                                n,
                                base_pos,
                                ctx,
                                theta_scale,
                                kv_slice,
                                q,
                                scores,
                                head_out,
                                rope,
                                &mut mix[..n * attn_heads_dim],
                            );
                        }
                        KvStorage::F16(kv) => {
                            let kv_range =
                                crate::F16Layout::slot_range(aw.slot * layer_stride, layer_stride);
                            let kv_slice = &mut kv[kv_range];
                            attention_chunk::<crate::F16Layout>(
                                &cfg,
                                aw,
                                exec,
                                pool,
                                &mut proj[..n * q_full_rows],
                                &mut k[..n * kv_dim],
                                &v[..n * kv_dim],
                                n,
                                base_pos,
                                ctx,
                                theta_scale,
                                kv_slice,
                                q,
                                scores,
                                head_out,
                                rope,
                                &mut mix[..n * attn_heads_dim],
                            );
                        }
                        KvStorage::Q8_0(kv) => {
                            let kv_range =
                                Q8Layout::slot_range(aw.slot * layer_stride, layer_stride);
                            let kv_slice = &mut kv[kv_range];
                            attention_chunk::<Q8Layout>(
                                &cfg,
                                aw,
                                exec,
                                pool,
                                &mut proj[..n * q_full_rows],
                                &mut k[..n * kv_dim],
                                &v[..n * kv_dim],
                                n,
                                base_pos,
                                ctx,
                                theta_scale,
                                kv_slice,
                                q,
                                scores,
                                head_out,
                                rope,
                                &mut mix[..n * attn_heads_dim],
                            );
                        }
                    }
                    let need_q8 = crate::needs_q8(aw.out.ty());
                    let need_q8_k = crate::needs_q8_k(aw.out.ty());
                    let rows = quantize_rotated_rows(
                        layer_rot[SITE_MIX].as_ref(),
                        rotated,
                        exec,
                        &mix[..n * attn_heads_dim],
                        attn_heads_dim,
                        n,
                        need_q8,
                        need_q8_k,
                        q8.as_mut_slice(),
                        q8_k.as_mut_slice(),
                    )?;
                    let (xq, xq_k) = (rows.q8, rows.q8_k);
                    crate::paged_accel::paged_matmul_weight(
                        exec,
                        pool,
                        provider.as_deref_mut(),
                        accelerator.as_deref_mut(),
                        phase,
                        node_ops,
                        matmul_ops,
                        &aw.out,
                        layer_idx,
                        &mut *hook,
                        &mix[..n * attn_heads_dim],
                        xq,
                        xq_k,
                        n,
                        d,
                        &mut xb[..n * d],
                        staging,
                    )?;
                }
            }
            for ti in 0..n {
                let r = ti * d..(ti + 1) * d;
                exec.axpy(1.0, &xb[r.clone()], &mut x[r.clone()]);
                exec.rmsnorm(
                    &mut xb[r.clone()],
                    &x[r],
                    &layer.post_attention_norm,
                    cfg.rms_eps,
                );
            }
            #[cfg(test)]
            trace::emit("attn_residual", Some(layer_idx), &x[..n * d], d);
            let need_q8 =
                crate::needs_q8(layer.ffn_gate.ty()) || crate::needs_q8(layer.ffn_up.ty());
            let need_q8_k =
                crate::needs_q8_k(layer.ffn_gate.ty()) || crate::needs_q8_k(layer.ffn_up.ty());
            let rows = quantize_rotated_rows(
                layer_rot[SITE_FFN].as_ref(),
                rotated,
                exec,
                &xb[..n * d],
                d,
                n,
                need_q8,
                need_q8_k,
                q8.as_mut_slice(),
                q8_k.as_mut_slice(),
            )?;
            let (xq, xq_k) = (rows.q8, rows.q8_k);
            crate::paged_accel::paged_matmul_weight(
                exec,
                pool,
                provider.as_deref_mut(),
                accelerator.as_deref_mut(),
                phase,
                node_ops,
                matmul_ops,
                &layer.ffn_gate,
                layer_idx,
                &mut *hook,
                &xb[..n * d],
                xq,
                xq_k,
                n,
                h,
                &mut gate[..n * h],
                staging,
            )?;
            crate::paged_accel::paged_matmul_weight(
                exec,
                pool,
                provider.as_deref_mut(),
                accelerator.as_deref_mut(),
                phase,
                node_ops,
                matmul_ops,
                &layer.ffn_up,
                layer_idx,
                &mut *hook,
                &xb[..n * d],
                xq,
                xq_k,
                n,
                h,
                &mut up[..n * h],
                staging,
            )?;
            for ti in 0..n {
                let r = ti * h..(ti + 1) * h;
                exec.silu_mul(&mut gate[r.clone()], &up[r]);
            }
            let need_q8 = crate::needs_q8(layer.ffn_down.ty());
            let need_q8_k = crate::needs_q8_k(layer.ffn_down.ty());
            let rows = quantize_rotated_rows(
                layer_rot[SITE_DOWN].as_ref(),
                rotated,
                exec,
                &gate[..n * h],
                h,
                n,
                need_q8,
                need_q8_k,
                q8.as_mut_slice(),
                q8_k.as_mut_slice(),
            )?;
            let (xq, xq_k) = (rows.q8, rows.q8_k);
            crate::paged_accel::paged_matmul_weight(
                exec,
                pool,
                provider.as_deref_mut(),
                accelerator.as_deref_mut(),
                phase,
                node_ops,
                matmul_ops,
                &layer.ffn_down,
                layer_idx,
                &mut *hook,
                &gate[..n * h],
                xq,
                xq_k,
                n,
                d,
                &mut xb[..n * d],
                staging,
            )?;
            for ti in 0..n {
                let r = ti * d..(ti + 1) * d;
                exec.axpy(1.0, &xb[r.clone()], &mut x[r]);
            }
            #[cfg(test)]
            trace::emit("l_out", Some(layer_idx), &x[..n * d], d);
        }
        match mode {
            BatchOutput::Plain { want_logits } => {
                if !want_logits {
                    return Ok(());
                }
                let last = (n - 1) * d..n * d;
                exec.rmsnorm(&mut xb[..d], &x[last], &w.output_norm, cfg.rms_eps);
                #[cfg(test)]
                trace::emit("result_norm", None, &xb[..d], d);
                let need_q8 = crate::needs_q8(w.output.ty());
                let need_q8_k = crate::needs_q8_k(w.output.ty());
                let rows = quantize_rotated_rows(
                    head_rot.as_ref(),
                    rotated,
                    exec,
                    &xb[..d],
                    d,
                    1,
                    need_q8,
                    need_q8_k,
                    q8.as_mut_slice(),
                    q8_k.as_mut_slice(),
                )?;
                let (xq, xq_k) = (rows.q8, rows.q8_k);
                crate::paged_accel::paged_matmul_weight(
                    exec,
                    pool,
                    provider,
                    accelerator.as_deref_mut(),
                    phase,
                    node_ops,
                    matmul_ops,
                    &w.output,
                    cfg.n_layers.saturating_sub(1),
                    &mut *hook,
                    &xb[..d],
                    xq,
                    xq_k,
                    1,
                    cfg.vocab_size,
                    &mut logits[..cfg.vocab_size],
                    staging,
                )?;
            }
            BatchOutput::Shard { .. } => return Err(qwen_graph_error()),
            BatchOutput::Verify { h_nextn, argmax } => {
                for (ti, slot) in argmax[..n].iter_mut().enumerate() {
                    let row = ti * d..(ti + 1) * d;
                    exec.rmsnorm(&mut xb[..d], &x[row.clone()], &w.output_norm, cfg.rms_eps);
                    #[cfg(test)]
                    trace::emit("result_norm", None, &xb[..d], d);
                    h_nextn[row].copy_from_slice(&xb[..d]);
                    let need_q8 = crate::needs_q8(w.output.ty());
                    let need_q8_k = crate::needs_q8_k(w.output.ty());
                    let rows = quantize_rotated_rows(
                        head_rot.as_ref(),
                        rotated,
                        exec,
                        &xb[..d],
                        d,
                        1,
                        need_q8,
                        need_q8_k,
                        q8.as_mut_slice(),
                        q8_k.as_mut_slice(),
                    )?;
                    let (xq, xq_k) = (rows.q8, rows.q8_k);
                    crate::paged_accel::paged_matmul_weight(
                        exec,
                        pool,
                        provider.as_deref_mut(),
                        accelerator.as_deref_mut(),
                        phase,
                        node_ops,
                        matmul_ops,
                        &w.output,
                        cfg.n_layers.saturating_sub(1),
                        &mut *hook,
                        &xb[..d],
                        xq,
                        xq_k,
                        1,
                        cfg.vocab_size,
                        &mut logits[..cfg.vocab_size],
                        staging,
                    )?;
                    *slot = crate::mtp::greedy_argmax(&logits[..cfg.vocab_size]);
                }
            }
            BatchOutput::Hidden {
                h_nextn,
                want_logits,
            } => {
                for ti in 0..n {
                    let row = ti * d..(ti + 1) * d;
                    exec.rmsnorm(&mut xb[..d], &x[row.clone()], &w.output_norm, cfg.rms_eps);
                    #[cfg(test)]
                    trace::emit("result_norm", None, &xb[..d], d);
                    h_nextn[row].copy_from_slice(&xb[..d]);
                    if ti + 1 == n && want_logits {
                        let need_q8 = crate::needs_q8(w.output.ty());
                        let need_q8_k = crate::needs_q8_k(w.output.ty());
                        let rows = quantize_rotated_rows(
                            head_rot.as_ref(),
                            rotated,
                            exec,
                            &xb[..d],
                            d,
                            1,
                            need_q8,
                            need_q8_k,
                            q8.as_mut_slice(),
                            q8_k.as_mut_slice(),
                        )?;
                        let (xq, xq_k) = (rows.q8, rows.q8_k);
                        crate::paged_accel::paged_matmul_weight(
                            exec,
                            pool,
                            provider.as_deref_mut(),
                            accelerator.as_deref_mut(),
                            phase,
                            node_ops,
                            matmul_ops,
                            &w.output,
                            cfg.n_layers.saturating_sub(1),
                            &mut *hook,
                            &xb[..d],
                            xq,
                            xq_k,
                            1,
                            cfg.vocab_size,
                            &mut logits[..cfg.vocab_size],
                            staging,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Test-only intermediate capture, named like llama.cpp's graph tensors
/// (`l_out-<layer>`, `attn_residual-<layer>`, `result_norm`) so they can be
/// compared with `tools/models/ref_layers.cpp` (Phase 20 C1).
#[cfg(test)]
pub(crate) mod trace {
    extern crate std;
    use alloc::string::String;
    use alloc::vec::Vec;
    use std::cell::RefCell;

    /// (name, row length, rows concatenated).
    pub type Capture = (String, usize, Vec<f32>);

    std::thread_local! {
        static SINK: RefCell<Option<Vec<Capture>>> = const { RefCell::new(None) };
    }

    pub fn start() {
        SINK.with(|s| *s.borrow_mut() = Some(Vec::new()));
    }

    pub fn take() -> Vec<Capture> {
        SINK.with(|s| s.borrow_mut().take().unwrap_or_default())
    }

    pub fn emit(name: &str, layer: Option<usize>, data: &[f32], row: usize) {
        SINK.with(|s| {
            if let Some(v) = s.borrow_mut().as_mut() {
                let name = match layer {
                    Some(l) => alloc::format!("{name}-{l}"),
                    None => String::from(name),
                };
                v.push((name, row, data.to_vec()));
            }
        });
    }
}

// ----------------------------------------------------- scalar math helpers

fn expf(x: f32) -> f32 {
    compute::math::expf(x)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + expf(-x))
}

/// SiLU as GGML computes it (`x / (1 + exp(-x))`).
fn silu(x: f32) -> f32 {
    x / (1.0 + expf(-x))
}

/// GGML `softplus`: identity above 20, else `log1p(exp(x))`.
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        crate::math::ln_f64(1.0 + f64::from(expf(x))) as f32
    }
}

/// `build_gdn_l2_norm`: `rms_norm(x, eps/n) / sqrt(n)`, i.e.
/// `x / sqrt(sum(x^2) + eps)`.
fn l2_norm_in_place(v: &mut [f32], eps: f32) {
    let n = v.len();
    debug_assert!(n > 0);
    let mut sum = 0.0f64;
    for &x in v.iter() {
        sum += f64::from(x * x);
    }
    let mean = sum as f32 / n as f32;
    let scale = 1.0 / sqrtf(mean + eps / n as f32);
    let factor = scale * (1.0 / sqrtf(n as f32));
    for x in v.iter_mut() {
        *x *= factor;
    }
}

/// One causal depthwise `ssm_conv` step for a single channel. `history` is
/// the previous `kernel - 1` inputs oldest-first; updated in place.
#[cfg(test)]
fn conv_step(history: &mut [f32], weights: &[f32], x: f32) -> f32 {
    let prev = history.len();
    debug_assert_eq!(weights.len(), prev + 1);
    let mut sum = 0.0f32;
    for j in 0..prev {
        sum += history[j] * weights[j];
    }
    sum += x * weights[prev];
    if prev > 0 {
        for j in 0..prev - 1 {
            history[j] = history[j + 1];
        }
        history[prev - 1] = x;
    }
    sum
}

/// Per-pair theta multiplier for IMROPE text positions:
/// `rope_theta^(-2/rope_dims)`.
fn rope_theta_scale(theta: f32, rope_dims: usize) -> f32 {
    if rope_dims == 0 {
        1.0
    } else {
        let arg = (-2.0 / rope_dims as f64) * crate::math::ln_f64(f64::from(theta));
        compute::math::expf(arg as f32)
    }
}

/// Fills the per-token RoPE cache (`cos[0..half]`, `sin[half..2*half]`).
///
/// llama.cpp uses `LLAMA_ROPE_TYPE_IMROPE` for qwen35, which dispatches to
/// `ggml_mrope_cache_init` with `sections = [11, 11, 10, 0]`. For text every
/// section has the same position `pos`; `theta_t/h/w/e` all start at `pos`
/// and are all multiplied by `theta_scale` on each pair iteration, so the
/// selected theta is `pos * theta_scale^pair` regardless of section. The
/// rotation uses NeoX ordering with offset `rope_dims/2`: pair `i` rotates
/// `(v[i], v[i + rope_dims/2])`.
fn rope_build_cache(pos: usize, rope_dims: usize, theta_scale: f32, cache: &mut [f32]) {
    let half = rope_dims / 2;
    debug_assert!(rope_dims.is_multiple_of(2));
    debug_assert!(cache.len() >= rope_dims);
    let mut theta = pos as f32;
    for i in 0..half {
        let (sin_t, cos_t) = crate::math::sin_cos_f32(theta);
        cache[i] = cos_t;
        cache[half + i] = sin_t;
        theta *= theta_scale;
    }
}

/// Applies the cached RoPE to the first `rope_dims` elements of a head.
fn apply_rope(v: &mut [f32], rope_dims: usize, cache: &[f32]) {
    let half = rope_dims / 2;
    for i in 0..half {
        let cos_t = cache[i];
        let sin_t = cache[half + i];
        let x0 = v[i];
        let x1 = v[i + half];
        v[i] = x0 * cos_t - x1 * sin_t;
        v[i + half] = x0 * sin_t + x1 * cos_t;
    }
}

/// Per-token part of a gated full-attention layer, after the batched Q/K/V
/// projections: `proj_row` is this token's `[q | gate]` per head, `k_row`/
/// `v_row` its K/V projections (`k_row` is normalised and rotated in place).
/// Writes the gated attention output (`n_heads * head_dim`) into `out`,
/// the input of `attn_output`.
#[allow(clippy::too_many_arguments)]
fn attention_core<L: KvLayout>(
    cfg: &Qwen35Config,
    aw: &AttnWeights<'_>,
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    proj_row: &[f32],
    k_row: &mut [f32],
    v_row: &[f32],
    pos: usize,
    ctx: usize,
    theta_scale: f32,
    kv: &mut [L::Elem],
    q_buf: &mut [f32],
    scores: &mut [f32],
    head_tmp: &mut [f32],
    rope: &mut [f32],
    out: &mut [f32],
) {
    let n_heads = cfg.n_heads;
    let n_kv_heads = cfg.n_kv_heads;
    let head_dim = cfg.head_dim;
    let rope_dims = cfg.rope_dims;

    // Per-head RMSNorm on q (from the first half of each [q | gate] block).
    for h in 0..n_heads {
        let gate_off = h * 2 * head_dim;
        exec.rmsnorm(
            &mut q_buf[h * head_dim..(h + 1) * head_dim],
            &proj_row[gate_off..gate_off + head_dim],
            &aw.q_norm,
            cfg.rms_eps,
        );
    }
    // Per-head RMSNorm on k.
    for kvh in 0..n_kv_heads {
        let off = kvh * head_dim;
        exec.rmsnorm(
            &mut head_tmp[..head_dim],
            &k_row[off..off + head_dim],
            &aw.k_norm,
            cfg.rms_eps,
        );
        k_row[off..off + head_dim].copy_from_slice(&head_tmp[..head_dim]);
    }

    // RoPE on q and k (first `rope_dims` of each head).
    rope_build_cache(pos, rope_dims, theta_scale, &mut rope[..rope_dims]);
    for h in 0..n_heads {
        apply_rope(
            &mut q_buf[h * head_dim..(h + 1) * head_dim],
            rope_dims,
            &rope[..rope_dims],
        );
    }
    for kvh in 0..n_kv_heads {
        apply_rope(
            &mut k_row[kvh * head_dim..(kvh + 1) * head_dim],
            rope_dims,
            &rope[..rope_dims],
        );
    }

    // Store K/V into the per-KV-head cache: [kv_head][ctx][head_dim].
    let kv_dim = n_kv_heads * head_dim;
    let head_stride = ctx * head_dim;
    let v_base = ctx * kv_dim;
    for kvh in 0..n_kv_heads {
        let off = kvh * head_dim;
        let dst_k = kvh * head_stride + pos * head_dim;
        L::store_slice(kv, dst_k, &k_row[off..off + head_dim]);
        let dst_v = v_base + kvh * head_stride + pos * head_dim;
        L::store_slice(kv, dst_v, &v_row[off..off + head_dim]);
    }

    // GQA attention; out = attn * sigmoid(gate), gate is the raw second half
    // of each head's [q | gate] projection.
    let group = n_heads / n_kv_heads;
    let scale = 1.0 / sqrtf(head_dim as f32);
    let kv_len = pos + 1;
    for h in 0..n_heads {
        let kvh = h / group;
        let k_base = kvh * head_stride;
        let v_base_h = v_base + kvh * head_stride;
        let q_off = h * head_dim;
        exec.record(backend_api::OpKind::AttentionHead);
        let k_slice = &kv[L::slot_range(k_base, kv_len * head_dim)];
        let v_slice = &kv[L::slot_range(v_base_h, kv_len * head_dim)];
        L::attention_head(
            exec.kernel(),
            &q_buf[q_off..q_off + head_dim],
            k_slice,
            v_slice,
            kv_len,
            head_dim,
            scale,
            &mut scores[..kv_len],
            &mut head_tmp[..head_dim],
        );
        let gate_off = h * 2 * head_dim + head_dim;
        for i in 0..head_dim {
            let g = sigmoid(proj_row[gate_off + i]);
            out[q_off + i] = head_tmp[i] * g;
        }
    }
}

/// Attention for a prefill chunk of `n` tokens at `base_pos..`. With a pool
/// and enough work, the cheap per-token parts (q/k norms, RoPE, K/V store)
/// run first in token order, then groups of tokens of one head run on the pool
/// with the same inputs as the serial path (a token reads
/// only positions `..=pos`, so storing the whole chunk's K/V first changes
/// nothing), then the sigmoid gate is applied in order. Results are
/// bit-identical to calling [`attention_core`] token by token, which is the
/// fallback.
#[allow(clippy::too_many_arguments)]
fn attention_chunk<L: KvLayout>(
    cfg: &Qwen35Config,
    aw: &AttnWeights<'_>,
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    pool: &dyn WorkerPool,
    proj: &mut [f32],
    k: &mut [f32],
    v: &[f32],
    n: usize,
    base_pos: usize,
    ctx: usize,
    theta_scale: f32,
    kv: &mut [L::Elem],
    q_buf: &mut [f32],
    scores: &mut [f32],
    head_tmp: &mut [f32],
    rope: &mut [f32],
    out: &mut [f32],
) {
    let hd = cfg.head_dim;
    let nh = cfg.n_heads;
    let nkv = cfg.n_kv_heads;
    let qfr = 2 * nh * hd;
    let ahd = nh * hd;
    let kv_dim = nkv * hd;
    let slot_len = ATTN_MAX_BATCH * (ctx + hd);
    let slots = attention_slots(pool, n, nh);
    let kv_total: u64 = (0..n).map(|t| (base_pos + t + 1) as u64).sum();
    let work = kv_total
        .saturating_mul(nh as u64)
        .saturating_mul(2 * hd as u64);
    let threshold = pool.inline_work_threshold();
    let pooled =
        slots > 1 && !(threshold > 0 && work < threshold) && scores.len() >= slots * slot_len;
    if !pooled {
        for ti in 0..n {
            attention_core::<L>(
                cfg,
                aw,
                exec,
                &proj[ti * qfr..(ti + 1) * qfr],
                &mut k[ti * kv_dim..(ti + 1) * kv_dim],
                &v[ti * kv_dim..(ti + 1) * kv_dim],
                base_pos + ti,
                ctx,
                theta_scale,
                kv,
                q_buf,
                scores,
                head_tmp,
                rope,
                &mut out[ti * ahd..(ti + 1) * ahd],
            );
        }
        return;
    }
    let rope_dims = cfg.rope_dims;
    let head_stride = ctx * hd;
    let v_base = ctx * kv_dim;
    // Phase 1 (token order): normalised + rotated q in place of each head's
    // q half of `proj`, normalised + rotated k, K/V stored at `pos`.
    for ti in 0..n {
        let pos = base_pos + ti;
        let prow = &mut proj[ti * qfr..(ti + 1) * qfr];
        for h in 0..nh {
            let off = h * 2 * hd;
            exec.rmsnorm(
                &mut head_tmp[..hd],
                &prow[off..off + hd],
                &aw.q_norm,
                cfg.rms_eps,
            );
            prow[off..off + hd].copy_from_slice(&head_tmp[..hd]);
        }
        let krow = &mut k[ti * kv_dim..(ti + 1) * kv_dim];
        for kvh in 0..nkv {
            let off = kvh * hd;
            exec.rmsnorm(
                &mut head_tmp[..hd],
                &krow[off..off + hd],
                &aw.k_norm,
                cfg.rms_eps,
            );
            krow[off..off + hd].copy_from_slice(&head_tmp[..hd]);
        }
        rope_build_cache(pos, rope_dims, theta_scale, &mut rope[..rope_dims]);
        for h in 0..nh {
            let off = h * 2 * hd;
            apply_rope(&mut prow[off..off + hd], rope_dims, &rope[..rope_dims]);
        }
        for kvh in 0..nkv {
            apply_rope(
                &mut krow[kvh * hd..(kvh + 1) * hd],
                rope_dims,
                &rope[..rope_dims],
            );
        }
        let vrow = &v[ti * kv_dim..(ti + 1) * kv_dim];
        for kvh in 0..nkv {
            let off = kvh * hd;
            let dst_k = kvh * head_stride + pos * hd;
            L::store_slice(kv, dst_k, &krow[off..off + hd]);
            let dst_v = v_base + kvh * head_stride + pos * hd;
            L::store_slice(kv, dst_v, &vrow[off..off + hd]);
        }
    }
    // Phase 2: the heads on the pool.
    attention_groups::<L>(
        pool,
        exec,
        kv,
        proj,
        scores,
        &mut out[..n * ahd],
        n,
        base_pos,
        ctx,
        nh,
        nkv,
        hd,
        1.0 / sqrtf(hd as f32),
        qfr,
        slots,
    );
    let proj_ro: &[f32] = proj;
    // Phase 3 (token order): out = attn * sigmoid(gate).
    for t in 0..n {
        for h in 0..nh {
            let gate_off = t * qfr + h * 2 * hd + hd;
            let so = t * ahd + h * hd;
            for i in 0..hd {
                let g = sigmoid(proj_ro[gate_off + i]);
                out[so + i] *= g;
            }
        }
    }
}

/// Largest DeltaNet state size the pooled prefill path supports (per-task
/// scratch lives on the stack).
const POOLED_DELTA_MAX_STATE: usize = 256;

/// Gated DeltaNet for a prefill chunk of `n` tokens. The causal conv and
/// q/k L2 norms run in token order (written in place into each token's
/// `proj` row); then the v heads, which are independent, are split into
/// groups across the pool and each group runs `delta_net_step` over all `n`
/// tokens in order on its own recurrent-state slice; then the gated RMSNorm
/// runs in token order. Per head this is the same sequence of operations on
/// the same values as [`delta_net_core`] token by token (the fallback), so
/// results are bit-identical.
#[allow(clippy::too_many_arguments)]
fn delta_net_chunk(
    cfg: &Qwen35Config,
    lw: &DeltaNetWeights<'_>,
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    pool: &dyn WorkerPool,
    proj: &mut [f32],
    ba: &[f32],
    n: usize,
    conv_buf: &mut [f32],
    head_tmp: &mut [f32],
    delta: &mut [f32],
    rec_state: &mut [f32],
    conv_state: &mut [f32],
    out: &mut [f32],
) {
    let state = cfg.ssm.state_size;
    let groups = cfg.ssm.groups;
    let v_heads = cfg.ssm.v_heads;
    let inner = cfg.ssm.inner;
    let key_dim = groups * state;
    let conv_channels = 2 * key_dim + inner;
    let rows = conv_channels + inner;
    // Head groups: the largest divisor of v_heads that fits the pool.
    let workers = pool.workers().min(v_heads);
    let slots = (1..=workers)
        .rev()
        .find(|s| v_heads.is_multiple_of(*s))
        .unwrap_or(1);
    let pooled = slots > 1 && n > 1 && state <= POOLED_DELTA_MAX_STATE;
    if !pooled {
        for ti in 0..n {
            delta_net_core(
                cfg,
                lw,
                exec,
                &mut proj[ti * rows..(ti + 1) * rows],
                &ba[ti * 2 * v_heads..(ti + 1) * 2 * v_heads],
                conv_buf,
                head_tmp,
                delta,
                rec_state,
                conv_state,
                &mut out[ti * inner..(ti + 1) * inner],
            );
        }
        return;
    }
    // Phase A (token order): conv + SiLU and q/k L2 norms, in place.
    let backend = exec.kernel();
    for ti in 0..n {
        let row = &mut proj[ti * rows..(ti + 1) * rows];
        backend.conv_silu(
            &mut row[..conv_channels],
            conv_state,
            &lw.conv,
            conv_channels,
        );
        for h in 0..groups {
            l2_norm_in_place(&mut row[h * state..(h + 1) * state], cfg.rms_eps);
        }
        for h in 0..groups {
            let base = key_dim + h * state;
            l2_norm_in_place(&mut row[base..base + state], cfg.rms_eps);
        }
    }
    // Phase B: head groups on the pool, tokens in order within each head.
    for _ in 0..n * v_heads {
        exec.record(OpKind::DeltaNetStep);
    }
    let kernel = exec.kernel();
    let heads_per_slot = v_heads / slots;
    let proj_ro: &[f32] = proj;
    // A head alone writes its `state` values of every token's row.
    let mix = as_atomic_bits(&mut out[..n * inner]);
    pool.run_chunked(
        &mut rec_state[..v_heads * state * state],
        heads_per_slot * state * state,
        &|slot, chunk| {
            let mut delta_buf = [0.0f32; POOLED_DELTA_MAX_STATE];
            let mut out_buf = [0.0f32; POOLED_DELTA_MAX_STATE];
            for local in 0..heads_per_slot {
                let h = slot * heads_per_slot + local;
                let g = h % groups;
                let s_h = &mut chunk[local * state * state..(local + 1) * state * state];
                for t in 0..n {
                    let row = &proj_ro[t * rows..(t + 1) * rows];
                    let ba_row = &ba[t * 2 * v_heads..(t + 1) * 2 * v_heads];
                    let beta = sigmoid(ba_row[h]);
                    let alpha = ba_row[v_heads + h];
                    let gate = softplus(alpha + lw.dt_bias[h]) * lw.ssm_a[h];
                    let v_off = 2 * key_dim + h * state;
                    kernel.delta_net_step(
                        s_h,
                        &row[g * state..(g + 1) * state],
                        &row[key_dim + g * state..key_dim + (g + 1) * state],
                        &row[v_off..v_off + state],
                        beta,
                        gate,
                        &mut delta_buf[..state],
                        &mut out_buf[..state],
                    );
                    let so = t * inner + h * state;
                    for (i, &val) in out_buf[..state].iter().enumerate() {
                        mix[so + i].store(val.to_bits(), Ordering::Relaxed);
                    }
                }
            }
        },
    );
    // Phase C (token order): gated RMSNorm with SiLU(z).
    for t in 0..n {
        let z = &proj_ro[t * rows + conv_channels..t * rows + conv_channels + inner];
        for h in 0..v_heads {
            let base = h * state;
            for i in 0..state {
                head_tmp[i] = out[t * inner + base + i];
            }
            exec.rmsnorm(
                &mut delta[..state],
                &head_tmp[..state],
                &lw.ssm_norm,
                cfg.rms_eps,
            );
            for i in 0..state {
                out[t * inner + base + i] = delta[i] * silu(z[base + i]);
            }
        }
    }
}

/// Per-token part of a Gated DeltaNet layer, after the batched input
/// projections: `proj_row` is this token's `[qkv_mixed | z]`, `ba_row` its
/// `[beta | alpha]`. Advances the causal-conv history and recurrent state by
/// one token and writes the gated-norm output (`inner`) into `out`, the
/// input of `ssm_out`.
#[allow(clippy::too_many_arguments)]
fn delta_net_core(
    cfg: &Qwen35Config,
    lw: &DeltaNetWeights<'_>,
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    proj_row: &mut [f32],
    ba_row: &[f32],
    _conv_buf: &mut [f32],
    head_tmp: &mut [f32],
    delta: &mut [f32],
    rec_state: &mut [f32],
    conv_state: &mut [f32],
    out: &mut [f32],
) {
    let state = cfg.ssm.state_size;
    let groups = cfg.ssm.groups;
    let v_heads = cfg.ssm.v_heads;
    let inner = cfg.ssm.inner;
    let key_dim = groups * state;
    let conv_channels = 2 * key_dim + inner;

    // Causal depthwise conv (per channel) + SiLU, in place in the qkv part.
    exec.kernel().conv_silu(
        &mut proj_row[..conv_channels],
        conv_state,
        &lw.conv,
        conv_channels,
    );
    let (conv_buf, z_all) = proj_row.split_at_mut(conv_channels);

    // L2-normalise q and k per head.
    for h in 0..groups {
        l2_norm_in_place(&mut conv_buf[h * state..(h + 1) * state], cfg.rms_eps);
    }
    for h in 0..groups {
        let base = key_dim + h * state;
        l2_norm_in_place(&mut conv_buf[base..base + state], cfg.rms_eps);
    }

    // Gated delta rule per v head, then gated RMSNorm with SiLU(z).
    let (qk, v_region) = conv_buf.split_at_mut(2 * key_dim);
    let (q_all, k_all) = qk.split_at_mut(key_dim);
    for h in 0..v_heads {
        let g = h % groups;
        let beta = sigmoid(ba_row[h]);
        let alpha = ba_row[v_heads + h];
        let gate = softplus(alpha + lw.dt_bias[h]) * lw.ssm_a[h];
        let q_h = &q_all[g * state..(g + 1) * state];
        let k_h = &k_all[g * state..(g + 1) * state];
        let v_h = &mut v_region[h * state..(h + 1) * state];
        let s_h = &mut rec_state[h * state * state..(h + 1) * state * state];
        exec.delta_net_step(
            s_h,
            q_h,
            k_h,
            v_h,
            beta,
            gate,
            delta,
            &mut head_tmp[..state],
        );
        v_h.copy_from_slice(&head_tmp[..state]);
    }
    let z = &z_all[..inner];
    for h in 0..v_heads {
        let base = h * state;
        exec.rmsnorm(
            &mut head_tmp[..state],
            &v_region[base..base + state],
            &lw.ssm_norm,
            cfg.rms_eps,
        );
        for i in 0..state {
            out[base + i] = head_tmp[i] * silu(z[base + i]);
        }
    }
}

/// Single-token gated attention layer (projections + core + output), used
/// by the hand-computed layer tests: input `xb` is the attention-normed
/// hidden state; the projected layer output overwrites `xb`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn attention_layer(
    cfg: &Qwen35Config,
    aw: &AttnWeights<'_>,
    backend: &dyn Backend,
    pool: &dyn WorkerPool,
    xb: &mut [f32],
    pos: usize,
    ctx: usize,
    theta_scale: f32,
    kv: &mut [f32],
    proj: &mut [f32],
    q_buf: &mut [f32],
    k_buf: &mut [f32],
    v_buf: &mut [f32],
    scores: &mut [f32],
    head_tmp: &mut [f32],
    rope: &mut [f32],
    q8: &mut [u8],
    staging: &[AtomicU32],
) {
    let counters = backend_api::OpCounters::new();
    let exec = CpuExecutor::new(backend, &counters);
    let d = cfg.dim;
    let attn_heads_dim = cfg.n_heads * cfg.head_dim;
    let q_full_rows = 2 * attn_heads_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let need =
        crate::needs_q8(aw.q.ty()) || crate::needs_q8(aw.k.ty()) || crate::needs_q8(aw.v.ty());
    let xq = quantize_rows(&exec, &xb[..d], d, 1, need, q8);
    crate::matmul_pooled(
        &exec,
        pool,
        aw.q.resident().unwrap(),
        &xb[..d],
        xq,
        None,
        1,
        q_full_rows,
        &mut proj[..q_full_rows],
        staging,
    );
    crate::matmul_pooled(
        &exec,
        pool,
        aw.k.resident().unwrap(),
        &xb[..d],
        xq,
        None,
        1,
        kv_dim,
        &mut k_buf[..kv_dim],
        staging,
    );
    crate::matmul_pooled(
        &exec,
        pool,
        aw.v.resident().unwrap(),
        &xb[..d],
        xq,
        None,
        1,
        kv_dim,
        &mut v_buf[..kv_dim],
        staging,
    );
    let mut mix = alloc::vec![0.0f32; attn_heads_dim];
    attention_core::<F32Layout>(
        cfg,
        aw,
        &exec,
        &proj[..q_full_rows],
        &mut k_buf[..kv_dim],
        &v_buf[..kv_dim],
        pos,
        ctx,
        theta_scale,
        kv,
        q_buf,
        scores,
        head_tmp,
        rope,
        &mut mix,
    );
    let need = crate::needs_q8(aw.out.ty());
    let xq = quantize_rows(&exec, &mix, attn_heads_dim, 1, need, q8);
    crate::matmul_pooled(
        &exec,
        pool,
        aw.out.resident().unwrap(),
        &mix,
        xq,
        None,
        1,
        d,
        &mut xb[..d],
        staging,
    );
}

/// Single-token Gated DeltaNet layer (projections + core + output), used by
/// the hand-computed layer tests.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn delta_net_layer(
    cfg: &Qwen35Config,
    lw: &DeltaNetWeights<'_>,
    backend: &dyn Backend,
    pool: &dyn WorkerPool,
    xb: &mut [f32],
    proj: &mut [f32],
    conv_buf: &mut [f32],
    ba: &mut [f32],
    q8: &mut [u8],
    head_tmp: &mut [f32],
    delta: &mut [f32],
    staging: &[AtomicU32],
    rec_state: &mut [f32],
    conv_state: &mut [f32],
) {
    let counters = backend_api::OpCounters::new();
    let exec = CpuExecutor::new(backend, &counters);
    let d = cfg.dim;
    let v_heads = cfg.ssm.v_heads;
    let inner = cfg.ssm.inner;
    let qkvz_rows = 2 * cfg.ssm.groups * cfg.ssm.state_size + 2 * inner;
    let need = crate::needs_q8(lw.qkv_gate.ty()) || crate::needs_q8(lw.beta_alpha.ty());
    let xq = quantize_rows(&exec, &xb[..d], d, 1, need, q8);
    crate::matmul_pooled(
        &exec,
        pool,
        lw.qkv_gate.resident().unwrap(),
        &xb[..d],
        xq,
        None,
        1,
        qkvz_rows,
        &mut proj[..qkvz_rows],
        staging,
    );
    crate::matmul_pooled(
        &exec,
        pool,
        lw.beta_alpha.resident().unwrap(),
        &xb[..d],
        xq,
        None,
        1,
        2 * v_heads,
        &mut ba[..2 * v_heads],
        staging,
    );
    let mut mix = alloc::vec![0.0f32; inner];
    delta_net_core(
        cfg,
        lw,
        &exec,
        &mut proj[..qkvz_rows],
        &ba[..2 * v_heads],
        conv_buf,
        head_tmp,
        delta,
        rec_state,
        conv_state,
        &mut mix,
    );
    let need = crate::needs_q8(lw.ssm_out.ty());
    let xq = quantize_rows(&exec, &mix, inner, 1, need, q8);
    crate::matmul_pooled(
        &exec,
        pool,
        lw.ssm_out.resident().unwrap(),
        &mix,
        xq,
        None,
        1,
        d,
        &mut xb[..d],
        staging,
    );
}

/// Quantizes `n` consecutive activation rows of `cols` values to Q8_0 when
/// `need` is set (one shared quantization per projection group). Identical
/// per row to the single-token path.
#[cfg(test)]
fn quantize_rows<'q>(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    x: &[f32],
    cols: usize,
    n: usize,
    need: bool,
    q8: &'q mut [u8],
) -> Option<&'q [u8]> {
    if !need {
        return None;
    }
    let qrow = cols / 32 * Q8_0_BLOCK_BYTES;
    for t in 0..n {
        exec.quantize_row_q8_0(
            &x[t * cols..(t + 1) * cols],
            &mut q8[t * qrow..(t + 1) * qrow],
        );
    }
    Some(&q8[..n * qrow])
}

#[cfg(test)]
#[allow(clippy::excessive_precision)]
mod tests {
    extern crate std;
    use super::*;
    use crate::{Model, NoHook, Session};
    use alloc::format;
    use alloc::string::String;
    use alloc::vec;
    use backend_scalar::Scalar;
    use model_format::{Gguf, Limits, Qwen35Ssm};
    use platform_api::InlinePool;

    const VOCAB: usize = 8;
    const DIM: usize = 16;
    const HIDDEN: usize = 24;
    const N_LAYERS: usize = 2;
    const MAX_SEQ: usize = 32;
    const N_HEADS: usize = 2;
    const N_KV_HEADS: usize = 1;
    const HEAD_DIM: usize = 8;
    const ROPE_DIMS: usize = 4;
    const CONV_KERNEL: usize = 4;
    const STATE: usize = 4;
    const GROUPS: usize = 2;
    const V_HEADS: usize = 2;
    const INNER: usize = V_HEADS * STATE;

    fn synthetic_config() -> Qwen35Config {
        let mut recurrent = [false; model_format::QWEN35_MAX_LAYERS];
        recurrent[0] = true;
        recurrent[1] = false;
        Qwen35Config {
            vocab_size: VOCAB,
            dim: DIM,
            hidden_dim: HIDDEN,
            n_layers: N_LAYERS,
            n_layers_all: N_LAYERS,
            n_heads: N_HEADS,
            n_kv_heads: N_KV_HEADS,
            head_dim: HEAD_DIM,
            rope_dims: ROPE_DIMS,
            rope_sections: [1, 1, 0, 0],
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
            max_seq_len: MAX_SEQ,
            ssm: Qwen35Ssm {
                conv_kernel: CONV_KERNEL,
                state_size: STATE,
                groups: GROUPS,
                v_heads: V_HEADS,
                inner: INNER,
            },
            recurrent,
            tied_embeddings: true,
        }
    }

    fn synthetic_mtp_config() -> Qwen35Config {
        let mut cfg = synthetic_config();
        cfg.n_layers_all = N_LAYERS + 1;
        cfg.recurrent[N_LAYERS] = false;
        cfg
    }

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    fn kv_str(out: &mut Vec<u8>, key: &str, val: &str) {
        push_str(out, key);
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(out, val);
    }
    fn kv_u32(out: &mut Vec<u8>, key: &str, val: u32) {
        push_str(out, key);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    }
    fn kv_f32(out: &mut Vec<u8>, key: &str, val: f32) {
        push_str(out, key);
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    }
    fn kv_str_array(out: &mut Vec<u8>, key: &str, vals: &[String]) {
        push_str(out, key);
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            push_str(out, v);
        }
    }

    fn gen(seed: u64, n: usize, scale: f32, bias: f32) -> Vec<f32> {
        let mut x = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((x >> 33) as u32) as f32 / (u32::MAX as f32 * 0.5) - 1.0;
            out.push(bias + u * scale);
        }
        out
    }

    type Entry = (String, Vec<u64>, Vec<f32>);

    fn build_synthetic_gguf(cfg: &Qwen35Config) -> Vec<u8> {
        build_synthetic_gguf_with(cfg, &|_| {}, false)
    }

    /// Rewrites every merged `attn_qkv_gate` / `ssm_beta_alpha` entry as its
    /// split pair, from the same numbers.
    fn split_entries(cfg: &Qwen35Config, entries: &mut Vec<Entry>) {
        let qkv_rows = 2 * cfg.ssm.groups * cfg.ssm.state_size + cfg.ssm.inner;
        let mut i = 0;
        while i < entries.len() {
            let (name, dims, data) = &entries[i];
            let cols = dims[0] as usize;
            let (merged, first, second, rows) = if name.ends_with("attn_qkv_gate.weight") {
                ("attn_qkv_gate", "attn_qkv", "attn_gate", qkv_rows)
            } else if name.ends_with("ssm_beta_alpha.weight") {
                ("ssm_beta_alpha", "ssm_beta", "ssm_alpha", cfg.ssm.v_heads)
            } else {
                i += 1;
                continue;
            };
            let (head, tail) = data.split_at(rows * cols);
            let head = (
                name.replace(merged, first),
                vec![cols as u64, rows as u64],
                head.to_vec(),
            );
            let tail = (
                name.replace(merged, second),
                vec![cols as u64, (tail.len() / cols) as u64],
                tail.to_vec(),
            );
            entries.splice(i..=i, [head, tail]);
            i += 2;
        }
    }

    /// `q8` stores the recurrent projections as `Q8_0` (scale `2^-10`)
    /// instead of F32; their width must be a multiple of 32.
    fn build_synthetic_gguf_with(
        cfg: &Qwen35Config,
        edit: &dyn Fn(&mut Vec<Entry>),
        q8: bool,
    ) -> Vec<u8> {
        let mtp_fixture = cfg.n_layers_all > cfg.n_layers;
        let mut entries: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        let mut seed = 100u64;
        entries.push((
            "token_embd.weight".into(),
            vec![cfg.dim as u64, cfg.vocab_size as u64],
            gen(1, cfg.vocab_size * cfg.dim, 0.2, 0.0),
        ));
        entries.push((
            "output_norm.weight".into(),
            vec![cfg.dim as u64],
            gen(2, cfg.dim, 0.05, 1.0),
        ));
        let key_dim = cfg.ssm.groups * cfg.ssm.state_size;
        let conv_channels = 2 * key_dim + cfg.ssm.inner;
        let qkvz_rows = conv_channels + cfg.ssm.inner;
        let attn_heads_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let add_mat = |entries: &mut Vec<(String, Vec<u64>, Vec<f32>)>,
                       name: String,
                       rows: usize,
                       cols: usize,
                       seed: &mut u64| {
            *seed += 1;
            entries.push((
                name,
                vec![cols as u64, rows as u64],
                gen(*seed, rows * cols, 0.08, 0.0),
            ));
        };
        for i in 0..cfg.n_layers {
            entries.push((
                format!("blk.{i}.attn_norm.weight"),
                vec![cfg.dim as u64],
                gen(10 + i as u64 * 30 + 1, cfg.dim, 0.05, 1.0),
            ));
            entries.push((
                format!("blk.{i}.post_attention_norm.weight"),
                vec![cfg.dim as u64],
                gen(10 + i as u64 * 30 + 2, cfg.dim, 0.05, 1.0),
            ));
            add_mat(
                &mut entries,
                format!("blk.{i}.ffn_gate.weight"),
                cfg.hidden_dim,
                cfg.dim,
                &mut seed,
            );
            add_mat(
                &mut entries,
                format!("blk.{i}.ffn_up.weight"),
                cfg.hidden_dim,
                cfg.dim,
                &mut seed,
            );
            add_mat(
                &mut entries,
                format!("blk.{i}.ffn_down.weight"),
                cfg.dim,
                cfg.hidden_dim,
                &mut seed,
            );
            if cfg.recurrent[i] {
                add_mat(
                    &mut entries,
                    format!("blk.{i}.attn_qkv_gate.weight"),
                    qkvz_rows,
                    cfg.dim,
                    &mut seed,
                );
                entries.push((
                    format!("blk.{i}.ssm_conv1d.weight"),
                    vec![cfg.ssm.conv_kernel as u64, conv_channels as u64],
                    gen(
                        100 + i as u64,
                        cfg.ssm.conv_kernel * conv_channels,
                        0.1,
                        0.0,
                    ),
                ));
                entries.push((
                    format!("blk.{i}.ssm_a"),
                    vec![cfg.ssm.v_heads as u64],
                    gen(200 + i as u64, cfg.ssm.v_heads, 0.05, -0.5),
                ));
                entries.push((
                    format!("blk.{i}.ssm_dt.bias"),
                    vec![cfg.ssm.v_heads as u64],
                    gen(300 + i as u64, cfg.ssm.v_heads, 0.1, 0.0),
                ));
                add_mat(
                    &mut entries,
                    format!("blk.{i}.ssm_beta_alpha.weight"),
                    cfg.ssm.v_heads * 2,
                    cfg.dim,
                    &mut seed,
                );
                entries.push((
                    format!("blk.{i}.ssm_norm.weight"),
                    vec![cfg.ssm.state_size as u64],
                    gen(400 + i as u64, cfg.ssm.state_size, 0.05, 1.0),
                ));
                add_mat(
                    &mut entries,
                    format!("blk.{i}.ssm_out.weight"),
                    cfg.dim,
                    cfg.ssm.inner,
                    &mut seed,
                );
            } else {
                add_mat(
                    &mut entries,
                    format!("blk.{i}.attn_q.weight"),
                    attn_heads_dim * 2,
                    cfg.dim,
                    &mut seed,
                );
                add_mat(
                    &mut entries,
                    format!("blk.{i}.attn_k.weight"),
                    kv_dim,
                    cfg.dim,
                    &mut seed,
                );
                add_mat(
                    &mut entries,
                    format!("blk.{i}.attn_v.weight"),
                    kv_dim,
                    cfg.dim,
                    &mut seed,
                );
                entries.push((
                    format!("blk.{i}.attn_q_norm.weight"),
                    vec![cfg.head_dim as u64],
                    gen(500 + i as u64, cfg.head_dim, 0.05, 1.0),
                ));
                entries.push((
                    format!("blk.{i}.attn_k_norm.weight"),
                    vec![cfg.head_dim as u64],
                    gen(600 + i as u64, cfg.head_dim, 0.05, 1.0),
                ));
                add_mat(
                    &mut entries,
                    format!("blk.{i}.attn_output.weight"),
                    cfg.dim,
                    attn_heads_dim,
                    &mut seed,
                );
            }
        }

        if cfg.n_layers_all > cfg.n_layers {
            let il = cfg.n_layers;
            for (suffix, seed) in [
                ("attn_norm.weight", 1000),
                ("post_attention_norm.weight", 1001),
                ("nextn.enorm.weight", 1002),
                ("nextn.hnorm.weight", 1003),
                ("nextn.shared_head_norm.weight", 1004),
            ] {
                entries.push((
                    format!("blk.{il}.{suffix}"),
                    vec![cfg.dim as u64],
                    gen(seed, cfg.dim, 0.05, 1.0),
                ));
            }
            for (suffix, seed) in [("attn_q_norm.weight", 1005), ("attn_k_norm.weight", 1006)] {
                entries.push((
                    format!("blk.{il}.{suffix}"),
                    vec![cfg.head_dim as u64],
                    gen(seed, cfg.head_dim, 0.05, 1.0),
                ));
            }
            add_mat(
                &mut entries,
                format!("blk.{il}.nextn.eh_proj.weight"),
                cfg.dim,
                2 * cfg.dim,
                &mut seed,
            );
            add_mat(
                &mut entries,
                format!("blk.{il}.attn_q.weight"),
                attn_heads_dim * 2,
                cfg.dim,
                &mut seed,
            );
            add_mat(
                &mut entries,
                format!("blk.{il}.attn_k.weight"),
                kv_dim,
                cfg.dim,
                &mut seed,
            );
            add_mat(
                &mut entries,
                format!("blk.{il}.attn_v.weight"),
                kv_dim,
                cfg.dim,
                &mut seed,
            );
            add_mat(
                &mut entries,
                format!("blk.{il}.attn_output.weight"),
                cfg.dim,
                attn_heads_dim,
                &mut seed,
            );
            add_mat(
                &mut entries,
                format!("blk.{il}.ffn_gate.weight"),
                cfg.hidden_dim,
                cfg.dim,
                &mut seed,
            );
            add_mat(
                &mut entries,
                format!("blk.{il}.ffn_up.weight"),
                cfg.hidden_dim,
                cfg.dim,
                &mut seed,
            );
            add_mat(
                &mut entries,
                format!("blk.{il}.ffn_down.weight"),
                cfg.dim,
                cfg.hidden_dim,
                &mut seed,
            );
        }

        if mtp_fixture {
            // Deterministic MTP fixture: zero trunk layer transforms preserve
            // the one-hot token embedding, so the target repeats the last
            // input token. The MTP head's eh_proj maps even token c -> c
            // (draft matches target) and odd token c -> (c+1)%VOCAB (first
            // draft mismatches), exercising accepted and rejected drafts
            // deterministically.
            let set =
                |entries: &mut Vec<(String, Vec<u64>, Vec<f32>)>, name: &str, data: Vec<f32>| {
                    let e = entries
                        .iter_mut()
                        .find(|(n, _, _)| n == name)
                        .unwrap_or_else(|| panic!("missing fixture tensor {name}"));
                    e.2 = data;
                };
            let mut emb = vec![0f32; cfg.vocab_size * cfg.dim];
            for t in 0..cfg.vocab_size {
                emb[t * cfg.dim + t] = 1.0;
            }
            set(&mut entries, "token_embd.weight", emb);
            set(&mut entries, "output_norm.weight", vec![1.0f32; cfg.dim]);
            let names: Vec<String> = entries.iter().map(|(n, _, _)| n.clone()).collect();
            for name in names {
                if let Some(rest) = name.strip_prefix("blk.") {
                    let Some((layers_str, suffix)) = rest.split_once('.') else {
                        continue;
                    };
                    let Ok(layer_idx) = layers_str.parse::<usize>() else {
                        continue;
                    };
                    if layer_idx < cfg.n_layers {
                        // Trunk matrices zero; norms stay positive generated.
                        if let Some(e) = entries.iter_mut().find(|(n, _, _)| *n == name) {
                            if e.1.len() == 2 {
                                e.2.fill(0.0);
                            }
                        }
                    } else {
                        // MTP block: attention/FFN zero, eh_proj custom,
                        // every norm weight one.
                        if let Some(e) = entries.iter_mut().find(|(n, _, _)| *n == name) {
                            if e.1.len() == 1 {
                                e.2.fill(1.0);
                            } else if suffix == "nextn.eh_proj.weight" {
                                let rows = cfg.dim;
                                let cols = 2 * cfg.dim;
                                let mut w = vec![0f32; rows * cols];
                                for c in 0..cfg.vocab_size {
                                    let target = if c % 2 == 0 {
                                        c
                                    } else {
                                        (c + 1) % cfg.vocab_size
                                    };
                                    w[target * cols + c] = 1.0;
                                }
                                e.2 = w;
                            } else {
                                e.2.fill(0.0);
                            }
                        }
                    }
                }
            }
        }

        let mut kv = Vec::new();
        kv_str(&mut kv, "general.architecture", "qwen35");
        kv_u32(&mut kv, "qwen35.block_count", cfg.n_layers_all as u32);
        kv_u32(&mut kv, "qwen35.context_length", cfg.max_seq_len as u32);
        kv_u32(&mut kv, "qwen35.embedding_length", cfg.dim as u32);
        kv_u32(&mut kv, "qwen35.feed_forward_length", cfg.hidden_dim as u32);
        kv_u32(&mut kv, "qwen35.attention.head_count", cfg.n_heads as u32);
        kv_u32(
            &mut kv,
            "qwen35.attention.head_count_kv",
            cfg.n_kv_heads as u32,
        );
        kv_u32(&mut kv, "qwen35.attention.key_length", cfg.head_dim as u32);
        kv_u32(
            &mut kv,
            "qwen35.attention.value_length",
            cfg.head_dim as u32,
        );
        kv_u32(
            &mut kv,
            "qwen35.nextn_predict_layers",
            (cfg.n_layers_all - cfg.n_layers) as u32,
        );
        kv_u32(&mut kv, "qwen35.rope.dimension_count", cfg.rope_dims as u32);
        kv_u32(
            &mut kv,
            "qwen35.ssm.conv_kernel",
            cfg.ssm.conv_kernel as u32,
        );
        kv_u32(&mut kv, "qwen35.ssm.state_size", cfg.ssm.state_size as u32);
        kv_u32(&mut kv, "qwen35.ssm.group_count", cfg.ssm.groups as u32);
        kv_u32(&mut kv, "qwen35.ssm.time_step_rank", cfg.ssm.v_heads as u32);
        kv_u32(&mut kv, "qwen35.ssm.inner_size", cfg.ssm.inner as u32);
        kv_f32(
            &mut kv,
            "qwen35.attention.layer_norm_rms_epsilon",
            cfg.rms_eps,
        );
        kv_f32(&mut kv, "qwen35.rope.freq_base", cfg.rope_theta);
        push_str(&mut kv, "qwen35.rope.dimension_sections");
        kv.extend_from_slice(&9u32.to_le_bytes());
        kv.extend_from_slice(&5u32.to_le_bytes());
        kv.extend_from_slice(&4u64.to_le_bytes());
        for &s in &cfg.rope_sections {
            kv.extend_from_slice(&(s as i32).to_le_bytes());
        }
        push_str(&mut kv, "qwen35.attention.recurrent_layers");
        kv.extend_from_slice(&9u32.to_le_bytes());
        kv.extend_from_slice(&7u32.to_le_bytes());
        kv.extend_from_slice(&(cfg.n_layers_all as u64).to_le_bytes());
        for i in 0..cfg.n_layers_all {
            kv.push(u8::from(cfg.recurrent[i]));
        }
        let tokens: Vec<String> = (0..cfg.vocab_size).map(|i| format!("t{i}")).collect();
        kv_str_array(&mut kv, "tokenizer.ggml.tokens", &tokens);
        let kv_count = 21u64;

        edit(&mut entries);
        let encoded: Vec<(u32, Vec<u8>)> = entries
            .iter()
            .map(|(name, dims, data)| {
                let projection = dims.len() == 2
                    && ["attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha"]
                        .iter()
                        .any(|kind| name.contains(kind));
                if !(q8 && projection) {
                    let raw = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                    return (0u32, raw);
                }
                let mut raw = Vec::new();
                for block in data.chunks_exact(32) {
                    raw.extend_from_slice(&0x1400u16.to_le_bytes());
                    raw.extend(
                        block
                            .iter()
                            .map(|v| (v * 1024.0).clamp(-127.0, 127.0) as i8 as u8),
                    );
                }
                (8u32, raw)
            })
            .collect();

        let mut offsets = Vec::new();
        let mut off = 0u64;
        for (_, raw) in &encoded {
            offsets.push(off);
            let bytes = raw.len() as u64;
            off = (off + bytes).div_ceil(32) * 32;
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        out.extend_from_slice(&kv_count.to_le_bytes());
        out.extend_from_slice(&kv);
        for (((name, dims, _), (ty, _)), offset) in entries.iter().zip(&encoded).zip(&offsets) {
            push_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
        }
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        let data_start = out.len();
        for ((_, raw), offset) in encoded.iter().zip(offsets.iter()) {
            let want = data_start + *offset as usize;
            if out.len() < want {
                out.resize(want, 0);
            }
            out.extend_from_slice(raw);
        }
        out
    }

    #[test]
    fn synthetic_graph_op_counters_match_logical_model() {
        let cfg = synthetic_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load_qwen35_with_config(&g, cfg).unwrap();
        let mut session = Session::new(
            &model,
            SessionOptions {
                kv_type: crate::KvType::F32,
                context_len: MAX_SEQ,
                max_bytes: u64::MAX,
            },
        )
        .unwrap();
        let backend = Scalar;
        let pool = InlinePool;
        let mut hook = NoHook;
        let prompt = [1u32, 2, 5];
        session
            .prefill(&prompt, &backend, &pool, &mut hook)
            .unwrap();
        let prefill = session.op_counters();
        // 1 recurrent layer (6 matmuls) + 1 attention layer (7) + output (1).
        assert_eq!(prefill.matmul, 14);
        assert_eq!(prefill.quantize_row_q8_0, 0, "F32 weights need no q8");
        // (4 recurrent + 5 attention) norms per token + 1 output norm.
        assert_eq!(prefill.rmsnorm, 9 * 3 + 1);
        assert_eq!(prefill.attention_head, 2 * 3);
        assert_eq!(prefill.axpy, 4 * 3);
        assert_eq!(prefill.silu_mul, 2 * 3);
        assert_eq!(prefill.delta_net_step, 2 * 3);
        assert_eq!(prefill.embedding, 3);
        assert_eq!(prefill.rope, 3);
        assert_eq!(prefill.kv_store, 3);
        assert_eq!(prefill.conv_silu, 3);
        assert_eq!(prefill.l2_norm, 4 * 3);
        assert_eq!(prefill.gated_silu, 2 * 3);
        assert_eq!(prefill.sigmoid_mul, 2 * 3);
        assert_eq!(prefill.total(), 72 + 36);
        assert_eq!(session.fallback_counts().total(), 0);
        let sched = session.schedule_stats();
        assert!(sched.executed_nodes > 0);
        assert_eq!(sched.fallback_nodes, 0);
        assert_eq!(sched.placed_nodes, sched.executed_nodes);

        session.reset_op_counters();
        session.reset_scheduler_counters();
        session.decode(3, &backend, &pool, &mut hook).unwrap();
        let decode = session.op_counters();
        assert_eq!(decode.matmul, 14);
        assert_eq!(decode.quantize_row_q8_0, 0);
        assert_eq!(decode.rmsnorm, 9 + 1);
        assert_eq!(decode.attention_head, 2);
        assert_eq!(decode.axpy, 4);
        assert_eq!(decode.silu_mul, 2);
        assert_eq!(decode.delta_net_step, 2);
        assert_eq!(decode.embedding, 1);
        assert_eq!(decode.rope, 1);
        assert_eq!(decode.kv_store, 1);
        assert_eq!(decode.conv_silu, 1);
        assert_eq!(decode.l2_norm, 4);
        assert_eq!(decode.gated_silu, 2);
        assert_eq!(decode.sigmoid_mul, 2);
        assert_eq!(decode.total(), 34 + 12);
        assert_eq!(session.fallback_counts().total(), 0);
        let sched = session.schedule_stats();
        assert!(sched.executed_nodes > 0);
        assert_eq!(sched.fallback_nodes, 0);
        assert_eq!(sched.placed_nodes, sched.executed_nodes);
    }

    #[test]
    fn qwen35_real_model_graph_counters_match_logical_model() {
        use std::path::PathBuf;
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let Some(path) = [
            root.join("models/qwen3.5-0.8b-q4_0.gguf"),
            root.join("tools/models/.cache/models/qwen3.5-0.8b-q4_0.gguf"),
        ]
        .into_iter()
        .find(|p| p.exists()) else {
            return;
        };
        let bytes = std::fs::read(&path).unwrap();
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        let mut session = Session::new(
            &model,
            SessionOptions {
                kv_type: crate::KvType::F32,
                context_len: 32,
                max_bytes: u64::MAX,
            },
        )
        .unwrap();
        #[cfg(target_arch = "aarch64")]
        let backend = backend_aarch64::Aarch64::new(platform_api::CpuFeatures {
            neon: true,
            fp16: true,
            dotprod: true,
            i8mm: false,
            sve: false,
        });
        #[cfg(not(target_arch = "aarch64"))]
        let backend = Scalar;
        let pool = InlinePool;
        let mut hook = NoHook;
        session
            .prefill(&[1, 2, 3, 4], &backend, &pool, &mut hook)
            .unwrap();
        let prefill = session.op_counters();
        // Existing E1 kinds keep their pre-graph counts for a 4-token chunk.
        assert_eq!(prefill.matmul, 151);
        assert_eq!(prefill.quantize_row_q8_0, 96 * 4 + 1);
        assert_eq!(prefill.rmsnorm, 396 * 4 + 1);
        assert_eq!(prefill.attention_head, 48 * 4);
        assert_eq!(prefill.delta_net_step, 288 * 4);
        assert_eq!(prefill.axpy, 48 * 4);
        assert_eq!(prefill.silu_mul, 24 * 4);
        // Newly counted direct op kinds (documented in execution-graph.md).
        assert_eq!(prefill.embedding, 4);
        assert_eq!(prefill.rope, 6 * 4);
        assert_eq!(prefill.kv_store, 6 * 4);
        assert_eq!(prefill.conv_silu, 18 * 4);
        assert_eq!(prefill.l2_norm, 18 * 4 * 32);
        assert_eq!(prefill.gated_silu, 18 * 4 * 16);
        assert_eq!(prefill.sigmoid_mul, 6 * 4 * 8);
        assert_eq!(prefill.total(), 3753 + 3772);
        assert_eq!(session.fallback_counts().total(), 0);

        session.reset_op_counters();
        session.decode(5, &backend, &pool, &mut hook).unwrap();
        let decode = session.op_counters();
        assert_eq!(decode.matmul, 151);
        assert_eq!(decode.quantize_row_q8_0, 97);
        assert_eq!(decode.rmsnorm, 397);
        assert_eq!(decode.attention_head, 48);
        assert_eq!(decode.delta_net_step, 288);
        assert_eq!(decode.axpy, 48);
        assert_eq!(decode.silu_mul, 24);
        assert_eq!(decode.embedding, 1);
        assert_eq!(decode.rope, 6);
        assert_eq!(decode.kv_store, 6);
        assert_eq!(decode.conv_silu, 18);
        assert_eq!(decode.l2_norm, 576);
        assert_eq!(decode.gated_silu, 288);
        assert_eq!(decode.sigmoid_mul, 48);
        assert_eq!(decode.total(), 1053 + 943);
        assert_eq!(session.fallback_counts().total(), 0);
    }

    #[test]
    fn synthetic_f16_kv_halves_attention_state_and_runs() {
        let cfg = synthetic_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load_qwen35_with_config(&g, cfg).unwrap();
        let plain = SessionOptions {
            context_len: 8,
            max_bytes: u64::MAX,
            kv_type: crate::KvType::F32,
        };
        let half = SessionOptions {
            context_len: 8,
            max_bytes: u64::MAX,
            kv_type: crate::KvType::F16,
        };
        let plan32 = crate::Session::plan(&model, &plain).unwrap();
        let plan16 = crate::Session::plan(&model, &half).unwrap();
        assert_eq!(plan16.kv_cache_bytes() * 2, plan32.kv_cache_bytes());
        assert_eq!(
            plan16.recurrent_state_bytes(),
            plan32.recurrent_state_bytes()
        );
        assert_eq!(plan16.conv_history_bytes(), plan32.conv_history_bytes());
        assert_eq!(plan16.scratch_bytes(), plan32.scratch_bytes());

        let backend = Scalar;
        let pool = InlinePool;
        let mut s32 = crate::Session::new(&model, plain).unwrap();
        let mut s16 = crate::Session::new(&model, half).unwrap();
        assert_eq!(
            s16.memory().kv_cache_bytes,
            plan16.state_bytes(),
            "F16 session memory matches plan"
        );
        assert_eq!(
            s32.memory().kv_cache_bytes,
            plan32.state_bytes(),
            "F32 session memory matches plan"
        );
        s32.prefill(&[1, 2, 5], &backend, &pool, &mut NoHook)
            .unwrap();
        s16.prefill(&[1, 2, 5], &backend, &pool, &mut NoHook)
            .unwrap();
        assert!(s16.logits().iter().all(|v| v.is_finite()));
        let max_diff = s32
            .logits()
            .iter()
            .zip(s16.logits())
            .fold(0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(max_diff.is_finite());
        s16.decode(3, &backend, &pool, &mut NoHook).unwrap();
        assert_eq!(s16.position(), 4);
        // The synthetic Qwen3.5 has head_dim 8 (not a multiple of 32), so
        // Q8_0 KV must be refused with InvalidConfig("head_dim").
        let q8 = Session::new(
            &model,
            SessionOptions {
                context_len: 8,
                max_bytes: u64::MAX,
                kv_type: crate::KvType::Q8_0,
            },
        )
        .unwrap_err();
        assert_eq!(
            q8,
            InferenceError::Model(GgufError::InvalidConfig("head_dim"))
        );
    }

    #[test]
    fn synthetic_mtp_session_plan_matches_memory() {
        let cfg = synthetic_mtp_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        assert!(model.mtp_weights().is_some());
        let opts = SessionOptions {
            kv_type: crate::KvType::F32,
            context_len: 8,
            max_bytes: u64::MAX,
        };
        let plan = crate::Session::plan(&model, &opts).unwrap();
        assert_eq!(plan.buffers().len(), 63);
        let session = Session::new(&model, opts).unwrap();
        let mem = session.memory();
        assert_eq!(plan.state_bytes(), mem.kv_cache_bytes);
        assert_eq!(plan.scratch_bytes(), mem.scratch_bytes);
        assert_eq!(
            plan.total_bytes(),
            mem.kv_cache_bytes.saturating_add(mem.scratch_bytes)
        );
        let mut ledger = [0u64; crate::memory::LEDGER_LEN];
        crate::memory::fill_session_memory(&session, &mut ledger);
        assert_eq!(ledger[crate::memory::SCRATCH], plan.scratch_bytes());
    }

    #[test]
    fn synthetic_session_plan_matches_session_memory() {
        let cfg = synthetic_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load_qwen35_with_config(&g, cfg).unwrap();
        let opts = SessionOptions {
            kv_type: crate::KvType::F32,
            context_len: 8,
            max_bytes: u64::MAX,
        };
        let plan = crate::Session::plan(&model, &opts).unwrap();
        assert_eq!(plan.buffers().len(), 63);
        let mut kv = 0u64;
        let mut recurrent = 0u64;
        let mut conv = 0u64;
        let mut scratch = 0u64;
        let mut total = 0u64;
        for b in plan.buffers() {
            total = total.checked_add(b.bytes).unwrap();
            match b.class {
                crate::SessionBufferClass::KvCache => kv += b.bytes,
                crate::SessionBufferClass::RecurrentState => recurrent += b.bytes,
                crate::SessionBufferClass::ConvHistory => conv += b.bytes,
                crate::SessionBufferClass::Scratch => scratch += b.bytes,
            }
        }
        assert_eq!(kv, plan.kv_cache_bytes());
        assert_eq!(recurrent, plan.recurrent_state_bytes());
        assert_eq!(conv, plan.conv_history_bytes());
        assert_eq!(scratch, plan.scratch_bytes());
        assert_eq!(total, plan.total_bytes());
        assert!(kv > 0);
        assert!(recurrent > 0);
        assert!(conv > 0);

        let session = Session::new(&model, opts).unwrap();
        let mem = session.memory();
        assert_eq!(plan.state_bytes(), mem.kv_cache_bytes);
        assert_eq!(plan.scratch_bytes(), mem.scratch_bytes);
        assert_eq!(
            plan.total_bytes(),
            mem.kv_cache_bytes.saturating_add(mem.scratch_bytes)
        );
        let mut ledger = [0u64; crate::memory::LEDGER_LEN];
        crate::memory::fill_session_memory(&session, &mut ledger);
        assert_eq!(ledger[crate::memory::KV_CACHE], plan.kv_cache_bytes());
        assert_eq!(
            ledger[crate::memory::RECURRENT_STATE],
            plan.recurrent_state_bytes()
        );
        assert_eq!(
            ledger[crate::memory::CONV_HISTORY],
            plan.conv_history_bytes()
        );
        assert_eq!(ledger[crate::memory::SCRATCH], plan.scratch_bytes());
    }

    #[test]
    fn synthetic_model_loads_and_runs() {
        let cfg = synthetic_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load_qwen35_with_config(&g, cfg).unwrap();
        assert!(model.weight_bytes() > 95);
        assert!(model.mtp_weights().is_none());
        // The complete synthetic fixture also parses through the frozen
        // Qwen35Config::from_gguf + public Model::load path.
        let parsed_cfg = Qwen35Config::from_gguf(&g).unwrap();
        assert_eq!(parsed_cfg, cfg);
        let public_model = Model::load(&g).unwrap();
        assert_eq!(public_model.weight_bytes(), model.weight_bytes());
        let mut session = Session::new(
            &model,
            SessionOptions {
                kv_type: crate::KvType::F32,
                context_len: 8,
                max_bytes: u64::MAX,
            },
        )
        .unwrap();
        assert_eq!(session.context_len(), 8);
        assert_eq!(session.vocab_size(), VOCAB);
        assert!(session.memory().kv_cache_bytes > 0);
        assert!(session.memory().scratch_bytes > 0);

        let backend = Scalar;
        let pool = InlinePool;
        let mut hook = NoHook;
        session
            .prefill(&[1, 2], &backend, &pool, &mut hook)
            .unwrap();
        assert_eq!(session.position(), 2);
        assert_eq!(session.logits().len(), VOCAB);
        assert!(session.logits().iter().all(|v| v.is_finite()));
        session.decode(3, &backend, &pool, &mut hook).unwrap();
        assert_eq!(session.position(), 3);
        assert!(!session.truncate(1));
        assert_eq!(session.position(), 3);
        session.reset();
        assert_eq!(session.position(), 0);
        let mut fresh = Session::new(
            &model,
            SessionOptions {
                kv_type: crate::KvType::F32,
                context_len: 8,
                max_bytes: u64::MAX,
            },
        )
        .unwrap();
        fresh.prefill(&[1], &backend, &pool, &mut hook).unwrap();
        assert!(fresh.logits().iter().all(|v| v.is_finite()));
        let first_logits = fresh.logits().to_vec();
        // reset() must clear recurrent + conv state so a fresh token sequence
        // is bit-identical to a brand-new session.
        fresh.reset();
        fresh.prefill(&[1], &backend, &pool, &mut hook).unwrap();
        assert_eq!(fresh.logits(), first_logits.as_slice());

        let err = Session::new(
            &model,
            SessionOptions {
                kv_type: crate::KvType::F32,
                context_len: 8,
                max_bytes: 1,
            },
        )
        .unwrap_err();
        assert!(matches!(err, InferenceError::OutOfMemoryBudget { .. }));
    }

    #[test]
    fn qwen35_verify_batch_matches_sequential_decode_and_rows() {
        let cfg = synthetic_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        let inline = InlinePool;
        let threaded = ThreadedPool { workers: 4 };
        let pools: [&dyn platform_api::WorkerPool; 2] = [&inline, &threaded];
        let prompt = [1u32, 2];
        let tokens = [3u32, 4, 5, 6];
        let dim = model.config.dim;
        let n = tokens.len();
        for pool in pools {
            let mut vb = qwen_session(&model, MAX_SEQ);
            vb.prefill(&prompt, &Scalar, pool, &mut NoHook).unwrap();
            let mut h = vec![0f32; n * dim];
            let mut argmax = vec![0u32; n];
            vb.verify_batch(&tokens, &Scalar, pool, &mut NoHook, &mut h, &mut argmax)
                .unwrap();
            assert_eq!(vb.position(), prompt.len() + n);

            // Plain step-by-step greedy decode of the same tokens.
            let mut seq = qwen_session(&model, MAX_SEQ);
            seq.prefill(&prompt, &Scalar, pool, &mut NoHook).unwrap();
            let mut expect = Vec::with_capacity(n);
            for &t in &tokens {
                seq.decode(t, &Scalar, pool, &mut NoHook).unwrap();
                expect.push(greedy_token(seq.logits()));
            }
            assert_eq!(argmax, expect, "verify per-row argmax vs sequential decode");
            assert_eq!(seq.position(), vb.position());
            for (i, (a, b)) in seq.logits().iter().zip(vb.logits()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "final logit[{i}]");
            }

            // One-token verify calls from the same prefix must reproduce every
            // h_nextn row, argmax and final logits bit-for-bit.
            let mut single = qwen_session(&model, MAX_SEQ);
            single.prefill(&prompt, &Scalar, pool, &mut NoHook).unwrap();
            for (i, &t) in tokens.iter().enumerate() {
                let mut h1 = vec![0f32; dim];
                let mut a1 = [0u32; 1];
                single
                    .verify_batch(&[t], &Scalar, pool, &mut NoHook, &mut h1, &mut a1)
                    .unwrap();
                for d in 0..dim {
                    assert_eq!(
                        h[i * dim + d].to_bits(),
                        h1[d].to_bits(),
                        "h_nextn row {i} dim {d}"
                    );
                }
                assert_eq!(a1[0], argmax[i]);
            }
            for (i, (a, b)) in single.logits().iter().zip(vb.logits()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "single-verify logit[{i}]");
            }
        }
    }

    #[test]
    fn speculative_snapshot_restore_replay_matches_fresh() {
        use crate::checkpoint::{CheckpointAdmission, SpeculativeSnapshot};
        let cfg = synthetic_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        let plan = SpeculativeSnapshot::plan(&model);
        assert!(plan.is_needed());
        assert!(
            SpeculativeSnapshot::try_alloc(plan, Some(plan.total_bytes() - 1), None)
                .0
                .is_none()
        );
        assert!(matches!(
            SpeculativeSnapshot::try_alloc(plan, None, Some(plan.total_bytes() - 1)),
            (
                None,
                CheckpointAdmission::Refused { requested_bytes }
            ) if requested_bytes == plan.total_bytes()
        ));
        let full = crate::mtp::MtpPlan::compute_with_snapshot(&cfg, MAX_SEQ, plan).unwrap();
        assert_eq!(full.recurrent_state_bytes(), plan.recurrent_bytes);
        assert_eq!(full.conv_history_bytes(), plan.conv_bytes);
        assert_eq!(
            full.total_bytes(),
            crate::mtp::MtpPlan::compute(&cfg, MAX_SEQ)
                .unwrap()
                .total_bytes()
                + plan.total_bytes()
        );
        assert!(full
            .buffers()
            .iter()
            .any(|b| b.class == SessionBufferClass::RecurrentState));
        assert!(full
            .buffers()
            .iter()
            .any(|b| b.class == SessionBufferClass::ConvHistory));

        let inline = InlinePool;
        let threaded = ThreadedPool { workers: 4 };
        let pools: [&dyn platform_api::WorkerPool; 2] = [&inline, &threaded];
        let prefix = [1u32, 2, 3, 4];
        let k_tokens = [5u32, 6, 7, 0];
        let j = 2usize;
        let probe = 3u32;
        for pool in pools {
            let mut work = qwen_session(&model, MAX_SEQ);
            work.prefill(&prefix, &Scalar, pool, &mut NoHook).unwrap();
            let p = work.position();
            let (snap, admission) = SpeculativeSnapshot::try_alloc(
                plan,
                Some(plan.total_bytes()),
                Some(plan.total_bytes()),
            );
            assert!(matches!(admission, CheckpointAdmission::Admitted { .. }));
            let mut snap = snap.unwrap();
            assert_eq!(snap.memory_bytes(), (plan.recurrent_bytes, plan.conv_bytes));
            assert!(snap.capture(&work));
            assert_eq!(snap.boundary(), p);
            assert!(snap.is_captured());

            // Run k verification tokens, then restore and replay j < k tokens.
            let n = k_tokens.len();
            let mut h = vec![0f32; n * model.config.dim];
            let mut argmax = vec![0u32; n];
            work.verify_batch(&k_tokens, &Scalar, pool, &mut NoHook, &mut h, &mut argmax)
                .unwrap();
            assert_eq!(work.position(), p + n);
            assert!(snap.restore(&mut work));
            assert_eq!(work.position(), p);
            for &t in &k_tokens[..j] {
                work.decode(t, &Scalar, pool, &mut NoHook).unwrap();
            }

            let mut fresh = qwen_session(&model, MAX_SEQ);
            fresh.prefill(&prefix, &Scalar, pool, &mut NoHook).unwrap();
            for &t in &k_tokens[..j] {
                fresh.decode(t, &Scalar, pool, &mut NoHook).unwrap();
            }
            assert_eq!(work.position(), fresh.position());
            for (i, (a, b)) in work.logits().iter().zip(fresh.logits()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "replayed logit[{i}]");
            }
            // A following probe token also matches bit-for-bit, proving the
            // restored recurrent/conv state and overwritten KV slots agree.
            work.decode(probe, &Scalar, pool, &mut NoHook).unwrap();
            fresh.decode(probe, &Scalar, pool, &mut NoHook).unwrap();
            for (i, (a, b)) in work.logits().iter().zip(fresh.logits()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "probe logit[{i}]");
            }
        }
    }

    /// Real-model verification-batch check (skipped when the model is absent;
    /// run with `--release -- --ignored --nocapture`): a target verify batch
    /// over four tokens yields the same per-row greedy argmax and final logits
    /// as decoding those tokens one by one.
    #[test]
    #[ignore = "needs models/qwen3.5-0.8b-q4_0.gguf; run --release -- --ignored --nocapture"]
    fn qwen35_real_model_verify_batch_matches_sequential_decode() {
        use std::path::PathBuf;
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let Some(path) = [
            root.join("models/qwen3.5-0.8b-q4_0.gguf"),
            root.join("tools/models/.cache/models/qwen3.5-0.8b-q4_0.gguf"),
        ]
        .into_iter()
        .find(|p| p.exists()) else {
            std::println!("skip: qwen3.5-0.8b-q4_0.gguf not found");
            return;
        };
        let bytes = std::fs::read(&path).unwrap();
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        assert!(model.is_qwen35());
        assert!(model.mtp_weights().is_some());
        let backend = Scalar;
        let pool = ThreadedPool { workers: 4 };
        let prompt = [1u32, 2];
        let tokens = [3u32, 4, 5, 6];
        let dim = model.config.dim;
        let n = tokens.len();
        let mut vb = qwen_session(&model, 16);
        vb.prefill(&prompt, &backend, &pool, &mut NoHook).unwrap();
        let mut h = vec![0f32; n * dim];
        let mut argmax = vec![0u32; n];
        vb.verify_batch(&tokens, &backend, &pool, &mut NoHook, &mut h, &mut argmax)
            .unwrap();
        assert!(h.iter().all(|v| v.is_finite()));
        assert_eq!(vb.position(), prompt.len() + n);

        let mut seq = qwen_session(&model, 16);
        seq.prefill(&prompt, &backend, &pool, &mut NoHook).unwrap();
        let mut expect = Vec::with_capacity(n);
        for &t in &tokens {
            seq.decode(t, &backend, &pool, &mut NoHook).unwrap();
            expect.push(greedy_token(seq.logits()));
        }
        assert_eq!(
            argmax, expect,
            "real-model verify argmax vs sequential decode"
        );
        for (i, (a, b)) in seq.logits().iter().zip(vb.logits()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "real-model verify logit[{i}]");
        }
        std::println!(
            "qwen35 verify batch: tokens={n} argmax={:?} final_logits_bit_identical=true mtp_loaded=true",
            argmax
        );
    }

    /// Q19-R-04: a hook cancelling after a recurrent layer must not leave
    /// half-advanced DeltaNet state behind a retry. The session resets, and
    /// re-running the prompt matches an uninterrupted fresh session.
    #[test]
    fn cancel_after_recurrent_layer_resets_session() {
        struct CancelAt(usize);
        impl crate::StepHook for CancelAt {
            fn between_layers(&mut self, layer: usize) -> bool {
                layer < self.0
            }
        }
        let cfg = synthetic_config();
        assert!(cfg.recurrent[0] && !cfg.recurrent[1]);
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load_qwen35_with_config(&g, cfg).unwrap();
        let opts = SessionOptions {
            kv_type: crate::KvType::F32,
            context_len: 8,
            max_bytes: u64::MAX,
        };
        let backend = Scalar;
        let pool = InlinePool;
        let mut fresh = Session::new(&model, opts).unwrap();
        fresh
            .prefill(&[1, 2], &backend, &pool, &mut NoHook)
            .unwrap();
        fresh.decode(3, &backend, &pool, &mut NoHook).unwrap();
        let want = fresh.logits().to_vec();

        let mut s = Session::new(&model, opts).unwrap();
        s.prefill(&[5], &backend, &pool, &mut NoHook).unwrap();
        let err = s
            .prefill(&[1, 2], &backend, &pool, &mut CancelAt(1))
            .unwrap_err();
        assert!(matches!(err, InferenceError::Cancelled));
        assert_eq!(s.position(), 0, "cancelled qwen35 prefill resets");
        s.prefill(&[1, 2], &backend, &pool, &mut NoHook).unwrap();
        let err = s.decode(3, &backend, &pool, &mut CancelAt(1)).unwrap_err();
        assert!(matches!(err, InferenceError::Cancelled));
        assert_eq!(s.position(), 0, "cancelled qwen35 decode resets");
        s.prefill(&[1, 2], &backend, &pool, &mut NoHook).unwrap();
        s.decode(3, &backend, &pool, &mut NoHook).unwrap();
        assert_eq!(s.logits(), want.as_slice());
    }

    #[test]
    fn discarded_turn_recovers_committed_boundary_and_refused_checkpoint_resets() {
        // Phase 20 D2 (contract 9, decision 3): Qwen3.5 conversations enable
        // the turn-boundary checkpoint by default, so discarding an in-progress
        // turn restores the committed state instead of resetting. When
        // admission is refused, the reset fallback is kept and reported.
        use crate::checkpoint::CheckpointAdmission;
        use crate::conversation::{Conversation, Recovery};
        use crate::{Sampler, SamplerConfig};
        let cfg = synthetic_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        let opts = SessionOptions {
            kv_type: crate::KvType::F32,
            context_len: 8,
            max_bytes: u64::MAX,
        };
        let backend = Scalar;
        let pool = InlinePool;
        let sampler = || Sampler::new(SamplerConfig::GREEDY, VOCAB);
        let mut conv = Conversation::new(
            Session::new(&model, opts).unwrap(),
            &backend,
            &pool,
            sampler(),
            None,
        );
        // Default enablement for Qwen3.5: one snapshot admitted.
        assert!(conv.has_checkpoint());
        let plan = crate::checkpoint::plan(&model);
        assert_eq!(
            conv.checkpoint_memory_bytes(),
            (plan.recurrent_bytes, plan.conv_bytes)
        );
        // Turn 1 committed.
        conv.begin_user_turn(&[1, 2]).unwrap();
        while conv.has_pending_prefill() {
            conv.prefill_step(8).unwrap();
        }
        conv.finish_turn().unwrap();
        let committed = conv.position();
        assert!(committed >= 2);
        assert_eq!(conv.take_recovery(), None);
        assert!(!conv.take_history_dropped());
        // Turn 2 prefilled, then discarded: checkpoint restores boundary.
        conv.begin_user_turn(&[3]).unwrap();
        while conv.has_pending_prefill() {
            conv.prefill_step(8).unwrap();
        }
        assert!(conv.position() > committed);
        conv.discard_turn();
        assert_eq!(conv.take_recovery(), Some(Recovery::Recovered));
        assert_eq!(conv.take_recovery(), None);
        assert!(!conv.take_history_dropped());
        assert_eq!(conv.position(), committed);
        assert_eq!(conv.boundary(), committed);
        // A discard before anything was prefilled keeps the history too.
        conv.begin_user_turn(&[1]).unwrap();
        while conv.has_pending_prefill() {
            conv.prefill_step(8).unwrap();
        }
        conv.finish_turn().unwrap();
        let kept = conv.position();
        conv.begin_user_turn(&[2]).unwrap();
        conv.discard_turn();
        assert_eq!(conv.take_recovery(), Some(Recovery::Recovered));
        assert!(!conv.take_history_dropped());
        assert_eq!(conv.position(), kept);

        // Refusal path (budget 0): no checkpoint, old reset behaviour, and
        // the recovery outcome says Reset with history_dropped set.
        let mut refused = Conversation::new(
            Session::new(&model, opts).unwrap(),
            &backend,
            &pool,
            sampler(),
            None,
        );
        assert_eq!(
            refused.enable_checkpoint(Some(0), None),
            CheckpointAdmission::Refused {
                requested_bytes: plan.total_bytes()
            }
        );
        assert!(!refused.has_checkpoint());
        assert_eq!(refused.checkpoint_memory_bytes(), (0, 0));
        refused.begin_user_turn(&[1, 2]).unwrap();
        while refused.has_pending_prefill() {
            refused.prefill_step(8).unwrap();
        }
        refused.finish_turn().unwrap();
        refused.begin_user_turn(&[3]).unwrap();
        while refused.has_pending_prefill() {
            refused.prefill_step(8).unwrap();
        }
        refused.discard_turn();
        // A second discard/discard after an error-path rollback must not mask
        // the Reset outcome.
        refused.discard_turn();
        assert_eq!(refused.take_recovery(), Some(Recovery::Reset));
        assert!(refused.take_history_dropped());
        assert!(!refused.take_history_dropped());
        assert_eq!(refused.position(), 0);
        assert_eq!(refused.boundary(), 0);
    }

    // ------------------------------------------------ 20 D2 conversation recovery

    const QWEN_END: u32 = 7;

    fn qwen_session<'m, 'a>(model: &'m Model<'a>, context_len: usize) -> Session<'m, 'a> {
        Session::new(
            model,
            SessionOptions {
                kv_type: crate::KvType::F32,
                context_len,
                max_bytes: u64::MAX,
            },
        )
        .unwrap()
    }

    /// Real threaded multi-worker pool for tests: `run` dispatches tasks over
    /// scoped OS threads and `run_chunked` gives each worker disjoint
    /// `&mut` chunks, matching the hosted pool's parallel DeltaNet path.
    struct ThreadedPool {
        workers: usize,
    }
    impl WorkerPool for ThreadedPool {
        fn workers(&self) -> usize {
            self.workers
        }
        fn run(&self, n_tasks: usize, f: &(dyn Fn(usize) + Sync)) {
            if n_tasks == 0 {
                return;
            }
            let workers = self.workers.max(1).min(n_tasks);
            if workers <= 1 {
                for i in 0..n_tasks {
                    f(i);
                }
                return;
            }
            let next = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(|| loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= n_tasks {
                            break;
                        }
                        f(i);
                    });
                }
            });
        }
        fn run_chunked(
            &self,
            data: &mut [f32],
            chunk_len: usize,
            f: &(dyn Fn(usize, &mut [f32]) + Sync),
        ) {
            assert!(chunk_len > 0);
            let mut chunks: Vec<(usize, &mut [f32])> =
                data.chunks_exact_mut(chunk_len).enumerate().collect();
            let n = chunks.len();
            let workers = self.workers.max(1).min(n.max(1));
            if workers <= 1 {
                for (i, chunk) in chunks.iter_mut() {
                    f(*i, chunk);
                }
                return;
            }
            let per = n.div_ceil(workers);
            // Scoped threads borrow disjoint `&mut` splits of `chunks` and
            // join before returning.
            std::thread::scope(|s| {
                let mut rest = chunks.as_mut_slice();
                while !rest.is_empty() {
                    let take = per.min(rest.len());
                    let (head, tail) = rest.split_at_mut(take);
                    rest = tail;
                    s.spawn(move || {
                        for (i, chunk) in head.iter_mut() {
                            f(*i, chunk);
                        }
                    });
                }
            });
        }
    }

    fn qwen_conversation<'m, 'a, 'b, 'p>(
        model: &'m Model<'a>,
        context_len: usize,
        backend: &'b dyn compute::Backend,
        pool: &'p dyn platform_api::WorkerPool,
    ) -> crate::conversation::Conversation<'m, 'a, 'b, 'p> {
        let sampler = crate::Sampler::new(crate::SamplerConfig::GREEDY, VOCAB);
        crate::conversation::Conversation::new(
            qwen_session(model, context_len),
            backend,
            pool,
            sampler,
            Some(QWEN_END),
        )
    }

    fn qwen_conversation_from_transcript<'m, 'a, 'b, 'p>(
        model: &'m Model<'a>,
        context_len: usize,
        transcript: &[u32],
        backend: &'b dyn compute::Backend,
        pool: &'p dyn platform_api::WorkerPool,
    ) -> crate::conversation::Conversation<'m, 'a, 'b, 'p> {
        let mut session = qwen_session(model, context_len);
        session
            .prefill(transcript, backend, pool, &mut NoHook)
            .unwrap();
        let sampler = crate::Sampler::new(crate::SamplerConfig::GREEDY, VOCAB);
        crate::conversation::Conversation::new(session, backend, pool, sampler, Some(QWEN_END))
    }

    /// Runs a full turn (prefill chunks of 4, greedy decode `n` tokens,
    /// finish) and returns `(generated, committed_kv_transcript)`.
    fn qwen_run_turn(
        conv: &mut crate::conversation::Conversation<'_, '_, '_, '_>,
        user: &[u32],
        n: usize,
    ) -> (Vec<u32>, Vec<u32>) {
        conv.begin_user_turn(user).unwrap();
        while conv.has_pending_prefill() {
            conv.prefill_step(4).unwrap();
        }
        let mut generated = Vec::new();
        for _ in 0..n {
            generated.push(conv.decode_step().unwrap());
        }
        conv.finish_turn().unwrap();
        let mut transcript = user.to_vec();
        transcript.extend_from_slice(&generated);
        if generated.last() != Some(&QWEN_END) {
            transcript.push(QWEN_END);
        }
        (generated, transcript)
    }

    fn assert_conversations_bit_identical(
        a: &crate::conversation::Conversation<'_, '_, '_, '_>,
        b: &crate::conversation::Conversation<'_, '_, '_, '_>,
    ) {
        assert_eq!(a.position(), b.position());
        assert_eq!(a.boundary(), b.boundary());
        assert_eq!(a.has_pending_prefill(), b.has_pending_prefill());
        if a.has_pending_prefill() {
            // The scores are only worked out at the end of a prompt.
            return;
        }
        assert_eq!(a.session().logits().len(), b.session().logits().len());
        for (i, (x, y)) in a
            .session()
            .logits()
            .iter()
            .zip(b.session().logits())
            .enumerate()
        {
            assert_eq!(x.to_bits(), y.to_bits(), "logit[{i}] differs: {x} vs {y}");
        }
    }

    #[test]
    fn a_resized_session_is_a_fresh_one_of_that_size() {
        let cfg = synthetic_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        for kv_type in [crate::KvType::F32, crate::KvType::F16] {
            let make = |context_len| {
                let opts = SessionOptions {
                    kv_type,
                    context_len,
                    max_bytes: u64::MAX,
                };
                Session::new(&model, opts).unwrap()
            };
            let (mut shrunk, mut fresh) = (make(MAX_SEQ), make(8));
            // Used, then emptied: nothing old may show.
            shrunk
                .prefill(&[4, 5, 6], &Scalar, &InlinePool, &mut NoHook)
                .unwrap();
            assert!(
                shrunk.resize_context(8, u64::MAX).is_err(),
                "it holds tokens"
            );
            assert_eq!(shrunk.context_len(), MAX_SEQ);
            shrunk.reset();
            shrunk.resize_context(8, u64::MAX).unwrap();
            assert_eq!(shrunk.context_len(), 8);
            assert_eq!(
                shrunk.memory().kv_cache_bytes,
                fresh.memory().kv_cache_bytes
            );
            assert_eq!(shrunk.memory().scratch_bytes, fresh.memory().scratch_bytes);
            for session in [&mut shrunk, &mut fresh] {
                session
                    .prefill(&[1, 2], &Scalar, &InlinePool, &mut NoHook)
                    .unwrap();
            }
            for token in [3u32, 4, 5, 6, 7, 1] {
                for session in [&mut shrunk, &mut fresh] {
                    session
                        .decode(token, &Scalar, &InlinePool, &mut NoHook)
                        .unwrap();
                }
                let bits = |s: &Session| s.logits().iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&shrunk), bits(&fresh));
            }
            for session in [&mut shrunk, &mut fresh] {
                assert!(matches!(
                    session.decode(1, &Scalar, &InlinePool, &mut NoHook),
                    Err(InferenceError::ContextExhausted)
                ));
            }
            assert!(make(8).resize_context(0, u64::MAX).is_err());
            assert!(make(8).resize_context(MAX_SEQ + 1, u64::MAX).is_err());
            // Over the budget: nothing changes.
            let mut small = make(8);
            let need = make(MAX_SEQ).memory();
            let need = need.kv_cache_bytes + need.scratch_bytes;
            assert!(small.resize_context(MAX_SEQ, need - 1).is_err());
            assert_eq!(small.context_len(), 8);
            // And larger again, up to its new end.
            small.resize_context(MAX_SEQ, need).unwrap();
            let mut large = make(MAX_SEQ);
            assert_eq!(small.memory().kv_cache_bytes, large.memory().kv_cache_bytes);
            for session in [&mut small, &mut large] {
                session
                    .prefill(&[1, 2, 3], &Scalar, &InlinePool, &mut NoHook)
                    .unwrap();
                for i in 3..MAX_SEQ as u32 {
                    session
                        .decode(1 + i % 6, &Scalar, &InlinePool, &mut NoHook)
                        .unwrap();
                }
            }
            for (x, y) in small.logits().iter().zip(large.logits()) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
    }

    #[test]
    fn a_cache_whose_new_block_is_refused_gets_its_old_size_back() {
        for ty in [crate::KvType::F32, crate::KvType::F16, crate::KvType::Q8_0] {
            let mut kv = KvStorage::alloc(ty, 256).unwrap();
            let bytes = kv.bytes();
            assert!(!kv.resize_empty(1, 1 << 50).unwrap());
            assert_eq!(kv.bytes(), bytes);
            assert!(kv.resize_empty(8, 2).unwrap());
            assert_eq!(kv.bytes() * 4, bytes);
        }
    }

    /// One decoded token at a time on several workers: the recurrence, the
    /// convolution and the FFN's gate give the bits of one worker.
    #[test]
    fn qwen35_single_token_steps_on_workers_give_the_same_bits() {
        let cfg = synthetic_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        let run = |pool: &dyn platform_api::WorkerPool| {
            let mut session = qwen_session(&model, MAX_SEQ);
            session.prefill(&[1], &Scalar, pool, &mut NoHook).unwrap();
            let mut seen = Vec::new();
            for token in [2u32, 3, 4, 5, 6] {
                session.decode(token, &Scalar, pool, &mut NoHook).unwrap();
                seen.extend(session.logits().iter().map(|x| x.to_bits()));
            }
            seen
        };
        let one = run(&InlinePool);
        for workers in [2, 3, 4] {
            assert_eq!(run(&ThreadedPool { workers }), one, "{workers} workers");
        }
    }

    /// Cancel mid-prefill after two committed turns: the next turn is
    /// bit-identical to a fresh conversation that only ever saw the committed
    /// turns, and the discarded user tokens are absent from the state.
    #[test]
    fn qwen35_cancel_mid_prefill_recovers_and_matches_committed_only_fresh() {
        use crate::conversation::{CancelOutcome, Recovery};
        let cfg = synthetic_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        let inline = InlinePool;
        let threaded = ThreadedPool { workers: 4 };
        let pools: [&dyn platform_api::WorkerPool; 2] = [&inline, &threaded];
        for pool in pools {
            // Two committed turns.
            let mut conv = qwen_conversation(&model, MAX_SEQ, &Scalar, pool);
            let mut committed = Vec::new();
            committed.extend_from_slice(&qwen_run_turn(&mut conv, &[1, 2], 2).1);
            committed.extend_from_slice(&qwen_run_turn(&mut conv, &[2, 3], 1).1);
            let committed_len = conv.position();
            assert_eq!(committed_len, committed.len());
            assert_eq!(conv.boundary(), committed_len);
            assert!(conv.take_recovery().is_none());
            assert!(!conv.take_history_dropped());

            // Turn 3 prefilled part-way and cancelled during prefill.
            conv.begin_user_turn(&[3, 4, 5]).unwrap();
            assert_eq!(conv.prefill_step(1).unwrap(), 1);
            assert!(conv.position() > committed_len);
            assert_eq!(conv.cancel(), CancelOutcome::RolledBack);
            assert_eq!(conv.take_recovery(), Some(Recovery::Recovered));
            assert_eq!(conv.take_recovery(), None);
            assert!(!conv.take_history_dropped());
            assert_eq!(conv.position(), committed_len);
            assert_eq!(conv.boundary(), committed_len);
            assert!(!conv.in_turn());

            // Next turn on both: recovered conversation vs a fresh one built
            // from only the committed transcript. Every prefill step, logit
            // and sampled token must match bit-identically.
            let mut fresh =
                qwen_conversation_from_transcript(&model, MAX_SEQ, &committed, &Scalar, pool);
            let user = [4u32, 5, 6];
            conv.begin_user_turn(&user).unwrap();
            fresh.begin_user_turn(&user).unwrap();
            let mut n_conv = 0usize;
            let mut n_fresh = 0usize;
            loop {
                let a = conv.prefill_step(1).unwrap();
                let b = fresh.prefill_step(1).unwrap();
                assert_eq!(a, b);
                n_conv += a;
                n_fresh += b;
                assert_conversations_bit_identical(&conv, &fresh);
                if a == 0 && b == 0 {
                    break;
                }
            }
            assert_eq!(n_conv, user.len());
            assert_eq!(n_fresh, user.len());
            // Plain fresh session over committed turns + user turn confirms
            // the recovered state never saw the cancelled tokens [3, 4, 5].
            let mut want = committed.clone();
            want.extend_from_slice(&user);
            let mut plain = qwen_session(&model, MAX_SEQ);
            plain.prefill(&want, &Scalar, pool, &mut NoHook).unwrap();
            for (i, (x, y)) in conv
                .session()
                .logits()
                .iter()
                .zip(plain.logits())
                .enumerate()
            {
                assert_eq!(x.to_bits(), y.to_bits(), "plain logit[{i}]");
            }
            for _ in 0..3 {
                let tok = conv.decode_step().unwrap();
                let ref_tok = fresh.decode_step().unwrap();
                assert_eq!(tok, ref_tok);
                assert_conversations_bit_identical(&conv, &fresh);
            }
        }
    }

    /// Thermal-style hook cancellation during decode (a token had already
    /// been decoded into the state) restores the previous committed boundary;
    /// the next turn matches a committed-only fresh conversation bit-for-bit
    /// and no token is applied twice.
    #[test]
    fn qwen35_cancel_mid_decode_hook_rolls_back_and_matches_fresh() {
        use crate::conversation::Recovery;
        struct Stop;
        impl crate::StepHook for Stop {
            fn between_layers(&mut self, _layer: usize) -> bool {
                false
            }
        }
        let cfg = synthetic_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        let inline = InlinePool;
        let threaded = ThreadedPool { workers: 4 };
        let pools: [&dyn platform_api::WorkerPool; 2] = [&inline, &threaded];
        for pool in pools {
            let mut conv = qwen_conversation(&model, MAX_SEQ, &Scalar, pool);
            let committed = qwen_run_turn(&mut conv, &[1, 2], 2).1;
            let committed_len = conv.position();

            conv.begin_user_turn(&[3, 4]).unwrap();
            while conv.has_pending_prefill() {
                conv.prefill_step(4).unwrap();
            }
            // Sample g1, then decode g1 and sample g2: recurrent/conv state
            // has advanced past the committed boundary by the time the hook
            // fires.
            let _g1 = conv.decode_step().unwrap();
            let _g2 = conv.decode_step().unwrap();
            assert!(conv.position() > committed_len);
            let err = conv.decode_step_with_hook(&mut Stop).unwrap_err();
            assert_eq!(err, InferenceError::Cancelled);
            assert_eq!(conv.take_recovery(), Some(Recovery::Recovered));
            assert!(!conv.take_history_dropped());
            assert_eq!(conv.position(), committed_len);
            assert_eq!(conv.boundary(), committed_len);
            assert!(!conv.in_turn());

            let mut fresh =
                qwen_conversation_from_transcript(&model, MAX_SEQ, &committed, &Scalar, pool);
            let user = [4u32, 5];
            conv.begin_user_turn(&user).unwrap();
            fresh.begin_user_turn(&user).unwrap();
            while conv.has_pending_prefill() || fresh.has_pending_prefill() {
                let a = conv.prefill_step(1).unwrap();
                let b = fresh.prefill_step(1).unwrap();
                assert_eq!(a, b);
                assert_conversations_bit_identical(&conv, &fresh);
            }
            for _ in 0..4 {
                let tok = conv.decode_step().unwrap();
                let ref_tok = fresh.decode_step().unwrap();
                assert_eq!(tok, ref_tok, "discarded turn token leaked");
                assert_conversations_bit_identical(&conv, &fresh);
            }
        }
    }

    /// User `cancel()` mid-decode with visible assistant tokens commits the
    /// partial turn at a new boundary; the next turn matches a fresh
    /// conversation over exactly the committed (including partial) turns.
    #[test]
    fn qwen35_cancel_mid_decode_commits_partial_and_matches_fresh() {
        use crate::conversation::{CancelOutcome, Recovery};
        let cfg = synthetic_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        let inline = InlinePool;
        let threaded = ThreadedPool { workers: 4 };
        let pools: [&dyn platform_api::WorkerPool; 2] = [&inline, &threaded];
        for pool in pools {
            let mut conv = qwen_conversation(&model, MAX_SEQ, &Scalar, pool);
            let mut committed = qwen_run_turn(&mut conv, &[1, 2], 2).1;

            conv.begin_user_turn(&[3, 4]).unwrap();
            while conv.has_pending_prefill() {
                conv.prefill_step(4).unwrap();
            }
            let g1 = conv.decode_step().unwrap();
            let g2 = conv.decode_step().unwrap();
            assert_eq!(
                conv.cancel(),
                CancelOutcome::CommittedPartial {
                    assistant_tokens: 2
                }
            );
            assert_eq!(conv.take_recovery(), Some(Recovery::Recovered));
            assert!(!conv.take_history_dropped());
            assert_eq!(conv.take_recovery(), None);
            let mut partial = vec![3u32, 4, g1, g2];
            if g2 != QWEN_END {
                partial.push(QWEN_END);
            }
            committed.extend_from_slice(&partial);
            assert_eq!(conv.position(), committed.len());
            assert_eq!(conv.boundary(), committed.len());

            let mut fresh =
                qwen_conversation_from_transcript(&model, MAX_SEQ, &committed, &Scalar, pool);
            let user = [5u32, 6];
            conv.begin_user_turn(&user).unwrap();
            fresh.begin_user_turn(&user).unwrap();
            while conv.has_pending_prefill() || fresh.has_pending_prefill() {
                let a = conv.prefill_step(1).unwrap();
                let b = fresh.prefill_step(1).unwrap();
                assert_eq!(a, b);
                assert_conversations_bit_identical(&conv, &fresh);
            }
            for _ in 0..3 {
                let tok = conv.decode_step().unwrap();
                let ref_tok = fresh.decode_step().unwrap();
                assert_eq!(tok, ref_tok);
                assert_conversations_bit_identical(&conv, &fresh);
            }
        }
    }

    /// TemplateCompatible replay on Qwen3.5: the replayed template prefix is
    /// snapshotted when its prefill completes. Cancelling the uncommitted
    /// user part restores the committed template boundary; the next turn
    /// does not re-apply the template tokens and matches a fresh session.
    #[test]
    fn qwen35_template_replay_boundary_snapshot_and_cancel() {
        use crate::chat::ThinkingHistory;
        use crate::conversation::{CancelOutcome, Recovery};
        let cfg = synthetic_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        let inline = InlinePool;
        let threaded = ThreadedPool { workers: 4 };
        let pools: [&dyn platform_api::WorkerPool; 2] = [&inline, &threaded];
        for pool in pools {
            let mut conv = qwen_conversation(&model, MAX_SEQ, &Scalar, pool);
            let (_generated, turn1) = qwen_run_turn(&mut conv, &[1, 2, 3], 2);
            conv.set_thinking_history(ThinkingHistory::TemplateCompatible);
            // Render history dropping the first generated token (as the
            // template does); turn1 = [user..., g1, g2, end] (or
            // [user..., end] if g2=end).
            let mut rendered = vec![1u32, 2, 3];
            if turn1.len() > 4 {
                rendered.extend_from_slice(&turn1[4..]);
            } else {
                rendered.push(QWEN_END);
            }
            conv.record_template_turn(&rendered).unwrap();

            // Cancelling before the replay prefix completes replays from 0
            // next turn (existing semantics).
            conv.begin_user_turn(&[4, 5]).unwrap();
            assert_eq!(conv.last_replay_tokens(), rendered.len());
            assert_eq!(conv.prefill_step(2).unwrap(), 2);
            assert_eq!(conv.cancel(), CancelOutcome::RolledBack);
            assert_eq!(conv.take_recovery(), Some(Recovery::Recovered));
            assert!(!conv.take_history_dropped());
            assert_eq!(conv.template_history(), &rendered[..]);
            assert_eq!(conv.position(), 0);

            // This replay completes the template prefix in capped prefill
            // calls: each call stops exactly at the committed template
            // boundary before uncommitted user tokens are applied.
            conv.begin_user_turn(&[4, 5]).unwrap();
            assert_eq!(conv.last_replay_tokens(), rendered.len());
            assert_eq!(
                conv.prefill_step(4).unwrap(),
                core::cmp::min(4, rendered.len())
            );
            if rendered.len() > 4 {
                assert_eq!(conv.prefill_step(4).unwrap(), rendered.len() - 4);
            }
            assert_eq!(
                conv.position(),
                rendered.len(),
                "replay prefix must stop at its committed boundary"
            );
            assert!(conv.take_recovery().is_none());
            // Now prefill one user token and cancel mid-user-prefill.
            assert_eq!(conv.prefill_step(1).unwrap(), 1);
            assert!(conv.position() > rendered.len());
            assert_eq!(conv.cancel(), CancelOutcome::RolledBack);
            assert_eq!(conv.take_recovery(), Some(Recovery::Recovered));
            assert!(!conv.take_history_dropped());
            assert_eq!(conv.position(), rendered.len());
            assert_eq!(conv.boundary(), rendered.len());
            assert_eq!(conv.template_history(), &rendered[..]);

            // Next turn continues from the restored template boundary: no
            // replay (last_replay_tokens == 0), and logits equal a fresh
            // session over rendered + new user exactly.
            conv.begin_user_turn(&[6]).unwrap();
            assert_eq!(conv.last_replay_tokens(), 0);
            while conv.has_pending_prefill() {
                conv.prefill_step(4).unwrap();
            }
            let mut expect = rendered.clone();
            expect.push(6);
            let mut fresh = qwen_session(&model, MAX_SEQ);
            fresh.prefill(&expect, &Scalar, pool, &mut NoHook).unwrap();
            assert_eq!(conv.position(), expect.len());
            for (i, (x, y)) in conv
                .session()
                .logits()
                .iter()
                .zip(fresh.logits())
                .enumerate()
            {
                assert_eq!(x.to_bits(), y.to_bits(), "replayed logit[{i}]");
            }
        }
    }

    /// Ledger accounting: the conversation helper adds the checkpoint bytes
    /// under RecurrentState + ConvHistory on top of the live session state.
    #[test]
    fn qwen35_checkpoint_bytes_count_as_recurrent_and_conv_in_ledger() {
        use crate::memory::{
            fill_conversation_memory, fill_session_memory, CONV_HISTORY, LEDGER_LEN,
            RECURRENT_STATE,
        };
        let cfg = synthetic_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        let mut conv = qwen_conversation(&model, MAX_SEQ, &Scalar, &InlinePool);
        let plan = crate::checkpoint::plan(&model);
        let mut live = [0u64; LEDGER_LEN];
        let mut with_cp = [0u64; LEDGER_LEN];
        fill_session_memory(conv.session(), &mut live);
        fill_conversation_memory(&conv, &mut with_cp);
        assert_eq!(
            with_cp[RECURRENT_STATE] - live[RECURRENT_STATE],
            plan.recurrent_bytes
        );
        assert_eq!(with_cp[CONV_HISTORY] - live[CONV_HISTORY], plan.conv_bytes);
        // Refused checkpoint contributes nothing.
        conv.enable_checkpoint(Some(0), None);
        let mut refused = [0u64; LEDGER_LEN];
        fill_conversation_memory(&conv, &mut refused);
        assert_eq!(refused, live);
    }

    /// Real-model check (skipped when the model is absent; run with
    /// `--release -- --ignored`): cancel mid-prefill and mid-decode on
    /// Qwen3.5 0.8B, then compare the next turn's logits/tokens against a
    /// fresh conversation that only saw the committed turns.
    #[test]
    #[ignore = "needs models/qwen3.5-0.8b-q4_0.gguf; run --release -- --ignored"]
    fn qwen35_real_model_recovery_matches_committed_only_fresh() {
        use crate::conversation::{CancelOutcome, Conversation, Recovery};
        use crate::{Sampler, SamplerConfig};
        use std::path::PathBuf;
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let Some(path) = [
            root.join("models/qwen3.5-0.8b-q4_0.gguf"),
            root.join("tools/models/.cache/models/qwen3.5-0.8b-q4_0.gguf"),
        ]
        .into_iter()
        .find(|p| p.exists()) else {
            std::println!("skip: qwen3.5-0.8b-q4_0.gguf not found");
            return;
        };
        let bytes = std::fs::read(&path).unwrap();
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        let backend = Scalar;
        let pool = ThreadedPool { workers: 4 };
        let sampler = || Sampler::new(SamplerConfig::GREEDY, model.config.vocab_size);
        let opts = SessionOptions {
            kv_type: crate::KvType::F32,
            context_len: 128,
            max_bytes: u64::MAX,
        };
        let end = 2u32;
        let mut conv = Conversation::new(
            Session::new(&model, opts).unwrap(),
            &backend,
            &pool,
            sampler(),
            Some(end),
        );
        assert!(conv.has_checkpoint());
        conv.begin_user_turn(&[1, 2, 3]).unwrap();
        while conv.has_pending_prefill() {
            conv.prefill_step(8).unwrap();
        }
        let g1 = conv.decode_step().unwrap();
        conv.finish_turn().unwrap();
        let mut committed = vec![1u32, 2, 3, g1];
        if g1 != end {
            committed.push(end);
        }
        let committed_len = conv.position();
        assert_eq!(committed_len, committed.len());

        // Cancel mid-prefill of turn 2, recover, then run turn 3 next to a
        // fresh conversation built only from the committed transcript.
        conv.begin_user_turn(&[4, 5, 6, 7]).unwrap();
        assert_eq!(conv.prefill_step(2).unwrap(), 2);
        assert_eq!(conv.cancel(), CancelOutcome::RolledBack);
        assert_eq!(conv.take_recovery(), Some(Recovery::Recovered));
        assert_eq!(conv.position(), committed_len);
        let mut fresh_s = Session::new(&model, opts).unwrap();
        fresh_s
            .prefill(&committed, &backend, &pool, &mut NoHook)
            .unwrap();
        let mut fresh = Conversation::new(fresh_s, &backend, &pool, sampler(), Some(end));
        let user = [8u32, 9, 10];
        conv.begin_user_turn(&user).unwrap();
        fresh.begin_user_turn(&user).unwrap();
        while conv.has_pending_prefill() || fresh.has_pending_prefill() {
            let a = conv.prefill_step(2).unwrap();
            let b = fresh.prefill_step(2).unwrap();
            assert_eq!(a, b);
            assert_eq!(conv.position(), fresh.position());
            for (i, (x, y)) in conv
                .session()
                .logits()
                .iter()
                .zip(fresh.session().logits())
                .enumerate()
            {
                assert_eq!(x.to_bits(), y.to_bits(), "prefill logit[{i}]");
            }
        }
        let mut turn3_gen = Vec::new();
        for _ in 0..2 {
            let tok = conv.decode_step().unwrap();
            let ref_tok = fresh.decode_step().unwrap();
            assert_eq!(tok, ref_tok);
            turn3_gen.push(tok);
            for (i, (x, y)) in conv
                .session()
                .logits()
                .iter()
                .zip(fresh.session().logits())
                .enumerate()
            {
                assert_eq!(x.to_bits(), y.to_bits(), "decode logit[{i}]");
            }
        }
        conv.finish_turn().unwrap();
        let mut committed2 = committed.clone();
        committed2.extend_from_slice(&user);
        committed2.extend_from_slice(&turn3_gen);
        if turn3_gen.last() != Some(&end) {
            committed2.push(end);
        }
        assert_eq!(conv.position(), committed2.len());

        // Cancel mid-decode (hook cancellation after two tokens sampled and
        // one decoded into the state), then compare turn 4 against a fresh
        // conversation built only from the committed turns.
        struct Stop;
        impl crate::StepHook for Stop {
            fn between_layers(&mut self, _layer: usize) -> bool {
                false
            }
        }
        let committed2_len = conv.position();
        conv.begin_user_turn(&[11, 12]).unwrap();
        while conv.has_pending_prefill() {
            conv.prefill_step(4).unwrap();
        }
        let _ = conv.decode_step().unwrap();
        let _ = conv.decode_step().unwrap();
        let err = conv.decode_step_with_hook(&mut Stop).unwrap_err();
        assert_eq!(err, InferenceError::Cancelled);
        assert_eq!(conv.take_recovery(), Some(Recovery::Recovered));
        assert_eq!(conv.position(), committed2_len);
        let mut fresh2_s = Session::new(&model, opts).unwrap();
        fresh2_s
            .prefill(&committed2, &backend, &pool, &mut NoHook)
            .unwrap();
        let mut fresh2 = Conversation::new(fresh2_s, &backend, &pool, sampler(), Some(end));
        let user2 = [13u32, 14];
        conv.begin_user_turn(&user2).unwrap();
        fresh2.begin_user_turn(&user2).unwrap();
        while conv.has_pending_prefill() || fresh2.has_pending_prefill() {
            let a = conv.prefill_step(2).unwrap();
            let b = fresh2.prefill_step(2).unwrap();
            assert_eq!(a, b);
            assert_eq!(conv.position(), fresh2.position());
            for (i, (x, y)) in conv
                .session()
                .logits()
                .iter()
                .zip(fresh2.session().logits())
                .enumerate()
            {
                assert_eq!(x.to_bits(), y.to_bits(), "decode-recovery logit[{i}]");
            }
        }
        let tok = conv.decode_step().unwrap();
        let ref_tok = fresh2.decode_step().unwrap();
        assert_eq!(tok, ref_tok);
    }

    fn qwen_conversation_with_mtp<'m, 'a, 'b, 'p>(
        model: &'m Model<'a>,
        context_len: usize,
        backend: &'b dyn compute::Backend,
        pool: &'p dyn platform_api::WorkerPool,
        n_max: Option<usize>,
        end_turn: Option<u32>,
    ) -> crate::conversation::Conversation<'m, 'a, 'b, 'p> {
        let sampler = crate::Sampler::new(crate::SamplerConfig::GREEDY, VOCAB);
        let mut conv = crate::conversation::Conversation::new(
            qwen_session(model, context_len),
            backend,
            pool,
            sampler,
            end_turn,
        );
        if let Some(n) = n_max {
            conv.enable_mtp(n).unwrap();
        }
        conv
    }

    fn assert_conv_logits_equal(
        a: &crate::conversation::Conversation<'_, '_, '_, '_>,
        b: &crate::conversation::Conversation<'_, '_, '_, '_>,
        what: &str,
    ) {
        for (i, (x, y)) in a
            .session()
            .logits()
            .iter()
            .zip(b.session().logits())
            .enumerate()
        {
            assert_eq!(x.to_bits(), y.to_bits(), "{what} logit[{i}]");
        }
    }

    #[test]
    fn conversation_enable_mtp_refusals_and_admission() {
        use crate::conversation::{Conversation, MtpRefusal};
        use crate::{Sampler, SamplerConfig};

        // No MTP head: the existing synthetic model has nextn_predict_layers=0.
        let cfg_plain = synthetic_config();
        let bytes_plain = build_synthetic_gguf(&cfg_plain);
        let g_plain = Gguf::parse(&bytes_plain, &Limits::default()).unwrap();
        let model_plain = Model::load(&g_plain).unwrap();
        assert!(model_plain.mtp_weights().is_none());
        let sampler = || Sampler::new(SamplerConfig::GREEDY, VOCAB);
        let mut no_head = Conversation::new(
            qwen_session(&model_plain, MAX_SEQ),
            &Scalar,
            &InlinePool,
            sampler(),
            Some(QWEN_END),
        );
        assert_eq!(no_head.enable_mtp(2), Err(MtpRefusal::NoHead));

        // MTP model: model loader exposes the head and weight bytes.
        let cfg = synthetic_mtp_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        assert!(model.mtp_weights().is_some());
        assert_eq!(model.mtp_weights().unwrap().layer_index(), N_LAYERS);

        // Non-greedy sampler.
        let mut non_greedy = Conversation::new(
            qwen_session(&model, MAX_SEQ),
            &Scalar,
            &InlinePool,
            Sampler::new(
                SamplerConfig {
                    temperature: 0.7,
                    top_k: 0,
                    top_p: 1.0,
                    seed: 1,
                },
                VOCAB,
            ),
            Some(QWEN_END),
        );
        assert_eq!(non_greedy.enable_mtp(2), Err(MtpRefusal::NonGreedy));

        // Draft length bounds.
        let mut conv = Conversation::new(
            qwen_session(&model, MAX_SEQ),
            &Scalar,
            &InlinePool,
            sampler(),
            Some(QWEN_END),
        );
        assert_eq!(conv.enable_mtp(0), Err(MtpRefusal::InvalidDraftLen));
        assert_eq!(
            conv.enable_mtp(crate::conversation::MTP_MAX_DRAFT + 1),
            Err(MtpRefusal::InvalidDraftLen)
        );

        // Exact MtpPlan admission failure and success.
        let snapshot_plan = crate::checkpoint::SpeculativeSnapshot::plan(&model);
        let loop_bytes = (36 * DIM * 4 + crate::mtp::MTP_MAX_BATCH * 4) as u64;
        let expected = crate::mtp::MtpPlan::compute_with_snapshot(&cfg, MAX_SEQ, snapshot_plan)
            .unwrap()
            .with_extra_scratch("speculative_loop.scratch", loop_bytes)
            .unwrap()
            .total_bytes();
        assert_eq!(
            conv.enable_mtp_with_bounds(2, Some(expected - 1), None),
            Err(MtpRefusal::Admission {
                requested_bytes: expected
            })
        );
        assert_eq!(
            conv.enable_mtp_with_bounds(2, None, Some(expected - 1)),
            Err(MtpRefusal::Admission {
                requested_bytes: expected
            })
        );
        assert_eq!(
            conv.enable_mtp_with_bounds(2, Some(expected), Some(expected)),
            Ok(())
        );
        assert!(conv.mtp_enabled());
        assert_eq!(conv.mtp_n_max(), Some(2));
        assert_eq!(conv.mtp_stats(), crate::conversation::MtpStats::default());

        // Paged session: explicitly refused (MTP for paged models is out of
        // scope in this wave).
        let mut provider = paged_weights::PagedWeights::open(
            alloc::boxed::Box::new(MemShard(bytes.clone())),
            paged_weights::CacheConfig {
                budget_bytes: 512,
                max_frame_bytes: 128,
            },
            &paged_weights::HeaderLimits::default(),
        )
        .unwrap();
        let paged = Model::load_paged(&mut provider).unwrap();
        assert!(paged.is_paged());
        assert!(paged.mtp_weights().is_none());
        let mut paged_conv = Conversation::new(
            qwen_session(&paged, MAX_SEQ),
            &Scalar,
            &InlinePool,
            sampler(),
            Some(QWEN_END),
        );
        assert_eq!(paged_conv.enable_mtp(2), Err(MtpRefusal::PagedSession));

        // Mid-conversation enable is refused.
        let mut started = Conversation::new(
            qwen_session(&model, MAX_SEQ),
            &Scalar,
            &InlinePool,
            sampler(),
            Some(QWEN_END),
        );
        started.begin_user_turn(&[1, 2]).unwrap();
        started.prefill_step(4).unwrap();
        assert_eq!(started.enable_mtp(2), Err(MtpRefusal::NotAtStart));
    }

    #[test]
    fn conversation_mtp_greedy_matches_plain_synthetic() {
        let cfg = synthetic_mtp_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        assert!(model.mtp_weights().is_some());
        let inline = InlinePool;
        let threaded = ThreadedPool { workers: 4 };
        let pools: [&dyn platform_api::WorkerPool; 2] = [&inline, &threaded];
        let prompts: [&[u32]; 3] = [&[1, 2, 3], &[4, 5], &[2, 1, 6, 3, 4]];

        for pool in pools {
            for &n_max in &[1usize, 2, 3, 4] {
                for prompt in prompts {
                    let mut plain = qwen_conversation_with_mtp(
                        &model,
                        MAX_SEQ,
                        &Scalar,
                        pool,
                        None,
                        Some(QWEN_END),
                    );
                    let mut mtp = qwen_conversation_with_mtp(
                        &model,
                        MAX_SEQ,
                        &Scalar,
                        pool,
                        Some(n_max),
                        Some(QWEN_END),
                    );
                    // Two turns to cover turn-boundary checkpoint sync.
                    let turns: [&[u32]; 2] = [prompt, &[5u32, 6, 3]];
                    let mut turn_stats = [crate::conversation::MtpStats::default(); 2];
                    for (turn, user) in turns.into_iter().enumerate() {
                        plain.begin_user_turn(user).unwrap();
                        mtp.begin_user_turn(user).unwrap();
                        while plain.has_pending_prefill() || mtp.has_pending_prefill() {
                            let a = plain.prefill_step(3).unwrap();
                            let b = mtp.prefill_step(3).unwrap();
                            assert_eq!(a, b);
                        }
                        let mut plain_tokens = Vec::new();
                        let mut mtp_tokens = Vec::new();
                        for _ in 0..10 {
                            let a = plain.decode_step().unwrap();
                            let b = mtp.decode_step().unwrap();
                            plain_tokens.push(a);
                            mtp_tokens.push(b);
                            if a == QWEN_END {
                                break;
                            }
                        }
                        assert_eq!(
                            mtp_tokens,
                            plain_tokens,
                            "pool={} n_max={n_max} turn={turn} prompt={prompt:?}",
                            pool.workers()
                        );
                        plain.finish_turn().unwrap();
                        mtp.finish_turn().unwrap();
                        assert_eq!(plain.position(), mtp.position());
                        assert_eq!(plain.boundary(), mtp.boundary());
                        assert_conv_logits_equal(
                            &plain,
                            &mtp,
                            "after finish_turn synthetic MTP parity",
                        );
                        if n_max > 1 {
                            turn_stats[turn] = mtp.mtp_stats();
                        }
                    }
                    if n_max > 1 {
                        let stats = turn_stats[0];
                        assert!(
                            stats.drafted > 0 && stats.verify_batches > 0,
                            "MTP did not speculate: {stats:?}"
                        );
                        if prompt[prompt.len() - 1] % 2 == 0 {
                            assert!(stats.accepted > 0, "even token should accept: {stats:?}");
                            assert_eq!(
                                stats.accepted, stats.drafted,
                                "even token drafts all match: {stats:?}"
                            );
                        } else {
                            assert_eq!(stats.accepted, 0, "odd token draft mismatch: {stats:?}");
                            assert!(stats.replays > 0, "mismatch must replay: {stats:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn conversation_mtp_early_stop_and_cancel_rewind_synthetic() {
        use crate::conversation::CancelOutcome;
        let cfg = synthetic_mtp_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        let pool = InlinePool;
        for stop_after in [1usize, 2, 3] {
            for prompt in [&[1u32, 2, 3][..], &[4, 0][..]] {
                let mut plain = qwen_conversation_with_mtp(
                    &model,
                    MAX_SEQ,
                    &Scalar,
                    &pool,
                    None,
                    Some(QWEN_END),
                );
                let mut mtp = qwen_conversation_with_mtp(
                    &model,
                    MAX_SEQ,
                    &Scalar,
                    &pool,
                    Some(4),
                    Some(QWEN_END),
                );
                plain.begin_user_turn(prompt).unwrap();
                mtp.begin_user_turn(prompt).unwrap();
                while plain.has_pending_prefill() || mtp.has_pending_prefill() {
                    assert_eq!(plain.prefill_step(4).unwrap(), mtp.prefill_step(4).unwrap());
                }
                for _ in 0..stop_after {
                    assert_eq!(plain.decode_step().unwrap(), mtp.decode_step().unwrap());
                }
                // Stop mid-buffer: finish_turn must rewind unreturned
                // speculative tokens before committing.
                plain.finish_turn().unwrap();
                mtp.finish_turn().unwrap();
                assert_eq!(plain.position(), mtp.position());
                assert_eq!(plain.boundary(), mtp.boundary());
                assert_conv_logits_equal(&plain, &mtp, "early-stop finish");

                // Next turn continues token-identically and state-identically.
                let user = [2u32, 6, 1];
                plain.begin_user_turn(&user).unwrap();
                mtp.begin_user_turn(&user).unwrap();
                while plain.has_pending_prefill() || mtp.has_pending_prefill() {
                    assert_eq!(plain.prefill_step(2).unwrap(), mtp.prefill_step(2).unwrap());
                }
                for _ in 0..12 {
                    let a = plain.decode_step().unwrap();
                    let b = mtp.decode_step().unwrap();
                    assert_eq!(a, b, "stop_after={stop_after}");
                    if a == QWEN_END {
                        break;
                    }
                }
                plain.finish_turn().unwrap();
                mtp.finish_turn().unwrap();
                assert_eq!(plain.position(), mtp.position());
                assert_conv_logits_equal(&plain, &mtp, "after early-stop next turn");
            }
        }

        // User cancel mid-buffer (two returned assistant tokens) commits the
        // partial turn and rewinds unreturned tokens, then the next turn
        // matches plain decoding. Pick a prompt whose first speculative round
        // matches at least one draft so a buffered suffix is present.
        let mut chosen = vec![1u32, 2, 3];
        'search: for a in 0..VOCAB as u32 {
            for b in 0..VOCAB as u32 {
                for c in 0..VOCAB as u32 {
                    let cand = [a, b, c];
                    let mut probe = qwen_conversation_with_mtp(
                        &model,
                        MAX_SEQ,
                        &Scalar,
                        &pool,
                        Some(4),
                        Some(QWEN_END),
                    );
                    probe.begin_user_turn(&cand).unwrap();
                    while probe.has_pending_prefill() {
                        probe.prefill_step(4).unwrap();
                    }
                    let _ = probe.decode_step();
                    let _ = probe.decode_step();
                    if probe.mtp_stats().accepted > 0 {
                        chosen = cand.to_vec();
                        break 'search;
                    }
                }
            }
        }
        let mut plain =
            qwen_conversation_with_mtp(&model, MAX_SEQ, &Scalar, &pool, None, Some(QWEN_END));
        let mut mtp =
            qwen_conversation_with_mtp(&model, MAX_SEQ, &Scalar, &pool, Some(4), Some(QWEN_END));
        for conv in [&mut plain, &mut mtp] {
            conv.begin_user_turn(&chosen).unwrap();
            while conv.has_pending_prefill() {
                conv.prefill_step(4).unwrap();
            }
        }
        for _ in 0..2 {
            assert_eq!(plain.decode_step().unwrap(), mtp.decode_step().unwrap());
        }
        assert!(
            mtp.mtp_stats().accepted > 0,
            "cancel test needs a buffered speculative suffix: {:?}",
            mtp.mtp_stats()
        );
        assert_eq!(
            plain.cancel(),
            CancelOutcome::CommittedPartial {
                assistant_tokens: 2
            }
        );
        assert_eq!(
            mtp.cancel(),
            CancelOutcome::CommittedPartial {
                assistant_tokens: 2
            }
        );
        assert_eq!(plain.position(), mtp.position());
        assert_eq!(plain.boundary(), mtp.boundary());
        assert!(mtp.take_recovery().is_some());
        assert_conv_logits_equal(&plain, &mtp, "cancel mid-buffer");

        plain.begin_user_turn(&[4, 5]).unwrap();
        mtp.begin_user_turn(&[4, 5]).unwrap();
        while plain.has_pending_prefill() || mtp.has_pending_prefill() {
            assert_eq!(plain.prefill_step(2).unwrap(), mtp.prefill_step(2).unwrap());
        }
        for _ in 0..12 {
            let a = plain.decode_step().unwrap();
            let b = mtp.decode_step().unwrap();
            assert_eq!(a, b, "after cancel mid-buffer");
        }
        plain.finish_turn().unwrap();
        mtp.finish_turn().unwrap();
        assert_eq!(plain.position(), mtp.position());
        assert_conv_logits_equal(&plain, &mtp, "after cancel next turn");
    }

    #[test]
    fn conversation_mtp_eog_mid_draft_and_context_full() {
        use crate::conversation::CancelOutcome;
        let cfg = synthetic_mtp_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        let pool = InlinePool;

        // Collect the unrestricted greedy stream to find tokens the synthetic
        // model actually emits, then use each as the end-of-turn token; both
        // stopping at it and continuing after it must match plain decoding.
        let mut plain = qwen_conversation_with_mtp(&model, MAX_SEQ, &Scalar, &pool, None, None);
        plain.begin_user_turn(&[1, 2, 3]).unwrap();
        while plain.has_pending_prefill() {
            plain.prefill_step(4).unwrap();
        }
        let mut stream = Vec::new();
        for _ in 0..16 {
            stream.push(plain.decode_step().unwrap());
        }
        let mut candidates: Vec<u32> = stream.clone();
        candidates.sort_unstable();
        candidates.dedup();

        for &end in &candidates {
            for n_max in [1usize, 4] {
                for stop_at_end in [true, false] {
                    let mut plain = qwen_conversation_with_mtp(
                        &model,
                        MAX_SEQ,
                        &Scalar,
                        &pool,
                        None,
                        Some(end),
                    );
                    let mut mtp = qwen_conversation_with_mtp(
                        &model,
                        MAX_SEQ,
                        &Scalar,
                        &pool,
                        Some(n_max),
                        Some(end),
                    );
                    plain.begin_user_turn(&[1, 2, 3]).unwrap();
                    mtp.begin_user_turn(&[1, 2, 3]).unwrap();
                    while plain.has_pending_prefill() || mtp.has_pending_prefill() {
                        assert_eq!(plain.prefill_step(4).unwrap(), mtp.prefill_step(4).unwrap());
                    }
                    let mut seen_end = false;
                    for _ in 0..16 {
                        let a = plain.decode_step().unwrap();
                        let b = mtp.decode_step().unwrap();
                        assert_eq!(a, b, "end={end} n_max={n_max} stop={stop_at_end}");
                        if a == end {
                            seen_end = true;
                            if stop_at_end {
                                break;
                            }
                        }
                    }
                    if stop_at_end {
                        assert!(seen_end, "terminal token not reached");
                    }
                    if !stop_at_end {
                        continue;
                    }
                    plain.finish_turn().unwrap();
                    mtp.finish_turn().unwrap();
                    assert_eq!(plain.position(), mtp.position());
                    assert_conv_logits_equal(&plain, &mtp, "EOG stop finish");
                }
            }
        }

        // Terminal matched as a draft token: even prompt token 4 makes the
        // MTP draft d0 = 4 == end_turn; the target matches it and the round
        // stops at the terminal token (restore+replay path, no trailing
        // tokens), then decode_step continues token-identically.
        for n_max in [1usize, 4] {
            let mut plain =
                qwen_conversation_with_mtp(&model, MAX_SEQ, &Scalar, &pool, None, Some(4));
            let mut mtp =
                qwen_conversation_with_mtp(&model, MAX_SEQ, &Scalar, &pool, Some(n_max), Some(4));
            for conv in [&mut plain, &mut mtp] {
                conv.begin_user_turn(&[1, 2, 4]).unwrap();
                while conv.has_pending_prefill() {
                    conv.prefill_step(4).unwrap();
                }
            }
            // First token is the plain sample; the next call runs a speculative
            // round whose first draft is the terminal token 4.
            assert_eq!(plain.decode_step().unwrap(), mtp.decode_step().unwrap());
            assert_eq!(plain.decode_step().unwrap(), 4);
            assert_eq!(mtp.decode_step().unwrap(), 4);
            let stats = mtp.mtp_stats();
            assert!(
                stats.drafted > 0 && stats.accepted > 0 && stats.replays > 0,
                "terminal matched draft path not exercised: {stats:?}"
            );
            for _ in 0..8 {
                let a = plain.decode_step().unwrap();
                let b = mtp.decode_step().unwrap();
                assert_eq!(a, b, "after terminal draft n_max={n_max}");
            }
        }

        // Context-full: both conversations hit the same context exhaustion
        // and roll back to the same boundary; a later shorter turn still
        // matches token-for-token.
        let ctx_len = 10usize;
        let mut plain =
            qwen_conversation_with_mtp(&model, ctx_len, &Scalar, &pool, None, Some(QWEN_END));
        let mut mtp =
            qwen_conversation_with_mtp(&model, ctx_len, &Scalar, &pool, Some(3), Some(QWEN_END));
        plain.begin_user_turn(&[1, 2, 3]).unwrap();
        mtp.begin_user_turn(&[1, 2, 3]).unwrap();
        while plain.has_pending_prefill() || mtp.has_pending_prefill() {
            assert_eq!(plain.prefill_step(4).unwrap(), mtp.prefill_step(4).unwrap());
        }
        let mut plain_err = None;
        let mut mtp_err = None;
        for _ in 0..16 {
            let a = plain.decode_step();
            let b = mtp.decode_step();
            match (a, b) {
                (Ok(x), Ok(y)) => assert_eq!(x, y, "context-full token"),
                (Err(x), Err(y)) => {
                    assert_eq!(x, y, "context-full error");
                    plain_err = Some(x);
                    mtp_err = Some(y);
                    break;
                }
                other => panic!("context-full mismatch: {other:?}"),
            }
        }
        assert_eq!(plain_err, Some(InferenceError::ContextExhausted));
        assert_eq!(mtp_err, Some(InferenceError::ContextExhausted));
        assert_eq!(plain.position(), 0);
        assert_eq!(mtp.position(), 0);
        assert_eq!(
            mtp.take_recovery(),
            Some(crate::conversation::Recovery::Recovered)
        );

        // Both recover for a new turn after the rollback.
        plain.begin_user_turn(&[4]).unwrap();
        mtp.begin_user_turn(&[4]).unwrap();
        while plain.has_pending_prefill() || mtp.has_pending_prefill() {
            assert_eq!(plain.prefill_step(2).unwrap(), mtp.prefill_step(2).unwrap());
        }
        for _ in 0..4 {
            assert_eq!(plain.decode_step().unwrap(), mtp.decode_step().unwrap());
        }
        // Also exercise cancel() with pending buffered tokens via a fresh
        // pair so recovery outcome is checked on this path too.
        plain.cancel();
        mtp.cancel();
        assert_eq!(plain.position(), mtp.position());
        assert_conv_logits_equal(&plain, &mtp, "context-full recovered turn");
        let _ = CancelOutcome::RolledBack;
    }

    #[test]
    fn conversation_mtp_hook_cancel_mid_round_rewinds_and_continues() {
        use crate::conversation::{Conversation, Recovery};
        use crate::{Sampler, SamplerConfig};
        struct Stop {
            calls: usize,
        }
        impl crate::StepHook for Stop {
            fn between_layers(&mut self, _layer: usize) -> bool {
                let call = self.calls;
                self.calls += 1;
                // Cancel on the second hook call (the second draft of the
                // round), after the first draft already mutated MTP state.
                call != 1
            }
        }
        let cfg = synthetic_mtp_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        let pool = InlinePool;
        let sampler = || Sampler::new(SamplerConfig::GREEDY, VOCAB);
        let mut conv = Conversation::new(
            qwen_session(&model, MAX_SEQ),
            &Scalar,
            &pool,
            sampler(),
            Some(QWEN_END),
        );
        conv.enable_mtp(4).unwrap();
        conv.begin_user_turn(&[1, 2, 3]).unwrap();
        while conv.has_pending_prefill() {
            conv.prefill_step(4).unwrap();
        }
        let _first = conv.decode_step().unwrap();
        let mut stop = Stop { calls: 0 };
        assert_eq!(
            conv.decode_step_with_hook(&mut stop),
            Err(InferenceError::Cancelled)
        );
        assert_eq!(stop.calls, 2);
        assert_eq!(conv.mtp_stats().drafted, 1);
        assert_eq!(conv.take_recovery(), Some(Recovery::Recovered));
        assert_eq!(conv.position(), 0);
        assert_eq!(conv.boundary(), 0);
        assert!(!conv.in_turn());

        // Continue on the same MTP conversation and compare with a fresh
        // MTP-off conversation over the new turn.
        conv.begin_user_turn(&[4, 5]).unwrap();
        let mut fresh = Conversation::new(
            qwen_session(&model, MAX_SEQ),
            &Scalar,
            &pool,
            sampler(),
            Some(QWEN_END),
        );
        fresh.begin_user_turn(&[4, 5]).unwrap();
        while conv.has_pending_prefill() || fresh.has_pending_prefill() {
            assert_eq!(
                conv.prefill_step(2).unwrap(),
                fresh.prefill_step(2).unwrap()
            );
        }
        for _ in 0..12 {
            let a = conv.decode_step().unwrap();
            let b = fresh.decode_step().unwrap();
            assert_eq!(a, b);
            if a == QWEN_END {
                break;
            }
        }
        conv.finish_turn().unwrap();
        fresh.finish_turn().unwrap();
        assert_eq!(conv.position(), fresh.position());
        for (i, (x, y)) in conv
            .session()
            .logits()
            .iter()
            .zip(fresh.session().logits())
            .enumerate()
        {
            assert_eq!(x.to_bits(), y.to_bits(), "post-cancel logit[{i}]");
        }
    }

    /// P20-A-12: cancel at every StepHook call index of a complete speculative
    /// round (draft, verify_batch, full-accept catch-up, rejection replay
    /// target forward and replay MTP catch-up) with n_max 2 and 3. Every
    /// cancelled round must report `Cancelled`, recover the committed history
    /// with no partial turn kept, leave MTP stats/state consistent, and the
    /// following turn must match a fresh MTP-off conversation over the same
    /// committed history (contracts 9 and 13).
    #[test]
    fn conversation_mtp_hook_cancel_every_round_call_recovers_and_matches_plain() {
        use crate::conversation::{Conversation, MtpStats, Recovery};
        use crate::{Sampler, SamplerConfig};

        struct CancelAtCall {
            cancel_at: usize,
            calls: usize,
            layers: Vec<(usize, usize)>,
        }
        impl CancelAtCall {
            fn new(cancel_at: usize) -> Self {
                Self {
                    cancel_at,
                    calls: 0,
                    layers: Vec::new(),
                }
            }
        }
        impl crate::StepHook for CancelAtCall {
            fn between_layers(&mut self, layer: usize) -> bool {
                let call = self.calls;
                self.layers.push((call, layer));
                self.calls += 1;
                call != self.cancel_at
            }
        }

        fn run_turn(
            conv: &mut Conversation<'_, '_, '_, '_>,
            user: &[u32],
            decode_n: usize,
            chunk: usize,
        ) -> Vec<u32> {
            conv.begin_user_turn(user).unwrap();
            while conv.has_pending_prefill() {
                conv.prefill_step(chunk).unwrap();
            }
            let mut generated = Vec::new();
            for _ in 0..decode_n {
                generated.push(conv.decode_step().unwrap());
            }
            conv.finish_turn().unwrap();
            generated
        }

        let cfg = synthetic_mtp_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        let pool = InlinePool;
        let sampler = || Sampler::new(SamplerConfig::GREEDY, VOCAB);

        let committed_user = [1u32, 2];
        let follow_user = [2u32, 5];
        const FOLLOW_DECODE: usize = 10;

        // (n_max, trigger user turn, expected path, expected hook layers of a
        // complete round). An even last prompt token makes every draft match
        // (full-accept catch-up); an odd one rejects the first draft (replay).
        for (n_max, trigger_user, full_accept, expected_layers) in [
            (2usize, &[1u32, 2, 4][..], true, vec![2usize, 2, 0, 1, 2]),
            (2usize, &[1u32, 2, 3][..], false, vec![2, 2, 0, 1, 0, 1, 2]),
            (3usize, &[1u32, 2, 4][..], true, vec![2, 2, 2, 0, 1, 2]),
            (
                3usize,
                &[1u32, 2, 3][..],
                false,
                vec![2, 2, 2, 0, 1, 0, 1, 2],
            ),
        ] {
            // Reference MTP-off conversation over the committed history only.
            let mut plain = Conversation::new(
                qwen_session(&model, MAX_SEQ),
                &Scalar,
                &pool,
                sampler(),
                Some(QWEN_END),
            );
            let t1_plain = run_turn(&mut plain, &committed_user, 2, 4);
            assert_eq!(t1_plain, vec![2, 2]);
            let committed_boundary = plain.position();
            assert_eq!(committed_boundary, 5);
            assert_eq!(plain.boundary(), committed_boundary);
            let committed_logits = plain.session().logits().to_vec();
            let expected_follow_tokens = run_turn(&mut plain, &follow_user, FOLLOW_DECODE, 2);
            let expected_position = plain.position();
            let expected_boundary = plain.boundary();
            let expected_logits = plain.session().logits().to_vec();

            // Fresh MTP-on reference over the same committed history and
            // following turn: expected MTP stats/state behaviour after cancel.
            let mut follow_ref = Conversation::new(
                qwen_session(&model, MAX_SEQ),
                &Scalar,
                &pool,
                sampler(),
                Some(QWEN_END),
            );
            follow_ref.enable_mtp(n_max).unwrap();
            assert_eq!(run_turn(&mut follow_ref, &committed_user, 2, 4), t1_plain);
            assert_eq!(
                run_turn(&mut follow_ref, &follow_user, FOLLOW_DECODE, 2),
                expected_follow_tokens
            );
            let expected_follow_stats = follow_ref.mtp_stats();

            // Baseline MTP-on round without cancellation: count every hook
            // call and record its layer so the sweep covers one full round.
            let mut baseline = Conversation::new(
                qwen_session(&model, MAX_SEQ),
                &Scalar,
                &pool,
                sampler(),
                Some(QWEN_END),
            );
            baseline.enable_mtp(n_max).unwrap();
            assert_eq!(run_turn(&mut baseline, &committed_user, 2, 4), t1_plain);
            assert_eq!(baseline.position(), committed_boundary);
            assert_eq!(
                baseline
                    .session()
                    .logits()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                committed_logits
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>()
            );
            baseline.begin_user_turn(trigger_user).unwrap();
            while baseline.has_pending_prefill() {
                baseline.prefill_step(4).unwrap();
            }
            let first = baseline.decode_step().unwrap();
            assert_eq!(first, trigger_user[trigger_user.len() - 1]);
            let mut base_hook = CancelAtCall::new(usize::MAX);
            let round_token = baseline.decode_step_with_hook(&mut base_hook).unwrap();
            assert_eq!(round_token, first);
            let total_calls = base_hook.calls;
            assert_eq!(total_calls, expected_layers.len());
            assert_eq!(
                base_hook.layers.iter().map(|&(_, l)| l).collect::<Vec<_>>(),
                expected_layers,
                "n_max={n_max} full_accept={full_accept}"
            );
            let round_stats = baseline.mtp_stats();
            if full_accept {
                assert_eq!(
                    round_stats,
                    MtpStats {
                        drafted: n_max as u64,
                        accepted: n_max as u64,
                        verify_batches: 1,
                        replays: 0,
                    }
                );
            } else {
                assert_eq!(
                    round_stats,
                    MtpStats {
                        drafted: n_max as u64,
                        accepted: 0,
                        verify_batches: 1,
                        replays: 1,
                    }
                );
            }

            // Cancel at every hook call index k of the complete round.
            for k in 0..total_calls {
                let mut conv = Conversation::new(
                    qwen_session(&model, MAX_SEQ),
                    &Scalar,
                    &pool,
                    sampler(),
                    Some(QWEN_END),
                );
                conv.enable_mtp(n_max).unwrap();
                assert_eq!(
                    run_turn(&mut conv, &committed_user, 2, 4),
                    t1_plain,
                    "n_max={n_max} k={k} committed turn parity"
                );
                assert_eq!(conv.position(), committed_boundary);

                conv.begin_user_turn(trigger_user).unwrap();
                while conv.has_pending_prefill() {
                    conv.prefill_step(4).unwrap();
                }
                assert_eq!(
                    conv.decode_step().unwrap(),
                    trigger_user[trigger_user.len() - 1]
                );
                let mut hook = CancelAtCall::new(k);
                let err = conv
                    .decode_step_with_hook(&mut hook)
                    .expect_err("cancelled hook must fail the decode step");
                assert_eq!(
                    err,
                    InferenceError::Cancelled,
                    "n_max={n_max} full_accept={full_accept} k={k}"
                );
                assert_eq!(hook.calls, k + 1, "cancel index {k}");
                assert_eq!(
                    hook.layers,
                    base_hook.layers[..=k],
                    "hook call prefix at k={k}"
                );

                // Contract 9: committed history kept, no partial turn kept,
                // recovery reported as Recovered.
                assert_eq!(
                    conv.take_recovery(),
                    Some(Recovery::Recovered),
                    "n_max={n_max} full_accept={full_accept} k={k}"
                );
                assert_eq!(conv.take_recovery(), None);
                assert!(!conv.take_history_dropped());
                assert!(!conv.in_turn(), "partial turn kept at k={k}");
                assert_eq!(conv.position(), committed_boundary);
                assert_eq!(conv.boundary(), committed_boundary);
                assert_eq!(conv.decode_step(), Err(InferenceError::EmptyInput));

                // MTP stats match exactly how far the cancelled round got
                // and satisfy the monotonic counter invariants.
                let stats = conv.mtp_stats();
                let expected_stats = if k < n_max {
                    MtpStats {
                        drafted: k as u64,
                        accepted: 0,
                        verify_batches: 0,
                        replays: 0,
                    }
                } else if k < n_max + 2 {
                    MtpStats {
                        drafted: n_max as u64,
                        accepted: 0,
                        verify_batches: 0,
                        replays: 0,
                    }
                } else if full_accept {
                    MtpStats {
                        drafted: n_max as u64,
                        accepted: n_max as u64,
                        verify_batches: 1,
                        replays: 0,
                    }
                } else {
                    MtpStats {
                        drafted: n_max as u64,
                        accepted: 0,
                        verify_batches: 1,
                        replays: 0,
                    }
                };
                assert_eq!(
                    stats, expected_stats,
                    "n_max={n_max} full_accept={full_accept} k={k}"
                );
                assert!(stats.accepted <= stats.drafted);
                assert!(stats.replays <= stats.verify_batches);
                assert!(conv.mtp_enabled());
                assert_eq!(conv.mtp_n_max(), Some(n_max));
                assert!(conv.has_checkpoint());

                // Contract 13: the following turn is token- and
                // state-identical to the fresh MTP-off reference over the
                // same committed history; it also speculates normally.
                conv.begin_user_turn(&follow_user).unwrap();
                assert_eq!(conv.mtp_stats(), MtpStats::default());
                while conv.has_pending_prefill() {
                    conv.prefill_step(2).unwrap();
                }
                let mut got = Vec::new();
                for _ in 0..FOLLOW_DECODE {
                    got.push(conv.decode_step().unwrap());
                }
                conv.finish_turn().unwrap();
                assert_eq!(
                    got, expected_follow_tokens,
                    "n_max={n_max} full_accept={full_accept} k={k}"
                );
                assert_eq!(conv.position(), expected_position);
                assert_eq!(conv.boundary(), expected_boundary);
                for (i, (x, y)) in conv
                    .session()
                    .logits()
                    .iter()
                    .zip(expected_logits.iter())
                    .enumerate()
                {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "n_max={n_max} full_accept={full_accept} k={k} follow logit[{i}]"
                    );
                }
                let follow_stats = conv.mtp_stats();
                assert!(
                    follow_stats.drafted > 0 && follow_stats.verify_batches > 0,
                    "following turn did not speculate: {follow_stats:?}"
                );
                assert_eq!(
                    follow_stats, expected_follow_stats,
                    "n_max={n_max} full_accept={full_accept} k={k} follow stats"
                );
                assert!(follow_stats.accepted <= follow_stats.drafted);
                assert!(follow_stats.replays <= follow_stats.verify_batches);
            }
        }
    }

    /// Contract 13 real-model gate (ignored; run in release with
    /// `-- --ignored --nocapture`): MTP-on and MTP-off greedy token streams
    /// are identical for 3 prompts x n_max 1..3 over 64 generated tokens each,
    /// and per-turn acceptance statistics are printed.
    #[test]
    #[ignore = "real model: needs models/qwen3.5-0.8b-q4_0.gguf; run --release -- --ignored --nocapture"]
    fn qwen35_real_model_mtp_matches_plain_greedy_64_tokens() {
        use crate::conversation::Conversation;
        use crate::{Sampler, SamplerConfig};
        #[cfg(target_arch = "aarch64")]
        use backend_aarch64::Aarch64;
        #[cfg(target_arch = "aarch64")]
        use platform_api::CpuFeatures;
        use tokenizer::Tokenizer;

        struct Aggregate {
            drafted: u64,
            accepted: u64,
            verify_batches: u64,
            replays: u64,
        }
        impl Aggregate {
            fn add(&mut self, s: crate::conversation::MtpStats) {
                self.drafted = self.drafted.saturating_add(s.drafted);
                self.accepted = self.accepted.saturating_add(s.accepted);
                self.verify_batches = self.verify_batches.saturating_add(s.verify_batches);
                self.replays = self.replays.saturating_add(s.replays);
            }
        }

        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let Some(path) = [
            root.join("models/qwen3.5-0.8b-q4_0.gguf"),
            root.join("tools/models/.cache/models/qwen3.5-0.8b-q4_0.gguf"),
        ]
        .into_iter()
        .find(|p| p.exists()) else {
            std::println!("skip: qwen3.5-0.8b-q4_0.gguf not found");
            return;
        };

        let bytes: &'static mut [u8] =
            std::boxed::Box::leak(std::fs::read(&path).unwrap().into_boxed_slice());
        #[cfg(target_arch = "aarch64")]
        let proof = {
            let proof =
                crate::repack_q4_0x4(&mut [&mut bytes[..]], &Limits::default(), &mut || true)
                    .unwrap();
            Some(proof)
        };
        #[cfg(not(target_arch = "aarch64"))]
        let _ = &bytes;
        let g = Gguf::parse(&bytes[..], &Limits::default()).unwrap();
        let tokenizer = Tokenizer::from_gguf(&g).unwrap();
        #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
        let mut model = Model::load(&g).unwrap();
        #[cfg(target_arch = "aarch64")]
        model.adopt_q4_0x4(proof.as_ref().unwrap()).unwrap();
        assert!(model.is_qwen35());
        assert!(model.mtp_weights().is_some());

        #[cfg(target_arch = "aarch64")]
        let aarch64 = Aarch64::new(CpuFeatures {
            neon: true,
            fp16: true,
            dotprod: true,
            i8mm: false,
            sve: false,
        });
        #[cfg(target_arch = "aarch64")]
        let backend: &dyn compute::Backend = &aarch64;
        #[cfg(not(target_arch = "aarch64"))]
        let scalar = Scalar;
        #[cfg(not(target_arch = "aarch64"))]
        let backend: &dyn compute::Backend = &scalar;
        let pool = InlinePool;
        let sampler = || Sampler::new(SamplerConfig::GREEDY, model.config.vocab_size);
        let end_turn = tokenizer.token_id("<|im_end|>");
        let prompts = [
            "Once upon a time",
            "The capital of France is",
            "In a small village",
        ];
        const GEN: usize = 64;

        let mut aggregate = Aggregate {
            drafted: 0,
            accepted: 0,
            verify_batches: 0,
            replays: 0,
        };
        for (pi, prompt_text) in prompts.iter().enumerate() {
            let mut prompt = Vec::new();
            tokenizer
                .encode(prompt_text, false, 32, &mut prompt)
                .unwrap();
            assert!(!prompt.is_empty(), "empty tokenized prompt {pi}");
            let context_len = prompt.len() + GEN + 8;
            let opts = SessionOptions {
                kv_type: crate::KvType::F32,
                context_len,
                max_bytes: u64::MAX,
            };
            for n_max in [1usize, 2, 3] {
                let mut plain = Conversation::new(
                    Session::new(&model, opts).unwrap(),
                    backend,
                    &pool,
                    sampler(),
                    end_turn,
                );
                let mut mtp = Conversation::new(
                    Session::new(&model, opts).unwrap(),
                    backend,
                    &pool,
                    sampler(),
                    end_turn,
                );
                mtp.enable_mtp(n_max).unwrap();
                plain.begin_user_turn(&prompt).unwrap();
                mtp.begin_user_turn(&prompt).unwrap();
                while plain.has_pending_prefill() || mtp.has_pending_prefill() {
                    assert_eq!(
                        plain.prefill_step(16).unwrap(),
                        mtp.prefill_step(16).unwrap()
                    );
                }
                let mut plain_tokens = Vec::with_capacity(GEN);
                let mut mtp_tokens = Vec::with_capacity(GEN);
                for step in 0..GEN {
                    let a = plain.decode_step().unwrap();
                    let b = mtp.decode_step().unwrap();
                    assert_eq!(
                        a, b,
                        "prompt={pi} ({prompt_text:?}) n_max={n_max} step={step} token mismatch"
                    );
                    plain_tokens.push(a);
                    mtp_tokens.push(b);
                }
                assert_eq!(plain_tokens, mtp_tokens);
                plain.finish_turn().unwrap();
                mtp.finish_turn().unwrap();
                assert_eq!(plain.position(), mtp.position());
                assert_eq!(plain.boundary(), mtp.boundary());
                let stats = mtp.mtp_stats();
                aggregate.add(stats);
                let rate = if stats.drafted == 0 {
                    0.0
                } else {
                    100.0 * stats.accepted as f64 / stats.drafted as f64
                };
                std::println!(
                    "real_mtp prompt={pi} n_max={n_max} tokens={GEN} tokens_identical=true drafted={} accepted={} verify_batches={} replays={} acceptance_pct={rate:.2}",
                    stats.drafted,
                    stats.accepted,
                    stats.verify_batches,
                    stats.replays
                );
            }
        }
        let agg_rate = if aggregate.drafted == 0 {
            0.0
        } else {
            100.0 * aggregate.accepted as f64 / aggregate.drafted as f64
        };
        std::println!(
            "real_mtp total prompts={} n_max=1..3 tokens_per_run={GEN} runs={} identical=true drafted={} accepted={} verify_batches={} replays={} acceptance_pct={agg_rate:.2}",
            prompts.len(),
            prompts.len() * 3,
            aggregate.drafted,
            aggregate.accepted,
            aggregate.verify_batches,
            aggregate.replays
        );
        assert!(aggregate.drafted > 0);
        assert!(aggregate.verify_batches > 0);
    }

    fn approx_slice(got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len());
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= tol,
                "index {i}: got {g}, want {w} (diff {})",
                (g - w).abs()
            );
        }
    }

    #[test]
    fn delta_net_math_helpers_hand_computed() {
        // L2 norm: x / sqrt(sum(x^2) + eps).
        let mut v = [3.0f32, 4.0];
        l2_norm_in_place(&mut v, 0.0);
        approx_slice(&v, &[0.6, 0.8], 1e-6);
        let mut v2 = [1.0f32, 1.0];
        l2_norm_in_place(&mut v2, 2.0);
        approx_slice(&v2, &[0.5, 0.5], 1e-6);

        // Causal conv channel state: weights [1, 2, 3] over [h0, h1, cur].
        let mut hist = [0.5f32, -1.0];
        let w = [1.0f32, 2.0, 3.0];
        assert!((conv_step(&mut hist, &w, 2.0) - 4.5).abs() < 1e-6);
        assert_eq!(hist, [-1.0, 2.0]);
        assert!((conv_step(&mut hist, &w, 1.0) - 6.0).abs() < 1e-6);
        assert_eq!(hist, [2.0, 1.0]);

        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!((softplus(0.0) - core::f32::consts::LN_2).abs() < 1e-5);
        assert!((softplus(25.0) - 25.0).abs() < 1e-6);
        assert!((silu(1.0) - 0.7310586).abs() < 1e-5);

        // Gated delta rule, state S = [[1,0],[0,2]] stored as M = S^T:
        // q=[1,1], k=[1,0], v=[3,4], beta=0.5, gate=0 (decay 1), S=2.
        // delta = [(3-1)*0.5, (4-0)*0.5] = [1,2]
        // M' = [[1+1,0],[0+2,2]] = [[2,0],[2,2]]
        // out[j] = dot(M' row j, q) / sqrt(2) = [2,4]/sqrt2 = [1.414214, 2.828427]
        let mut state = [1.0f32, 0.0, 0.0, 2.0];
        let q = [1.0f32, 1.0];
        let k = [1.0f32, 0.0];
        let vv = [3.0f32, 4.0];
        let mut delta = [0.0f32; 2];
        let mut out = [0.0f32; 2];
        Scalar.delta_net_step(&mut state, &q, &k, &vv, 0.5, 0.0, &mut delta, &mut out);
        assert_eq!(state, [2.0, 0.0, 2.0, 2.0]);
        assert!((delta[0] - 1.0).abs() < 1e-6 && (delta[1] - 2.0).abs() < 1e-6);
        approx_slice(
            &out,
            &[core::f32::consts::SQRT_2, 2.0 * core::f32::consts::SQRT_2],
            1e-5,
        );

        // Decay e^gate scales the whole matrix before the update.
        let mut state = [2.0f32, 0.0, 0.0, 2.0];
        Scalar.delta_net_step(
            &mut state,
            &q,
            &k,
            &vv,
            0.25,
            crate::math::ln_f64(0.5) as f32,
            &mut delta,
            &mut out,
        );
        // decay 0.5 -> M=[[1,0],[0,1]]; delta=[(3-1)*.25,(4-0)*.25]=[0.5,1]
        // M'=[[1.5,0],[1,1]]; out=[dot(row0,q), dot(row1,q)]/sqrt2=[1.5,2]/sqrt2
        approx_slice(&state, &[1.5, 0.0, 1.0, 1.0], 1e-5);
        approx_slice(&out, &[1.5 / 2.0f32.sqrt(), 2.0 / 2.0f32.sqrt()], 1e-5);
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        let mut b = vec![0u8; v.len() * 4];
        for (i, &x) in v.iter().enumerate() {
            b[i * 4..(i + 1) * 4].copy_from_slice(&x.to_le_bytes());
        }
        b
    }

    #[test]
    fn delta_net_layer_hand_computed_two_tokens() {
        // Tiny config: state 2, 1 group, 1 v-head, inner 2, conv kernel 2.
        let mut cfg = synthetic_config();
        cfg.dim = 4;
        cfg.hidden_dim = 1;
        cfg.rms_eps = 0.0;
        cfg.ssm = Qwen35Ssm {
            conv_kernel: 2,
            state_size: 2,
            groups: 1,
            v_heads: 1,
            inner: 2,
        };
        // Projections only read x[0] = 1, so their output equals the first
        // column values below.
        let qkvz_vals = [0.5f32, -0.25, 1.0, 0.5, 0.75, -0.5, 0.25, 0.5];
        let mut qkv_data = vec![0.0f32; 8 * 4];
        for (r, &v) in qkvz_vals.iter().enumerate() {
            qkv_data[r * 4] = v;
        }
        let qkv_bytes = f32_bytes(&qkv_data);
        let qkv_gate = WeightMatrix::new(GgmlType::F32, 8, 4, &qkv_bytes).unwrap();
        let mut ba_data = vec![0.0f32; 2 * 4];
        ba_data[0] = 0.2;
        ba_data[4] = -0.3;
        let ba_bytes = f32_bytes(&ba_data);
        let beta_alpha = WeightMatrix::new(GgmlType::F32, 2, 4, &ba_bytes).unwrap();
        let out_vals = [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, -1.0];
        let out_bytes = f32_bytes(&out_vals);
        let ssm_out = WeightMatrix::new(GgmlType::F32, 4, 2, &out_bytes).unwrap();
        let conv = {
            let mut c = Vec::new();
            for _ in 0..6 {
                c.push(0.5f32);
                c.push(1.0f32);
            }
            c
        };
        let lw = DeltaNetWeights {
            qkv_gate: WeightRef::Resident(qkv_gate),
            conv,
            ssm_a: vec![0.5],
            dt_bias: vec![0.1],
            beta_alpha: WeightRef::Resident(beta_alpha),
            gate_part: None,
            alpha_part: None,
            ssm_norm: vec![1.0, 2.0],
            ssm_out: WeightRef::Resident(ssm_out),
            slot: 0,
        };
        let backend = Scalar;
        let pool = InlinePool;
        let staging = crate::alloc_atomics(8).unwrap();
        let mut xb = vec![1.0f32, 0.0, 0.0, 0.0];
        let mut proj = vec![0.0f32; 8];
        let mut conv_buf = vec![0.0f32; 6];
        let mut ba = vec![0.0f32; 2];
        let mut q8 = vec![0u8; 64];
        let mut head_tmp = vec![0.0f32; 2];
        let mut delta = vec![0.0f32; 2];
        let mut rec_state = vec![0.0f32; 4];
        let mut conv_state = vec![0.0f32; 6];

        delta_net_layer(
            &cfg,
            &lw,
            &backend,
            &pool,
            &mut xb,
            &mut proj,
            &mut conv_buf,
            &mut ba,
            &mut q8,
            &mut head_tmp,
            &mut delta,
            &staging,
            &mut rec_state,
            &mut conv_state,
        );
        approx_slice(&xb, &[0.1863733, -0.3058937, -0.1195203, 0.3990803], 2e-5);
        approx_slice(&conv_state, &[0.5, -0.25, 1.0, 0.5, 0.75, -0.5], 1e-6);
        approx_slice(
            &rec_state,
            &[0.25769593, 0.10970751, -0.09549838, -0.04065601],
            2e-5,
        );

        // Second token with the same input x[0]=1: conv history and the
        // recurrent state both feed in.
        xb.copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        delta_net_layer(
            &cfg,
            &lw,
            &backend,
            &pool,
            &mut xb,
            &mut proj,
            &mut conv_buf,
            &mut ba,
            &mut q8,
            &mut head_tmp,
            &mut delta,
            &staging,
            &mut rec_state,
            &mut conv_state,
        );
        approx_slice(&xb, &[0.1900423, -0.2578390, -0.0677967, 0.3528602], 2e-5);
        approx_slice(
            &rec_state,
            &[0.58698649, 0.24741321, -0.17989520, -0.07605623],
            2e-5,
        );
    }

    #[test]
    fn rope_text_pairs_hand_computed() {
        let theta_scale = rope_theta_scale(10_000.0, 4);
        assert!(
            (theta_scale - 0.01).abs() < 1e-6,
            "theta_scale={theta_scale}"
        );
        let mut cache = [0.0f32; 4];
        rope_build_cache(1, 4, theta_scale, &mut cache);
        // Pair 0 angle = 1 rad; pair 1 angle = 0.01 rad.
        approx_slice(&cache[0..2], &[0.5403023, 0.9999500], 2e-6);
        approx_slice(&cache[2..4], &[0.8414710, 0.00999983], 2e-6);
        let mut v = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        apply_rope(&mut v, 4, &cache);
        // NeoX half-split: pairs (0,2) and (1,3) rotate; dims 4..8 untouched.
        approx_slice(
            &v,
            &[
                -1.9841106, 1.9599007, 2.4623779, 4.0197997, 5.0, 6.0, 7.0, 8.0,
            ],
            3e-6,
        );

        // pos 0 is the identity.
        let mut cache0 = [0.0f32; 4];
        rope_build_cache(0, 4, theta_scale, &mut cache0);
        let mut v0 = [1.0f32, 2.0, 3.0, 4.0];
        apply_rope(&mut v0, 4, &cache0);
        assert_eq!(v0, [1.0, 2.0, 3.0, 4.0]);

        // IMROPE sections [11,11,10,0] over 64 rope dims: llama.cpp's
        // ggml_mrope_cache_init picks temporal/height/width by sector, but
        // theta_t/h/w all advance by theta_scale every pair and all four
        // positions equal `pos`, so every pair sees pos * theta_scale^pair.
        let theta64 = rope_theta_scale(1e7, 64);
        let mut cache64 = [0.0f32; 64];
        rope_build_cache(5, 64, theta64, &mut cache64);
        let base = 1e7f64;
        for pair in 0..32usize {
            let angle = 5.0 * base.powf(-2.0 / 64.0).powi(pair as i32);
            let (sin_w, cos_w) = angle.sin_cos();
            assert!(
                (f64::from(cache64[pair]) - cos_w).abs() < 3e-6,
                "pair {pair} cos"
            );
            assert!(
                (f64::from(cache64[32 + pair]) - sin_w).abs() < 3e-6,
                "pair {pair} sin"
            );
        }
    }

    #[test]
    fn gated_attention_layer_hand_computed_two_tokens() {
        let mut cfg = synthetic_config();
        cfg.dim = 4;
        cfg.hidden_dim = 1;
        cfg.n_heads = 2;
        cfg.n_kv_heads = 1;
        cfg.head_dim = 4;
        cfg.rope_dims = 2;
        cfg.rope_theta = 1.0;
        cfg.rms_eps = 0.0;

        // Projection outputs per input basis vector: col0 is token 0's x,
        // col1 is token 1's x. q/gate: head0 q=[1,0,0,0], head1 q=[0,1,0,0],
        // gates all zero (sigmoid 0.5). k=[1,0,0,0] both tokens.
        // v col0=[1,2,3,4], col1=[1,0,0,0].
        let q_col = [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let mut q_data = vec![0.0f32; 16 * 4];
        for r in 0..16 {
            q_data[r * 4] = q_col[r];
            q_data[r * 4 + 1] = q_col[r];
        }
        let q_bytes = f32_bytes(&q_data);
        let q = WeightMatrix::new(GgmlType::F32, 16, 4, &q_bytes).unwrap();
        let k_col = [1.0f32, 0.0, 0.0, 0.0];
        let mut k_data = vec![0.0f32; 4 * 4];
        for r in 0..4 {
            k_data[r * 4] = k_col[r];
            k_data[r * 4 + 1] = k_col[r];
        }
        let k_bytes = f32_bytes(&k_data);
        let k = WeightMatrix::new(GgmlType::F32, 4, 4, &k_bytes).unwrap();
        let v0 = [1.0f32, 2.0, 3.0, 4.0];
        let v1 = [1.0f32, 0.0, 0.0, 0.0];
        let mut v_data = vec![0.0f32; 4 * 4];
        for r in 0..4 {
            v_data[r * 4] = v0[r];
            v_data[r * 4 + 1] = v1[r];
        }
        let v_bytes = f32_bytes(&v_data);
        let v = WeightMatrix::new(GgmlType::F32, 4, 4, &v_bytes).unwrap();
        let mut out_data = vec![0.0f32; 4 * 8];
        for r in 0..4 {
            out_data[r * 8 + r] = 1.0;
            out_data[r * 8 + 4 + r] = 1.0;
        }
        let out_bytes = f32_bytes(&out_data);
        let out = WeightMatrix::new(GgmlType::F32, 4, 8, &out_bytes).unwrap();
        let aw = AttnWeights {
            q: WeightRef::Resident(q),
            k: WeightRef::Resident(k),
            v: WeightRef::Resident(v),
            q_norm: vec![1.0; 4],
            k_norm: vec![1.0; 4],
            out: WeightRef::Resident(out),
            slot: 0,
        };

        let backend = Scalar;
        let pool = InlinePool;
        let staging = crate::alloc_atomics(16).unwrap();
        let ctx = 4usize;
        let mut kv = vec![0.0f32; 2 * ctx * 4];
        let mut proj = vec![0.0f32; 16];
        let mut q_buf = vec![0.0f32; 8];
        let mut k_buf = vec![0.0f32; 4];
        let mut v_buf = vec![0.0f32; 4];
        let mut scores = vec![0.0f32; ctx];
        let mut head_tmp = vec![0.0f32; 4];
        let mut rope = vec![0.0f32; 2];
        let mut q8 = vec![0u8; 64];
        let theta_scale = rope_theta_scale(cfg.rope_theta, cfg.rope_dims);

        // Token 0 at pos 0: RoPE is identity, single position softmax = 1.
        let mut xb = vec![1.0f32, 0.0, 0.0, 0.0];
        attention_layer(
            &cfg,
            &aw,
            &backend,
            &pool,
            &mut xb,
            0,
            ctx,
            theta_scale,
            &mut kv,
            &mut proj,
            &mut q_buf,
            &mut k_buf,
            &mut v_buf,
            &mut scores,
            &mut head_tmp,
            &mut rope,
            &mut q8,
            &staging,
        );
        approx_slice(&xb, &[1.0, 2.0, 3.0, 4.0], 2e-5);
        // Cached K (pos 0) and V layout: [kv_head][ctx][head_dim].
        approx_slice(&kv[0..4], &[2.0, 0.0, 0.0, 0.0], 1e-6);
        approx_slice(&kv[ctx * 4..ctx * 4 + 4], &[1.0, 2.0, 3.0, 4.0], 1e-6);

        // Token 1 at pos 1: RoPE rotates the (dim0, dim1) pair by 1 rad.
        // q0=[2c,2s,0,0], q1=[-2s,2c,0,0], k1=[2c,2s,0,0]. The score scale
        // is 1/sqrt(4)=0.5, softmax covers cached pos 0 and pos 1, and the
        // output is gated by sigmoid(0)=0.5.
        let mut xb1 = vec![0.0f32, 1.0, 0.0, 0.0];
        attention_layer(
            &cfg,
            &aw,
            &backend,
            &pool,
            &mut xb1,
            1,
            ctx,
            theta_scale,
            &mut kv,
            &mut proj,
            &mut q_buf,
            &mut k_buf,
            &mut v_buf,
            &mut scores,
            &mut head_tmp,
            &mut rope,
            &mut q8,
            &staging,
        );
        approx_slice(&xb1, &[1.0, 0.4417874, 0.6626811, 0.8835748], 3e-5);
        approx_slice(&kv[4..8], &[1.0806046, 1.6829420, 0.0, 0.0], 2e-6);
        approx_slice(&kv[ctx * 4 + 4..ctx * 4 + 8], &[1.0, 0.0, 0.0, 0.0], 1e-6);
    }

    /// Sequential multi-worker pool: reports `N` workers and invokes every
    /// task (on the calling thread) so the split code path is exercised
    /// deterministically without threads.
    struct SeqPool<const N: usize>;
    impl<const N: usize> WorkerPool for SeqPool<N> {
        fn workers(&self) -> usize {
            N
        }
        fn run(&self, n_tasks: usize, f: &(dyn Fn(usize) + Sync)) {
            for i in 0..n_tasks {
                f(i);
            }
        }
    }

    #[test]
    fn workers_1_2_3_4_bit_identical() {
        let cfg = synthetic_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load_qwen35_with_config(&g, cfg).unwrap();
        let backend = Scalar;
        let opts = SessionOptions {
            kv_type: crate::KvType::F32,
            context_len: 8,
            max_bytes: u64::MAX,
        };
        let plan = Session::plan(&model, &opts).unwrap();
        let rec_len = (plan.recurrent_state_bytes() / 4) as usize;
        let conv_len = (plan.conv_history_bytes() / 4) as usize;
        let prompt = [1u32, 2, 5, 7];
        let run = |pool: &dyn platform_api::WorkerPool| {
            let mut s = Session::new(&model, opts).unwrap();
            s.prefill(&prompt, &backend, pool, &mut NoHook).unwrap();
            let logits_bits = |s: &Session<'_, '_>| -> Vec<u32> {
                s.logits().iter().map(|x| x.to_bits()).collect()
            };
            let state_bits = |s: &Session<'_, '_>| -> (Vec<u32>, Vec<u32>) {
                let mut rec = vec![0f32; rec_len];
                let mut conv = vec![0f32; conv_len];
                assert!(s.copy_qwen35_recurrent_state(&mut rec, &mut conv));
                (
                    rec.iter().map(|x| x.to_bits()).collect(),
                    conv.iter().map(|x| x.to_bits()).collect(),
                )
            };
            let mut tokens = Vec::new();
            let mut logits = vec![logits_bits(&s)];
            let mut states = vec![state_bits(&s)];
            for _ in 0..4 {
                let tok = greedy_token(s.logits());
                tokens.push(tok);
                s.decode(tok, &backend, pool, &mut NoHook).unwrap();
                logits.push(logits_bits(&s));
                states.push(state_bits(&s));
            }
            (tokens, logits, states)
        };
        let expected = run(&InlinePool);
        let seq2 = SeqPool::<2>;
        let seq3 = SeqPool::<3>;
        let seq4 = SeqPool::<4>;
        let pools: [&dyn platform_api::WorkerPool; 6] = [
            &seq2,
            &seq3,
            &seq4,
            &ThreadedPool { workers: 2 },
            &ThreadedPool { workers: 3 },
            &ThreadedPool { workers: 4 },
        ];
        for pool in pools {
            let got = run(pool);
            assert_eq!(got.0, expected.0, "greedy tokens differ");
            assert_eq!(got.1, expected.1, "logits bytes differ");
            assert_eq!(got.2, expected.2, "recurrent/conv state bytes differ");
        }
    }

    struct MemShard(Vec<u8>);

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

    fn greedy_token(logits: &[f32]) -> u32 {
        let mut best = 0usize;
        for (i, &v) in logits.iter().enumerate().skip(1) {
            if v > logits[best] {
                best = i;
            }
        }
        best as u32
    }

    #[test]
    fn synthetic_paged_qwen35_matches_resident_tokens_and_logits() {
        let cfg = synthetic_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let resident = Model::load(&g).unwrap();
        assert!(resident.is_qwen35());
        assert!(!resident.is_paged());
        let budget = 512u64;
        let frame = 128u32;
        let mut provider = paged_weights::PagedWeights::open(
            alloc::boxed::Box::new(MemShard(bytes.clone())),
            paged_weights::CacheConfig {
                budget_bytes: budget,
                max_frame_bytes: frame,
            },
            &paged_weights::HeaderLimits::default(),
        )
        .unwrap();
        let mut paged = Model::load_paged(&mut provider).unwrap();
        assert!(paged.is_qwen35());
        assert!(paged.is_paged());
        assert_eq!(paged.config, resident.config);
        assert_eq!(paged.weight_bytes(), resident.weight_bytes());
        assert!(paged.weight_bytes() > budget);
        assert!(matches!(
            paged.adopt_q4_0x4(&crate::Q4x4Repacked::default()),
            Err(InferenceError::Model(GgufError::InvalidConfig(_)))
        ));
        let backend = Scalar;
        let pool = ThreadedPool { workers: 4 };
        // 20 tokens > BATCH (16): exercises two prefill chunks plus decode.
        let prompt: Vec<u32> = (0..20).map(|i| ((i * 3 + 1) % VOCAB) as u32).collect();
        let gen_tokens = 8usize;
        let opts = SessionOptions {
            kv_type: crate::KvType::F32,
            context_len: MAX_SEQ,
            max_bytes: u64::MAX,
        };
        let mut rs = Session::new(&resident, opts).unwrap();
        let mut ps = Session::new(&paged, opts).unwrap();
        let mut hook = NoHook;
        rs.prefill(&prompt, &backend, &pool, &mut hook).unwrap();
        ps.prefill_paged(&prompt, &backend, &pool, &mut hook, &mut provider)
            .unwrap();
        let mut max_diff = 0f32;
        for (a, b) in rs.logits().iter().zip(ps.logits()) {
            max_diff = max_diff.max((a - b).abs());
        }
        let mut r_tokens = Vec::new();
        let mut p_tokens = Vec::new();
        r_tokens.push(greedy_token(rs.logits()));
        p_tokens.push(greedy_token(ps.logits()));
        for _ in 0..gen_tokens {
            let rt = *r_tokens.last().unwrap();
            let pt = *p_tokens.last().unwrap();
            rs.decode(rt, &backend, &pool, &mut hook).unwrap();
            ps.decode_paged(pt, &backend, &pool, &mut hook, &mut provider)
                .unwrap();
            for (a, b) in rs.logits().iter().zip(ps.logits()) {
                max_diff = max_diff.max((a - b).abs());
            }
            r_tokens.push(greedy_token(rs.logits()));
            p_tokens.push(greedy_token(ps.logits()));
        }
        assert_eq!(r_tokens, p_tokens, "paged token ids must match resident");
        assert!(max_diff <= 1e-5, "max logit abs diff too large: {max_diff}");
        let stats = provider.stats();
        let resident_bytes = provider.resident_bytes();
        std::println!(
            "synthetic paged qwen35: max_logit_abs_diff={max_diff} hits={} misses={} evictions={} reads={} bytes_read={} peak_resident_bytes={} small_weight_bytes={} metadata_bytes={} model_weight_bytes={}",
            stats.hits,
            stats.misses,
            stats.evictions,
            stats.reads,
            stats.bytes_read,
            resident_bytes.peak_resident_bytes,
            stats.small_weight_bytes,
            stats.metadata_bytes,
            paged.weight_bytes()
        );
        assert!(stats.misses > 0);
        assert!(stats.evictions > 0);
        assert_eq!(stats.pinned_bytes, 0);
        assert!(stats.cache_live_bytes <= budget);
        assert!(resident_bytes.peak_resident_bytes < paged.weight_bytes());

        // Cancellation on a paged Qwen3.5 decode resets the recurrent session
        // (matching the resident path's recovery semantics) and leaks no pins.
        struct CancelAtLayer1;
        impl crate::StepHook for CancelAtLayer1 {
            fn between_layers(&mut self, layer: usize) -> bool {
                layer < 1
            }
        }
        assert!(ps.position() > 0);
        assert_eq!(
            ps.decode_paged(0, &backend, &pool, &mut CancelAtLayer1, &mut provider)
                .unwrap_err(),
            InferenceError::Cancelled
        );
        assert_eq!(ps.position(), 0);
        assert_eq!(provider.stats().pinned_bytes, 0);
    }

    /// Loyal-shaped recurrent geometry: `v_heads = 3 * groups`, widths that
    /// are multiples of 32 so the `Q8_0` variant exercises quantized inputs.
    fn split_config() -> Qwen35Config {
        let mut cfg = synthetic_config();
        cfg.dim = 32;
        cfg.ssm = Qwen35Ssm {
            conv_kernel: CONV_KERNEL,
            state_size: 16,
            groups: 2,
            v_heads: 6,
            inner: 96,
        };
        cfg
    }

    fn open_paged(bytes: &[u8]) -> paged_weights::PagedWeights<'static> {
        paged_weights::PagedWeights::open(
            alloc::boxed::Box::new(MemShard(bytes.to_vec())),
            paged_weights::CacheConfig {
                budget_bytes: 16 * 1024,
                max_frame_bytes: 4 * 1024,
            },
            &paged_weights::HeaderLimits::default(),
        )
        .unwrap()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Prefill (two chunks), decode, a verify batch, a snapshot rollback and
    /// replay; returns every logits, hidden and recurrent/conv state bit.
    fn split_trace(
        model: &Model<'_>,
        mut provider: Option<&mut paged_weights::PagedWeights<'_>>,
        pool: &dyn WorkerPool,
    ) -> Vec<Vec<u32>> {
        use crate::checkpoint::SpeculativeSnapshot;
        let opts = SessionOptions {
            kv_type: crate::KvType::F32,
            context_len: MAX_SEQ,
            max_bytes: u64::MAX,
        };
        let plan = Session::plan(model, &opts).unwrap();
        let mut s = Session::new(model, opts).unwrap();
        let mut rec = vec![0f32; (plan.recurrent_state_bytes() / 4) as usize];
        let mut conv = vec![0f32; (plan.conv_history_bytes() / 4) as usize];
        let mut out = Vec::new();
        let mut record = |s: &Session<'_, '_>, out: &mut Vec<Vec<u32>>| {
            assert!(s.copy_qwen35_recurrent_state(&mut rec, &mut conv));
            out.push(bits(s.logits()));
            out.push(bits(&rec));
            out.push(bits(&conv));
        };
        let prompt: Vec<u32> = (0..19).map(|i| ((i * 3 + 1) % VOCAB) as u32).collect();
        match provider.as_deref_mut() {
            Some(p) => s
                .prefill_paged(&prompt, &Scalar, pool, &mut NoHook, p)
                .unwrap(),
            None => s.prefill(&prompt, &Scalar, pool, &mut NoHook).unwrap(),
        };
        record(&s, &mut out);
        for t in [3u32, 1] {
            match provider.as_deref_mut() {
                Some(p) => s.decode_paged(t, &Scalar, pool, &mut NoHook, p).unwrap(),
                None => s.decode(t, &Scalar, pool, &mut NoHook).unwrap(),
            };
            record(&s, &mut out);
        }
        // Batched verify and checkpoint/rollback are resident-only paths.
        if provider.is_none() {
            let snapshot_plan = SpeculativeSnapshot::plan(model);
            let mut snap = SpeculativeSnapshot::try_alloc(snapshot_plan, None, None)
                .0
                .unwrap();
            assert!(snap.capture(&s));
            let tokens = [2u32, 4, 6, 5, 0];
            let mut h = vec![0f32; tokens.len() * model.config.dim];
            let mut argmax = vec![0u32; tokens.len()];
            s.verify_batch(&tokens, &Scalar, pool, &mut NoHook, &mut h, &mut argmax)
                .unwrap();
            out.push(bits(&h));
            out.push(argmax);
            record(&s, &mut out);
            assert!(snap.restore(&mut s));
            record(&s, &mut out);
            s.decode(7, &Scalar, pool, &mut NoHook).unwrap();
            record(&s, &mut out);
        }
        out
    }

    #[test]
    fn split_projections_match_merged_bit_for_bit() {
        let cfg = split_config();
        for q8 in [false, true] {
            let merged = build_synthetic_gguf_with(&cfg, &|_| {}, q8);
            let split = build_synthetic_gguf_with(&cfg, &|e| split_entries(&cfg, e), q8);
            let gm = Gguf::parse(&merged, &Limits::default()).unwrap();
            let gs = Gguf::parse(&split, &Limits::default()).unwrap();
            assert!(gs.tensor("blk.0.attn_qkv_gate.weight").is_none());
            assert_eq!(gs.tensor("blk.0.attn_gate.weight").unwrap().dims[1], 96);
            assert_eq!(gs.tensor("blk.0.ssm_alpha.weight").unwrap().dims[1], 6);
            // `load` runs the header validation; `load_paged` repeats it.
            let mm = Model::load(&gm).unwrap();
            let ms = Model::load(&gs).unwrap();
            assert_eq!(mm.weight_bytes(), ms.weight_bytes());
            let opts = SessionOptions {
                kv_type: crate::KvType::F32,
                context_len: MAX_SEQ,
                max_bytes: u64::MAX,
            };
            let (pm, ps) = (
                Session::plan(&mm, &opts).unwrap(),
                Session::plan(&ms, &opts).unwrap(),
            );
            assert_eq!(pm.total_bytes(), ps.total_bytes(), "no extra scratch");
            let expected = split_trace(&mm, None, &InlinePool);
            let mut provider = open_paged(&merged);
            let paged_model = Model::load_paged(&mut provider).unwrap();
            let expected_paged = split_trace(&paged_model, Some(&mut provider), &InlinePool);
            let pools: [&dyn WorkerPool; 3] = [
                &InlinePool,
                &ThreadedPool { workers: 3 },
                &ThreadedPool { workers: 4 },
            ];
            for pool in pools {
                assert_eq!(split_trace(&ms, None, pool), expected, "q8={q8}");
                let mut provider = open_paged(&split);
                let paged_model = Model::load_paged(&mut provider).unwrap();
                assert_eq!(paged_model.weight_bytes(), ms.weight_bytes());
                assert_eq!(
                    split_trace(&paged_model, Some(&mut provider), pool),
                    expected_paged,
                    "paged q8={q8}"
                );
                assert_eq!(provider.stats().pinned_bytes, 0);
            }
            // Paged prefill/decode agree with the resident run of the same file.
            assert_eq!(expected_paged[..], expected[..expected_paged.len()]);
        }
    }

    /// Loads resident (bypassing header validation) and paged, returning both
    /// errors.
    fn split_load_errors(cfg: &Qwen35Config, edit: &dyn Fn(&mut Vec<Entry>)) -> [GgufError; 2] {
        let bytes = build_synthetic_gguf_with(cfg, edit, false);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model_error = |e: InferenceError| match e {
            InferenceError::Model(e) => e,
            other => panic!("unexpected error {other:?}"),
        };
        let resident = model_error(Model::load_qwen35_with_config(&g, *cfg).err().unwrap());
        let paged = paged_weights::PagedWeights::open(
            alloc::boxed::Box::new(MemShard(bytes.clone())),
            paged_weights::CacheConfig {
                budget_bytes: 16 * 1024,
                max_frame_bytes: 4 * 1024,
            },
            &paged_weights::HeaderLimits::default(),
        );
        // The paged header runs the same shape validation at open.
        let paged = match paged {
            Ok(mut p) => model_error(Model::load_paged(&mut p).err().unwrap()),
            Err(e) => model_error(crate::weights::map_paged_error(e)),
        };
        [resident, paged]
    }

    #[test]
    fn split_projection_layout_errors() {
        let cfg = split_config();
        for (merged, first, second) in [
            ("attn_qkv_gate", "attn_qkv", "attn_gate"),
            ("ssm_beta_alpha", "ssm_beta", "ssm_alpha"),
        ] {
            let name = |kind: &str| format!("blk.0.{kind}.weight");
            // Both forms present: the whole pair, or just one half of it.
            for extra in [first, second] {
                let both = split_load_errors(&cfg, &|e| {
                    let mut split = e.clone();
                    split_entries(&cfg, &mut split);
                    let entry = split.into_iter().find(|x| x.0 == name(extra)).unwrap();
                    e.push(entry);
                });
                for err in both {
                    assert!(
                        matches!(err, GgufError::InvalidConfig(_)),
                        "{extra}: {err:?}"
                    );
                }
            }
            // Half of a pair, and neither form.
            for drop in [&[first][..], &[second], &[first, second]] {
                let got = split_load_errors(&cfg, &|e| {
                    split_entries(&cfg, e);
                    e.retain(|x| drop.iter().all(|k| x.0 != name(k)));
                });
                assert_eq!(got, [GgufError::MissingTensor; 2], "{merged} {drop:?}");
            }
            // Wrong shapes: one row short, on either half.
            for half in [first, second] {
                let got = split_load_errors(&cfg, &|e| {
                    split_entries(&cfg, e);
                    let x = e.iter_mut().find(|x| x.0 == name(half)).unwrap();
                    x.1[1] -= 1;
                    x.2.truncate(x.1[0] as usize * x.1[1] as usize);
                });
                // The paged header reports shape mismatches in its own words.
                let want = [
                    GgufError::BadTensorShape,
                    GgufError::InvalidConfig("tensor shape"),
                ];
                assert_eq!(got, want, "{half}");
            }
        }
    }

    #[test]
    fn absent_mtp_block_loads_without_mtp_and_partial_is_refused() {
        let cfg = synthetic_mtp_config();
        let absent =
            build_synthetic_gguf_with(&cfg, &|e| e.retain(|x| !x.0.starts_with("blk.2.")), false);
        let g = Gguf::parse(&absent, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        assert!(model.mtp_weights().is_none());
        let mut conv = qwen_conversation(&model, MAX_SEQ, &Scalar, &InlinePool);
        assert_eq!(
            conv.enable_mtp(2).unwrap_err(),
            crate::conversation::MtpRefusal::NoHead
        );
        let mut provider = open_paged(&absent);
        assert!(Model::load_paged(&mut provider)
            .unwrap()
            .mtp_weights()
            .is_none());

        for drop in ["blk.2.nextn.hnorm.weight", "blk.2.attn_q.weight"] {
            let partial = build_synthetic_gguf_with(&cfg, &|e| e.retain(|x| x.0 != drop), false);
            let g = Gguf::parse(&partial, &Limits::default()).unwrap();
            assert_eq!(
                Model::load(&g).err().unwrap(),
                InferenceError::Model(GgufError::MissingTensor),
                "{drop}"
            );
        }
        // A single surviving block tensor is still a partial block.
        let lone = build_synthetic_gguf_with(
            &cfg,
            &|e| e.retain(|x| !x.0.starts_with("blk.2.") || x.0 == "blk.2.attn_norm.weight"),
            false,
        );
        let g = Gguf::parse(&lone, &Limits::default()).unwrap();
        assert!(Model::load(&g).is_err());
    }

    #[test]
    fn read_only_visitor_includes_mtp_own_matrices() {
        let cfg = synthetic_mtp_config();
        let bytes = build_synthetic_gguf(&cfg);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let mut model = Model::load_qwen35_with_config(&g, cfg).unwrap();
        let mut ro_count = 0usize;
        let mut ro_bytes = 0u64;
        model
            .for_each_matrix(&mut |m| {
                ro_count += 1;
                ro_bytes += m.data().len() as u64;
                Ok(())
            })
            .unwrap();
        let mut rw_count = 0usize;
        let mut rw_bytes = 0u64;
        model
            .for_each_matrix_mut(&mut |m| {
                rw_count += 1;
                rw_bytes += m.data().len() as u64;
                Ok(())
            })
            .unwrap();
        assert_eq!(ro_count, rw_count);
        assert_eq!(ro_bytes, rw_bytes);
        // Trunk: token_embd + output (2) + recurrent layer (6) + attention
        // layer (7) = 15; MTP own matrices: 8 = 23 total.
        assert_eq!(ro_count, 23);
        assert!(ro_bytes > 0);
    }
}

/// Phase 20 C1: writes our per-layer hidden states for a prompt in the
/// `tools/models/ref_layers.cpp` format. Run explicitly:
/// `BMLLM_TRACE_MODEL=models/qwen3.5-0.8b-q4_0.gguf BMLLM_TRACE_IDS=1,2,3
///  BMLLM_TRACE_OUT=/path/ours.bin cargo test --release -p inference-core
///  --lib qwen35::trace_dump -- --ignored`
#[cfg(test)]
mod trace_dump {
    extern crate std;
    use alloc::vec::Vec;
    use std::io::Write;

    #[test]
    #[ignore]
    fn dump_layers() {
        let model_path = std::env::var("BMLLM_TRACE_MODEL").expect("BMLLM_TRACE_MODEL");
        let ids: Vec<u32> = std::env::var("BMLLM_TRACE_IDS")
            .expect("BMLLM_TRACE_IDS")
            .split(',')
            .map(|t| t.trim().parse().unwrap())
            .collect();
        let out = std::env::var("BMLLM_TRACE_OUT").expect("BMLLM_TRACE_OUT");
        let bytes = std::fs::read(&model_path).unwrap();
        let gguf = model_format::Gguf::parse(&bytes, &model_format::Limits::default()).unwrap();
        let model = crate::Model::load(&gguf).unwrap();
        let mut session = crate::Session::new(
            &model,
            crate::SessionOptions {
                kv_type: crate::KvType::F32,
                context_len: 512,
                max_bytes: u64::MAX,
            },
        )
        .unwrap();
        let scalar = backend_scalar::Scalar;
        let neon = backend_aarch64::Aarch64::new(platform_api::CpuFeatures {
            neon: cfg!(target_arch = "aarch64"),
            fp16: cfg!(target_arch = "aarch64"),
            dotprod: cfg!(target_arch = "aarch64"),
            i8mm: false,
            sve: false,
        });
        let backend: &dyn compute::Backend = if std::env::var_os("BMLLM_TRACE_NEON").is_some() {
            &neon
        } else {
            &scalar
        };
        let pool = platform_api::InlinePool;
        super::trace::start();
        session
            .prefill(&ids, backend, &pool, &mut crate::NoHook)
            .unwrap();
        let rows = super::trace::take();
        // Prefill runs in chunks: concatenate each name's rows in order.
        let mut merged: Vec<super::trace::Capture> = Vec::new();
        for (name, row, data) in rows {
            if let Some(m) = merged.iter_mut().find(|m| m.0 == name) {
                m.2.extend_from_slice(&data);
            } else {
                merged.push((name, row, data));
            }
        }
        let mut f = std::fs::File::create(&out).unwrap();
        for (name, row, data) in merged {
            f.write_all(&(name.len() as u32).to_le_bytes()).unwrap();
            f.write_all(name.as_bytes()).unwrap();
            f.write_all(&(row as u32).to_le_bytes()).unwrap();
            f.write_all(&((data.len() / row) as u32).to_le_bytes())
                .unwrap();
            for v in data {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
    }
}

#[cfg(test)]
#[path = "qwen35_rotation_tests.rs"]
mod rotation_tests;

#[cfg(test)]
#[path = "qwen35_oracle_tests.rs"]
mod oracle_tests;
