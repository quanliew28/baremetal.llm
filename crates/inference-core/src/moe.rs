//! Mixture-of-Experts (MoE) routing and expert FFN helpers (Phase 20G G2).
//!
//! Architecture-independent core: deterministic router gating/top-k/norm
//! (`route`), zero-copy views over resident 3-D expert stacks
//! (`ExpertTensorRef`), and routed/shared expert FFNs that call the existing
//! `backend-api`/`compute` kernels. All caller-side work uses stack arrays and
//! borrowed slices; no allocation happens on the per-token path.
//!
//! Step 2 scope: resident 3-D F32/F16/Q4_0/Q8_0 expert tensors. Step 3 adds
//! paged expert tensors resolved through `paged_weights` (expert row spans,
//! tiled zero-copy pins and top-k prefetch); architecture wiring is a later
//! step (see docs/phase20/moe.md).

use alloc::vec::Vec;
use backend_api::CpuExecutor;
use compute::math::expf;
use compute::{Backend, GgmlType, WeightMatrix, Q8_0_BLOCK_BYTES, QK};
use model_format::{Gguf, TensorInfo};
use paged_weights::{
    CancelToken, ExpertMatrixDesc, ExpertRowSpan, PagedError, PagedWeights, TensorId,
};

use crate::{paged_accel, AcceleratorState, InferenceError, PlacementPhase, MAX_BACKENDS};

/// Maximum number of experts accepted in a MoE layer (matches llama.cpp
/// `LLAMA_MAX_EXPERTS` at the pinned reference).
pub const MOE_MAX_EXPERTS: usize = 1024;
/// Maximum number of selected experts (top-k) accepted by [`route`].
pub const MOE_MAX_TOP_K: usize = 32;
/// llama.cpp's lower clamp for the selected-weight normalisation sum
/// (`src/llama-graph.cpp:2572`).
pub const MOE_WEIGHT_NORM_EPS: f32 = 6.103_515_6e-5;

/// Router gating function variants from the pinned llama.cpp reference
/// (`src/llama-graph.cpp:2462-2478`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatingFunc {
    /// Stable softmax over all experts. Qwen2MoE, Qwen3MoE, Qwen35MoE and
    /// GraniteMoE use this variant.
    Softmax,
    /// Element-wise `1 / (1 + exp(-x))` over all experts.
    Sigmoid,
    /// Recognised reference variant, rejected in step 2.
    SoftmaxWeight,
    /// Recognised reference variant, rejected in step 2.
    SqrtSoftplus,
}

/// Validated MoE layer configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeConfig {
    /// Number of routed experts (`1..=MOE_MAX_EXPERTS`).
    pub n_expert: u16,
    /// Number of experts selected per token (`1..=min(n_expert,
    /// MOE_MAX_TOP_K)`).
    pub n_expert_used: u16,
    /// Expert intermediate width (`ffn_*_exps` rows / down columns).
    pub n_ff_exp: u32,
    /// Shared-expert intermediate width; `0` means no shared expert.
    pub n_ff_shexp: u32,
    /// Router gating function.
    pub gating: GatingFunc,
    /// Normalise the selected weights to sum to 1 (`norm_w` in llama.cpp).
    pub norm_topk: bool,
    /// Multiplier applied after normalisation; `0.0` or `1.0` means no scaling
    /// (matching llama.cpp's `expert_weights_scale` convention).
    pub weight_scale: f32,
    /// When true the shared expert output is multiplied by
    /// `sigmoid(dot(ffn_gate_inp_shexp, x))`; when false it is added un-gated.
    pub shared_gate: bool,
}

impl MoeConfig {
    /// Checks configuration bounds and rejects unsupported gating variants
    /// (typed error, never a panic).
    pub fn validate(&self) -> Result<(), MoeError> {
        if self.n_expert == 0 || usize::from(self.n_expert) > MOE_MAX_EXPERTS {
            return Err(MoeError::InvalidConfig("n_expert"));
        }
        if self.n_expert_used == 0
            || self.n_expert_used > self.n_expert
            || usize::from(self.n_expert_used) > MOE_MAX_TOP_K
        {
            return Err(MoeError::InvalidConfig("n_expert_used"));
        }
        if self.n_ff_exp == 0 {
            return Err(MoeError::InvalidConfig("n_ff_exp"));
        }
        if !self.weight_scale.is_finite() {
            return Err(MoeError::InvalidConfig("weight_scale"));
        }
        match self.gating {
            GatingFunc::Softmax | GatingFunc::Sigmoid => Ok(()),
            other => Err(MoeError::UnsupportedGating(other)),
        }
    }

    /// Dimension in elements used by the router (`ffn_gate_inp` columns).
    pub fn n_ff_exp_usize(&self) -> Result<usize, MoeError> {
        usize::try_from(self.n_ff_exp).map_err(|_| MoeError::InvalidConfig("n_ff_exp"))
    }

    /// Shared-expert intermediate width as `usize`.
    pub fn n_ff_shexp_usize(&self) -> Result<usize, MoeError> {
        usize::try_from(self.n_ff_shexp).map_err(|_| MoeError::InvalidConfig("n_ff_shexp"))
    }
}

/// Selected expert and its final multiplier, in descending-weight order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertChoice {
    pub expert: u16,
    pub weight: f32,
}

/// Fixed-capacity routing result (no heap allocation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Route {
    pub len: u8,
    pub choices: [ExpertChoice; MOE_MAX_TOP_K],
}

impl Route {
    /// Empty route (no experts selected).
    pub const fn empty() -> Self {
        Self {
            len: 0,
            choices: [ExpertChoice {
                expert: 0,
                weight: 0.0,
            }; MOE_MAX_TOP_K],
        }
    }

    /// Selected experts in descending-weight order.
    pub fn choices(&self) -> &[ExpertChoice] {
        &self.choices[..usize::from(self.len)]
    }
}

impl Default for Route {
    fn default() -> Self {
        Self::empty()
    }
}

/// Typed MoE error; no failure path panics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MoeError {
    InvalidConfig(&'static str),
    UnsupportedGating(GatingFunc),
    UnsupportedTensorType(u32),
    MissingTensor,
    BadTensorShape,
    InvalidExpert {
        expert: u16,
        n_expert: u16,
    },
    ShapeMismatch {
        expected: usize,
        got: usize,
    },
    /// A paged expert FFN/prefetch operation needs a provider; this tensor is
    /// paged but `expert_ffn` (resident-only) was called with it.
    NotResident,
    /// Error from the paged weight provider (I/O, cancellation, budget, ...).
    Paged(PagedError),
}

impl core::fmt::Display for MoeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidConfig(what) => write!(f, "invalid MoE config: {what}"),
            Self::UnsupportedGating(g) => write!(f, "unsupported MoE gating {g:?}"),
            Self::UnsupportedTensorType(t) => write!(f, "unsupported MoE tensor type {t}"),
            Self::MissingTensor => f.write_str("missing MoE tensor"),
            Self::BadTensorShape => f.write_str("bad MoE tensor shape"),
            Self::InvalidExpert { expert, n_expert } => {
                write!(f, "expert {expert} out of range 0..{n_expert}")
            }
            Self::ShapeMismatch { expected, got } => {
                write!(f, "shape mismatch: expected {expected}, got {got}")
            }
            Self::NotResident => f.write_str("MoE tensor is paged; use the paged FFN path"),
            Self::Paged(e) => write!(f, "paged weights error: {e}"),
        }
    }
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + expf(-x))
}

/// Routes one token from router logits.
///
/// * `Softmax`: stable softmax over all experts; `Sigmoid`: element-wise
///   sigmoid over all experts. Other variants are rejected.
/// * Top-k selects the largest probabilities; ties are broken deterministically
///   by the lower expert index (the reference comparator's tie order is
///   unspecified, see docs/phase20/moe.md §1.1).
/// * `norm_topk` divides the selected weights by
///   `max(sum, MOE_WEIGHT_NORM_EPS)`, then `weight_scale` (when neither 0 nor
///   1) multiplies all selected weights.
pub fn route(cfg: &MoeConfig, logits: &[f32], out: &mut Route) -> Result<(), MoeError> {
    cfg.validate()?;
    let n = usize::from(cfg.n_expert);
    let k = usize::from(cfg.n_expert_used);
    if logits.len() != n {
        return Err(MoeError::ShapeMismatch {
            expected: n,
            got: logits.len(),
        });
    }
    let mut probs = [0.0f32; MOE_MAX_EXPERTS];
    match cfg.gating {
        GatingFunc::Softmax => {
            let mut max = f32::NEG_INFINITY;
            for &v in logits {
                if v > max {
                    max = v;
                }
            }
            let mut sum = 0.0f32;
            for (p, &v) in probs.iter_mut().zip(logits) {
                *p = expf(v - max);
                sum += *p;
            }
            let inv = 1.0 / sum;
            for p in probs.iter_mut().take(n) {
                *p *= inv;
            }
        }
        GatingFunc::Sigmoid => {
            for (p, &v) in probs.iter_mut().zip(logits) {
                *p = sigmoid_f32(v);
            }
        }
        other => return Err(MoeError::UnsupportedGating(other)),
    }

    let mut used = [false; MOE_MAX_EXPERTS];
    out.len = 0;
    for slot in 0..k {
        let mut best: Option<usize> = None;
        for (e, &p) in probs.iter().enumerate().take(n) {
            if used[e] {
                continue;
            }
            match best {
                None => best = Some(e),
                Some(b) if p > probs[b] => best = Some(e),
                Some(_) => {}
            }
        }
        let e = best.ok_or(MoeError::InvalidConfig("n_expert_used"))?;
        used[e] = true;
        out.choices[slot] = ExpertChoice {
            expert: e as u16,
            weight: probs[e],
        };
    }
    out.len = k as u8;

    if cfg.norm_topk {
        let mut sum = 0.0f32;
        for choice in out.choices.iter().take(k) {
            sum += choice.weight;
        }
        if sum < MOE_WEIGHT_NORM_EPS {
            sum = MOE_WEIGHT_NORM_EPS;
        }
        for choice in out.choices.iter_mut().take(k) {
            choice.weight /= sum;
        }
    }
    if cfg.weight_scale != 0.0 && cfg.weight_scale != 1.0 {
        for choice in out.choices.iter_mut().take(k) {
            choice.weight *= cfg.weight_scale;
        }
    }
    Ok(())
}

/// Zero-copy view of a 3-D expert stack (`ffn_*_exps`).
///
/// GGUF dims are `[cols, rows, n_expert]`; expert `e` is the contiguous byte
/// slice `e * rows * row_bytes .. (e + 1) * rows * row_bytes`, which forms a
/// regular 2-D [`WeightMatrix`] of `rows × cols` (resident) or a set of
/// expert-span frames served by [`PagedWeights`] (paged). Q4_0x4 repacked
/// layouts are refused because their interleaved rows are not per-expert
/// contiguous.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertTensorRef<'a> {
    Resident {
        ty: GgmlType,
        n_expert: u16,
        rows: u32,
        cols: u32,
        row_bytes: u32,
        data: &'a [u8],
    },
    Paged {
        id: TensorId,
        desc: ExpertMatrixDesc,
    },
}

impl<'a> ExpertTensorRef<'a> {
    /// Builds a paged expert-stack handle from a header descriptor.
    pub fn from_paged(id: TensorId, desc: ExpertMatrixDesc) -> Result<Self, MoeError> {
        if desc.n_expert == 0 || desc.n_expert > u32::from(u16::MAX) {
            return Err(MoeError::BadTensorShape);
        }
        if !matches!(
            desc.ty,
            GgmlType::F32 | GgmlType::F16 | GgmlType::Q4_0 | GgmlType::Q8_0
        ) {
            return Err(MoeError::UnsupportedTensorType(desc.ty.id()));
        }
        Ok(Self::Paged { id, desc })
    }

    /// Looks up `name` in a paged provider's header and builds a paged handle.
    pub fn load_paged(provider: &PagedWeights<'_>, name: &str) -> Result<Self, MoeError> {
        let header = provider.header();
        let id = header.tensor_id(name).ok_or(MoeError::MissingTensor)?;
        let desc = header.expert_desc(id).ok_or(MoeError::BadTensorShape)?;
        Self::from_paged(id, desc)
    }
    /// Validates a parsed GGUF tensor as an expert stack.
    pub fn from_tensor(t: &TensorInfo<'a>) -> Result<Self, MoeError> {
        if t.n_dims != 3 {
            return Err(MoeError::BadTensorShape);
        }
        if !matches!(
            t.ty,
            GgmlType::F32 | GgmlType::F16 | GgmlType::Q4_0 | GgmlType::Q8_0
        ) {
            return Err(MoeError::UnsupportedTensorType(t.ty.id()));
        }
        let cols = usize::try_from(t.dims[0]).map_err(|_| MoeError::BadTensorShape)?;
        let rows = usize::try_from(t.dims[1]).map_err(|_| MoeError::BadTensorShape)?;
        let n_expert_u64 = t.dims[2];
        if cols == 0 || rows == 0 || n_expert_u64 == 0 {
            return Err(MoeError::BadTensorShape);
        }
        if n_expert_u64 > MOE_MAX_EXPERTS as u64 {
            return Err(MoeError::BadTensorShape);
        }
        let row_bytes = t.ty.row_bytes(cols).ok_or(MoeError::BadTensorShape)?;
        let per_expert = rows
            .checked_mul(row_bytes)
            .ok_or(MoeError::BadTensorShape)?;
        let total = per_expert
            .checked_mul(n_expert_u64 as usize)
            .ok_or(MoeError::BadTensorShape)?;
        if t.data.len() != total {
            return Err(MoeError::BadTensorShape);
        }
        let n_expert = u16::try_from(n_expert_u64).map_err(|_| MoeError::BadTensorShape)?;
        let rows_u32 = u32::try_from(rows).map_err(|_| MoeError::BadTensorShape)?;
        let cols_u32 = u32::try_from(cols).map_err(|_| MoeError::BadTensorShape)?;
        let row_bytes_u32 = u32::try_from(row_bytes).map_err(|_| MoeError::BadTensorShape)?;
        Ok(Self::Resident {
            ty: t.ty,
            n_expert,
            rows: rows_u32,
            cols: cols_u32,
            row_bytes: row_bytes_u32,
            data: t.data,
        })
    }

    /// Looks up `name` in a parsed GGUF and validates it as an expert stack.
    pub fn load(g: &Gguf<'a>, name: &str) -> Result<Self, MoeError> {
        let t = g.tensor(name).ok_or(MoeError::MissingTensor)?;
        Self::from_tensor(t)
    }

    /// Weight element type.
    pub fn ty(&self) -> GgmlType {
        match self {
            Self::Resident { ty, .. } => *ty,
            Self::Paged { desc, .. } => desc.ty,
        }
    }

    /// Number of expert slices.
    pub fn n_expert(&self) -> u16 {
        match self {
            Self::Resident { n_expert, .. } => *n_expert,
            Self::Paged { desc, .. } => desc.n_expert as u16,
        }
    }

    /// Rows per expert slice.
    pub fn rows(&self) -> u32 {
        match self {
            Self::Resident { rows, .. } => *rows,
            Self::Paged { desc, .. } => desc.rows,
        }
    }

    /// Columns (contiguous input features) of each expert matrix.
    pub fn cols(&self) -> u32 {
        match self {
            Self::Resident { cols, .. } => *cols,
            Self::Paged { desc, .. } => desc.cols,
        }
    }

    /// Bytes per row of one expert matrix.
    pub fn row_bytes(&self) -> u32 {
        match self {
            Self::Resident { row_bytes, .. } => *row_bytes,
            Self::Paged { desc, .. } => desc.row_bytes,
        }
    }

    /// Bytes in one expert slice (`rows * row_bytes`).
    pub fn slice_bytes(&self) -> u64 {
        u64::from(self.rows()) * u64::from(self.row_bytes())
    }

    /// Total bytes in the whole 3-D tensor (saturating for forged handles).
    pub fn total_bytes(&self) -> u64 {
        self.slice_bytes()
            .saturating_mul(u64::from(self.n_expert()))
    }

    /// Resident zero-copy 2-D matrix for expert `expert`; bounds are checked.
    /// Paged expert stacks must be fetched through [`expert_ffn_paged`] /
    /// [`PagedWeights::pin_expert_rows`].
    pub fn resident_matrix(&self, expert: u16) -> Result<WeightMatrix<'a>, MoeError> {
        match self {
            Self::Paged { .. } => Err(MoeError::NotResident),
            Self::Resident {
                ty,
                n_expert,
                rows,
                cols,
                row_bytes,
                data,
            } => {
                if expert >= *n_expert {
                    return Err(MoeError::InvalidExpert {
                        expert,
                        n_expert: *n_expert,
                    });
                }
                let per = (*rows as usize)
                    .checked_mul(*row_bytes as usize)
                    .ok_or(MoeError::BadTensorShape)?;
                let start = (expert as usize)
                    .checked_mul(per)
                    .ok_or(MoeError::BadTensorShape)?;
                let end = start.checked_add(per).ok_or(MoeError::BadTensorShape)?;
                let slice = data.get(start..end).ok_or(MoeError::BadTensorShape)?;
                WeightMatrix::new(*ty, *rows as usize, *cols as usize, slice)
                    .ok_or(MoeError::BadTensorShape)
            }
        }
    }
}

/// Caller-provided scratch for routed/shared expert FFNs. Slices must be at
/// least as long as the corresponding expert widths; no allocation happens
/// inside the FFN helpers.
#[derive(Debug)]
pub struct MoeScratch<'a> {
    /// At least `max(n_ff_exp, n_ff_shexp)` floats.
    pub gate: &'a mut [f32],
    /// At least `max(n_ff_exp, n_ff_shexp)` floats.
    pub up: &'a mut [f32],
    /// At least `dim` floats.
    pub expert_out: &'a mut [f32],
    /// Q8_0 activation buffer for `dim`-wide inputs when gate/up are quantized:
    /// `dim / 32 * Q8_0_BLOCK_BYTES` bytes (may be empty for F32/F16).
    pub q8_d: &'a mut [u8],
    /// Q8_0 activation buffer for `n_ff`-wide hidden inputs when down is
    /// quantized: `n_ff / 32 * Q8_0_BLOCK_BYTES` bytes (may be empty for
    /// F32/F16).
    pub q8_h: &'a mut [u8],
}

/// Resident MoE layer weights: router (`ffn_gate_inp`, F32 `[n_expert * dim]`
/// row-major), three zero-copy 3-D expert stacks, optional un-gated/gated
/// shared expert and the validated routing/execution config.
#[derive(Debug)]
pub struct MoeLayerWeights<'a> {
    /// `ffn_gate_inp.weight` F32 `[n_expert, dim]`, stored row-major.
    pub router: Vec<f32>,
    /// `ffn_gate_exps.weight` `[dim, n_ff_exp, n_expert]`.
    pub gate_exps: ExpertTensorRef<'a>,
    /// `ffn_up_exps.weight` `[dim, n_ff_exp, n_expert]`.
    pub up_exps: ExpertTensorRef<'a>,
    /// `ffn_down_exps.weight` `[n_ff_exp, dim, n_expert]`.
    pub down_exps: ExpertTensorRef<'a>,
    /// Shared expert weights when `cfg.n_ff_shexp > 0`.
    pub shared: Option<SharedExpertWeights<'a>>,
    /// Validated MoE configuration.
    pub cfg: MoeConfig,
}

/// Computes router logits `logits[e] = dot(router[e], x)` for all experts
/// through the existing counted `CpuExecutor::dot` op. No allocation.
pub fn router_logits(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    x: &[f32],
    cfg: &MoeConfig,
    router: &[f32],
    logits: &mut [f32],
) -> Result<(), MoeError> {
    cfg.validate()?;
    let dim = x.len();
    let n = usize::from(cfg.n_expert);
    if dim == 0 {
        return Err(MoeError::BadTensorShape);
    }
    if logits.len() != n {
        return Err(MoeError::ShapeMismatch {
            expected: n,
            got: logits.len(),
        });
    }
    let expected = n.checked_mul(dim).ok_or(MoeError::BadTensorShape)?;
    if router.len() != expected {
        return Err(MoeError::ShapeMismatch {
            expected,
            got: router.len(),
        });
    }
    for (e, slot) in logits.iter_mut().enumerate() {
        *slot = exec.dot(&router[e * dim..(e + 1) * dim], x);
    }
    Ok(())
}

/// Zero-copy 2-D shared-expert matrices plus the optional scalar gate vector.
#[derive(Clone, Copy, Debug)]
pub struct SharedExpertWeights<'a> {
    /// `ffn_gate_shexp.weight`: rows `n_ff_shexp`, cols `dim`.
    pub gate: WeightMatrix<'a>,
    /// `ffn_up_shexp.weight`: rows `n_ff_shexp`, cols `dim`.
    pub up: WeightMatrix<'a>,
    /// `ffn_down_shexp.weight`: rows `dim`, cols `n_ff_shexp`.
    pub down: WeightMatrix<'a>,
    /// `ffn_gate_inp_shexp.weight` (F32 `[dim]`) when `cfg.shared_gate`.
    pub gate_inp: Option<&'a [f32]>,
}

fn q8_row_bytes(cols: usize) -> Result<usize, MoeError> {
    if !cols.is_multiple_of(QK) {
        return Err(MoeError::BadTensorShape);
    }
    Ok(cols / QK * Q8_0_BLOCK_BYTES)
}

fn check_slice(expected: usize, got: usize) -> Result<(), MoeError> {
    if got < expected {
        return Err(MoeError::ShapeMismatch { expected, got });
    }
    Ok(())
}

fn expert_dims_match(
    cfg: &MoeConfig,
    gate_exps: &ExpertTensorRef<'_>,
    up_exps: &ExpertTensorRef<'_>,
    down_exps: &ExpertTensorRef<'_>,
    dim: usize,
) -> Result<usize, MoeError> {
    let n_ff = cfg.n_ff_exp_usize()?;
    let n_expert = u32::from(cfg.n_expert);
    for (tensor, rows, cols) in [
        (gate_exps, n_ff, dim),
        (up_exps, n_ff, dim),
        (down_exps, dim, n_ff),
    ] {
        if u32::from(tensor.n_expert()) != n_expert
            || tensor.rows() as usize != rows
            || tensor.cols() as usize != cols
        {
            return Err(MoeError::BadTensorShape);
        }
    }
    if dim == 0 {
        return Err(MoeError::BadTensorShape);
    }
    Ok(n_ff)
}

fn validate_route(cfg: &MoeConfig, route: &Route) -> Result<(), MoeError> {
    if usize::from(route.len) > MOE_MAX_TOP_K {
        return Err(MoeError::ShapeMismatch {
            expected: MOE_MAX_TOP_K,
            got: usize::from(route.len),
        });
    }
    if usize::from(route.len) != usize::from(cfg.n_expert_used) {
        return Err(MoeError::ShapeMismatch {
            expected: usize::from(cfg.n_expert_used),
            got: usize::from(route.len),
        });
    }
    for choice in route.choices() {
        if choice.expert >= cfg.n_expert {
            return Err(MoeError::InvalidExpert {
                expert: choice.expert,
                n_expert: cfg.n_expert,
            });
        }
    }
    Ok(())
}

/// Tile row count for an expert matrix so each pinned row span fits
/// `max_frame_bytes` (rows rounded down to a multiple of 4 when possible,
/// matching the dense paged planner).
fn tile_rows_for(rows: u32, row_bytes: u32, max_frame_bytes: u32) -> u32 {
    let rb = (row_bytes as usize).max(1);
    let mut tile = (max_frame_bytes as usize / rb).max(1);
    if tile >= 4 {
        tile = tile / 4 * 4;
    }
    let tile = tile.min(rows as usize).max(1);
    u32::try_from(tile).unwrap_or(rows).max(1)
}

fn expert_matvec(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    provider: Option<&mut PagedWeights<'_>>,
    tensor: &ExpertTensorRef<'_>,
    expert: u16,
    x: &[f32],
    xq: Option<&[u8]>,
    out: &mut [f32],
) -> Result<(), MoeError> {
    match tensor {
        ExpertTensorRef::Resident { .. } => {
            let w = tensor.resident_matrix(expert)?;
            if out.len() != w.rows() {
                return Err(MoeError::ShapeMismatch {
                    expected: w.rows(),
                    got: out.len(),
                });
            }
            exec.matmul(&w, x, xq, None, 1, 0..w.rows(), out);
            Ok(())
        }
        ExpertTensorRef::Paged { id, desc } => {
            let Some(provider) = provider else {
                return Err(MoeError::NotResident);
            };
            if u32::from(expert) >= desc.n_expert {
                return Err(MoeError::InvalidExpert {
                    expert,
                    n_expert: desc.n_expert as u16,
                });
            }
            if out.len() != desc.rows as usize {
                return Err(MoeError::ShapeMismatch {
                    expected: desc.rows as usize,
                    got: out.len(),
                });
            }
            let tile = tile_rows_for(desc.rows, desc.row_bytes, provider.max_frame_bytes());
            let mut start = 0u32;
            while start < desc.rows {
                let end = start.saturating_add(tile).min(desc.rows);
                let span = ExpertRowSpan {
                    tensor: *id,
                    expert: u32::from(expert),
                    start_row: start,
                    end_row: end,
                };
                let lease = provider
                    .pin_expert_rows(&[span], &())
                    .map_err(MoeError::Paged)?;
                let w = lease.matrix(0);
                let rows = (end - start) as usize;
                exec.matmul(
                    &w,
                    x,
                    xq,
                    None,
                    1,
                    0..rows,
                    &mut out[start as usize..end as usize],
                );
                start = end;
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn expert_ffn_impl(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    x: &[f32],
    cfg: &MoeConfig,
    route: &Route,
    gate_exps: &ExpertTensorRef<'_>,
    up_exps: &ExpertTensorRef<'_>,
    down_exps: &ExpertTensorRef<'_>,
    mut provider: Option<&mut PagedWeights<'_>>,
    scratch: &mut MoeScratch<'_>,
    out: &mut [f32],
) -> Result<(), MoeError> {
    cfg.validate()?;
    let dim = x.len();
    let n_ff = expert_dims_match(cfg, gate_exps, up_exps, down_exps, dim)?;
    if out.len() != dim {
        return Err(MoeError::ShapeMismatch {
            expected: dim,
            got: out.len(),
        });
    }
    validate_route(cfg, route)?;
    check_slice(n_ff, scratch.gate.len())?;
    check_slice(n_ff, scratch.up.len())?;
    check_slice(dim, scratch.expert_out.len())?;

    let qrow_d = q8_row_bytes(dim)?;
    let qrow_h = q8_row_bytes(n_ff)?;
    let need_q8_d = gate_exps.ty().is_q8_activated() || up_exps.ty().is_q8_activated();
    let need_q8_h = down_exps.ty().is_q8_activated();
    if need_q8_d {
        check_slice(qrow_d, scratch.q8_d.len())?;
    }
    if need_q8_h {
        check_slice(qrow_h, scratch.q8_h.len())?;
    }

    let MoeScratch {
        gate,
        up,
        expert_out,
        q8_d,
        q8_h,
    } = scratch;
    let gate = &mut gate[..n_ff];
    let up = &mut up[..n_ff];
    let expert_out = &mut expert_out[..dim];
    if need_q8_d {
        exec.quantize_row_q8_0(x, &mut q8_d[..qrow_d]);
    }
    for v in out.iter_mut() {
        *v = 0.0;
    }
    for choice in route.choices() {
        let xq_d = if need_q8_d {
            Some(&q8_d[..qrow_d])
        } else {
            None
        };
        expert_matvec(
            exec,
            provider.as_deref_mut(),
            gate_exps,
            choice.expert,
            x,
            xq_d,
            gate,
        )?;
        expert_matvec(
            exec,
            provider.as_deref_mut(),
            up_exps,
            choice.expert,
            x,
            xq_d,
            up,
        )?;
        exec.silu_mul(gate, up);
        if need_q8_h {
            exec.quantize_row_q8_0(gate, &mut q8_h[..qrow_h]);
        }
        let xq_h = if need_q8_h {
            Some(&q8_h[..qrow_h])
        } else {
            None
        };
        expert_matvec(
            exec,
            provider.as_deref_mut(),
            down_exps,
            choice.expert,
            gate,
            xq_h,
            expert_out,
        )?;
        exec.axpy(choice.weight, expert_out, out);
    }
    Ok(())
}

/// Routed expert FFN for one token: for each selected expert
/// `gate = W_gate[e] * x`, `up = W_up[e] * x`, `h = silu(gate) * up`,
/// `out_e = W_down[e] * h`, then `out += choice.weight * out_e` in selected
/// order (zeroing `out` first). Resident-only; uses the existing
/// `compute::Backend` kernels through `exec`; no allocation. For paged
/// expert stacks use [`expert_ffn_paged`].
#[allow(clippy::too_many_arguments)]
pub fn expert_ffn(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    x: &[f32],
    cfg: &MoeConfig,
    route: &Route,
    gate_exps: &ExpertTensorRef<'_>,
    up_exps: &ExpertTensorRef<'_>,
    down_exps: &ExpertTensorRef<'_>,
    scratch: &mut MoeScratch<'_>,
    out: &mut [f32],
) -> Result<(), MoeError> {
    expert_ffn_impl(
        exec, x, cfg, route, gate_exps, up_exps, down_exps, None, scratch, out,
    )
}

/// Paged routed expert FFN for one token. Each expert matrix is pinned tile
/// by tile through [`PagedWeights::pin_expert_rows`] (expert-aware row spans)
/// and multiplied by the same `compute::Backend` kernels as
/// [`expert_ffn`]; output is numerically identical to the resident path for
/// the same weights and backend. No allocation.
#[allow(clippy::too_many_arguments)]
pub fn expert_ffn_paged(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    x: &[f32],
    cfg: &MoeConfig,
    route: &Route,
    gate_exps: &ExpertTensorRef<'_>,
    up_exps: &ExpertTensorRef<'_>,
    down_exps: &ExpertTensorRef<'_>,
    provider: &mut PagedWeights<'_>,
    scratch: &mut MoeScratch<'_>,
    out: &mut [f32],
) -> Result<(), MoeError> {
    expert_ffn_impl(
        exec,
        x,
        cfg,
        route,
        gate_exps,
        up_exps,
        down_exps,
        Some(provider),
        scratch,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
fn expert_matvec_paged_accel(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    provider: &mut PagedWeights<'_>,
    tensor: &ExpertTensorRef<'_>,
    expert: u16,
    x: &[f32],
    xq: Option<&[u8]>,
    out: &mut [f32],
    accelerator: Option<&mut AcceleratorState>,
    phase: PlacementPhase,
    node: u32,
    hook: &mut dyn FnMut(usize) -> bool,
    node_ops: &mut [u64; MAX_BACKENDS],
    matmul_ops: &mut [u64; MAX_BACKENDS],
) -> Result<(), InferenceError> {
    match tensor {
        ExpertTensorRef::Resident { .. } => {
            if !hook(node as usize) {
                return Err(InferenceError::Cancelled);
            }
            let w = tensor
                .resident_matrix(expert)
                .map_err(crate::map_moe_exec_error)?;
            if out.len() != w.rows() {
                return Err(crate::map_moe_exec_error(MoeError::ShapeMismatch {
                    expected: w.rows(),
                    got: out.len(),
                }));
            }
            exec.matmul(&w, x, xq, None, 1, 0..w.rows(), out);
            Ok(())
        }
        ExpertTensorRef::Paged { id, desc } => {
            if u32::from(expert) >= desc.n_expert {
                return Err(crate::map_moe_exec_error(MoeError::InvalidExpert {
                    expert,
                    n_expert: desc.n_expert as u16,
                }));
            }
            if out.len() != desc.rows as usize {
                return Err(crate::map_moe_exec_error(MoeError::ShapeMismatch {
                    expected: desc.rows as usize,
                    got: out.len(),
                }));
            }
            paged_accel::paged_expert_matvec(
                exec,
                Some(provider),
                accelerator,
                phase,
                node_ops,
                matmul_ops,
                node,
                hook,
                *id,
                *desc,
                expert,
                x,
                xq,
                out,
            )
        }
    }
}

/// Accelerator-aware paged routed expert FFN for one token. Routing has
/// already happened in the caller; this helper only touches the selected
/// experts of `route` in route order, accumulating into `out` with the exact
/// resident order (`zero out`, then `axpy(choice.weight, expert_out, out)`).
/// Paged expert matvecs go through the shared region-prepared path when an
/// eligible accelerator is attached, and otherwise through the same CPU
/// expert-row pinning path as [`expert_ffn_paged`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn expert_ffn_paged_accel(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    x: &[f32],
    cfg: &MoeConfig,
    route: &Route,
    gate_exps: &ExpertTensorRef<'_>,
    up_exps: &ExpertTensorRef<'_>,
    down_exps: &ExpertTensorRef<'_>,
    provider: &mut PagedWeights<'_>,
    mut accelerator: Option<&mut AcceleratorState>,
    phase: PlacementPhase,
    node: u32,
    hook: &mut dyn FnMut(usize) -> bool,
    node_ops: &mut [u64; MAX_BACKENDS],
    matmul_ops: &mut [u64; MAX_BACKENDS],
    scratch: &mut MoeScratch<'_>,
    out: &mut [f32],
) -> Result<(), InferenceError> {
    cfg.validate().map_err(crate::map_moe_exec_error)?;
    let dim = x.len();
    let n_ff = expert_dims_match(cfg, gate_exps, up_exps, down_exps, dim)
        .map_err(crate::map_moe_exec_error)?;
    if out.len() != dim {
        return Err(crate::map_moe_exec_error(MoeError::ShapeMismatch {
            expected: dim,
            got: out.len(),
        }));
    }
    validate_route(cfg, route).map_err(crate::map_moe_exec_error)?;
    check_slice(n_ff, scratch.gate.len()).map_err(crate::map_moe_exec_error)?;
    check_slice(n_ff, scratch.up.len()).map_err(crate::map_moe_exec_error)?;
    check_slice(dim, scratch.expert_out.len()).map_err(crate::map_moe_exec_error)?;

    let qrow_d = q8_row_bytes(dim).map_err(crate::map_moe_exec_error)?;
    let qrow_h = q8_row_bytes(n_ff).map_err(crate::map_moe_exec_error)?;
    let need_q8_d = gate_exps.ty().is_q8_activated() || up_exps.ty().is_q8_activated();
    let need_q8_h = down_exps.ty().is_q8_activated();
    if need_q8_d {
        check_slice(qrow_d, scratch.q8_d.len()).map_err(crate::map_moe_exec_error)?;
    }
    if need_q8_h {
        check_slice(qrow_h, scratch.q8_h.len()).map_err(crate::map_moe_exec_error)?;
    }

    let MoeScratch {
        gate,
        up,
        expert_out,
        q8_d,
        q8_h,
    } = scratch;
    let gate = &mut gate[..n_ff];
    let up = &mut up[..n_ff];
    let expert_out = &mut expert_out[..dim];
    if need_q8_d {
        exec.quantize_row_q8_0(x, &mut q8_d[..qrow_d]);
    }
    for v in out.iter_mut() {
        *v = 0.0;
    }
    for choice in route.choices() {
        let xq_d = if need_q8_d {
            Some(&q8_d[..qrow_d])
        } else {
            None
        };
        expert_matvec_paged_accel(
            exec,
            &mut *provider,
            gate_exps,
            choice.expert,
            x,
            xq_d,
            gate,
            accelerator.as_deref_mut(),
            phase,
            node,
            hook,
            node_ops,
            matmul_ops,
        )?;
        expert_matvec_paged_accel(
            exec,
            &mut *provider,
            up_exps,
            choice.expert,
            x,
            xq_d,
            up,
            accelerator.as_deref_mut(),
            phase,
            node,
            hook,
            node_ops,
            matmul_ops,
        )?;
        exec.silu_mul(gate, up);
        if need_q8_h {
            exec.quantize_row_q8_0(gate, &mut q8_h[..qrow_h]);
        }
        let xq_h = if need_q8_h {
            Some(&q8_h[..qrow_h])
        } else {
            None
        };
        expert_matvec_paged_accel(
            exec,
            &mut *provider,
            down_exps,
            choice.expert,
            gate,
            xq_h,
            expert_out,
            accelerator.as_deref_mut(),
            phase,
            node,
            hook,
            node_ops,
            matmul_ops,
        )?;
        exec.axpy(choice.weight, expert_out, out);
    }
    Ok(())
}

const PREFETCH_SPANS: usize = 16;

fn prefetch_expert_tensor(
    provider: &mut PagedWeights<'_>,
    tensor: &ExpertTensorRef<'_>,
    expert: u16,
    cancel: &dyn CancelToken,
) -> Result<(), MoeError> {
    let ExpertTensorRef::Paged { id, desc } = tensor else {
        return Ok(());
    };
    if u32::from(expert) >= desc.n_expert {
        return Err(MoeError::InvalidExpert {
            expert,
            n_expert: desc.n_expert as u16,
        });
    }
    let tile = tile_rows_for(desc.rows, desc.row_bytes, provider.max_frame_bytes());
    let mut spans = [ExpertRowSpan {
        tensor: *id,
        expert: u32::from(expert),
        start_row: 0,
        end_row: 0,
    }; PREFETCH_SPANS];
    let mut start = 0u32;
    loop {
        let mut n = 0usize;
        while start < desc.rows && n < PREFETCH_SPANS {
            let end = start.saturating_add(tile).min(desc.rows);
            spans[n] = ExpertRowSpan {
                tensor: *id,
                expert: u32::from(expert),
                start_row: start,
                end_row: end,
            };
            n += 1;
            start = end;
        }
        if n == 0 {
            break;
        }
        provider
            .prefetch_expert_rows(&spans[..n], cancel)
            .map_err(MoeError::Paged)?;
        if n < PREFETCH_SPANS {
            break;
        }
    }
    Ok(())
}

/// Prefetches the selected experts of one [`Route`] into a paged provider as
/// soon as router logits have been routed. For each selected expert in
/// descending-weight order it issues `prefetch_expert_rows` for the gate, up
/// and down expert row tiles through the same tile planner used by
/// [`expert_ffn_paged`], so a subsequent forward hits the cache. Resident
/// tensors are a no-op. Cancellation and provider errors propagate; the
/// provider's eviction policy is respected (MoE should keep the default
/// `EvictionPolicy::Lru`).
#[allow(clippy::too_many_arguments)]
pub fn prefetch_route(
    provider: &mut PagedWeights<'_>,
    cfg: &MoeConfig,
    route: &Route,
    gate_exps: &ExpertTensorRef<'_>,
    up_exps: &ExpertTensorRef<'_>,
    down_exps: &ExpertTensorRef<'_>,
    cancel: &dyn CancelToken,
) -> Result<(), MoeError> {
    cfg.validate()?;
    let dim = gate_exps.cols() as usize;
    if dim == 0 {
        return Err(MoeError::BadTensorShape);
    }
    expert_dims_match(cfg, gate_exps, up_exps, down_exps, dim)?;
    validate_route(cfg, route)?;
    for choice in route.choices() {
        for tensor in [gate_exps, up_exps, down_exps] {
            prefetch_expert_tensor(provider, tensor, choice.expert, cancel)?;
        }
    }
    Ok(())
}

/// Shared-expert FFN for one token: `s = W_down * (silu(W_gate * x) *
/// (W_up * x))`; when `cfg.shared_gate` is true `s` is multiplied by
/// `sigmoid(dot(gate_inp, x))`; then `out += s`. Uses the existing kernels;
/// no allocation.
pub fn shared_expert_ffn(
    exec: &CpuExecutor<'_, dyn Backend + '_>,
    x: &[f32],
    cfg: &MoeConfig,
    weights: &SharedExpertWeights<'_>,
    scratch: &mut MoeScratch<'_>,
    out: &mut [f32],
) -> Result<(), MoeError> {
    cfg.validate()?;
    let n_ff = cfg.n_ff_shexp_usize()?;
    if n_ff == 0 {
        return Err(MoeError::InvalidConfig("n_ff_shexp"));
    }
    let dim = x.len();
    if dim == 0
        || weights.gate.cols() != dim
        || weights.gate.rows() != n_ff
        || weights.up.cols() != dim
        || weights.up.rows() != n_ff
        || weights.down.cols() != n_ff
        || weights.down.rows() != dim
    {
        return Err(MoeError::BadTensorShape);
    }
    if out.len() != dim {
        return Err(MoeError::ShapeMismatch {
            expected: dim,
            got: out.len(),
        });
    }
    let gate_inp = match (cfg.shared_gate, weights.gate_inp) {
        (true, Some(g)) if g.len() == dim => Some(g),
        (true, _) => {
            return Err(MoeError::ShapeMismatch {
                expected: dim,
                got: weights.gate_inp.map_or(0, |g| g.len()),
            });
        }
        (false, None) => None,
        (false, Some(g)) => {
            return Err(MoeError::ShapeMismatch {
                expected: 0,
                got: g.len(),
            });
        }
    };
    let qrow_d = q8_row_bytes(dim)?;
    let qrow_h = q8_row_bytes(n_ff)?;
    let need_q8_d = weights.gate.ty().is_q8_activated() || weights.up.ty().is_q8_activated();
    let need_q8_h = weights.down.ty().is_q8_activated();
    check_slice(n_ff, scratch.gate.len())?;
    check_slice(n_ff, scratch.up.len())?;
    check_slice(dim, scratch.expert_out.len())?;
    if need_q8_d {
        check_slice(qrow_d, scratch.q8_d.len())?;
    }
    if need_q8_h {
        check_slice(qrow_h, scratch.q8_h.len())?;
    }

    let MoeScratch {
        gate,
        up,
        expert_out,
        q8_d,
        q8_h,
    } = scratch;
    let gate = &mut gate[..n_ff];
    let up = &mut up[..n_ff];
    let expert_out = &mut expert_out[..dim];
    if need_q8_d {
        exec.quantize_row_q8_0(x, &mut q8_d[..qrow_d]);
    }
    let xq_d = if need_q8_d {
        Some(&q8_d[..qrow_d])
    } else {
        None
    };
    exec.matmul(&weights.gate, x, xq_d, None, 1, 0..n_ff, gate);
    exec.matmul(&weights.up, x, xq_d, None, 1, 0..n_ff, up);
    exec.silu_mul(gate, up);
    if need_q8_h {
        exec.quantize_row_q8_0(gate, &mut q8_h[..qrow_h]);
    }
    let xq_h = if need_q8_h {
        Some(&q8_h[..qrow_h])
    } else {
        None
    };
    exec.matmul(&weights.down, gate, xq_h, None, 1, 0..dim, expert_out);
    let scale = match gate_inp {
        Some(g) => sigmoid_f32(exec.dot(g, x)),
        None => 1.0,
    };
    exec.axpy(scale, expert_out, out);
    Ok(())
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use alloc::boxed::Box;
    use alloc::format;
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;
    use backend_api::OpCounters;
    use backend_scalar::Scalar;
    use model_format::{GraniteMoeConfig, Limits};
    use paged_weights::{CacheConfig, HeaderLimits};
    use platform_api::InlinePool;
    use storage_api::StorageError;

    const DIM: usize = 32;
    const N_FF: usize = 32;
    const N_EXPERT: usize = 4;
    const TOP_K: usize = 2;

    fn base_cfg() -> MoeConfig {
        MoeConfig {
            n_expert: N_EXPERT as u16,
            n_expert_used: TOP_K as u16,
            n_ff_exp: N_FF as u32,
            n_ff_shexp: N_FF as u32,
            gating: GatingFunc::Softmax,
            norm_topk: true,
            weight_scale: 1.0,
            shared_gate: false,
        }
    }

    fn assert_f32_close(actual: &[f32], expected: &[f64], tol: f32, label: &str) -> f32 {
        let mut max_diff = 0.0f32;
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            let d = (f64::from(a) - e).abs() as f32;
            max_diff = max_diff.max(d);
            assert!(
                d <= tol,
                "{label}[{i}]: actual {a}, expected {e}, diff {d} > {tol}"
            );
        }
        max_diff
    }

    #[test]
    fn route_softmax_topk_norm_and_scale() {
        let mut cfg = base_cfg();
        let logits = [2.0f32, 1.0, 0.0, -1.0];
        let mut r = Route::empty();
        route(&cfg, &logits, &mut r).unwrap();
        assert_eq!(r.len, 2);
        assert_eq!(r.choices()[0].expert, 0);
        assert_eq!(r.choices()[1].expert, 1);
        let sum: f32 = r.choices().iter().map(|c| c.weight).sum();
        assert!((sum - 1.0).abs() < 1e-6, "norm sum {sum}");
        let max = 2.0f64;
        let exps: Vec<f64> = logits.iter().map(|&v| (f64::from(v) - max).exp()).collect();
        let total: f64 = exps.iter().sum();
        let e0 = exps[0] / total;
        let e1 = exps[1] / total;
        assert!((f64::from(r.choices()[0].weight) - e0 / (e0 + e1)).abs() < 1e-6);
        assert!((f64::from(r.choices()[1].weight) - e1 / (e0 + e1)).abs() < 1e-6);

        // norm off: weights are raw softmax over all experts, sum < 1.
        cfg.norm_topk = false;
        route(&cfg, &logits, &mut r).unwrap();
        let sum: f32 = r.choices().iter().map(|c| c.weight).sum();
        assert!((f64::from(sum) - (e0 + e1)).abs() < 1e-6);
        assert!((f64::from(r.choices()[0].weight) - e0).abs() < 1e-6);

        // weight_scale multiplies after norm.
        cfg.norm_topk = true;
        cfg.weight_scale = 2.5;
        route(&cfg, &logits, &mut r).unwrap();
        let sum: f32 = r.choices().iter().map(|c| c.weight).sum();
        assert!((sum - 2.5).abs() < 1e-5, "scaled sum {sum}");
    }

    #[test]
    fn route_sigmoid_norm_on_off() {
        let mut cfg = base_cfg();
        cfg.gating = GatingFunc::Sigmoid;
        let logits = [2.0f32, -1.0, 0.5, 4.0];
        let mut r = Route::empty();
        route(&cfg, &logits, &mut r).unwrap();
        assert_eq!(r.choices()[0].expert, 3);
        assert_eq!(r.choices()[1].expert, 0);
        let sum: f32 = r.choices().iter().map(|c| c.weight).sum();
        assert!((sum - 1.0).abs() < 1e-6);
        let s = |v: f32| 1.0 / (1.0 + (-f64::from(v)).exp());
        let w3 = s(4.0);
        let w0 = s(2.0);
        assert!((f64::from(r.choices()[0].weight) - w3 / (w3 + w0)).abs() < 1e-6);
        assert!((f64::from(r.choices()[1].weight) - w0 / (w3 + w0)).abs() < 1e-6);

        cfg.norm_topk = false;
        route(&cfg, &logits, &mut r).unwrap();
        assert!(((f64::from(r.choices()[0].weight) - w3).abs()) < 1e-6);
        assert!(((f64::from(r.choices()[1].weight) - w0).abs()) < 1e-6);
    }

    #[test]
    fn route_ties_k1_kn_and_scale() {
        let mut cfg = base_cfg();
        let logits = [2.0f32, 2.0, 2.0, 2.0];
        // k = n with all equal: lower expert index first.
        cfg.n_expert_used = 4;
        let mut r = Route::empty();
        route(&cfg, &logits, &mut r).unwrap();
        let ids: Vec<u16> = r.choices().iter().map(|c| c.expert).collect();
        assert_eq!(ids, vec![0, 1, 2, 3]);
        for c in r.choices() {
            assert!((c.weight - 0.25).abs() < 1e-6);
        }
        // k = 1: first expert wins a tie.
        cfg.n_expert_used = 1;
        route(&cfg, &logits, &mut r).unwrap();
        assert_eq!(r.len, 1);
        assert_eq!(r.choices()[0].expert, 0);
        assert!((r.choices()[0].weight - 1.0).abs() < 1e-6);
        // partial tie: equal top scores resolve to lower ids.
        let logits = [1.0f32, 3.0, 3.0, 0.0];
        cfg.n_expert_used = 2;
        route(&cfg, &logits, &mut r).unwrap();
        let ids: Vec<u16> = r.choices().iter().map(|c| c.expert).collect();
        assert_eq!(ids, vec![1, 2]);
        // weight_scale = 0 means no scaling (llama.cpp convention).
        cfg.weight_scale = 0.0;
        route(&cfg, &logits, &mut r).unwrap();
        let sum: f32 = r.choices().iter().map(|c| c.weight).sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn route_rejects_invalid_inputs() {
        let mut cfg = base_cfg();
        let logits = [0.0f32; N_EXPERT];
        let mut r = Route::empty();
        let mut bad = cfg;
        bad.n_expert = 0;
        assert_eq!(
            route(&bad, &logits, &mut r),
            Err(MoeError::InvalidConfig("n_expert"))
        );
        let mut bad = cfg;
        bad.n_expert_used = 0;
        assert_eq!(
            route(&bad, &logits, &mut r),
            Err(MoeError::InvalidConfig("n_expert_used"))
        );
        let mut bad = cfg;
        bad.n_expert_used = 5;
        assert_eq!(
            route(&bad, &logits, &mut r),
            Err(MoeError::InvalidConfig("n_expert_used"))
        );
        let mut bad = cfg;
        bad.n_expert = (MOE_MAX_EXPERTS + 1) as u16;
        bad.n_expert_used = 1;
        assert_eq!(
            route(&bad, &logits, &mut r),
            Err(MoeError::InvalidConfig("n_expert"))
        );
        let mut bad = cfg;
        bad.n_ff_exp = 0;
        assert_eq!(
            route(&bad, &logits, &mut r),
            Err(MoeError::InvalidConfig("n_ff_exp"))
        );
        let mut bad = cfg;
        bad.weight_scale = f32::NAN;
        assert_eq!(
            route(&bad, &logits, &mut r),
            Err(MoeError::InvalidConfig("weight_scale"))
        );
        assert_eq!(
            route(&cfg, &logits[..3], &mut r),
            Err(MoeError::ShapeMismatch {
                expected: N_EXPERT,
                got: 3
            })
        );
        cfg.gating = GatingFunc::SoftmaxWeight;
        assert_eq!(
            route(&cfg, &logits, &mut r),
            Err(MoeError::UnsupportedGating(GatingFunc::SoftmaxWeight))
        );
        cfg.gating = GatingFunc::SqrtSoftplus;
        assert_eq!(
            route(&cfg, &logits, &mut r),
            Err(MoeError::UnsupportedGating(GatingFunc::SqrtSoftplus))
        );
    }

    // ---- synthetic tiny MoE GGUF builder (qwen3moe-style names) ----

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
    fn gen(seed: u64, n: usize, scale: f32) -> Vec<f32> {
        let mut x = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((x >> 33) as u32) as f32 / (u32::MAX as f32 * 0.5) - 1.0;
            out.push(u * scale);
        }
        out
    }
    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }
    fn matrix_bytes(ty: GgmlType, rows: usize, cols: usize, vals: &[f32]) -> Vec<u8> {
        assert_eq!(vals.len(), rows * cols);
        match ty {
            GgmlType::F32 => f32_bytes(vals),
            GgmlType::Q8_0 => {
                assert!(cols.is_multiple_of(QK));
                let mut out = Vec::with_capacity(rows * cols / QK * Q8_0_BLOCK_BYTES);
                for row in vals.chunks_exact(cols) {
                    for block in row.chunks_exact(QK) {
                        let mut blk = [0u8; Q8_0_BLOCK_BYTES];
                        crate::store_q8_0_row(block, &mut blk);
                        out.extend_from_slice(&blk);
                    }
                }
                out
            }
            GgmlType::Q4_0 => {
                assert!(cols.is_multiple_of(QK));
                let mut out = Vec::with_capacity(rows * cols / QK * compute::Q4_0_BLOCK_BYTES);
                for row in vals.chunks_exact(cols) {
                    for block in row.chunks_exact(QK) {
                        let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
                        let d = if amax == 0.0 { 0.0 } else { amax / 7.0 };
                        let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
                        let mut blk = [0u8; compute::Q4_0_BLOCK_BYTES];
                        blk[..2].copy_from_slice(&compute::f16::f32_to_f16(d).to_le_bytes());
                        for j in 0..QK / 2 {
                            let lo = ((block[j] * inv).round() as i32 + 8).clamp(0, 15) as u8;
                            let hi =
                                ((block[j + QK / 2] * inv).round() as i32 + 8).clamp(0, 15) as u8;
                            blk[2 + j] = lo | (hi << 4);
                        }
                        out.extend_from_slice(&blk);
                    }
                }
                out
            }
            other => panic!("unsupported synthetic type {other:?}"),
        }
    }
    fn expert_stack_bytes(
        ty: GgmlType,
        n_expert: usize,
        rows: usize,
        cols: usize,
        seed0: u64,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        for e in 0..n_expert {
            let vals = gen(seed0 + e as u64 * 17, rows * cols, 0.08);
            out.extend_from_slice(&matrix_bytes(ty, rows, cols, &vals));
        }
        out
    }

    struct SynthMoe {
        bytes: Vec<u8>,
    }

    impl SynthMoe {
        fn build(ty: GgmlType, with_shared: bool) -> Self {
            // token_embd/output_norm make the fixture look like a complete model.
            let mut tensors: Vec<(&'static str, Vec<u64>, GgmlType, Vec<u8>)> = vec![
                (
                    "token_embd.weight",
                    vec![DIM as u64, 8],
                    GgmlType::F32,
                    f32_bytes(&gen(1, 8 * DIM, 0.2)),
                ),
                (
                    "output_norm.weight",
                    vec![DIM as u64],
                    GgmlType::F32,
                    f32_bytes(
                        &gen(2, DIM, 0.05)
                            .iter()
                            .map(|v| v + 1.0)
                            .collect::<Vec<_>>(),
                    ),
                ),
                (
                    "blk.0.ffn_norm.weight",
                    vec![DIM as u64],
                    GgmlType::F32,
                    f32_bytes(
                        &gen(3, DIM, 0.05)
                            .iter()
                            .map(|v| v + 1.0)
                            .collect::<Vec<_>>(),
                    ),
                ),
                (
                    "blk.0.ffn_gate_inp.weight",
                    vec![DIM as u64, N_EXPERT as u64],
                    GgmlType::F32,
                    f32_bytes(&gen(10, N_EXPERT * DIM, 0.3)),
                ),
                (
                    "blk.0.ffn_gate_exps.weight",
                    vec![DIM as u64, N_FF as u64, N_EXPERT as u64],
                    ty,
                    expert_stack_bytes(ty, N_EXPERT, N_FF, DIM, 100),
                ),
                (
                    "blk.0.ffn_up_exps.weight",
                    vec![DIM as u64, N_FF as u64, N_EXPERT as u64],
                    ty,
                    expert_stack_bytes(ty, N_EXPERT, N_FF, DIM, 200),
                ),
                (
                    "blk.0.ffn_down_exps.weight",
                    vec![N_FF as u64, DIM as u64, N_EXPERT as u64],
                    ty,
                    expert_stack_bytes(ty, N_EXPERT, DIM, N_FF, 300),
                ),
            ];
            if with_shared {
                tensors.push((
                    "blk.0.ffn_gate_inp_shexp.weight",
                    vec![DIM as u64],
                    GgmlType::F32,
                    f32_bytes(&gen(400, DIM, 0.2)),
                ));
                tensors.push((
                    "blk.0.ffn_gate_shexp.weight",
                    vec![DIM as u64, N_FF as u64],
                    GgmlType::F32,
                    f32_bytes(&gen(401, N_FF * DIM, 0.08)),
                ));
                tensors.push((
                    "blk.0.ffn_up_shexp.weight",
                    vec![DIM as u64, N_FF as u64],
                    GgmlType::F32,
                    f32_bytes(&gen(402, N_FF * DIM, 0.08)),
                ));
                tensors.push((
                    "blk.0.ffn_down_shexp.weight",
                    vec![N_FF as u64, DIM as u64],
                    GgmlType::F32,
                    f32_bytes(&gen(403, DIM * N_FF, 0.08)),
                ));
            }

            let kv_count = 9u64;
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            out.extend_from_slice(&kv_count.to_le_bytes());
            kv_str(&mut out, "general.architecture", "qwen3moe");
            kv_str(&mut out, "general.name", "synthetic tiny moe");
            kv_u32(&mut out, "qwen3moe.block_count", 1);
            kv_u32(&mut out, "qwen3moe.embedding_length", DIM as u32);
            kv_u32(&mut out, "qwen3moe.feed_forward_length", N_FF as u32);
            kv_u32(&mut out, "qwen3moe.expert_feed_forward_length", N_FF as u32);
            kv_u32(&mut out, "qwen3moe.expert_count", N_EXPERT as u32);
            kv_u32(&mut out, "qwen3moe.expert_used_count", TOP_K as u32);
            kv_f32(&mut out, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-6);

            let mut offsets = Vec::with_capacity(tensors.len());
            let mut data_len = 0usize;
            for (_, _, _, bytes) in &tensors {
                data_len = data_len.div_ceil(32) * 32;
                offsets.push(data_len as u64);
                data_len += bytes.len();
            }
            for (i, (name, dims, ty, bytes)) in tensors.iter().enumerate() {
                push_str(&mut out, name);
                out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for d in dims {
                    out.extend_from_slice(&d.to_le_bytes());
                }
                out.extend_from_slice(&ty.id().to_le_bytes());
                out.extend_from_slice(&offsets[i].to_le_bytes());
                let _ = bytes;
            }
            let data_start = out.len().div_ceil(32) * 32;
            out.resize(data_start, 0);
            for (i, (_, _, _, bytes)) in tensors.iter().enumerate() {
                let want = data_start + offsets[i] as usize;
                out.resize(want, 0);
                out.extend_from_slice(bytes);
            }
            Self { bytes: out }
        }

        fn parse(&self) -> Gguf<'_> {
            Gguf::parse(&self.bytes, &Limits::default()).unwrap()
        }
    }

    // ---- independent naive f64 reference (no moe.rs/Backend calls) ----

    fn naive_f16_to_f64(bits: u16) -> f64 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exp = ((bits >> 10) & 0x1f) as i32;
        let frac = (bits & 0x3ff) as f64;
        let v = if exp == 0 {
            frac * 2.0f64.powi(-24)
        } else if exp == 31 {
            if frac == 0.0 {
                f64::INFINITY
            } else {
                f64::NAN
            }
        } else {
            (1.0 + frac / 1024.0) * 2.0f64.powi(exp - 15)
        };
        sign * v
    }

    fn naive_f32_row(t: &TensorInfo<'_>, row: usize, cols: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(cols);
        if t.ty == GgmlType::F32 {
            let off = row * cols * 4;
            for c in 0..cols {
                let b = &t.data[off + c * 4..off + c * 4 + 4];
                out.push(f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
            }
            return out;
        }
        assert_eq!(t.ty, GgmlType::Q8_0);
        let blocks = cols / 32;
        let row_bytes = blocks * 34;
        let row_data = &t.data[row * row_bytes..(row + 1) * row_bytes];
        for b in row_data.chunks_exact(34) {
            let d = naive_f16_to_f64(u16::from_le_bytes([b[0], b[1]]));
            for i in 0..32 {
                out.push(d * f64::from(b[2 + i] as i8));
            }
        }
        out
    }

    fn naive_expert_matrix(
        t: &TensorInfo<'_>,
        expert: usize,
        rows: usize,
        cols: usize,
    ) -> Vec<f64> {
        let per_row = if t.ty == GgmlType::F32 {
            cols * 4
        } else {
            cols / 32 * 34
        };
        let per_expert = rows * per_row;
        let start = expert * per_expert;
        let mut out = Vec::with_capacity(rows * cols);
        let slice = &t.data[start..start + per_expert];
        for r in 0..rows {
            let mut view = *t;
            view.data = &slice[r * per_row..(r + 1) * per_row];
            out.extend_from_slice(&naive_f32_row(&view, 0, cols));
        }
        out
    }

    fn naive_softmax(logits: &[f64]) -> Vec<f64> {
        let max = logits.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
        let exps: Vec<f64> = logits.iter().map(|&v| (v - max).exp()).collect();
        let sum: f64 = exps.iter().sum();
        exps.into_iter().map(|v| v / sum).collect()
    }

    fn naive_matvec(weights: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; rows];
        for (r, o) in out.iter_mut().enumerate() {
            let row = &weights[r * cols..(r + 1) * cols];
            *o = row.iter().zip(x).map(|(w, v)| w * v).sum();
        }
        out
    }

    fn naive_route_and_ffn(
        g: &Gguf<'_>,
        cfg: &MoeConfig,
        x: &[f64],
    ) -> (Vec<u16>, Vec<f64>, Vec<f64>) {
        let dim = x.len();
        let router_t = g.tensor("blk.0.ffn_gate_inp.weight").unwrap();
        let router_vals: Vec<f64> = (0..N_EXPERT)
            .flat_map(|e| naive_f32_row(router_t, e, dim))
            .collect();
        let logits = naive_matvec(&router_vals, N_EXPERT, dim, x);
        let probs = match cfg.gating {
            GatingFunc::Softmax => naive_softmax(&logits),
            GatingFunc::Sigmoid => logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect(),
            _ => unreachable!(),
        };
        let mut chosen: Vec<usize> = (0..N_EXPERT).collect();
        // Descending probability; equal probabilities keep the lower index.
        chosen.sort_by(|&a, &b| {
            probs[b]
                .partial_cmp(&probs[a])
                .unwrap_or(core::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let k = usize::from(cfg.n_expert_used);
        let mut ids = Vec::new();
        let mut weights = Vec::new();
        for &e in chosen.iter().take(k) {
            ids.push(e as u16);
            weights.push(probs[e]);
        }
        if cfg.norm_topk {
            let mut sum: f64 = weights.iter().sum();
            if sum < f64::from(MOE_WEIGHT_NORM_EPS) {
                sum = f64::from(MOE_WEIGHT_NORM_EPS);
            }
            for w in &mut weights {
                *w /= sum;
            }
        }
        if cfg.weight_scale != 0.0 && cfg.weight_scale != 1.0 {
            for w in &mut weights {
                *w *= f64::from(cfg.weight_scale);
            }
        }
        let gate_t = g.tensor("blk.0.ffn_gate_exps.weight").unwrap();
        let up_t = g.tensor("blk.0.ffn_up_exps.weight").unwrap();
        let down_t = g.tensor("blk.0.ffn_down_exps.weight").unwrap();
        let mut out = vec![0.0f64; dim];
        for (slot, &e) in chosen.iter().take(k).enumerate() {
            let wg = naive_expert_matrix(gate_t, e, N_FF, dim);
            let wu = naive_expert_matrix(up_t, e, N_FF, dim);
            let wd = naive_expert_matrix(down_t, e, dim, N_FF);
            let gate = naive_matvec(&wg, N_FF, dim, x);
            let up = naive_matvec(&wu, N_FF, dim, x);
            let h: Vec<f64> = gate
                .iter()
                .zip(&up)
                .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            let e_out = naive_matvec(&wd, dim, N_FF, &h);
            for (o, &v) in out.iter_mut().zip(&e_out) {
                *o += weights[slot] * v;
            }
        }
        (ids, weights, out)
    }

    fn naive_shared(g: &Gguf<'_>, cfg: &MoeConfig, x: &[f64], gated: bool) -> Vec<f64> {
        let dim = x.len();
        let gate_t = g.tensor("blk.0.ffn_gate_shexp.weight").unwrap();
        let up_t = g.tensor("blk.0.ffn_up_shexp.weight").unwrap();
        let down_t = g.tensor("blk.0.ffn_down_shexp.weight").unwrap();
        let wg: Vec<f64> = (0..N_FF)
            .flat_map(|r| naive_f32_row(gate_t, r, dim))
            .collect();
        let wu: Vec<f64> = (0..N_FF)
            .flat_map(|r| naive_f32_row(up_t, r, dim))
            .collect();
        let wd: Vec<f64> = (0..dim)
            .flat_map(|r| naive_f32_row(down_t, r, N_FF))
            .collect();
        let gate = naive_matvec(&wg, N_FF, dim, x);
        let up = naive_matvec(&wu, N_FF, dim, x);
        let h: Vec<f64> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
            .collect();
        let mut s = naive_matvec(&wd, dim, N_FF, &h);
        if gated {
            let gi = g.tensor("blk.0.ffn_gate_inp_shexp.weight").unwrap();
            let gate_vec = naive_f32_row(gi, 0, dim);
            let dot: f64 = gate_vec.iter().zip(x).map(|(a, b)| a * b).sum();
            let scale = 1.0 / (1.0 + (-dot).exp());
            for v in &mut s {
                *v *= scale;
            }
        }
        let _ = cfg;
        s
    }

    fn run_expert_ffn_vs_naive(ty: GgmlType, tol: f32) {
        let synth = SynthMoe::build(ty, false);
        let gguf = synth.parse();
        let cfg = base_cfg();
        let gate_exps = ExpertTensorRef::load(&gguf, "blk.0.ffn_gate_exps.weight").unwrap();
        let up_exps = ExpertTensorRef::load(&gguf, "blk.0.ffn_up_exps.weight").unwrap();
        let down_exps = ExpertTensorRef::load(&gguf, "blk.0.ffn_down_exps.weight").unwrap();
        let router_t = gguf.tensor("blk.0.ffn_gate_inp.weight").unwrap();
        let router = router_t.as_matrix().unwrap();

        let backend: &dyn Backend = &Scalar;
        let counters = OpCounters::new();
        let exec = CpuExecutor::new(backend, &counters);
        let mut x = vec![0.0f32; DIM];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (i as f32 * 0.13 - 2.0) * 0.4;
        }
        let mut logits = vec![0.0f32; N_EXPERT];
        exec.matmul(&router, &x, None, None, 1, 0..N_EXPERT, &mut logits);
        let mut r = Route::empty();
        route(&cfg, &logits, &mut r).unwrap();
        let x_f64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        let (naive_ids, _naive_weights, naive_out) = naive_route_and_ffn(&gguf, &cfg, &x_f64);
        let actual_ids: Vec<u16> = r.choices().iter().map(|c| c.expert).collect();
        assert_eq!(actual_ids, naive_ids, "routing ids differ");

        let mut gate = vec![0.0f32; N_FF];
        let mut up = vec![0.0f32; N_FF];
        let mut tmp = vec![0.0f32; DIM];
        let mut q8_d = if ty.is_q8_activated() {
            vec![0u8; DIM / QK * Q8_0_BLOCK_BYTES]
        } else {
            Vec::new()
        };
        let mut q8_h = if ty.is_q8_activated() {
            vec![0u8; N_FF / QK * Q8_0_BLOCK_BYTES]
        } else {
            Vec::new()
        };
        let mut out = vec![0.0f32; DIM];
        let mut scratch = MoeScratch {
            gate: &mut gate,
            up: &mut up,
            expert_out: &mut tmp,
            q8_d: &mut q8_d,
            q8_h: &mut q8_h,
        };
        expert_ffn(
            &exec,
            &x,
            &cfg,
            &r,
            &gate_exps,
            &up_exps,
            &down_exps,
            &mut scratch,
            &mut out,
        )
        .unwrap();
        let diff = assert_f32_close(&out, &naive_out, tol, "expert_ffn");
        std::println!("moe expert FFN {ty:?} max_abs_diff={diff}");
    }

    #[test]
    fn expert_ffn_f32_matches_naive() {
        run_expert_ffn_vs_naive(GgmlType::F32, 1e-5);
    }

    #[test]
    fn expert_ffn_q8_0_matches_naive_dequantized() {
        run_expert_ffn_vs_naive(GgmlType::Q8_0, 1e-3);
    }

    #[test]
    fn expert_slice_addressing_and_bounds() {
        for ty in [GgmlType::F32, GgmlType::Q8_0] {
            let synth = SynthMoe::build(ty, false);
            let gguf = synth.parse();
            let t = gguf.tensor("blk.0.ffn_gate_exps.weight").unwrap();
            let exps = ExpertTensorRef::load(&gguf, "blk.0.ffn_gate_exps.weight").unwrap();
            assert_eq!(exps.n_expert(), N_EXPERT as u16);
            assert_eq!(exps.rows(), N_FF as u32);
            assert_eq!(exps.cols(), DIM as u32);
            let row_bytes = ty.row_bytes(DIM).unwrap();
            assert_eq!(exps.row_bytes() as usize, row_bytes);
            assert_eq!(exps.slice_bytes() as usize, N_FF * row_bytes);
            assert_eq!(exps.total_bytes(), t.data.len() as u64);
            assert_eq!(exps.ty(), ty);
            for e in 0..N_EXPERT {
                let m = exps.resident_matrix(e as u16).unwrap();
                assert_eq!(m.rows(), N_FF);
                assert_eq!(m.cols(), DIM);
                assert_eq!(m.ty(), ty);
                let start = e * N_FF * row_bytes;
                let want = &t.data[start..start + N_FF * row_bytes];
                assert_eq!(m.data(), want);
                // Zero-copy: pointer identity with the GGUF tensor slice.
                assert_eq!(m.data().as_ptr(), want.as_ptr());
            }
            let m0 = exps.resident_matrix(0).unwrap();
            let m1 = exps.resident_matrix(1).unwrap();
            assert_ne!(m0.data(), m1.data());
            assert_eq!(
                exps.resident_matrix(N_EXPERT as u16).unwrap_err(),
                MoeError::InvalidExpert {
                    expert: N_EXPERT as u16,
                    n_expert: N_EXPERT as u16
                }
            );
            assert!(matches!(
                ExpertTensorRef::load(&gguf, "missing.weight"),
                Err(MoeError::MissingTensor)
            ));
        }

        // Shape/type validation on synthetic TensorInfo values.
        let data = [0u8; 16];
        let bad_dims = TensorInfo {
            first_row: 0,
            name: "x",
            dims: [DIM as u64, N_FF as u64, 0, 0],
            n_dims: 3,
            ty: GgmlType::F32,
            data: &data,
            shard: 0,
            offset: 0,
        };
        assert_eq!(
            ExpertTensorRef::from_tensor(&bad_dims),
            Err(MoeError::BadTensorShape)
        );
        let bad_ndims = TensorInfo {
            first_row: 0,
            name: "x",
            dims: [DIM as u64, N_FF as u64, 0, 0],
            n_dims: 2,
            ty: GgmlType::F32,
            data: &data,
            shard: 0,
            offset: 0,
        };
        assert_eq!(
            ExpertTensorRef::from_tensor(&bad_ndims),
            Err(MoeError::BadTensorShape)
        );
        let bad_len = TensorInfo {
            first_row: 0,
            name: "x",
            dims: [DIM as u64, N_FF as u64, N_EXPERT as u64, 0],
            n_dims: 3,
            ty: GgmlType::F32,
            data: &data,
            shard: 0,
            offset: 0,
        };
        assert_eq!(
            ExpertTensorRef::from_tensor(&bad_len),
            Err(MoeError::BadTensorShape)
        );
        let bad_ty = TensorInfo {
            first_row: 0,
            name: "x",
            dims: [DIM as u64, N_FF as u64, N_EXPERT as u64, 0],
            n_dims: 3,
            ty: GgmlType::Q4_0x4,
            data: &data,
            shard: 0,
            offset: 0,
        };
        assert_eq!(
            ExpertTensorRef::from_tensor(&bad_ty),
            Err(MoeError::UnsupportedTensorType(GgmlType::Q4_0x4.id()))
        );
    }

    #[test]
    fn shared_expert_gated_and_ungated_match_naive() {
        let synth = SynthMoe::build(GgmlType::F32, true);
        let gguf = synth.parse();
        let mut cfg = base_cfg();
        cfg.n_ff_shexp = N_FF as u32;
        let gate_inp_t = gguf.tensor("blk.0.ffn_gate_inp_shexp.weight").unwrap();
        let mut gate_inp = vec![0.0f32; DIM];
        for (i, b) in gate_inp_t.data.chunks_exact(4).enumerate() {
            gate_inp[i] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
        let weights = SharedExpertWeights {
            gate: gguf
                .tensor("blk.0.ffn_gate_shexp.weight")
                .unwrap()
                .as_matrix()
                .unwrap(),
            up: gguf
                .tensor("blk.0.ffn_up_shexp.weight")
                .unwrap()
                .as_matrix()
                .unwrap(),
            down: gguf
                .tensor("blk.0.ffn_down_shexp.weight")
                .unwrap()
                .as_matrix()
                .unwrap(),
            gate_inp: Some(&gate_inp),
        };
        let backend: &dyn Backend = &Scalar;
        let counters = OpCounters::new();
        let exec = CpuExecutor::new(backend, &counters);
        let x: Vec<f32> = (0..DIM).map(|i| (i as f32 * 0.11 - 1.5) * 0.35).collect();
        let x_f64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        let mut gate = vec![0.0f32; N_FF];
        let mut up = vec![0.0f32; N_FF];
        let mut tmp = vec![0.0f32; DIM];
        let mut q8_d = Vec::new();
        let mut q8_h = Vec::new();
        let mut out = vec![0.0f32; DIM];
        let mut scratch = MoeScratch {
            gate: &mut gate,
            up: &mut up,
            expert_out: &mut tmp,
            q8_d: &mut q8_d,
            q8_h: &mut q8_h,
        };
        for gated in [true, false] {
            cfg.shared_gate = gated;
            let mut w = weights;
            w.gate_inp = gated.then_some(gate_inp.as_slice());
            for (i, v) in out.iter_mut().enumerate() {
                *v = i as f32 * 0.001;
            }
            let before = out.clone();
            shared_expert_ffn(&exec, &x, &cfg, &w, &mut scratch, &mut out).unwrap();
            let s = naive_shared(&gguf, &cfg, &x_f64, gated);
            let added: Vec<f32> = out.iter().zip(&before).map(|(&a, &b)| a - b).collect();
            let diff = assert_f32_close(&added, &s, 1e-5, "shared_expert");
            std::println!("moe shared gated={gated} max_abs_diff={diff}");
        }
        // Routed + shared combined (qwen3.5-style MoE layer output).
        cfg.shared_gate = true;
        let gate_exps = ExpertTensorRef::load(&gguf, "blk.0.ffn_gate_exps.weight").unwrap();
        let up_exps = ExpertTensorRef::load(&gguf, "blk.0.ffn_up_exps.weight").unwrap();
        let down_exps = ExpertTensorRef::load(&gguf, "blk.0.ffn_down_exps.weight").unwrap();
        let router = gguf
            .tensor("blk.0.ffn_gate_inp.weight")
            .unwrap()
            .as_matrix()
            .unwrap();
        let mut logits = vec![0.0f32; N_EXPERT];
        exec.matmul(&router, &x, None, None, 1, 0..N_EXPERT, &mut logits);
        let mut r = Route::empty();
        route(&cfg, &logits, &mut r).unwrap();
        let mut combined = vec![0.0f32; DIM];
        expert_ffn(
            &exec,
            &x,
            &cfg,
            &r,
            &gate_exps,
            &up_exps,
            &down_exps,
            &mut scratch,
            &mut combined,
        )
        .unwrap();
        shared_expert_ffn(&exec, &x, &cfg, &weights, &mut scratch, &mut combined).unwrap();
        let (_ids, _, routed_naive) = naive_route_and_ffn(&gguf, &cfg, &x_f64);
        let shared_naive = naive_shared(&gguf, &cfg, &x_f64, true);
        let expected: Vec<f64> = routed_naive
            .iter()
            .zip(&shared_naive)
            .map(|(a, b)| a + b)
            .collect();
        let diff = assert_f32_close(&combined, &expected, 1e-5, "routed_plus_shared");
        std::println!("moe routed+shared max_abs_diff={diff}");
    }

    #[test]
    fn expert_ffn_rejects_bad_shapes_and_short_scratch() {
        let synth = SynthMoe::build(GgmlType::F32, false);
        let gguf = synth.parse();
        let cfg = base_cfg();
        let gate_exps = ExpertTensorRef::load(&gguf, "blk.0.ffn_gate_exps.weight").unwrap();
        let up_exps = ExpertTensorRef::load(&gguf, "blk.0.ffn_up_exps.weight").unwrap();
        let down_exps = ExpertTensorRef::load(&gguf, "blk.0.ffn_down_exps.weight").unwrap();
        let backend: &dyn Backend = &Scalar;
        let counters = OpCounters::new();
        let exec = CpuExecutor::new(backend, &counters);
        let mut r = Route::empty();
        r.len = 2;
        r.choices[0] = ExpertChoice {
            expert: 0,
            weight: 0.5,
        };
        r.choices[1] = ExpertChoice {
            expert: 1,
            weight: 0.5,
        };
        let x = vec![0.0f32; DIM];
        let mut gate = vec![0.0f32; N_FF];
        let mut up = vec![0.0f32; N_FF];
        let mut tmp = vec![0.0f32; DIM];
        let mut out = vec![0.0f32; DIM];
        {
            let mut scratch = MoeScratch {
                gate: &mut gate[..N_FF - 1],
                up: &mut up,
                expert_out: &mut tmp,
                q8_d: &mut [],
                q8_h: &mut [],
            };
            assert_eq!(
                expert_ffn(
                    &exec,
                    &x,
                    &cfg,
                    &r,
                    &gate_exps,
                    &up_exps,
                    &down_exps,
                    &mut scratch,
                    &mut out
                ),
                Err(MoeError::ShapeMismatch {
                    expected: N_FF,
                    got: N_FF - 1
                })
            );
        }
        let mut scratch = MoeScratch {
            gate: &mut gate,
            up: &mut up,
            expert_out: &mut tmp,
            q8_d: &mut [],
            q8_h: &mut [],
        };
        let bad_route = Route::empty();
        assert_eq!(
            expert_ffn(
                &exec,
                &x,
                &cfg,
                &bad_route,
                &gate_exps,
                &up_exps,
                &down_exps,
                &mut scratch,
                &mut out
            ),
            Err(MoeError::ShapeMismatch {
                expected: TOP_K,
                got: 0
            })
        );
        let mut bad_route = r;
        bad_route.choices[1].expert = N_EXPERT as u16;
        assert_eq!(
            expert_ffn(
                &exec,
                &x,
                &cfg,
                &bad_route,
                &gate_exps,
                &up_exps,
                &down_exps,
                &mut scratch,
                &mut out
            ),
            Err(MoeError::InvalidExpert {
                expert: N_EXPERT as u16,
                n_expert: N_EXPERT as u16
            })
        );
    }

    struct MemShard(Vec<u8>);

    impl paged_weights::ShardStore for MemShard {
        fn shard_count(&self) -> u32 {
            1
        }
        fn size(&mut self, shard: u32) -> Result<u64, StorageError> {
            if shard == 0 {
                Ok(self.0.len() as u64)
            } else {
                Err(StorageError::BadPath)
            }
        }
        fn read_exact_at(
            &mut self,
            shard: u32,
            offset: u64,
            buf: &mut [u8],
        ) -> Result<(), StorageError> {
            if shard != 0 {
                return Err(StorageError::BadPath);
            }
            let start = usize::try_from(offset)
                .map_err(|_| StorageError::Corrupt(paged_weights::SHORT_READ))?;
            let end = start
                .checked_add(buf.len())
                .ok_or(StorageError::Corrupt(paged_weights::SHORT_READ))?;
            let data = self
                .0
                .get(start..end)
                .ok_or(StorageError::Corrupt(paged_weights::SHORT_READ))?;
            buf.copy_from_slice(data);
            Ok(())
        }
    }

    struct CancelAlways;

    impl paged_weights::CancelToken for CancelAlways {
        fn is_cancelled(&self) -> bool {
            true
        }
    }

    fn expected_route_frames(
        provider: &paged_weights::PagedWeights<'_>,
        routes: &Route,
        tensors: &[&ExpertTensorRef<'_>; 3],
    ) -> usize {
        let max_frame = provider.max_frame_bytes();
        let mut frames = 0usize;
        for _ in routes.choices() {
            for tensor in tensors {
                if let ExpertTensorRef::Paged { desc, .. } = tensor {
                    let tile = tile_rows_for(desc.rows, desc.row_bytes, max_frame);
                    frames += desc.rows.div_ceil(tile) as usize;
                }
            }
        }
        frames
    }

    fn run_paged_expert_ffn_matches_resident(ty: GgmlType, budget: u64) {
        let synth = SynthMoe::build(ty, false);
        let gguf = synth.parse();
        let cfg = base_cfg();
        let gate_r = ExpertTensorRef::load(&gguf, "blk.0.ffn_gate_exps.weight").unwrap();
        let up_r = ExpertTensorRef::load(&gguf, "blk.0.ffn_up_exps.weight").unwrap();
        let down_r = ExpertTensorRef::load(&gguf, "blk.0.ffn_down_exps.weight").unwrap();
        let router = gguf
            .tensor("blk.0.ffn_gate_inp.weight")
            .unwrap()
            .as_matrix()
            .unwrap();
        let backend: &dyn Backend = &Scalar;
        let counters = OpCounters::new();
        let exec = CpuExecutor::new(backend, &counters);
        let x: Vec<f32> = (0..DIM).map(|i| (i as f32 * 0.11 - 1.3) * 0.3).collect();
        let mut logits = vec![0.0f32; N_EXPERT];
        exec.matmul(&router, &x, None, None, 1, 0..N_EXPERT, &mut logits);
        let mut r = Route::empty();
        route(&cfg, &logits, &mut r).unwrap();
        assert_eq!(r.len as usize, TOP_K);

        let mut gate = vec![0.0f32; N_FF];
        let mut up = vec![0.0f32; N_FF];
        let mut tmp = vec![0.0f32; DIM];
        let mut q8_d = if ty.is_q8_activated() {
            vec![0u8; DIM / QK * Q8_0_BLOCK_BYTES]
        } else {
            Vec::new()
        };
        let mut q8_h = if ty.is_q8_activated() {
            vec![0u8; N_FF / QK * Q8_0_BLOCK_BYTES]
        } else {
            Vec::new()
        };
        let mut resident_out = vec![0.0f32; DIM];
        {
            let mut scratch = MoeScratch {
                gate: &mut gate,
                up: &mut up,
                expert_out: &mut tmp,
                q8_d: &mut q8_d,
                q8_h: &mut q8_h,
            };
            expert_ffn(
                &exec,
                &x,
                &cfg,
                &r,
                &gate_r,
                &up_r,
                &down_r,
                &mut scratch,
                &mut resident_out,
            )
            .unwrap();
        }

        let mut provider = PagedWeights::open(
            Box::new(MemShard(synth.bytes.clone())),
            CacheConfig {
                budget_bytes: budget,
                max_frame_bytes: 1024,
            },
            &HeaderLimits::default(),
        )
        .unwrap();
        let gate_p = ExpertTensorRef::load_paged(&provider, "blk.0.ffn_gate_exps.weight").unwrap();
        let up_p = ExpertTensorRef::load_paged(&provider, "blk.0.ffn_up_exps.weight").unwrap();
        let down_p = ExpertTensorRef::load_paged(&provider, "blk.0.ffn_down_exps.weight").unwrap();
        assert!(matches!(gate_p, ExpertTensorRef::Paged { .. }));
        assert_eq!(
            gate_p.resident_matrix(0).unwrap_err(),
            MoeError::NotResident
        );
        assert_eq!(gate_p.ty(), ty);

        let expected_frames = expected_route_frames(&provider, &r, &[&gate_p, &up_p, &down_p]);
        prefetch_route(&mut provider, &cfg, &r, &gate_p, &up_p, &down_p, &()).unwrap();
        let s = provider.stats();
        assert_eq!(s.pinned_bytes, 0);
        assert_eq!(s.misses, expected_frames as u64);
        assert_eq!(s.reads, expected_frames as u64);
        assert_eq!(s.hits, 0);
        assert!(s.cache_live_bytes <= budget);

        let mut paged_out = vec![0.0f32; DIM];
        let mut gate = vec![0.0f32; N_FF];
        let mut up = vec![0.0f32; N_FF];
        let mut tmp = vec![0.0f32; DIM];
        let mut q8_d = if ty.is_q8_activated() {
            vec![0u8; DIM / QK * Q8_0_BLOCK_BYTES]
        } else {
            Vec::new()
        };
        let mut q8_h = if ty.is_q8_activated() {
            vec![0u8; N_FF / QK * Q8_0_BLOCK_BYTES]
        } else {
            Vec::new()
        };
        let reads_before_ffn = provider.stats().reads;
        {
            let mut scratch = MoeScratch {
                gate: &mut gate,
                up: &mut up,
                expert_out: &mut tmp,
                q8_d: &mut q8_d,
                q8_h: &mut q8_h,
            };
            expert_ffn_paged(
                &exec,
                &x,
                &cfg,
                &r,
                &gate_p,
                &up_p,
                &down_p,
                &mut provider,
                &mut scratch,
                &mut paged_out,
            )
            .unwrap();
        }
        assert_eq!(paged_out.len(), resident_out.len());
        for (i, (&a, &b)) in paged_out.iter().zip(&resident_out).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "paged/resident bit mismatch at {i}: paged {a}, resident {b}"
            );
        }
        let s = provider.stats();
        assert_eq!(s.pinned_bytes, 0);
        assert!(s.cache_live_bytes <= budget);
        if budget >= (expected_frames as u64 * 1024) {
            assert_eq!(s.reads, reads_before_ffn, "fully prefetched tiles must hit");
            assert_eq!(s.hits, expected_frames as u64);
        } else {
            assert!(s.evictions > 0);
        }

        // Cancelled prefetch propagates without reading or caching a frame.
        let mut provider2 = PagedWeights::open(
            Box::new(MemShard(synth.bytes.clone())),
            CacheConfig {
                budget_bytes: 4096,
                max_frame_bytes: 1024,
            },
            &HeaderLimits::default(),
        )
        .unwrap();
        let gate_p2 =
            ExpertTensorRef::load_paged(&provider2, "blk.0.ffn_gate_exps.weight").unwrap();
        let up_p2 = ExpertTensorRef::load_paged(&provider2, "blk.0.ffn_up_exps.weight").unwrap();
        let down_p2 =
            ExpertTensorRef::load_paged(&provider2, "blk.0.ffn_down_exps.weight").unwrap();
        assert_eq!(
            prefetch_route(
                &mut provider2,
                &cfg,
                &r,
                &gate_p2,
                &up_p2,
                &down_p2,
                &CancelAlways,
            ),
            Err(MoeError::Paged(PagedError::Cancelled))
        );
        assert_eq!(provider2.stats().frames, 0);
        assert_eq!(provider2.stats().reads, 0);
        std::println!(
            "moe paged {ty:?} budget={budget} frames={expected_frames} bit-exact resident match"
        );
    }

    #[test]
    fn paged_expert_ffn_matches_resident_exactly() {
        run_paged_expert_ffn_matches_resident(GgmlType::F32, 64 * 1024);
        run_paged_expert_ffn_matches_resident(GgmlType::F32, 2048);
        run_paged_expert_ffn_matches_resident(GgmlType::Q8_0, 64 * 1024);
        run_paged_expert_ffn_matches_resident(GgmlType::Q8_0, 2048);
    }

    #[test]
    fn expert_ffn_accumulates_in_route_order_and_preserves_ties() {
        let synth = SynthMoe::build(GgmlType::F32, false);
        let gguf = synth.parse();
        let mut cfg = base_cfg();
        cfg.n_expert_used = 3;
        cfg.n_ff_shexp = 0;
        let mut tie = Route::empty();
        route(&cfg, &[2.0f32, 2.0, 2.0, 2.0], &mut tie).unwrap();
        let tie_ids: Vec<u16> = tie.choices().iter().map(|c| c.expert).collect();
        assert_eq!(tie_ids, vec![0, 1, 2]);
        for c in tie.choices() {
            assert!((c.weight - 1.0 / 3.0).abs() < 1e-6);
        }

        let mut r = Route::empty();
        r.len = 3;
        r.choices[0] = ExpertChoice {
            expert: 0,
            weight: 0.4,
        };
        r.choices[1] = ExpertChoice {
            expert: 2,
            weight: 0.35,
        };
        r.choices[2] = ExpertChoice {
            expert: 1,
            weight: 0.25,
        };

        let gate_r = ExpertTensorRef::load(&gguf, "blk.0.ffn_gate_exps.weight").unwrap();
        let up_r = ExpertTensorRef::load(&gguf, "blk.0.ffn_up_exps.weight").unwrap();
        let down_r = ExpertTensorRef::load(&gguf, "blk.0.ffn_down_exps.weight").unwrap();
        let x: Vec<f32> = (0..DIM).map(|i| (i as f32 * 0.09 - 1.1) * 0.3).collect();
        let backend: &dyn Backend = &Scalar;
        let counters = OpCounters::new();
        let exec = CpuExecutor::new(backend, &counters);

        let mut out_res = vec![0.0f32; DIM];
        let mut gate = vec![0.0f32; N_FF];
        let mut up = vec![0.0f32; N_FF];
        let mut tmp = vec![0.0f32; DIM];
        let mut scratch = MoeScratch {
            gate: &mut gate,
            up: &mut up,
            expert_out: &mut tmp,
            q8_d: &mut [],
            q8_h: &mut [],
        };
        expert_ffn(
            &exec,
            &x,
            &cfg,
            &r,
            &gate_r,
            &up_r,
            &down_r,
            &mut scratch,
            &mut out_res,
        )
        .unwrap();

        let mut cfg1 = cfg;
        cfg1.n_expert_used = 1;
        let mut expert_outs = Vec::new();
        for choice in r.choices() {
            let mut one = Route::empty();
            one.len = 1;
            one.choices[0] = ExpertChoice {
                expert: choice.expert,
                weight: 1.0,
            };
            let mut gate = vec![0.0f32; N_FF];
            let mut up = vec![0.0f32; N_FF];
            let mut tmp = vec![0.0f32; DIM];
            let mut out = vec![0.0f32; DIM];
            let mut scratch = MoeScratch {
                gate: &mut gate,
                up: &mut up,
                expert_out: &mut tmp,
                q8_d: &mut [],
                q8_h: &mut [],
            };
            expert_ffn(
                &exec,
                &x,
                &cfg1,
                &one,
                &gate_r,
                &up_r,
                &down_r,
                &mut scratch,
                &mut out,
            )
            .unwrap();
            expert_outs.push(out);
        }
        let mut manual = vec![0.0f32; DIM];
        for (i, choice) in r.choices().iter().enumerate() {
            exec.axpy(choice.weight, &expert_outs[i], &mut manual);
        }
        let mut reversed = vec![0.0f32; DIM];
        for (i, choice) in r.choices().iter().enumerate().rev() {
            exec.axpy(choice.weight, &expert_outs[i], &mut reversed);
        }
        assert_eq!(
            out_res.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            manual.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_ne!(
            manual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            reversed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "test route/weights must expose accumulation-order sensitivity"
        );

        let mut provider = PagedWeights::open(
            Box::new(MemShard(synth.bytes.clone())),
            CacheConfig {
                budget_bytes: 64 * 1024,
                max_frame_bytes: 1024,
            },
            &HeaderLimits::default(),
        )
        .unwrap();
        let gate_p = ExpertTensorRef::load_paged(&provider, "blk.0.ffn_gate_exps.weight").unwrap();
        let up_p = ExpertTensorRef::load_paged(&provider, "blk.0.ffn_up_exps.weight").unwrap();
        let down_p = ExpertTensorRef::load_paged(&provider, "blk.0.ffn_down_exps.weight").unwrap();
        let mut out_paged = vec![0.0f32; DIM];
        let mut gate = vec![0.0f32; N_FF];
        let mut up = vec![0.0f32; N_FF];
        let mut tmp = vec![0.0f32; DIM];
        let mut scratch = MoeScratch {
            gate: &mut gate,
            up: &mut up,
            expert_out: &mut tmp,
            q8_d: &mut [],
            q8_h: &mut [],
        };
        expert_ffn_paged(
            &exec,
            &x,
            &cfg,
            &r,
            &gate_p,
            &up_p,
            &down_p,
            &mut provider,
            &mut scratch,
            &mut out_paged,
        )
        .unwrap();
        assert_eq!(
            out_paged.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_res.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let mut out_accel = vec![0.0f32; DIM];
        let mut gate = vec![0.0f32; N_FF];
        let mut up = vec![0.0f32; N_FF];
        let mut tmp = vec![0.0f32; DIM];
        let mut scratch = MoeScratch {
            gate: &mut gate,
            up: &mut up,
            expert_out: &mut tmp,
            q8_d: &mut [],
            q8_h: &mut [],
        };
        let mut node_ops = [0u64; crate::MAX_BACKENDS];
        let mut matmul_ops = [0u64; crate::MAX_BACKENDS];
        expert_ffn_paged_accel(
            &exec,
            &x,
            &cfg,
            &r,
            &gate_p,
            &up_p,
            &down_p,
            &mut provider,
            None,
            crate::PlacementPhase::Decode,
            0,
            &mut |_| true,
            &mut node_ops,
            &mut matmul_ops,
            &mut scratch,
            &mut out_accel,
        )
        .unwrap();
        assert_eq!(
            out_accel.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_res.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
    // ---- synthetic tiny granitemoe fixture + independent naive full model ----

    const GR_VOCAB: usize = 8;
    const GR_LAYERS: usize = 2;
    const GR_HEADS: usize = 2;
    const GR_KV_HEADS: usize = 1;
    const GR_HEAD_DIM: usize = DIM / GR_HEADS;
    const GR_KV_DIM: usize = GR_KV_HEADS * GR_HEAD_DIM;
    const GR_MAX_SEQ: usize = 32;
    const GR_ROPE_THETA: f32 = 10_000.0;
    const GR_RMS_EPS: f32 = 1e-6;

    #[derive(Clone, Copy, Debug)]
    struct GraniteScalars {
        embedding: Option<f32>,
        residual: Option<f32>,
        attention: Option<f32>,
        logit_scale: f32,
    }

    fn granite_defaults() -> GraniteScalars {
        GraniteScalars {
            embedding: None,
            residual: None,
            attention: None,
            logit_scale: 1.0,
        }
    }

    #[test]
    fn rotation_metadata_on_granite_moe_is_refused_resident_and_paged() {
        let plain = build_granite_gguf(granite_defaults());
        // `prism.hadamard.version = 1` plus padding to 64 bytes, inserted
        // before the other metadata so tensor data stays aligned.
        let mut extra = Vec::new();
        for (key, ty, value) in [
            ("prism.hadamard.version", 4u32, &1u32.to_le_bytes()[..]),
            ("x.pad", 8, &[1, 0, 0, 0, 0, 0, 0, 0, b'p']),
        ] {
            extra.extend_from_slice(&(key.len() as u64).to_le_bytes());
            extra.extend_from_slice(key.as_bytes());
            extra.extend_from_slice(&ty.to_le_bytes());
            extra.extend_from_slice(value);
        }
        assert_eq!(extra.len() % 32, 0);
        let count = u64::from_le_bytes(plain[16..24].try_into().unwrap()) + 2;
        let mut bytes = plain[..16].to_vec();
        bytes.extend_from_slice(&count.to_le_bytes());
        bytes.extend_from_slice(&extra);
        bytes.extend_from_slice(&plain[24..]);

        let load = |bytes: &[u8]| {
            let g = model_format::Gguf::parse(bytes, &Limits::default()).unwrap();
            let resident = crate::Model::load(&g).map(|_| ());
            let mut provider = paged_weights::PagedWeights::open(
                Box::new(MemShard(bytes.to_vec())),
                CacheConfig {
                    budget_bytes: 1 << 20,
                    max_frame_bytes: 1 << 16,
                },
                &HeaderLimits::default(),
            )
            .unwrap();
            [
                resident,
                crate::Model::load_paged(&mut provider).map(|_| ()),
            ]
        };
        assert_eq!(load(&plain), [Ok(()), Ok(())]);
        for got in load(&bytes) {
            let got = format!("{got:?}");
            assert!(
                got.contains("prism.hadamard: unsupported architecture"),
                "{got}"
            );
        }
    }

    fn build_granite_gguf(s: GraniteScalars) -> Vec<u8> {
        build_granite_gguf_typed(s, GgmlType::F32)
    }

    fn build_granite_gguf_typed(s: GraniteScalars, ty: GgmlType) -> Vec<u8> {
        let mut tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();
        let embedding = gen(101, GR_VOCAB * DIM, 0.35);
        tensors.push((
            String::from("token_embd.weight"),
            vec![DIM as u64, GR_VOCAB as u64],
            ty,
            matrix_bytes(ty, GR_VOCAB, DIM, &embedding),
        ));
        let output_norm: Vec<f32> = gen(102, DIM, 0.05).iter().map(|v| v + 1.0).collect();
        tensors.push((
            String::from("output_norm.weight"),
            vec![DIM as u64],
            GgmlType::F32,
            f32_bytes(&output_norm),
        ));
        for layer in 0..GR_LAYERS {
            let base = 1000u64 + layer as u64 * 100;
            let attn_norm: Vec<f32> = gen(base + 1, DIM, 0.05).iter().map(|v| v + 1.0).collect();
            let ffn_norm: Vec<f32> = gen(base + 2, DIM, 0.05).iter().map(|v| v + 1.0).collect();
            tensors.push((
                format!("blk.{layer}.attn_norm.weight"),
                vec![DIM as u64],
                GgmlType::F32,
                f32_bytes(&attn_norm),
            ));
            tensors.push((
                format!("blk.{layer}.ffn_norm.weight"),
                vec![DIM as u64],
                GgmlType::F32,
                f32_bytes(&ffn_norm),
            ));
            tensors.push((
                format!("blk.{layer}.attn_q.weight"),
                vec![DIM as u64, DIM as u64],
                ty,
                matrix_bytes(ty, DIM, DIM, &gen(base + 3, DIM * DIM, 0.15)),
            ));
            tensors.push((
                format!("blk.{layer}.attn_k.weight"),
                vec![DIM as u64, GR_KV_DIM as u64],
                ty,
                matrix_bytes(ty, GR_KV_DIM, DIM, &gen(base + 4, GR_KV_DIM * DIM, 0.15)),
            ));
            tensors.push((
                format!("blk.{layer}.attn_v.weight"),
                vec![DIM as u64, GR_KV_DIM as u64],
                ty,
                matrix_bytes(ty, GR_KV_DIM, DIM, &gen(base + 5, GR_KV_DIM * DIM, 0.15)),
            ));
            tensors.push((
                format!("blk.{layer}.attn_output.weight"),
                vec![DIM as u64, DIM as u64],
                ty,
                matrix_bytes(ty, DIM, DIM, &gen(base + 6, DIM * DIM, 0.15)),
            ));
            tensors.push((
                format!("blk.{layer}.ffn_gate_inp.weight"),
                vec![DIM as u64, N_EXPERT as u64],
                GgmlType::F32,
                f32_bytes(&gen(base + 7, N_EXPERT * DIM, 0.45)),
            ));
            tensors.push((
                format!("blk.{layer}.ffn_gate_exps.weight"),
                vec![DIM as u64, N_FF as u64, N_EXPERT as u64],
                ty,
                expert_stack_bytes(ty, N_EXPERT, N_FF, DIM, base + 10),
            ));
            tensors.push((
                format!("blk.{layer}.ffn_up_exps.weight"),
                vec![DIM as u64, N_FF as u64, N_EXPERT as u64],
                ty,
                expert_stack_bytes(ty, N_EXPERT, N_FF, DIM, base + 20),
            ));
            tensors.push((
                format!("blk.{layer}.ffn_down_exps.weight"),
                vec![N_FF as u64, DIM as u64, N_EXPERT as u64],
                ty,
                expert_stack_bytes(ty, N_EXPERT, DIM, N_FF, base + 30),
            ));
        }

        let mut kv = Vec::new();
        kv_str(&mut kv, "general.architecture", "granitemoe");
        kv_str(&mut kv, "general.name", "synthetic tiny granite moe");
        kv_u32(&mut kv, "granitemoe.block_count", GR_LAYERS as u32);
        kv_u32(&mut kv, "granitemoe.embedding_length", DIM as u32);
        kv_u32(&mut kv, "granitemoe.feed_forward_length", N_FF as u32);
        kv_u32(&mut kv, "granitemoe.expert_count", N_EXPERT as u32);
        kv_u32(&mut kv, "granitemoe.expert_used_count", TOP_K as u32);
        kv_u32(&mut kv, "granitemoe.attention.head_count", GR_HEADS as u32);
        kv_u32(
            &mut kv,
            "granitemoe.attention.head_count_kv",
            GR_KV_HEADS as u32,
        );
        kv_f32(
            &mut kv,
            "granitemoe.attention.layer_norm_rms_epsilon",
            GR_RMS_EPS,
        );
        kv_u32(&mut kv, "granitemoe.context_length", GR_MAX_SEQ as u32);
        kv_f32(&mut kv, "granitemoe.rope.freq_base", GR_ROPE_THETA);
        kv_u32(
            &mut kv,
            "granitemoe.rope.dimension_count",
            GR_HEAD_DIM as u32,
        );
        kv_u32(&mut kv, "granitemoe.vocab_size", GR_VOCAB as u32);
        kv_f32(&mut kv, "granitemoe.logit_scale", s.logit_scale);
        if let Some(v) = s.embedding {
            kv_f32(&mut kv, "granitemoe.embedding_scale", v);
        }
        if let Some(v) = s.residual {
            kv_f32(&mut kv, "granitemoe.residual_scale", v);
        }
        if let Some(v) = s.attention {
            kv_f32(&mut kv, "granitemoe.attention.scale", v);
        }
        let kv_count = 15
            + s.embedding.is_some() as u64
            + s.residual.is_some() as u64
            + s.attention.is_some() as u64;

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&kv_count.to_le_bytes());
        out.extend_from_slice(&kv);
        let mut offsets = Vec::with_capacity(tensors.len());
        let mut data_len = 0usize;
        for (_, _, _, bytes) in &tensors {
            data_len = data_len.div_ceil(32) * 32;
            offsets.push(data_len as u64);
            data_len += bytes.len();
        }
        for (i, (name, dims, tensor_ty, _)) in tensors.iter().enumerate() {
            push_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&tensor_ty.id().to_le_bytes());
            out.extend_from_slice(&offsets[i].to_le_bytes());
        }
        let data_start = out.len().div_ceil(32) * 32;
        out.resize(data_start + data_len, 0);
        for (i, (_, _, _, bytes)) in tensors.iter().enumerate() {
            let start = data_start + offsets[i] as usize;
            out[start..start + bytes.len()].copy_from_slice(bytes);
        }
        out
    }

    fn naive_f64_tensor(g: &Gguf<'_>, name: &str) -> Vec<f64> {
        let t = g.tensor(name).unwrap_or_else(|| panic!("missing {name}"));
        t.data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64)
            .collect()
    }

    #[derive(Clone)]
    struct NaiveGraniteLayer {
        attn_norm: Vec<f64>,
        ffn_norm: Vec<f64>,
        attn_q: Vec<f64>,
        attn_k: Vec<f64>,
        attn_v: Vec<f64>,
        attn_output: Vec<f64>,
        router: Vec<f64>,
        gate_exps: Vec<Vec<f64>>,
        up_exps: Vec<Vec<f64>>,
        down_exps: Vec<Vec<f64>>,
    }

    struct NaiveGranite {
        dim: usize,
        n_ff: usize,
        n_experts: usize,
        top_k: usize,
        vocab: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_theta: f64,
        rms_eps: f64,
        embedding_scale: f64,
        residual_scale: f64,
        attention_scale: f64,
        logit_scale: f64,
        token_embd: Vec<f64>,
        output: Vec<f64>,
        output_norm: Vec<f64>,
        layers: Vec<NaiveGraniteLayer>,
    }

    impl NaiveGranite {
        fn from_bytes(bytes: &[u8], s: GraniteScalars) -> Self {
            let g = Gguf::parse(bytes, &Limits::default()).unwrap();
            let mut layers = Vec::new();
            for layer in 0..GR_LAYERS {
                let prefix = format!("blk.{layer}.");
                let gate_full = naive_f64_tensor(&g, &format!("{prefix}ffn_gate_exps.weight"));
                let up_full = naive_f64_tensor(&g, &format!("{prefix}ffn_up_exps.weight"));
                let down_full = naive_f64_tensor(&g, &format!("{prefix}ffn_down_exps.weight"));
                let per_gate = N_FF * DIM;
                let per_down = DIM * N_FF;
                let mut gate_exps = Vec::new();
                let mut up_exps = Vec::new();
                let mut down_exps = Vec::new();
                for e in 0..N_EXPERT {
                    gate_exps.push(gate_full[e * per_gate..(e + 1) * per_gate].to_vec());
                    up_exps.push(up_full[e * per_gate..(e + 1) * per_gate].to_vec());
                    down_exps.push(down_full[e * per_down..(e + 1) * per_down].to_vec());
                }
                layers.push(NaiveGraniteLayer {
                    attn_norm: naive_f64_tensor(&g, &format!("{prefix}attn_norm.weight")),
                    ffn_norm: naive_f64_tensor(&g, &format!("{prefix}ffn_norm.weight")),
                    attn_q: naive_f64_tensor(&g, &format!("{prefix}attn_q.weight")),
                    attn_k: naive_f64_tensor(&g, &format!("{prefix}attn_k.weight")),
                    attn_v: naive_f64_tensor(&g, &format!("{prefix}attn_v.weight")),
                    attn_output: naive_f64_tensor(&g, &format!("{prefix}attn_output.weight")),
                    router: naive_f64_tensor(&g, &format!("{prefix}ffn_gate_inp.weight")),
                    gate_exps,
                    up_exps,
                    down_exps,
                });
            }
            let token_embd = naive_f64_tensor(&g, "token_embd.weight");
            let output = match g.tensor("output.weight") {
                Some(_) => naive_f64_tensor(&g, "output.weight"),
                None => token_embd.clone(),
            };
            let embedding_scale = match s.embedding {
                Some(v) if v != 0.0 => f64::from(v),
                _ => 1.0,
            };
            let residual_scale = match s.residual {
                Some(v) if v != 0.0 => f64::from(v),
                _ => 1.0,
            };
            let attention_scale = match s.attention {
                Some(v) if v != 0.0 => f64::from(v),
                _ => 1.0 / (GR_HEAD_DIM as f64).sqrt(),
            };
            Self {
                dim: DIM,
                n_ff: N_FF,
                n_experts: N_EXPERT,
                top_k: TOP_K,
                vocab: GR_VOCAB,
                n_heads: GR_HEADS,
                n_kv_heads: GR_KV_HEADS,
                head_dim: GR_HEAD_DIM,
                rope_theta: f64::from(GR_ROPE_THETA),
                rms_eps: f64::from(GR_RMS_EPS),
                embedding_scale,
                residual_scale,
                attention_scale,
                logit_scale: f64::from(s.logit_scale),
                token_embd,
                output,
                output_norm: naive_f64_tensor(&g, "output_norm.weight"),
                layers,
            }
        }

        fn rmsnorm(&self, x: &[f64], w: &[f64]) -> Vec<f64> {
            let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
            let inv = 1.0 / (mean + self.rms_eps).sqrt();
            x.iter().zip(w).map(|(a, b)| a * inv * b).collect()
        }

        fn matvec(&self, w: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
            let mut out = vec![0.0; rows];
            for r in 0..rows {
                let mut acc = 0.0;
                for c in 0..cols {
                    acc += w[r * cols + c] * x[c];
                }
                out[r] = acc;
            }
            out
        }

        fn rope(&self, v: &mut [f64], pos: usize) {
            let half = self.head_dim / 2;
            for i in 0..half {
                let angle =
                    pos as f64 * self.rope_theta.powf(-2.0 * i as f64 / self.head_dim as f64);
                let (sin, cos) = angle.sin_cos();
                let x0 = v[2 * i];
                let x1 = v[2 * i + 1];
                v[2 * i] = x0 * cos - x1 * sin;
                v[2 * i + 1] = x0 * sin + x1 * cos;
            }
        }

        fn softmax(logits: &[f64]) -> Vec<f64> {
            let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = logits.iter().map(|v| (v - max).exp()).collect();
            let sum: f64 = exps.iter().sum();
            exps.into_iter().map(|v| v / sum).collect()
        }

        /// Full causal forward over `tokens` from position 0; returns f64
        /// logits for the last token.
        #[allow(clippy::needless_range_loop)]
        fn logits_for(&self, tokens: &[u32]) -> Vec<f64> {
            let dim = self.dim;
            let kv_dim = self.n_kv_heads * self.head_dim;
            let group = self.n_heads / self.n_kv_heads;
            let mut x: Vec<Vec<f64>> = tokens
                .iter()
                .map(|&tok| {
                    let row = &self.token_embd[tok as usize * dim..(tok as usize + 1) * dim];
                    row.iter().map(|v| v * self.embedding_scale).collect()
                })
                .collect();
            for layer in &self.layers {
                let mut k_cache: Vec<Vec<f64>> = Vec::with_capacity(tokens.len());
                let mut v_cache: Vec<Vec<f64>> = Vec::with_capacity(tokens.len());
                let mut next_x: Vec<Vec<f64>> = Vec::with_capacity(tokens.len());
                for t in 0..tokens.len() {
                    let inp = &x[t];
                    let cur = self.rmsnorm(inp, &layer.attn_norm);
                    let mut q = self.matvec(&layer.attn_q, dim, dim, &cur);
                    let mut k = self.matvec(&layer.attn_k, kv_dim, dim, &cur);
                    let v = self.matvec(&layer.attn_v, kv_dim, dim, &cur);
                    for h in 0..self.n_heads {
                        self.rope(&mut q[h * self.head_dim..(h + 1) * self.head_dim], t);
                    }
                    for h in 0..self.n_kv_heads {
                        self.rope(&mut k[h * self.head_dim..(h + 1) * self.head_dim], t);
                    }
                    k_cache.push(k);
                    v_cache.push(v);
                    let mut attn_out = vec![0.0; dim];
                    for h in 0..self.n_heads {
                        let kvh = h / group;
                        let qh = &q[h * self.head_dim..(h + 1) * self.head_dim];
                        let mut scores = Vec::with_capacity(t + 1);
                        for pos in 0..=t {
                            let kh = &k_cache[pos][kvh * self.head_dim..(kvh + 1) * self.head_dim];
                            let mut dot = 0.0;
                            for i in 0..self.head_dim {
                                dot += qh[i] * kh[i];
                            }
                            scores.push(dot * self.attention_scale);
                        }
                        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let exps: Vec<f64> = scores.iter().map(|v| (v - max).exp()).collect();
                        let sum: f64 = exps.iter().sum();
                        let out_h = &mut attn_out[h * self.head_dim..(h + 1) * self.head_dim];
                        for (pos, e) in exps.iter().enumerate() {
                            let p = e / sum;
                            let vh = &v_cache[pos][kvh * self.head_dim..(kvh + 1) * self.head_dim];
                            for i in 0..self.head_dim {
                                out_h[i] += p * vh[i];
                            }
                        }
                    }
                    let attn_proj = self.matvec(&layer.attn_output, dim, dim, &attn_out);
                    let mut ffn_inp = vec![0.0; dim];
                    for i in 0..dim {
                        ffn_inp[i] = inp[i] + self.residual_scale * attn_proj[i];
                    }
                    let normed = self.rmsnorm(&ffn_inp, &layer.ffn_norm);
                    let mut logits = vec![0.0; self.n_experts];
                    for e in 0..self.n_experts {
                        let row = &layer.router[e * dim..(e + 1) * dim];
                        let mut acc = 0.0;
                        for c in 0..dim {
                            acc += row[c] * normed[c];
                        }
                        logits[e] = acc;
                    }
                    let probs = Self::softmax(&logits);
                    let mut used = vec![false; self.n_experts];
                    let mut chosen: Vec<(usize, f64)> = Vec::new();
                    for _ in 0..self.top_k {
                        let mut best: Option<usize> = None;
                        for e in 0..self.n_experts {
                            if used[e] {
                                continue;
                            }
                            match best {
                                None => best = Some(e),
                                Some(b) if probs[e] > probs[b] => best = Some(e),
                                Some(_) => {}
                            }
                        }
                        let e = best.unwrap();
                        used[e] = true;
                        chosen.push((e, probs[e]));
                    }
                    let sum_w: f64 = chosen.iter().map(|&(_, w)| w).sum();
                    let norm = sum_w.max(6.103_515_625e-5);
                    let mut moe_out = vec![0.0; dim];
                    for &(e, w) in &chosen {
                        let weight = w / norm;
                        let gate = self.matvec(&layer.gate_exps[e], self.n_ff, dim, &normed);
                        let up = self.matvec(&layer.up_exps[e], self.n_ff, dim, &normed);
                        let h: Vec<f64> = gate
                            .iter()
                            .zip(&up)
                            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                            .collect();
                        let down = self.matvec(&layer.down_exps[e], dim, self.n_ff, &h);
                        for i in 0..dim {
                            moe_out[i] += weight * down[i];
                        }
                    }
                    let mut x_t = vec![0.0; dim];
                    for i in 0..dim {
                        x_t[i] = ffn_inp[i] + self.residual_scale * moe_out[i];
                    }
                    next_x.push(x_t);
                }
                x = next_x;
            }
            let last = x.last().expect("non-empty sequence");
            let normed = self.rmsnorm(last, &self.output_norm);
            let mut logits = self.matvec(&self.output, self.vocab, dim, &normed);
            let scale = 1.0 / self.logit_scale;
            for v in logits.iter_mut() {
                *v *= scale;
            }
            logits
        }
    }

    fn argmax_f32(logits: &[f32]) -> u32 {
        let mut best = 0usize;
        for (i, &v) in logits.iter().enumerate().skip(1) {
            if v > logits[best] {
                best = i;
            }
        }
        best as u32
    }

    fn argmax_f64(logits: &[f64]) -> u32 {
        let mut best = 0usize;
        for (i, &v) in logits.iter().enumerate().skip(1) {
            if v > logits[best] {
                best = i;
            }
        }
        best as u32
    }

    fn max_diff_f32_f64(a: &[f32], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (f64::from(x) - y).abs())
            .fold(0.0, f64::max)
    }

    fn max_diff_f32(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x - y).abs() as f64)
            .fold(0.0, f64::max)
    }

    fn engine_greedy_from_bytes(
        bytes: &[u8],
        prompt: &[u32],
        steps: usize,
    ) -> (Vec<u32>, Vec<Vec<f32>>) {
        let g = Gguf::parse(bytes, &Limits::default()).unwrap();
        let model = crate::Model::load(&g).unwrap();
        let backend = Scalar;
        let pool = InlinePool;
        let mut hook = crate::NoHook;
        let mut session = crate::Session::new(
            &model,
            crate::SessionOptions {
                kv_type: crate::KvType::F32,
                context_len: prompt.len() + steps + 2,
                max_bytes: u64::MAX,
            },
        )
        .unwrap();
        session.prefill(prompt, &backend, &pool, &mut hook).unwrap();
        let mut tokens = Vec::with_capacity(steps);
        let mut logit_steps = Vec::with_capacity(steps);
        for step in 0..steps {
            let logits = session.logits().to_vec();
            let tok = argmax_f32(&logits);
            tokens.push(tok);
            logit_steps.push(logits);
            if step + 1 < steps {
                session.decode(tok, &backend, &pool, &mut hook).unwrap();
            }
        }
        (tokens, logit_steps)
    }

    fn naive_greedy(
        naive: &NaiveGranite,
        prompt: &[u32],
        steps: usize,
    ) -> (Vec<u32>, Vec<Vec<f64>>) {
        let mut seq = prompt.to_vec();
        let mut tokens = Vec::with_capacity(steps);
        let mut logit_steps = Vec::with_capacity(steps);
        for _ in 0..steps {
            let logits = naive.logits_for(&seq);
            let tok = argmax_f64(&logits);
            tokens.push(tok);
            logit_steps.push(logits);
            seq.push(tok);
        }
        (tokens, logit_steps)
    }

    fn granite_greedy_logits_bits(
        model: &crate::Model<'_>,
        prompt: &[u32],
        steps: usize,
    ) -> Vec<Vec<u32>> {
        let backend = Scalar;
        let pool = InlinePool;
        let mut hook = crate::NoHook;
        let mut session = crate::Session::new(
            model,
            crate::SessionOptions {
                kv_type: crate::KvType::F32,
                context_len: prompt.len() + steps + 2,
                max_bytes: u64::MAX,
            },
        )
        .unwrap();
        session.prefill(prompt, &backend, &pool, &mut hook).unwrap();
        let mut out = Vec::with_capacity(steps);
        for step in 0..steps {
            let logits = session.logits().to_vec();
            out.push(logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            if step + 1 < steps {
                let tok = argmax_f32(&logits);
                session.decode(tok, &backend, &pool, &mut hook).unwrap();
            }
        }
        out
    }

    #[test]
    fn granite_moe_full_model_matches_naive_reference() {
        let tol = 1e-4f64;
        for (label, scalars) in [
            ("defaults", granite_defaults()),
            (
                "all_scalars",
                GraniteScalars {
                    embedding: Some(2.0),
                    residual: Some(0.5),
                    attention: Some(0.3),
                    logit_scale: 3.0,
                },
            ),
        ] {
            let bytes = build_granite_gguf(scalars);
            let naive = NaiveGranite::from_bytes(&bytes, scalars);
            let prompt = [1u32, 4, 2, 7, 3];
            let steps = 6;
            let (etoks, elogs) = engine_greedy_from_bytes(&bytes, &prompt, steps);
            let (ntoks, nlogs) = naive_greedy(&naive, &prompt, steps);
            assert_eq!(etoks, ntoks, "{label}: greedy tokens differ");
            let mut max_diff = 0.0f64;
            for (step, (el, nl)) in elogs.iter().zip(&nlogs).enumerate() {
                let d = max_diff_f32_f64(el, nl);
                max_diff = max_diff.max(d);
                assert!(
                    d <= tol,
                    "{label}: step {step} logits max_abs_diff={d} > tol={tol}"
                );
            }
            std::println!(
                "granite moe full model {label}: logits max_abs_diff={max_diff:.9} tol={tol} tokens={etoks:?}"
            );
        }
    }

    #[test]
    fn granite_moe_each_scalar_changes_output_like_reference() {
        let tol = 1e-4f64;
        let base = granite_defaults();
        let base_bytes = build_granite_gguf(base);
        let base_naive = NaiveGranite::from_bytes(&base_bytes, base);
        let prompt = [1u32, 4, 2, 7, 3];
        let (_, base_engine) = engine_greedy_from_bytes(&base_bytes, &prompt, 1);
        let base_engine = &base_engine[0];
        let base_ref = base_naive.logits_for(&prompt);
        assert!(max_diff_f32_f64(base_engine, &base_ref) <= tol);

        let variants = [
            (
                "embedding_scale",
                GraniteScalars {
                    embedding: Some(2.0),
                    ..base
                },
            ),
            (
                "residual_scale",
                GraniteScalars {
                    residual: Some(0.25),
                    ..base
                },
            ),
            (
                "attention_scale",
                GraniteScalars {
                    attention: Some(1.0),
                    ..base
                },
            ),
            (
                "logit_scale",
                GraniteScalars {
                    logit_scale: 6.0,
                    ..base
                },
            ),
        ];
        for (label, scalars) in variants {
            let bytes = build_granite_gguf(scalars);
            let naive = NaiveGranite::from_bytes(&bytes, scalars);
            let (_, engine) = engine_greedy_from_bytes(&bytes, &prompt, 1);
            let engine = &engine[0];
            let reference = naive.logits_for(&prompt);
            let diff = max_diff_f32_f64(engine, &reference);
            assert!(diff <= tol, "{label}: max_abs_diff={diff} > tol={tol}");
            let engine_change = max_diff_f32(engine, base_engine);
            let ref_change = base_ref
                .iter()
                .zip(&reference)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(
                engine_change > 1e-4 && ref_change > 1e-4,
                "{label}: scalar did not change output (engine {engine_change}, ref {ref_change})"
            );
            // The delta versus the default configuration follows the reference.
            let delta_diff = engine
                .iter()
                .zip(base_engine)
                .zip(base_ref.iter().zip(&reference))
                .map(|((&e, &be), (&br, &r))| {
                    let de = f64::from(e - be);
                    let dr = r - br;
                    (de - dr).abs()
                })
                .fold(0.0, f64::max);
            assert!(
                delta_diff <= tol,
                "{label}: delta max_abs_diff={delta_diff} > tol={tol}"
            );
            std::println!(
                "granite moe scalar {label}: logits_diff_vs_ref={diff:.9} change={engine_change:.6} ref_change={ref_change:.6} delta_diff={delta_diff:.9}"
            );
        }
    }

    #[test]
    fn granite_moe_routing_and_forward_are_deterministic() {
        // Router tie determinism: equal scores select lower expert indices
        // in a stable order on every call.
        let cfg = MoeConfig {
            n_expert: N_EXPERT as u16,
            n_expert_used: TOP_K as u16,
            n_ff_exp: N_FF as u32,
            n_ff_shexp: 0,
            gating: GatingFunc::Softmax,
            norm_topk: true,
            weight_scale: 0.0,
            shared_gate: false,
        };
        let logits = [2.0f32, 2.0, 2.0, 2.0];
        let mut r1 = Route::empty();
        let mut r2 = Route::empty();
        route(&cfg, &logits, &mut r1).unwrap();
        route(&cfg, &logits, &mut r2).unwrap();
        assert_eq!(r1, r2);
        assert_eq!(r1.choices()[0].expert, 0);
        assert_eq!(r1.choices()[1].expert, 1);

        // Full-model forward (prefill + decode) is bit-identical across
        // repeated sessions and after a session reset.
        let scalars = GraniteScalars {
            embedding: Some(1.5),
            residual: Some(0.5),
            attention: Some(0.25),
            logit_scale: 2.0,
        };
        let bytes = build_granite_gguf(scalars);
        let prompt = [1u32, 4, 2, 7, 3];
        let (t1, l1) = engine_greedy_from_bytes(&bytes, &prompt, 5);
        let (t2, l2) = engine_greedy_from_bytes(&bytes, &prompt, 5);
        assert_eq!(t1, t2);
        for (a, b) in l1.iter().flatten().zip(l2.iter().flatten()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = crate::Model::load(&g).unwrap();
        let cfg = GraniteMoeConfig::from_gguf(&g).unwrap();
        assert_eq!(cfg.n_expert, N_EXPERT as u16);
        assert_eq!(cfg.n_expert_used, TOP_K as u16);
        assert_eq!(cfg.logit_scale, 2.0);
        let backend = Scalar;
        let pool = InlinePool;
        let mut hook = crate::NoHook;
        let mut session = crate::Session::new(
            &model,
            crate::SessionOptions {
                kv_type: crate::KvType::F32,
                context_len: 32,
                max_bytes: u64::MAX,
            },
        )
        .unwrap();
        session
            .prefill(&prompt, &backend, &pool, &mut hook)
            .unwrap();
        let first = session.logits().to_vec();
        session.reset();
        session
            .prefill(&prompt, &backend, &pool, &mut hook)
            .unwrap();
        let again = session.logits().to_vec();
        for (a, b) in first.iter().zip(&again) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let tok = argmax_f32(&first);
        session.decode(tok, &backend, &pool, &mut hook).unwrap();
        let dec1 = session.logits().to_vec();
        session.reset();
        session
            .prefill(&prompt, &backend, &pool, &mut hook)
            .unwrap();
        session.decode(tok, &backend, &pool, &mut hook).unwrap();
        let dec2 = session.logits().to_vec();
        for (a, b) in dec1.iter().zip(&dec2) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    #[test]
    fn granite_moe_q4_0_repack_bit_identical_and_expert_stacks_stay_plain() {
        let scalars = GraniteScalars {
            embedding: Some(1.5),
            residual: Some(0.5),
            attention: Some(0.25),
            logit_scale: 2.0,
        };
        let bytes = build_granite_gguf_typed(scalars, GgmlType::Q4_0);
        let prompt = [1u32, 4, 2, 7, 3];
        let steps = 4;
        let plain_logits = {
            let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
            let model = crate::Model::load(&g).unwrap();
            granite_greedy_logits_bits(&model, &prompt, steps)
        };
        let expert_names: Vec<String> = (0..GR_LAYERS)
            .flat_map(|layer| {
                [
                    format!("blk.{layer}.ffn_gate_exps.weight"),
                    format!("blk.{layer}.ffn_up_exps.weight"),
                    format!("blk.{layer}.ffn_down_exps.weight"),
                ]
            })
            .collect();
        let (expert_before, dense_before) = {
            let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
            let experts: Vec<(GgmlType, Vec<u8>)> = expert_names
                .iter()
                .map(|name| {
                    let t = g.tensor(name).unwrap();
                    (t.ty, t.data.to_vec())
                })
                .collect();
            let dense = g.tensor("blk.0.attn_q.weight").unwrap();
            assert_eq!(dense.ty, GgmlType::Q4_0);
            (experts, dense.data.to_vec())
        };

        let mut packed = bytes.clone();
        let proof =
            crate::repack_q4_0x4(&mut [&mut packed[..]], &Limits::default(), &mut || true).unwrap();
        // Only dense 2-D Q4_0 matrices are repacked: token_embd plus the four
        // attention projections per layer; all 3-D expert stacks are skipped.
        assert_eq!(proof.tensors(), 1 + GR_LAYERS * 4);
        assert!(proof.bytes > 0);
        assert_ne!(packed, bytes);

        {
            let g = Gguf::parse(&packed, &Limits::default()).unwrap();
            for (name, (ty, before)) in expert_names.iter().zip(&expert_before) {
                let t = g.tensor(name).unwrap();
                assert_eq!(t.ty, GgmlType::Q4_0, "{name} type changed by repack");
                assert_eq!(&t.data, before, "{name} bytes changed by repack");
                assert_eq!(t.ty, *ty);
            }
            let dense = g.tensor("blk.0.attn_q.weight").unwrap();
            assert_eq!(dense.ty, GgmlType::Q4_0);
            assert_ne!(&dense.data, &dense_before);
        }

        let g = Gguf::parse(&packed, &Limits::default()).unwrap();
        let mut model = crate::Model::load(&g).unwrap();
        model.adopt_q4_0x4(&proof).unwrap();
        let repacked_logits = granite_greedy_logits_bits(&model, &prompt, steps);
        assert_eq!(repacked_logits, plain_logits);
        std::println!(
            "granite moe Q4_0 repack proof tensors={} bytes={} logits bit-identical over {steps} steps",
            proof.tensors(),
            proof.bytes
        );
    }

    #[test]
    fn granite_moe_q8_0_repack_is_noop_and_adopt_succeeds() {
        let bytes = build_granite_gguf_typed(granite_defaults(), GgmlType::Q8_0);
        let prompt = [1u32, 4, 2, 7, 3];
        let steps = 3;
        let plain_logits = {
            let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
            let model = crate::Model::load(&g).unwrap();
            granite_greedy_logits_bits(&model, &prompt, steps)
        };

        let mut packed = bytes.clone();
        let proof =
            crate::repack_q4_0x4(&mut [&mut packed[..]], &Limits::default(), &mut || true).unwrap();
        assert_eq!(proof.tensors(), 0);
        assert_eq!(proof.bytes, 0);
        assert_eq!(packed, bytes);

        let g = Gguf::parse(&packed, &Limits::default()).unwrap();
        let mut model = crate::Model::load(&g).unwrap();
        model.adopt_q4_0x4(&proof).unwrap();
        let repacked_logits = granite_greedy_logits_bits(&model, &prompt, steps);
        assert_eq!(repacked_logits, plain_logits);
        assert!(g
            .tensors()
            .iter()
            .all(|t| t.ty != GgmlType::Q4_0x4 && t.ty != GgmlType::Q4_0));
        std::println!("granite moe Q8_0 repack is a no-op: 0 tensors, 0 bytes, adopt OK");
    }

    // ---- hostile-input tests (Phase 20 audit P20-A-20) ----

    fn find_header_bytes(hay: &[u8], needle: &[u8]) -> usize {
        hay.windows(needle.len())
            .position(|w| w == needle)
            .unwrap_or_else(|| panic!("pattern not found"))
    }

    fn kv_value_pos(bytes: &[u8], key: &str) -> usize {
        let p = find_header_bytes(bytes, key.as_bytes());
        let len = u64::from_le_bytes(bytes[p - 8..p].try_into().unwrap());
        assert_eq!(len as usize, key.len(), "key length prefix");
        p + key.len() + 4
    }

    fn patch_kv_u32(bytes: &mut [u8], key: &str, value: u32) {
        let p = kv_value_pos(bytes, key);
        let ty = u32::from_le_bytes(bytes[p - 4..p].try_into().unwrap());
        assert_eq!(ty, 4, "{key} should be U32");
        bytes[p..p + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn patch_kv_f32(bytes: &mut [u8], key: &str, value: f32) {
        let p = kv_value_pos(bytes, key);
        let ty = u32::from_le_bytes(bytes[p - 4..p].try_into().unwrap());
        assert_eq!(ty, 6, "{key} should be F32");
        bytes[p..p + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn patch_kv_type(bytes: &mut [u8], key: &str, ty: u32) {
        let p = kv_value_pos(bytes, key);
        bytes[p - 4..p].copy_from_slice(&ty.to_le_bytes());
    }

    fn rename_kv_key(bytes: &mut [u8], key: &str) {
        let p = find_header_bytes(bytes, key.as_bytes());
        let len = u64::from_le_bytes(bytes[p - 8..p].try_into().unwrap());
        assert_eq!(len as usize, key.len(), "key length prefix");
        let last = bytes[p + key.len() - 1];
        bytes[p + key.len() - 1] = if last == b'x' { b'y' } else { b'x' };
    }

    fn patch_tensor_dims(bytes: &mut [u8], name: &str, dims: &[u64]) {
        let p = find_header_bytes(bytes, name.as_bytes());
        let len = u64::from_le_bytes(bytes[p - 8..p].try_into().unwrap());
        assert_eq!(len as usize, name.len(), "tensor name length");
        let n_dims_pos = p + name.len();
        let n_dims = u32::from_le_bytes(bytes[n_dims_pos..n_dims_pos + 4].try_into().unwrap());
        assert_eq!(n_dims as usize, dims.len(), "tensor n_dims");
        let dims_pos = n_dims_pos + 4;
        for (i, &d) in dims.iter().enumerate() {
            let o = dims_pos + i * 8;
            bytes[o..o + 8].copy_from_slice(&d.to_le_bytes());
        }
    }

    fn granite_pipeline_error(bytes: &[u8]) -> Option<crate::InferenceError> {
        let g = match Gguf::parse(bytes, &Limits::default()) {
            Ok(g) => g,
            Err(e) => return Some(crate::InferenceError::from(e)),
        };
        crate::Model::load(&g).err()
    }

    #[test]
    fn granite_moe_hostile_metadata_is_rejected_with_typed_errors() {
        use crate::InferenceError::Model;
        use model_format::GgufError;

        let base_scalars = GraniteScalars {
            embedding: Some(1.0),
            residual: Some(1.0),
            attention: Some(1.0),
            logit_scale: 1.0,
        };
        let base = build_granite_gguf(base_scalars);
        assert!(
            granite_pipeline_error(&base).is_none(),
            "valid base must load"
        );

        // expert_count: zero, huge, above the implementation cap, and greater
        // than the tensor's expert dimension.
        for (value, what) in [
            (0u32, "invalid"),
            (u32::MAX, "invalid"),
            ((model_format::GRANITEMOE_MAX_EXPERTS as u32) + 1, "invalid"),
            (N_EXPERT as u32 + 4, "shape"),
        ] {
            let mut bytes = base.clone();
            patch_kv_u32(&mut bytes, "granitemoe.expert_count", value);
            let err = granite_pipeline_error(&bytes)
                .unwrap_or_else(|| panic!("expert_count={value} accepted"));
            match (what, err) {
                ("invalid", Model(GgufError::InvalidConfig("granitemoe.expert_count"))) => {}
                ("shape", Model(GgufError::BadTensorShape)) => {}
                (_, other) => panic!("expert_count={value}: unexpected {other:?}"),
            }
        }

        // expert_used_count: zero and greater than expert_count.
        for value in [0u32, N_EXPERT as u32 + 1, u32::MAX] {
            let mut bytes = base.clone();
            patch_kv_u32(&mut bytes, "granitemoe.expert_used_count", value);
            let err = granite_pipeline_error(&bytes)
                .unwrap_or_else(|| panic!("expert_used_count={value} accepted"));
            assert!(
                matches!(
                    err,
                    Model(GgufError::InvalidConfig("granitemoe.expert_used_count"))
                ),
                "expert_used_count={value}: unexpected {err:?}"
            );
        }

        // context_length: zero and implausibly huge (would otherwise be
        // carried into LlamaConfig and allocation plans).
        for value in [
            0u32,
            model_format::GRANITEMOE_MAX_SEQ_LEN as u32 + 1,
            u32::MAX,
        ] {
            let mut bytes = base.clone();
            patch_kv_u32(&mut bytes, "granitemoe.context_length", value);
            let err = granite_pipeline_error(&bytes)
                .unwrap_or_else(|| panic!("context_length={value} accepted"));
            let key = "granitemoe.context_length";
            let expected = if value == 0 {
                GgufError::InvalidConfig(key)
            } else {
                GgufError::OutOfRange {
                    key,
                    value: value.into(),
                    max: model_format::GRANITEMOE_MAX_SEQ_LEN as u64,
                }
            };
            assert!(
                matches!(err, Model(e) if e == expected),
                "context_length={value}: unexpected {err:?}"
            );
        }

        // Scales: NaN, infinities and negative values are all rejected.
        for key in [
            "granitemoe.embedding_scale",
            "granitemoe.residual_scale",
            "granitemoe.attention.scale",
            "granitemoe.logit_scale",
        ] {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.5f32, -1.0f32] {
                let mut bytes = base.clone();
                patch_kv_f32(&mut bytes, key, value);
                let err = granite_pipeline_error(&bytes)
                    .unwrap_or_else(|| panic!("{key}={value} accepted"));
                assert!(
                    matches!(err, Model(GgufError::InvalidConfig(what)) if what == key),
                    "{key}={value}: unexpected {err:?}"
                );
            }
        }

        // Missing required keys.
        for key in [
            "general.architecture",
            "granitemoe.embedding_length",
            "granitemoe.feed_forward_length",
            "granitemoe.block_count",
            "granitemoe.attention.head_count",
            "granitemoe.attention.layer_norm_rms_epsilon",
            "granitemoe.context_length",
            "granitemoe.expert_count",
            "granitemoe.expert_used_count",
            "granitemoe.logit_scale",
            "granitemoe.vocab_size",
        ] {
            let mut bytes = base.clone();
            rename_kv_key(&mut bytes, key);
            let err =
                granite_pipeline_error(&bytes).unwrap_or_else(|| panic!("missing {key} accepted"));
            assert!(
                matches!(err, Model(GgufError::MissingKey(_))),
                "missing {key}: unexpected {err:?}"
            );
        }

        // Wrong value types (U32 field encoded as F32).
        for key in [
            "granitemoe.embedding_length",
            "granitemoe.feed_forward_length",
            "granitemoe.block_count",
            "granitemoe.attention.head_count",
            "granitemoe.attention.head_count_kv",
            "granitemoe.context_length",
            "granitemoe.expert_count",
            "granitemoe.expert_used_count",
            "granitemoe.vocab_size",
        ] {
            let mut bytes = base.clone();
            patch_kv_type(&mut bytes, key, 6);
            let err = granite_pipeline_error(&bytes)
                .unwrap_or_else(|| panic!("wrong type for {key} accepted"));
            assert!(
                matches!(err, Model(GgufError::WrongKeyType(what)) if what == key),
                "wrong type for {key}: unexpected {err:?}"
            );
        }
        // Wrong non-numeric type for a scale and for the architecture string.
        for (key, ty) in [
            ("granitemoe.embedding_scale", 7u32),
            ("general.architecture", 4u32),
        ] {
            let mut bytes = base.clone();
            patch_kv_type(&mut bytes, key, ty);
            assert!(
                granite_pipeline_error(&bytes).is_some(),
                "wrong type for {key} accepted"
            );
        }
    }

    #[test]
    fn granite_moe_hostile_expert_tensor_shapes_are_rejected() {
        use crate::InferenceError::Model;
        use model_format::GgufError;

        let base = build_granite_gguf(granite_defaults());
        let gate = "blk.0.ffn_gate_exps.weight";
        let up = "blk.0.ffn_up_exps.weight";
        let down = "blk.0.ffn_down_exps.weight";

        // Dimension products overflowing u64/usize fail during GGUF parsing.
        for dims in [
            vec![u64::MAX, u64::MAX, N_EXPERT as u64],
            vec![u64::MAX, N_FF as u64, N_EXPERT as u64],
            vec![1u64 << 40, 1u64 << 40, N_EXPERT as u64],
        ] {
            let mut bytes = base.clone();
            patch_tensor_dims(&mut bytes, gate, &dims);
            let err = granite_pipeline_error(&bytes)
                .unwrap_or_else(|| panic!("overflow dims {dims:?} accepted"));
            assert!(
                matches!(err, Model(GgufError::BadTensorShape)),
                "overflow dims {dims:?}: unexpected {err:?}"
            );
        }

        // Wrong dimension order on `down` (same element count, so the GGUF
        // parser accepts it and the config validator must reject it).
        let mut bytes = base.clone();
        patch_tensor_dims(
            &mut bytes,
            down,
            &[N_FF as u64, N_EXPERT as u64, DIM as u64],
        );
        assert!(matches!(
            granite_pipeline_error(&bytes),
            Some(Model(GgufError::BadTensorShape))
        ));

        // Mismatched across gate/up/down (up has the same byte count but the
        // wrong dims for its role).
        for name in [gate, up, down] {
            let mut bytes = base.clone();
            patch_tensor_dims(
                &mut bytes,
                name,
                &[N_FF as u64, N_EXPERT as u64, DIM as u64],
            );
            let err = granite_pipeline_error(&bytes)
                .unwrap_or_else(|| panic!("wrong dims on {name} accepted"));
            assert!(
                matches!(err, Model(GgufError::BadTensorShape)),
                "wrong dims on {name}: unexpected {err:?}"
            );
        }
    }

    #[test]
    fn expert_tensor_ref_rejects_hostile_bounds_and_overflow() {
        let data = [0u8; 16];
        let make = |dims: [u64; 4], ty: GgmlType| TensorInfo {
            first_row: 0,
            name: "x",
            dims,
            n_dims: 3,
            ty,
            data: &data,
            shard: 0,
            offset: 0,
        };
        // Overflowing element products, zero/absent dims and too many experts
        // are rejected before any slicing.
        for dims in [
            [u64::MAX, u64::MAX, 2, 0],
            [u64::MAX, 1, 2, 0],
            [DIM as u64, u64::MAX, 2, 0],
            [DIM as u64, N_FF as u64, (MOE_MAX_EXPERTS as u64) + 1, 0],
            [DIM as u64, 0, 2, 0],
            [0, N_FF as u64, 2, 0],
        ] {
            let t = make(dims, GgmlType::F32);
            assert_eq!(
                ExpertTensorRef::from_tensor(&t).unwrap_err(),
                MoeError::BadTensorShape,
                "dims {dims:?}"
            );
        }
        // Q8_0 columns that are not whole 32-element blocks.
        let bad_cols = make([33, 2, 2, 0], GgmlType::Q8_0);
        assert_eq!(
            ExpertTensorRef::from_tensor(&bad_cols).unwrap_err(),
            MoeError::BadTensorShape
        );

        // Forged resident handle with maximum u32 rows/row_bytes: slice offset
        // arithmetic overflows checked usize math instead of wrapping.
        let forged = ExpertTensorRef::Resident {
            ty: GgmlType::F32,
            n_expert: 2,
            rows: u32::MAX,
            cols: u32::MAX,
            row_bytes: u32::MAX,
            data: &data,
        };
        assert_eq!(forged.total_bytes(), u64::MAX);
        assert_eq!(
            forged.resident_matrix(1).unwrap_err(),
            MoeError::BadTensorShape
        );
        assert_eq!(
            forged.resident_matrix(0).unwrap_err(),
            MoeError::BadTensorShape
        );

        // Out-of-range expert indices are always typed InvalidExpert errors,
        // including the u16 boundary.
        let one = ExpertTensorRef::Resident {
            ty: GgmlType::F32,
            n_expert: 1,
            rows: 1,
            cols: 4,
            row_bytes: 16,
            data: &data,
        };
        for expert in [1u16, 2, u16::MAX] {
            assert_eq!(
                one.resident_matrix(expert).unwrap_err(),
                MoeError::InvalidExpert {
                    expert,
                    n_expert: 1
                }
            );
        }
        // Short data slice: expert 1 is in range but its byte range is absent.
        let two = ExpertTensorRef::Resident {
            ty: GgmlType::F32,
            n_expert: 2,
            rows: 1,
            cols: 4,
            row_bytes: 16,
            data: &data,
        };
        assert_eq!(
            two.resident_matrix(1).unwrap_err(),
            MoeError::BadTensorShape
        );
        assert_eq!(
            two.resident_matrix(2).unwrap_err(),
            MoeError::InvalidExpert {
                expert: 2,
                n_expert: 2
            }
        );
    }

    struct HostileRng(u64);

    impl HostileRng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn below(&mut self, n: usize) -> usize {
            if n == 0 {
                0
            } else {
                (self.next() % n as u64) as usize
            }
        }
    }

    fn mutate_granite_bytes(rng: &mut HostileRng, base: &[u8]) -> Vec<u8> {
        let mut buf = base.to_vec();
        let ops = 1 + rng.below(6);
        for _ in 0..ops {
            if buf.is_empty() {
                buf.push(rng.next() as u8);
                continue;
            }
            match rng.below(9) {
                0 => {
                    let i = rng.below(buf.len());
                    buf[i] ^= 1 << rng.below(8);
                }
                1 | 2 => {
                    let i = rng.below(buf.len());
                    buf[i] = rng.next() as u8;
                }
                3 => {
                    if buf.len() >= 4 {
                        let i = rng.below(buf.len() - 3);
                        let interesting: [u32; 10] = [
                            0,
                            1,
                            2,
                            3,
                            4,
                            0x7fff_ffff,
                            0xffff_ffff,
                            0x8000_0000,
                            1 << 20,
                            1 << 26,
                        ];
                        let v = interesting[rng.below(interesting.len())];
                        buf[i..i + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                4 => {
                    if buf.len() >= 8 {
                        let i = rng.below(buf.len() - 7);
                        let v = match rng.below(6) {
                            0 => 0u64,
                            1 => 1,
                            2 => u64::MAX,
                            3 => 1 << 62,
                            4 => rng.next(),
                            _ => rng.next() % 100_000,
                        };
                        buf[i..i + 8].copy_from_slice(&v.to_le_bytes());
                    }
                }
                5 => {
                    let n = rng.below(buf.len() + 1);
                    buf.truncate(n);
                }
                6 => {
                    let n = 1 + rng.below(16.min(buf.len()));
                    let i = rng.below(buf.len() - n + 1);
                    buf.drain(i..i + n);
                }
                7 => {
                    let n = 1 + rng.below(16);
                    let i = rng.below(buf.len() + 1);
                    let ins: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
                    buf.splice(i..i, ins);
                }
                _ => {
                    let cap = 512.min(buf.len() + 1);
                    let n = rng.below(cap);
                    buf.truncate(n);
                }
            }
        }
        buf
    }

    #[test]
    fn granite_moe_seeded_mutation_fuzz_never_panics_through_model_load() {
        let base = build_granite_gguf(GraniteScalars {
            embedding: Some(1.5),
            residual: Some(0.5),
            attention: Some(0.25),
            logit_scale: 2.0,
        });
        let g = Gguf::parse(&base, &Limits::default()).unwrap();
        assert!(crate::Model::load(&g).is_ok(), "base fixture must load");
        drop(g);

        let mut rng = HostileRng(0x5eed_2020_0020);
        let mut parsed_ok = 0usize;
        let mut loaded_ok = 0usize;
        for case in 0..300usize {
            let mutated = mutate_granite_bytes(&mut rng, &base);
            let outcome =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    match Gguf::parse(&mutated, &Limits::default()) {
                        Ok(gguf) => {
                            let loaded = crate::Model::load(&gguf).is_ok();
                            (true, loaded)
                        }
                        Err(_) => (false, false),
                    }
                }));
            let (parsed, loaded) =
                outcome.unwrap_or_else(|_| panic!("granite mutation case {case} panicked"));
            parsed_ok += usize::from(parsed);
            loaded_ok += usize::from(loaded);
        }
        // Deterministic sanity: the loop ran all cases and some mutations hit
        // only tensor payload bytes, so parsed/loaded counts are reproducible.
        std::println!(
            "granite mutation fuzz: 300 cases, parsed_ok={parsed_ok}, loaded_ok={loaded_ok}"
        );
    }
}
