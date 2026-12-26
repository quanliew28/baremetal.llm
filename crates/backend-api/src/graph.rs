//! Accelerator-independent op-graph description and host bindings.
//!
//! The graph is a flat, allocation-free slice of [`GraphOp`] values using
//! symbolic [`TensorId`]s. A backend may accept the whole slice in one
//! submission (`submit_graph`, allowing fusion or one device command buffer)
//! or execute one op at a time (`submit_op`). [`GraphIo`] resolves symbolic
//! ids to typed borrowed slices; each method is a closure-based accessor so
//! the implementation can hand out disjoint immutable inputs and mutable
//! outputs without `unsafe`.
//!
//! Graph operations are out-of-place (an op never writes a tensor it reads in
//! the same op). `softmax`, `silu_mul` and `axpy` therefore take an explicit
//! `out` tensor. `weight` operands are raw GGML-layout bytes
//! ([`DType`] `rows × cols`); `q8` operands are quantized activation bytes for
//! the weight type (`Q8_0` blocks for legacy quantized weights, `Q8_K`
//! super-blocks for K-quant weights).

use crate::buffer::{BackendError, TensorHandle};
use crate::capabilities::{validate_matmul_contract, DType, MatMulActivation, OpKind};

/// Symbolic tensor identifier within one graph submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TensorId(pub u32);

/// Maximum number of ops accepted in one graph.
pub const MAX_GRAPH_OPS: u32 = 4096;

/// One operation in the graph. Dimensions are `u32`; backends validate them
/// against [`crate::capabilities::Capabilities::max_dim`].
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphOp {
    /// `out[i] = Σ_c W[row_start + i, c] · x[c]` for `rows` rows.
    MatVec {
        weight: TensorId,
        weight_ty: DType,
        rows: u32,
        cols: u32,
        row_start: u32,
        row_end: u32,
        x: TensorId,
        q8: Option<TensorId>,
        out: TensorId,
    },
    /// Batched matvec: `out[t * (row_end-row_start) + i]`.
    MatMul {
        weight: TensorId,
        weight_ty: DType,
        rows: u32,
        cols: u32,
        row_start: u32,
        row_end: u32,
        tokens: u32,
        x: TensorId,
        q8: Option<TensorId>,
        out: TensorId,
    },
    /// Matmul against a backend-resident prepared weight handle.
    ///
    /// For [`MatMulActivation::F32`], `x` is an f32 activation handle and
    /// `q8` must be `None`. For [`MatMulActivation::Q8_0Quantized`], `x` is
    /// the f32 activation handle and `q8` is the quantized activation handle.
    /// This op is never dispatched through host [`GraphIo`] bindings.
    MatMulPrepared {
        weight: TensorHandle,
        weight_ty: DType,
        activation: MatMulActivation,
        rows: u32,
        cols: u32,
        row_start: u32,
        row_end: u32,
        tokens: u32,
        x: TensorHandle,
        q8: Option<TensorHandle>,
        out: TensorHandle,
    },
    /// GGML `quantize_row_q8_0`: f32 `x` → Q8_0 bytes `out`.
    QuantizeRowQ8_0 { x: TensorId, out: TensorId },
    /// GGML `quantize_row_q8_K_ref`: f32 `x` → Q8_K bytes `out`.
    QuantizeRowQ8_K { x: TensorId, out: TensorId },
    /// RMS norm: `out = x / sqrt(mean(x²) + eps) * weight`.
    RmsNorm {
        x: TensorId,
        weight: TensorId,
        out: TensorId,
        eps_bits: u32,
    },
    /// Numerically stable softmax of `x` written to `out`.
    Softmax { x: TensorId, out: TensorId },
    /// Dot product of `a` and `b` into the one-element tensor `out`.
    Dot {
        a: TensorId,
        b: TensorId,
        out: TensorId,
    },
    /// `out = y + alpha * x`.
    Axpy {
        alpha_bits: u32,
        x: TensorId,
        y: TensorId,
        out: TensorId,
    },
    /// SwiGLU: `out = silu(gate) * up`.
    SiluMul {
        gate: TensorId,
        up: TensorId,
        out: TensorId,
    },
    /// Gated DeltaNet recurrence (Qwen3.5): `state` is updated in place,
    /// `delta` holds scratch intermediates and `out` receives the result.
    DeltaNetStep {
        state: TensorId,
        q: TensorId,
        k: TensorId,
        v: TensorId,
        delta: TensorId,
        out: TensorId,
        size: u32,
        beta_bits: u32,
        gate_bits: u32,
    },
    /// One head of scaled dot-product attention; `scores` and `out` are outputs.
    AttentionHead {
        q: TensorId,
        k: TensorId,
        v: TensorId,
        scores: TensorId,
        out: TensorId,
        kv_len: u32,
        head_dim: u32,
        scale_bits: u32,
    },
}

/// A flat operation graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpGraph<'a> {
    pub ops: &'a [GraphOp],
}

impl<'a> OpGraph<'a> {
    pub const fn new(ops: &'a [GraphOp]) -> Self {
        Self { ops }
    }

    pub const fn len(&self) -> usize {
        self.ops.len()
    }

    pub const fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }
}

impl GraphOp {
    pub const fn kind(&self) -> OpKind {
        match self {
            Self::MatVec { .. } => OpKind::MatVec,
            Self::MatMul { .. } => OpKind::MatMul,
            Self::MatMulPrepared { .. } => OpKind::MatMul,
            Self::QuantizeRowQ8_0 { .. } => OpKind::QuantizeRowQ8_0,
            Self::QuantizeRowQ8_K { .. } => OpKind::QuantizeRowQ8_K,
            Self::RmsNorm { .. } => OpKind::RmsNorm,
            Self::Softmax { .. } => OpKind::Softmax,
            Self::Dot { .. } => OpKind::Dot,
            Self::Axpy { .. } => OpKind::Axpy,
            Self::SiluMul { .. } => OpKind::SiluMul,
            Self::AttentionHead { .. } => OpKind::AttentionHead,
            Self::DeltaNetStep { .. } => OpKind::DeltaNetStep,
        }
    }

    /// Structural validation independent of a backend's capabilities.
    pub fn validate(&self) -> Result<(), BackendError> {
        match *self {
            Self::MatVec {
                weight_ty,
                rows,
                cols,
                row_start,
                row_end,
                ..
            } => {
                validate_matrix(weight_ty, rows, cols)?;
                if row_start >= row_end || row_end > rows {
                    return Err(BackendError::InvalidArgument("invalid matvec row range"));
                }
                Ok(())
            }
            Self::MatMul {
                weight_ty,
                rows,
                cols,
                row_start,
                row_end,
                tokens,
                ..
            } => {
                validate_matrix(weight_ty, rows, cols)?;
                if row_start >= row_end || row_end > rows {
                    return Err(BackendError::InvalidArgument("invalid matmul row range"));
                }
                if tokens == 0 {
                    return Err(BackendError::InvalidArgument("matmul tokens is zero"));
                }
                Ok(())
            }
            Self::MatMulPrepared {
                weight_ty,
                activation,
                rows,
                cols,
                row_start,
                row_end,
                tokens,
                q8,
                ..
            } => {
                validate_matrix(weight_ty, rows, cols)?;
                if row_start >= row_end || row_end > rows {
                    return Err(BackendError::InvalidArgument(
                        "invalid matmul_prepared row range",
                    ));
                }
                if tokens == 0 {
                    return Err(BackendError::InvalidArgument(
                        "matmul_prepared tokens is zero",
                    ));
                }
                validate_matmul_contract(weight_ty, activation)?;
                match activation {
                    MatMulActivation::F32 => {
                        if q8.is_some() {
                            return Err(BackendError::InvalidArgument(
                                "f32 activation matmul requires q8 to be None",
                            ));
                        }
                    }
                    MatMulActivation::Q8_0Quantized | MatMulActivation::Q8_KQuantized => {
                        if q8.is_none() {
                            return Err(BackendError::InvalidArgument(
                                "quantized activation matmul requires q8 handle",
                            ));
                        }
                    }
                }
                Ok(())
            }
            Self::QuantizeRowQ8_0 { .. } => Ok(()),
            Self::QuantizeRowQ8_K { .. } => Ok(()),
            Self::RmsNorm { .. } => Ok(()),
            Self::Softmax { .. } => Ok(()),
            Self::Dot { .. } => Ok(()),
            Self::Axpy { .. } => Ok(()),
            Self::SiluMul { .. } => Ok(()),
            Self::AttentionHead {
                kv_len, head_dim, ..
            } => {
                if kv_len == 0 || head_dim == 0 {
                    return Err(BackendError::InvalidArgument(
                        "attention needs kv_len and head_dim > 0",
                    ));
                }
                Ok(())
            }
            Self::DeltaNetStep { size, .. } => {
                if size == 0 {
                    return Err(BackendError::InvalidArgument(
                        "delta_net_step needs size > 0",
                    ));
                }
                Ok(())
            }
        }
    }
}

fn validate_matrix(weight_ty: DType, rows: u32, cols: u32) -> Result<(), BackendError> {
    if rows == 0 || cols == 0 {
        return Err(BackendError::InvalidArgument("matrix dimension is zero"));
    }
    if matches!(
        weight_ty,
        DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q4_0x4 | DType::Q8_0x4
    ) && !cols.is_multiple_of(32)
    {
        return Err(BackendError::InvalidArgument(
            "quantized matrix cols must be a multiple of 32",
        ));
    }
    if weight_ty.is_q8_k_activated() && !cols.is_multiple_of(256) {
        return Err(BackendError::InvalidArgument(
            "K-quant matrix cols must be a multiple of 256",
        ));
    }
    Ok(())
}

/// Validate a whole graph: bounded length, each op structurally valid, and
/// quantized weights accompanied by a `q8` activation tensor.
pub fn validate_graph(graph: &OpGraph<'_>) -> Result<(), BackendError> {
    if graph.ops.len() > MAX_GRAPH_OPS as usize {
        return Err(BackendError::InvalidArgument("graph exceeds MAX_GRAPH_OPS"));
    }
    for op in graph.ops {
        op.validate()?;
        match *op {
            GraphOp::MatVec { weight_ty, q8, .. } | GraphOp::MatMul { weight_ty, q8, .. } => {
                if (matches!(
                    weight_ty,
                    DType::Q4_0 | DType::Q4_1 | DType::Q8_0 | DType::Q4_0x4 | DType::Q8_0x4
                ) || weight_ty.is_q8_k_activated())
                    && q8.is_none()
                {
                    return Err(BackendError::InvalidArgument(
                        "quantized matmul requires q8 activations",
                    ));
                }
            }
            // `MatMulPrepared` carries `TensorHandle`s, not host `GraphIo`
            // tensors; its contract and q8 rules are checked by `validate()`.
            GraphOp::MatMulPrepared { .. } => {}
            _ => {}
        }
    }
    Ok(())
}

/// Callback for matrix ops: weight bytes, f32 activation, optional q8
/// activation, mutable output.
pub type MatMulFn<'a> = dyn FnMut(&[u8], &[f32], Option<&[u8]>, &mut [f32]) + 'a;
/// Callback for `quantize_row_q8_0`: f32 input, mutable byte output.
pub type QuantizeFn<'a> = dyn FnMut(&[f32], &mut [u8]) + 'a;
/// Callback for two-input f32 ops (`rmsnorm`, `silu_mul`): two inputs and a
/// mutable output.
pub type F32PairFn<'a> = dyn FnMut(&[f32], &[f32], &mut [f32]) + 'a;
/// Callback for one-input f32 ops (`softmax`): input and mutable output.
pub type F32UnaryFn<'a> = dyn FnMut(&[f32], &mut [f32]) + 'a;
/// Callback for `axpy`: alpha, x, y, mutable output.
pub type AxpyFn<'a> = dyn FnMut(f32, &[f32], &[f32], &mut [f32]) + 'a;
/// Callback for `attention_head`: q, k, v, mutable scores, mutable output.
pub type AttentionFn<'a> = dyn FnMut(&[f32], &[f32], &[f32], &mut [f32], &mut [f32]) + 'a;
/// Callback for `delta_net_step`: mutable state, q, k, v, beta, gate,
/// mutable delta, mutable output.
pub type DeltaNetFn<'a> =
    dyn FnMut(&mut [f32], &[f32], &[f32], &[f32], f32, f32, &mut [f32], &mut [f32]) + 'a;

/// Host-side resolution of symbolic tensor ids to borrowed slices.
///
/// Implementations must return [`BackendError::MissingTensor`] for unknown
/// ids and `InvalidArgument` on length/shape mismatch. Inputs and outputs of
/// one closure invocation are distinct tensors; an implementation must reject
/// aliasing rather than create overlapping `&`/`&mut` borrows.
pub trait GraphIo {
    fn matvec(
        &mut self,
        weight: TensorId,
        x: TensorId,
        q8: Option<TensorId>,
        out: TensorId,
        f: &mut MatMulFn<'_>,
    ) -> Result<(), BackendError>;

    fn matmul(
        &mut self,
        weight: TensorId,
        x: TensorId,
        q8: Option<TensorId>,
        out: TensorId,
        f: &mut MatMulFn<'_>,
    ) -> Result<(), BackendError>;

    fn quantize_row_q8_0(
        &mut self,
        x: TensorId,
        out: TensorId,
        f: &mut QuantizeFn<'_>,
    ) -> Result<(), BackendError>;

    fn quantize_row_q8_k(
        &mut self,
        x: TensorId,
        out: TensorId,
        f: &mut QuantizeFn<'_>,
    ) -> Result<(), BackendError>;

    fn rmsnorm(
        &mut self,
        x: TensorId,
        weight: TensorId,
        out: TensorId,
        f: &mut F32PairFn<'_>,
    ) -> Result<(), BackendError>;

    fn softmax(
        &mut self,
        x: TensorId,
        out: TensorId,
        f: &mut F32UnaryFn<'_>,
    ) -> Result<(), BackendError>;

    fn dot(
        &mut self,
        a: TensorId,
        b: TensorId,
        out: TensorId,
        f: &mut F32PairFn<'_>,
    ) -> Result<(), BackendError>;

    fn axpy(
        &mut self,
        alpha: f32,
        x: TensorId,
        y: TensorId,
        out: TensorId,
        f: &mut AxpyFn<'_>,
    ) -> Result<(), BackendError>;

    fn silu_mul(
        &mut self,
        gate: TensorId,
        up: TensorId,
        out: TensorId,
        f: &mut F32PairFn<'_>,
    ) -> Result<(), BackendError>;

    /// Resolves the mutable `state` in place and `delta`/`out` outputs.
    #[allow(clippy::too_many_arguments)]
    fn delta_net_step(
        &mut self,
        state: TensorId,
        q: TensorId,
        k: TensorId,
        v: TensorId,
        beta: f32,
        gate: f32,
        delta: TensorId,
        out: TensorId,
        f: &mut DeltaNetFn<'_>,
    ) -> Result<(), BackendError>;

    #[allow(clippy::too_many_arguments)]
    fn attention_head(
        &mut self,
        q: TensorId,
        k: TensorId,
        v: TensorId,
        scores: TensorId,
        out: TensorId,
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        f: &mut AttentionFn<'_>,
    ) -> Result<(), BackendError>;
}
