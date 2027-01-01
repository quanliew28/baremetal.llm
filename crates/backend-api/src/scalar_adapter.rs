//! Adapts any existing `compute::Backend` (in particular `backend_scalar::Scalar`)
//! behind [`AcceleratorBackend`] with host-owned tensors and no behaviour
//! change: every graph op is translated 1:1 to the matching
//! `compute::Backend` method.

use compute::{
    Activation, Backend, GgmlType, WeightMatrix, Q8_0_BLOCK_BYTES, Q8_K_BLOCK_BYTES, QK, QK_K,
};

use crate::backend::AcceleratorBackend;
use crate::buffer::{Alignment, BackendError, BufferRequest, TensorHandle};
use crate::capabilities::{Capabilities, DType, OpKind};
use crate::cpu_exec::OpCounters;
use crate::fallback::{
    CpuFallback, ExecutionReport, FallbackPolicy, NumericalClass, OpDisposition,
};
use crate::graph::{validate_graph, GraphIo, GraphOp, OpGraph};
use crate::sync::{FenceId, FenceState, Submission, Timeout};

/// CPU adapter over an existing `compute::Backend` implementation.
#[derive(Debug)]
pub struct CpuAdapter<B: Backend> {
    inner: B,
    caps: Capabilities,
    next_fence: u32,
    counters: OpCounters,
}

impl<B: Backend> CpuAdapter<B> {
    /// Wraps `inner`. Limits are deliberately generous (`u32::MAX` dims,
    /// `u64::MAX / 4` tensor bytes) because the frozen CPU contract does not
    /// impose accelerator limits; callers can still apply their own budget.
    pub fn new(inner: B) -> Self {
        let caps = Capabilities::cpu_reference(inner.name(), u64::MAX / 4, u32::MAX);
        Self {
            inner,
            caps,
            next_fence: 0,
            counters: OpCounters::new(),
        }
    }

    pub fn inner(&self) -> &B {
        &self.inner
    }

    /// Per-op counters for ops executed through this adapter (logical ops:
    /// one increment per graph/fallback op).
    pub fn counters(&self) -> &OpCounters {
        &self.counters
    }

    /// Zeroes the per-op counters.
    pub fn reset_counters(&self) {
        self.counters.reset();
    }

    fn issue_fence(&mut self) -> FenceId {
        self.next_fence += 1;
        FenceId(self.next_fence)
    }

    fn known_fence(&self, fence: FenceId) -> Result<(), BackendError> {
        if fence.0 == 0 || fence.0 > self.next_fence {
            Err(BackendError::InvalidFence(fence))
        } else {
            Ok(())
        }
    }

    fn check_op_supported(&self, op: &GraphOp, index: u32) -> Result<(), BackendError> {
        if matches!(op, GraphOp::MatMulPrepared { .. }) {
            return Err(BackendError::UnsupportedCapability(
                "cpu adapter does not support prepared device-operand matmul",
            ));
        }
        let kind = op.kind();
        if !self.caps.supports_op(kind) {
            return Err(BackendError::UnsupportedOp {
                op: kind,
                op_index: index,
            });
        }
        let (ty, rows, cols, tokens) = match *op {
            GraphOp::MatVec {
                weight_ty,
                rows,
                cols,
                ..
            } => (Some(weight_ty), Some(rows), Some(cols), 1u32),
            GraphOp::MatMul {
                weight_ty,
                rows,
                cols,
                tokens,
                ..
            } => (Some(weight_ty), Some(rows), Some(cols), tokens),
            _ => (None, None, None, 1),
        };
        if let Some(ty) = ty {
            if !self.caps.supports_weight(ty) {
                return Err(BackendError::UnsupportedDType(ty));
            }
            let act = if matches!(
                ty,
                DType::Q4_K | DType::Q5_K | DType::Q6_K | DType::Q4_Kx4 | DType::Q6_Kx4
            ) {
                DType::Q8_K
            } else {
                DType::F32
            };
            if !self.caps.supports_activation(act) {
                return Err(BackendError::UnsupportedDType(ty));
            }
        }
        if let Some(dim) = rows.into_iter().chain(cols).max() {
            if dim > self.caps.max_dim {
                return Err(BackendError::ExceedsLimit {
                    requested: dim as u64,
                    limit: self.caps.max_dim as u64,
                });
            }
        }
        if tokens > self.caps.max_batch_tokens {
            return Err(BackendError::ExceedsLimit {
                requested: tokens as u64,
                limit: self.caps.max_batch_tokens as u64,
            });
        }
        if let GraphOp::AttentionHead {
            kv_len, head_dim, ..
        } = *op
        {
            if kv_len > self.caps.max_dim || head_dim > self.caps.max_dim {
                return Err(BackendError::ExceedsLimit {
                    requested: kv_len.max(head_dim) as u64,
                    limit: self.caps.max_dim as u64,
                });
            }
        }
        Ok(())
    }
}

/// Translates and executes one graph op on a `compute::Backend`.
pub fn execute_scalar_op<B: Backend>(
    backend: &B,
    op: &GraphOp,
    io: &mut dyn GraphIo,
) -> Result<(), BackendError> {
    match *op {
        GraphOp::MatVec {
            weight,
            weight_ty,
            rows,
            cols,
            row_start,
            row_end,
            x,
            q8,
            out,
        } => {
            let mut result = Ok(());
            let ty = weight_ty.to_ggml();
            io.matvec(weight, x, q8, out, &mut |wd, xd, q8d, outd| {
                let Some(w) = WeightMatrix::new(ty, rows as usize, cols as usize, wd) else {
                    result = Err(BackendError::InvalidArgument("weight shape mismatch"));
                    return;
                };
                let row_count = (row_end - row_start) as usize;
                if outd.len() != row_count || xd.len() != cols as usize {
                    result = Err(BackendError::InvalidArgument("matvec shape mismatch"));
                    return;
                }
                if matches!(
                    ty,
                    GgmlType::Q4_0
                        | GgmlType::Q4_1
                        | GgmlType::Q8_0
                        | GgmlType::Q4_0x4
                        | GgmlType::Q4_0r4
                        | GgmlType::Q8_0x4
                ) {
                    let want = cols as usize / QK * Q8_0_BLOCK_BYTES;
                    if q8d.map(|q| q.len()) != Some(want) {
                        result = Err(BackendError::InvalidArgument(
                            "q8 activation length mismatch",
                        ));
                        return;
                    }
                }
                if matches!(
                    ty,
                    GgmlType::Q4_K
                        | GgmlType::Q5_K
                        | GgmlType::Q6_K
                        | GgmlType::Q4_Kx4
                        | GgmlType::Q6_Kx4
                ) {
                    let want = cols as usize / QK_K * Q8_K_BLOCK_BYTES;
                    if q8d.map(|q| q.len()) != Some(want) {
                        result = Err(BackendError::InvalidArgument(
                            "q8_k activation length mismatch",
                        ));
                        return;
                    }
                }
                let is_k = matches!(
                    ty,
                    GgmlType::Q4_K
                        | GgmlType::Q5_K
                        | GgmlType::Q6_K
                        | GgmlType::Q4_Kx4
                        | GgmlType::Q6_Kx4
                );
                backend.matvec(
                    &w,
                    &Activation {
                        f32: xd,
                        q8: if is_k { None } else { q8d },
                        q8_k: if is_k { q8d } else { None },
                    },
                    row_start as usize..row_end as usize,
                    outd,
                );
            })?;
            result
        }
        GraphOp::MatMul {
            weight,
            weight_ty,
            rows,
            cols,
            row_start,
            row_end,
            tokens,
            x,
            q8,
            out,
        } => {
            let mut result = Ok(());
            let ty = weight_ty.to_ggml();
            io.matmul(weight, x, q8, out, &mut |wd, xd, q8d, outd| {
                let Some(w) = WeightMatrix::new(ty, rows as usize, cols as usize, wd) else {
                    result = Err(BackendError::InvalidArgument("weight shape mismatch"));
                    return;
                };
                let row_count = (row_end - row_start) as usize;
                let tok = tokens as usize;
                if outd.len() != tok * row_count || xd.len() != tok * cols as usize {
                    result = Err(BackendError::InvalidArgument("matmul shape mismatch"));
                    return;
                }
                if matches!(
                    ty,
                    GgmlType::Q4_0
                        | GgmlType::Q4_1
                        | GgmlType::Q8_0
                        | GgmlType::Q4_0x4
                        | GgmlType::Q4_0r4
                        | GgmlType::Q8_0x4
                ) {
                    let want = tok * (cols as usize / QK * Q8_0_BLOCK_BYTES);
                    if q8d.map(|q| q.len()) != Some(want) {
                        result = Err(BackendError::InvalidArgument(
                            "q8 activation length mismatch",
                        ));
                        return;
                    }
                }
                if matches!(
                    ty,
                    GgmlType::Q4_K
                        | GgmlType::Q5_K
                        | GgmlType::Q6_K
                        | GgmlType::Q4_Kx4
                        | GgmlType::Q6_Kx4
                ) {
                    let want = tok * (cols as usize / QK_K * Q8_K_BLOCK_BYTES);
                    if q8d.map(|q| q.len()) != Some(want) {
                        result = Err(BackendError::InvalidArgument(
                            "q8_k activation length mismatch",
                        ));
                        return;
                    }
                }
                let is_k = matches!(
                    ty,
                    GgmlType::Q4_K
                        | GgmlType::Q5_K
                        | GgmlType::Q6_K
                        | GgmlType::Q4_Kx4
                        | GgmlType::Q6_Kx4
                );
                backend.matmul(
                    &w,
                    xd,
                    if is_k { None } else { q8d },
                    if is_k { q8d } else { None },
                    tok,
                    row_start as usize..row_end as usize,
                    outd,
                );
            })?;
            result
        }
        GraphOp::MatMulPrepared { .. } => Err(BackendError::UnsupportedCapability(
            "cpu adapter does not support prepared device-operand matmul",
        )),
        GraphOp::QuantizeRowQ8_0 { x, out } => {
            let mut result = Ok(());
            io.quantize_row_q8_0(x, out, &mut |xd, outd| {
                if xd.len() % QK != 0 || outd.len() != xd.len() / QK * Q8_0_BLOCK_BYTES {
                    result = Err(BackendError::InvalidArgument("quantize shape mismatch"));
                    return;
                }
                backend.quantize_row_q8_0(xd, outd);
            })?;
            result
        }
        GraphOp::QuantizeRowQ8_K { x, out } => {
            let mut result = Ok(());
            io.quantize_row_q8_k(x, out, &mut |xd, outd| {
                if xd.len() % QK_K != 0 || outd.len() != xd.len() / QK_K * Q8_K_BLOCK_BYTES {
                    result = Err(BackendError::InvalidArgument("quantize shape mismatch"));
                    return;
                }
                backend.quantize_row_q8_k(xd, outd);
            })?;
            result
        }
        GraphOp::RmsNorm {
            x,
            weight,
            out,
            eps_bits,
        } => {
            let mut result = Ok(());
            io.rmsnorm(x, weight, out, &mut |xd, wd, outd| {
                if xd.len() != outd.len() || xd.len() != wd.len() {
                    result = Err(BackendError::InvalidArgument("rmsnorm shape mismatch"));
                    return;
                }
                backend.rmsnorm(outd, xd, wd, f32::from_bits(eps_bits));
            })?;
            result
        }
        GraphOp::Softmax { x, out } => {
            let mut result = Ok(());
            io.softmax(x, out, &mut |xd, outd| {
                if xd.len() != outd.len() {
                    result = Err(BackendError::InvalidArgument("softmax shape mismatch"));
                    return;
                }
                outd.copy_from_slice(xd);
                backend.softmax(outd);
            })?;
            result
        }
        GraphOp::Dot { a, b, out } => {
            let mut result = Ok(());
            io.dot(a, b, out, &mut |ad, bd, outd| {
                if ad.len() != bd.len() || outd.len() != 1 {
                    result = Err(BackendError::InvalidArgument("dot shape mismatch"));
                    return;
                }
                outd[0] = backend.dot(ad, bd);
            })?;
            result
        }
        GraphOp::Axpy {
            alpha_bits,
            x,
            y,
            out,
        } => {
            let mut result = Ok(());
            io.axpy(
                f32::from_bits(alpha_bits),
                x,
                y,
                out,
                &mut |alpha, xd, yd, outd| {
                    if xd.len() != yd.len() || xd.len() != outd.len() {
                        result = Err(BackendError::InvalidArgument("axpy shape mismatch"));
                        return;
                    }
                    outd.copy_from_slice(yd);
                    backend.axpy(alpha, xd, outd);
                },
            )?;
            result
        }
        GraphOp::SiluMul { gate, up, out } => {
            let mut result = Ok(());
            io.silu_mul(gate, up, out, &mut |gd, ud, outd| {
                if gd.len() != ud.len() || gd.len() != outd.len() {
                    result = Err(BackendError::InvalidArgument("silu_mul shape mismatch"));
                    return;
                }
                outd.copy_from_slice(gd);
                backend.silu_mul(outd, ud);
            })?;
            result
        }
        GraphOp::DeltaNetStep {
            state,
            q,
            k,
            v,
            delta,
            out,
            size,
            beta_bits,
            gate_bits,
        } => {
            let mut result = Ok(());
            let size = size as usize;
            let beta = f32::from_bits(beta_bits);
            let gate = f32::from_bits(gate_bits);
            io.delta_net_step(
                state,
                q,
                k,
                v,
                beta,
                gate,
                delta,
                out,
                &mut |stated, qd, kd, vd, b, g, deltad, outd| {
                    if stated.len() != size * size
                        || qd.len() != size
                        || kd.len() != size
                        || vd.len() != size
                        || deltad.len() < size
                        || outd.len() < size
                    {
                        result = Err(BackendError::InvalidArgument(
                            "delta_net_step shape mismatch",
                        ));
                        return;
                    }
                    backend.delta_net_step(stated, qd, kd, vd, b, g, deltad, outd);
                },
            )?;
            result
        }
        GraphOp::AttentionHead {
            q,
            k,
            v,
            scores,
            out,
            kv_len,
            head_dim,
            scale_bits,
        } => {
            let mut result = Ok(());
            let kv_len = kv_len as usize;
            let head_dim = head_dim as usize;
            let scale = f32::from_bits(scale_bits);
            io.attention_head(
                q,
                k,
                v,
                scores,
                out,
                kv_len,
                head_dim,
                scale,
                &mut |qd, kd, vd, scored, outd| {
                    if qd.len() != head_dim
                        || kd.len() != kv_len * head_dim
                        || vd.len() != kv_len * head_dim
                        || scored.len() < kv_len
                        || outd.len() != head_dim
                    {
                        result = Err(BackendError::InvalidArgument("attention shape mismatch"));
                        return;
                    }
                    backend.attention_head(qd, kd, vd, kv_len, head_dim, scale, scored, outd);
                },
            )?;
            result
        }
    }
}

impl<B: Backend> AcceleratorBackend for CpuAdapter<B> {
    fn capabilities(&self) -> Capabilities {
        self.caps
    }

    fn allocate(&mut self, _request: BufferRequest) -> Result<TensorHandle, BackendError> {
        Err(BackendError::UnsupportedCapability(
            "cpu adapter uses host-owned tensors",
        ))
    }

    fn free(&mut self, _handle: TensorHandle) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedCapability(
            "cpu adapter uses host-owned tensors",
        ))
    }

    fn write(
        &mut self,
        _handle: TensorHandle,
        _offset: u64,
        _src: &[u8],
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedCapability(
            "cpu adapter uses host-owned tensors",
        ))
    }

    fn read(
        &self,
        _handle: TensorHandle,
        _offset: u64,
        _dst: &mut [u8],
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedCapability(
            "cpu adapter uses host-owned tensors",
        ))
    }

    fn submit_graph(
        &mut self,
        graph: &OpGraph<'_>,
        io: &mut dyn GraphIo,
        _policy: FallbackPolicy,
    ) -> Result<Submission, BackendError> {
        validate_graph(graph)?;
        let mut report = ExecutionReport::new(graph.len());
        for (index, op) in graph.ops.iter().enumerate() {
            self.check_op_supported(op, index as u32)?;
            execute_scalar_op(&self.inner, op, io)?;
            self.counters.record(op.kind());
            report.record(OpDisposition::Backend);
        }
        let fence = self.issue_fence();
        Ok(Submission { fence, report })
    }

    fn poll(&self, fence: FenceId) -> Result<FenceState, BackendError> {
        self.known_fence(fence)?;
        Ok(FenceState::Complete)
    }

    fn wait(&mut self, fence: FenceId, _timeout: Timeout) -> Result<(), BackendError> {
        self.known_fence(fence)?;
        Ok(())
    }
}

impl<B: Backend> CpuFallback for CpuAdapter<B> {
    fn numerical_class(&self, _op: OpKind) -> NumericalClass {
        NumericalClass::BitExact
    }

    fn execute_op(&mut self, op: &GraphOp, io: &mut dyn GraphIo) -> Result<(), BackendError> {
        op.validate()?;
        execute_scalar_op(&self.inner, op, io)?;
        self.counters.record(op.kind());
        Ok(())
    }
}

/// Type alias matching the default scalar backend for convenience.
pub type ScalarAdapter = CpuAdapter<backend_scalar::Scalar>;

impl Default for ScalarAdapter {
    fn default() -> Self {
        Self::new(backend_scalar::Scalar)
    }
}

/// A simple descriptor of the host alignment the CPU adapter accepts.
pub const CPU_HOST_ALIGNMENT: Alignment = Alignment::F32;
