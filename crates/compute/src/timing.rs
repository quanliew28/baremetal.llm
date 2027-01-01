//! Per-operation timing wrapper around a [`Backend`] (profiling only).
//!
//! Every trait method, including the defaulted `matmul` / `attention_head`,
//! is forwarded to the inner backend unchanged, so results are identical;
//! the time spent in each method is summed across all calling cores.

use core::ops::Range;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::{Activation, Backend, WeightMatrix};

/// `(operation, total ns, calls)` for every operation.
pub type OpTotals = [(&'static str, u64, u64); 11];

/// Operation names, in [`TimingBackend::totals`] order.
pub const OPS: [&str; 11] = [
    "matvec",
    "matmul",
    "quantize",
    "rmsnorm",
    "softmax",
    "dot",
    "axpy",
    "silu_mul",
    "attention",
    "conv_silu",
    "delta_net_step",
];

pub struct TimingBackend<'a> {
    inner: &'a dyn Backend,
    now: &'a (dyn Fn() -> u64 + Sync),
    ns: [AtomicU64; 11],
    calls: [AtomicU64; 11],
}

impl core::fmt::Debug for TimingBackend<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TimingBackend")
            .field("inner", &self.inner.name())
            .finish_non_exhaustive()
    }
}

impl<'a> TimingBackend<'a> {
    /// `now` returns a monotonic time in nanoseconds.
    pub fn new(inner: &'a dyn Backend, now: &'a (dyn Fn() -> u64 + Sync)) -> Self {
        Self {
            inner,
            now,
            ns: [const { AtomicU64::new(0) }; 11],
            calls: [const { AtomicU64::new(0) }; 11],
        }
    }

    #[inline]
    fn time<R>(&self, op: usize, f: impl FnOnce() -> R) -> R {
        let t0 = (self.now)();
        let r = f();
        let dt = (self.now)().saturating_sub(t0);
        self.ns[op].fetch_add(dt, Ordering::Relaxed);
        self.calls[op].fetch_add(1, Ordering::Relaxed);
        r
    }

    /// `(name, total ns, calls)` per operation.
    pub fn totals(&self) -> OpTotals {
        core::array::from_fn(|i| {
            (
                OPS[i],
                self.ns[i].load(Ordering::Relaxed),
                self.calls[i].load(Ordering::Relaxed),
            )
        })
    }

    pub fn reset(&self) {
        for i in 0..11 {
            self.ns[i].store(0, Ordering::Relaxed);
            self.calls[i].store(0, Ordering::Relaxed);
        }
    }
}

impl Backend for TimingBackend<'_> {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn matvec(
        &self,
        w: &WeightMatrix<'_>,
        x: &Activation<'_>,
        rows: Range<usize>,
        out: &mut [f32],
    ) {
        self.time(0, || self.inner.matvec(w, x, rows, out))
    }
    fn begin_phase(&self, phase: crate::Phase) {
        self.inner.begin_phase(phase);
    }
    fn takes_whole(&self, w: &WeightMatrix<'_>) -> bool {
        self.inner.takes_whole(w)
    }
    fn shares(&self, w: &WeightMatrix<'_>) -> bool {
        self.inner.shares(w)
    }
    // Starting and waiting count as matmul time.
    fn start_matmul(
        &self,
        w: &WeightMatrix<'_>,
        x: &[f32],
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
    ) -> usize {
        self.time(1, || self.inner.start_matmul(w, x, xq, xq_k, tokens))
    }
    fn finish_matmul(
        &self,
        w: &WeightMatrix<'_>,
        x: &[f32],
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
        out: &mut [f32],
    ) -> bool {
        self.time(1, || self.inner.finish_matmul(w, x, xq, xq_k, tokens, out))
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_head_batch(
        &self,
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
        self.time(8, || {
            self.inner.attention_head_batch(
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
            )
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn attention_head_f16_batch(
        &self,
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
        self.time(8, || {
            self.inner.attention_head_f16_batch(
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
            )
        })
    }

    fn lost(&self) -> bool {
        self.inner.lost()
    }
    fn wants_wide_rows(&self, w: &WeightMatrix<'_>) -> bool {
        self.inner.wants_wide_rows(w)
    }
    fn quantize_row_q8_0(&self, x: &[f32], out: &mut [u8]) {
        self.time(2, || self.inner.quantize_row_q8_0(x, out))
    }
    fn quantize_row_q8_k(&self, x: &[f32], out: &mut [u8]) {
        self.time(2, || self.inner.quantize_row_q8_k(x, out))
    }
    fn rmsnorm(&self, out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
        self.time(3, || self.inner.rmsnorm(out, x, weight, eps))
    }
    fn softmax(&self, x: &mut [f32]) {
        self.time(4, || self.inner.softmax(x))
    }
    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        self.time(5, || self.inner.dot(a, b))
    }
    fn axpy(&self, a: f32, x: &[f32], y: &mut [f32]) {
        self.time(6, || self.inner.axpy(a, x, y))
    }
    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        self.time(7, || self.inner.silu_mul(gate, up))
    }
    fn conv_silu(&self, data: &mut [f32], state: &mut [f32], weights: &[f32], channels: usize) {
        self.time(9, || self.inner.conv_silu(data, state, weights, channels))
    }
    fn kv_scores4(
        &self,
        codec: crate::kv::KvCodec,
        q: [&[f32]; 4],
        rows: &[u8],
        scale: f32,
        out: &mut [f32],
    ) {
        self.time(8, || self.inner.kv_scores4(codec, q, rows, scale, out))
    }
    fn kv_accumulate4(&self, codec: crate::kv::KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
        self.time(8, || self.inner.kv_accumulate4(codec, p, rows, out))
    }
    fn kv_weights(&self, logits: &mut [f32], floor: f32) -> (f32, f32) {
        self.time(8, || self.inner.kv_weights(logits, floor))
    }
    fn kv_scores(
        &self,
        codec: crate::kv::KvCodec,
        q: &[f32],
        rows: &[u8],
        scale: f32,
        out: &mut [f32],
    ) {
        self.time(8, || self.inner.kv_scores(codec, q, rows, scale, out))
    }
    fn kv_accumulate(&self, codec: crate::kv::KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
        self.time(8, || self.inner.kv_accumulate(codec, p, rows, out))
    }
    #[allow(clippy::too_many_arguments)]
    fn delta_net_step(
        &self,
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        beta: f32,
        gate: f32,
        delta: &mut [f32],
        out: &mut [f32],
    ) {
        self.time(10, || {
            self.inner
                .delta_net_step(state, q, k, v, beta, gate, delta, out)
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn matmul(
        &self,
        w: &WeightMatrix<'_>,
        x: &[f32],
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
        rows: Range<usize>,
        out: &mut [f32],
    ) {
        self.time(1, || self.inner.matmul(w, x, xq, xq_k, tokens, rows, out))
    }
    #[allow(clippy::too_many_arguments)]
    fn attention_head(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        self.time(8, || {
            self.inner
                .attention_head(q, k, v, kv_len, head_dim, scale, scores, out)
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn attention_head_f16(
        &self,
        q: &[f32],
        k: &[u16],
        v: &[u16],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        self.time(8, || {
            self.inner
                .attention_head_f16(q, k, v, kv_len, head_dim, scale, scores, out)
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn attention_head_q8(
        &self,
        q: &[f32],
        k: &[u8],
        v: &[u8],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        self.time(8, || {
            self.inner
                .attention_head_q8(q, k, v, kv_len, head_dim, scale, scores, out)
        })
    }
}
