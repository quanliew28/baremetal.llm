//! Prototype tensor-block cache over `FileStore::read_at` (Phase 17 C, step 4).
//!
//! Host-only investigation, **not** wired into any default path. A [`Backend`]
//! wrapper intercepts `matvec`/`matmul`, maps each weight matrix's slice back
//! to its file offset and streams it through [`BlockCache`] with an LRU byte
//! budget before delegating to the real backend. The prototype still needs a
//! fully loaded copy of the GGUF to build the `Model` metadata/slices (and
//! token-embedding row gathers and norms are not intercepted), so it measures
//! the cost of paged weight access honestly, not a memory saving yet.

use compute::{Activation, Backend, WeightMatrix};
use model_store::host::DirStore;
use model_store::reader::FileRead;
use model_store::{BlockCache, CacheStats, ModelError};
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

struct State {
    store: DirStore,
    cache: BlockCache,
    scratch: Vec<u8>,
    error: Option<ModelError>,
}

impl std::fmt::Debug for PagedBackend<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PagedBackend")
            .field("path", &self.path)
            .field("base", &self.base)
            .field("file_len", &self.file_len)
            .finish_non_exhaustive()
    }
}

/// Backend wrapper that serves weight bytes from a byte-budgeted block cache.
pub struct PagedBackend<'a> {
    inner: &'a dyn Backend,
    path: String,
    base: usize,
    file_len: usize,
    state: Mutex<State>,
    passthrough: AtomicU64,
    matvec_calls: AtomicU64,
    matmul_calls: AtomicU64,
}

impl<'a> PagedBackend<'a> {
    /// `root`/`path` address the GGUF inside a `DirStore`; `base` is the
    /// address of the loaded buffer the `Model` slices point into.
    pub fn new(
        inner: &'a dyn Backend,
        root: &Path,
        path: &str,
        base: usize,
        file_len: usize,
        block_bytes: usize,
        budget_bytes: u64,
    ) -> Self {
        Self {
            inner,
            path: path.to_string(),
            base,
            file_len,
            state: Mutex::new(State {
                store: DirStore::new(root),
                cache: BlockCache::new(block_bytes, budget_bytes),
                scratch: Vec::new(),
                error: None,
            }),
            passthrough: AtomicU64::new(0),
            matvec_calls: AtomicU64::new(0),
            matmul_calls: AtomicU64::new(0),
        }
    }

    fn read_via_cache(&self, offset: u64, len: usize) -> bool {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        st.scratch.clear();
        if st.scratch.try_reserve(len).is_err() {
            if st.error.is_none() {
                st.error = Some(ModelError::AllocFailed { needed: len as u64 });
            }
            return false;
        }
        st.scratch.resize(len, 0);
        let State {
            store,
            cache,
            scratch,
            error,
        } = &mut *st;
        let mut src = FileRead {
            store,
            path: &self.path,
        };
        match cache.read_into(&mut src, self.file_len as u64, offset, scratch) {
            Ok(()) => true,
            Err(e) => {
                if error.is_none() {
                    *error = Some(e);
                }
                false
            }
        }
    }

    /// Current cache counters.
    pub fn stats(&self) -> CacheStats {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .cache
            .stats()
    }

    /// Zero cache counters while keeping resident blocks.
    pub fn reset_stats(&self) {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .cache
            .reset_stats();
    }

    /// First I/O or allocation error seen (the `Backend` trait cannot return
    /// errors, so the driver checks this after each phase).
    pub fn take_error(&self) -> Option<ModelError> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .error
            .take()
    }

    /// Weight accesses that did not map into the loaded file buffer.
    pub fn passthrough_calls(&self) -> u64 {
        self.passthrough.load(Ordering::Relaxed)
    }

    pub fn matvec_calls(&self) -> u64 {
        self.matvec_calls.load(Ordering::Relaxed)
    }

    pub fn matmul_calls(&self) -> u64 {
        self.matmul_calls.load(Ordering::Relaxed)
    }

    /// Returns `Some(offset)` when `w.data` lies inside the loaded file.
    fn file_offset(&self, w: &WeightMatrix<'_>) -> Option<u64> {
        let addr = w.data().as_ptr() as usize;
        let end = addr.wrapping_add(w.data().len());
        if addr < self.base || end > self.base.saturating_add(self.file_len) {
            return None;
        }
        Some((addr - self.base) as u64)
    }

    /// Same shape as `w`, backed by the first `w.data().len()` scratch bytes.
    /// Panics only if the scratch buffer is shorter than the weight, which
    /// `read_via_cache` rules out by sizing it to the requested length.
    fn paged_weight<'s>(&self, w: &WeightMatrix<'_>, scratch: &'s [u8]) -> WeightMatrix<'s> {
        let len = w.data().len();
        WeightMatrix::new(w.ty(), w.rows(), w.cols(), &scratch[..len])
            .expect("paged scratch holds the whole weight with the original shape")
    }

    fn with_paged<R>(&self, w: &WeightMatrix<'_>, f: impl FnOnce(&WeightMatrix<'_>) -> R) -> R {
        let Some(offset) = self.file_offset(w) else {
            self.passthrough.fetch_add(1, Ordering::Relaxed);
            return f(w);
        };
        let len = w.data().len();
        if !self.read_via_cache(offset, len) {
            // The paged read failed (recorded for `take_error`); compute from
            // the resident weights so the backend never sees a short buffer.
            self.passthrough.fetch_add(1, Ordering::Relaxed);
            return f(w);
        }
        let st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let paged = self.paged_weight(w, &st.scratch);
        f(&paged)
    }
}

impl Backend for PagedBackend<'_> {
    fn name(&self) -> &'static str {
        "paged"
    }

    fn matvec(
        &self,
        w: &WeightMatrix<'_>,
        x: &Activation<'_>,
        rows: Range<usize>,
        out: &mut [f32],
    ) {
        self.matvec_calls.fetch_add(1, Ordering::Relaxed);
        self.with_paged(w, |paged| self.inner.matvec(paged, x, rows, out));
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
        self.matmul_calls.fetch_add(1, Ordering::Relaxed);
        self.with_paged(w, |paged| {
            self.inner.matmul(paged, x, xq, xq_k, tokens, rows, out)
        });
    }

    fn lost(&self) -> bool {
        self.inner.lost()
    }
    fn wants_wide_rows(&self, w: &WeightMatrix<'_>) -> bool {
        self.inner.wants_wide_rows(w)
    }
    fn conv_silu(&self, data: &mut [f32], state: &mut [f32], weights: &[f32], channels: usize) {
        self.inner.conv_silu(data, state, weights, channels)
    }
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
    }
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
        self.inner
            .attention_head_f16(q, k, v, kv_len, head_dim, scale, scores, out)
    }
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
        self.inner
            .attention_head_q8(q, k, v, kv_len, head_dim, scale, scores, out)
    }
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
    }
    fn kv_scores4(
        &self,
        codec: compute::kv::KvCodec,
        q: [&[f32]; 4],
        rows: &[u8],
        scale: f32,
        out: &mut [f32],
    ) {
        self.inner.kv_scores4(codec, q, rows, scale, out)
    }
    fn kv_accumulate4(&self, codec: compute::kv::KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
        self.inner.kv_accumulate4(codec, p, rows, out)
    }
    fn kv_weights(&self, logits: &mut [f32], floor: f32) -> (f32, f32) {
        self.inner.kv_weights(logits, floor)
    }
    fn kv_scores(
        &self,
        codec: compute::kv::KvCodec,
        q: &[f32],
        rows: &[u8],
        scale: f32,
        out: &mut [f32],
    ) {
        self.inner.kv_scores(codec, q, rows, scale, out)
    }
    fn kv_accumulate(&self, codec: compute::kv::KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
        self.inner.kv_accumulate(codec, p, rows, out)
    }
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
        self.inner
            .delta_net_step(state, q, k, v, beta, gate, delta, out)
    }
    fn quantize_row_q8_0(&self, x: &[f32], out: &mut [u8]) {
        self.inner.quantize_row_q8_0(x, out)
    }

    fn quantize_row_q8_k(&self, x: &[f32], out: &mut [u8]) {
        self.inner.quantize_row_q8_k(x, out)
    }
    fn rmsnorm(&self, out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
        self.inner.rmsnorm(out, x, weight, eps)
    }
    fn softmax(&self, x: &mut [f32]) {
        self.inner.softmax(x)
    }
    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        self.inner.dot(a, b)
    }
    fn axpy(&self, a: f32, x: &[f32], y: &mut [f32]) {
        self.inner.axpy(a, x, y)
    }
    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        self.inner.silu_mul(gate, up)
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
        self.inner
            .attention_head(q, k, v, kv_len, head_dim, scale, scores, out)
    }
}

include!("paged_stream.rs");

pub fn run_cli(args: &[String]) -> Result<(), String> {
    if args.first().map(String::as_str) == Some("run") {
        return run_paged_infer_cli(&args[1..]);
    }
    run_paged_stream_cli(args)
}
