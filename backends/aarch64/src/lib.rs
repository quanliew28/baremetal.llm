//! Optimized AArch64 backend (NEON, FEAT_DotProd, optional FEAT_FP16)
//! selected by *runtime* feature detection with safe fallback to
//! `backend-scalar`. Builds on every target; on non-AArch64 targets (or when
//! `CpuFeatures::neon` is false) every method is the scalar backend under
//! another name.
//!
//! OWNER: Agent G.
//!
//! # Feature paths
//!
//! `Aarch64::new(features)` stores the platform's runtime `CpuFeatures`
//! verbatim; nothing here probes the CPU itself. Each dispatch checks the
//! relevant flag and only then calls the matching `#[target_feature]`
//! function:
//!
//! * `neon` — baseline AArch64 NEON kernels for F32/F16 matvec, Q8_0/Q4_0
//!   widening-multiply matvec, quantization, norms and elementwise ops.
//! * `neon + dotprod` — Q8_0/Q4_0 matvec via `SDOT` (`sdot` inline asm; the
//!   `vdotq_s32` intrinsic is still unstable on stable Rust 1.94).
//! * `neon` or `neon + dotprod` — `TQ1_0`, `Q3_K` and `Q2_K` matvec/matmul
//!   with `Q8_K` activations (`ternary.rs`, `kquant_low.rs`), bit-identical
//!   to the scalar reference.
//! * `neon + fp16` — F16 matvec widening half weights to f32 with the
//!   hardware FP16 conversion intrinsics before NEON FMA accumulation.
//! * `i8mm` and `sve` are ignored: no I8MM code path exists in this crate,
//!   and nothing here requires SVE. `name()` never advertises them.
//!
//! # Safety argument for the `unsafe` kernels
//!
//! Tree-level compilation is for the baseline AArch64 ISA; NEON/FP16
//! conversion, dotprod and fp16-processing instructions are emitted only in
//! functions annotated with the matching `#[target_feature(enable = ...)]`.
//! The safe [`Backend`] methods are the only callers of those functions and
//! each call is dominated by a runtime check of `self.features.<flag>` (and
//! `cfg!(target_arch = "aarch64")`), which came from the platform's feature
//! detection. Every pointer access inside a kernel is bounded by the slice
//! lengths validated at the top of the trait method (`WeightMatrix` shape,
//! `out.len() == rows.len()`, activation/quantized-block lengths); kernels
//! only read the weight/activation inputs and write each output element
//! exactly once. See `docs/unsafe-inventory.md` (Agent G).
//!
//! # Numerical contract
//!
//! * Integer Q8_0×Q8_0 and Q4_0×Q8_0 block sums are exact `i32` (SDOT lanes
//!   or widening NEON multiplies) and the block scaling is
//!   `(sum as f32) * (d_w * d_x)`, identical to `backend-scalar`; only the
//!   f32 order in which block results are added may differ.
//! * `quantize_row_q8_0` is bit-identical to `backend_scalar`: the same
//!   `amax`, `d = amax / 127`, `id = 1 / d` and round-half-away-from-zero
//!   (`FCVTAS` == `roundf` here). Blocks with a non-finite input fall back to
//!   the scalar loop so special values are bit-identical too.
//! * F32/F16 matvec, `dot`, `rmsnorm`, `softmax` and `silu_mul` use NEON
//!   FMA / vector accumulation and differ from scalar only by f32
//!   rounding/order (tolerances in `tests.rs`). `silu_mul` evaluates `exp`
//!   with the vectorised Cody–Waite polynomial in `neon::exp_ps`; its measured
//!   maximum error against `backend_scalar::expf` is documented in
//!   `docs/kernels.md`. `axpy` forwards to scalar: a NEON variant was benchmarked
//!   and removed because it was not faster than the auto-vectorised scalar loop.
//! * `Q2_K`/`Q3_K`/`TQ1_0` weights run the scalar reference kernels.
//! * K-quant weights (`Q4_K`/`Q5_K`/`Q6_K`) × `Q8_K` activations: on
//!   `neon + dotprod`, NEON/SDOT kernels compute exact `i32` partials and the
//!   per-super-block f32 update in the same no-FMA order as `backend_scalar`;
//!   `quantize_row_q8_k` uses NEON on `neon` (special/non-finite blocks
//!   delegate to scalar). All K matvec/matmul outputs (`to_bits()`) and Q8_K
//!   bytes are **bit-identical** to scalar. Non-DotProd K paths delegate to
//!   scalar.
#![no_std]

#[cfg(target_arch = "aarch64")]
use compute::GgmlType;
use compute::{Activation, Backend, WeightMatrix, Q8_0_BLOCK_BYTES, QK};
use core::ops::Range;
use core::sync::atomic::{AtomicBool, Ordering};
use platform_api::CpuFeatures;

/// Which Q4_K / Q6_K prompt kernels [`Aarch64`] runs; see [`set_fast_kquant`].
static FAST_KQUANT: AtomicBool = AtomicBool::new(true);

/// Selects the Q4_K / Q6_K prompt kernels of `kquant_fast` (the default) or
/// the older ones, for comparison. Both give the same bits.
pub fn set_fast_kquant(on: bool) {
    FAST_KQUANT.store(on, Ordering::Relaxed);
}

/// Whether the `kquant_fast` kernels are selected.
pub fn fast_kquant() -> bool {
    FAST_KQUANT.load(Ordering::Relaxed)
}

static X4_INTERLEAVED: AtomicBool = AtomicBool::new(true);

/// Selects the `Q4_0x4` / `Q8_0x4` prompt kernels that interleave four
/// tokens' activations (the default; off selects the 8-token tile kernels,
/// with the same results).
pub fn set_x4_interleaved(on: bool) {
    X4_INTERLEAVED.store(on, Ordering::Relaxed);
}

/// Whether [`set_x4_interleaved`] turned the interleaved kernels on.
pub fn x4_interleaved() -> bool {
    X4_INTERLEAVED.load(Ordering::Relaxed)
}

static FAST_EXP: AtomicBool = AtomicBool::new(true);

/// Selects the shorter `exp` scaling in softmax and SwiGLU (the default), with
/// the same results as the longer one.
pub fn set_fast_exp(on: bool) {
    FAST_EXP.store(on, Ordering::Relaxed);
}

/// Whether [`set_fast_exp`] left the shorter `exp` on.
pub fn fast_exp() -> bool {
    FAST_EXP.load(Ordering::Relaxed)
}

static SHARED_ATTENTION: AtomicBool = AtomicBool::new(true);

/// Selects the binary16 K/V attention kernel that widens each block of rows
/// once for its queries and takes two K rows a step (the default for heads that
/// [`set_gemm_attention`] cannot take, or with that off), with the
/// same results as the older one.
pub fn set_shared_attention(on: bool) {
    SHARED_ATTENTION.store(on, Ordering::Relaxed);
}

/// Whether [`set_shared_attention`] left the shared kernel on.
pub fn shared_attention() -> bool {
    SHARED_ATTENTION.load(Ordering::Relaxed)
}

static GEMM_ATTENTION: AtomicBool = AtomicBool::new(true);

/// Selects the binary16 K/V attention kernel that keeps the queries in
/// registers (the default), for
/// [`attention_head_f16_batch`](Aarch64::attention_head_f16_batch) and the
/// one-token [`attention_head_f16`](Aarch64::attention_head_f16) alike, so
/// that a prompt gives the same bits however it is cut. Its rounding differs
/// from the other kernels'. Heads it cannot take (not a multiple of 4, or
/// over 128) keep theirs in both calls.
pub fn set_gemm_attention(on: bool) {
    GEMM_ATTENTION.store(on, Ordering::Relaxed);
}

/// Whether [`set_gemm_attention`] turned the register kernel on.
pub fn gemm_attention() -> bool {
    GEMM_ATTENTION.load(Ordering::Relaxed)
}

#[cfg(target_arch = "aarch64")]
mod kquant_fast;
#[cfg(target_arch = "aarch64")]
mod kquant_low;
#[cfg(target_arch = "aarch64")]
mod kv;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
pub mod probe;
#[cfg(target_arch = "aarch64")]
mod q4_1;
#[cfg(target_arch = "aarch64")]
mod q4_rows;
#[cfg(target_arch = "aarch64")]
mod ternary;
#[cfg(target_arch = "aarch64")]
pub mod tq1_bench;
#[cfg(target_arch = "aarch64")]
mod x4_il;
#[cfg(target_arch = "aarch64")]
pub use ternary::{Tq1Kernel, Tq1Stage};

#[cfg(test)]
mod tests;

/// Optimized backend. Construct with the platform's detected features.
#[derive(Debug, Clone, Copy)]
pub struct Aarch64 {
    pub features: CpuFeatures,
}

impl Aarch64 {
    pub const fn new(features: CpuFeatures) -> Self {
        Self { features }
    }

    #[inline]
    fn neon(&self) -> bool {
        cfg!(target_arch = "aarch64") && self.features.neon
    }

    #[inline]
    fn dotprod(&self) -> bool {
        self.neon() && self.features.dotprod
    }

    #[inline]
    fn fp16(&self) -> bool {
        self.neon() && self.features.fp16
    }
}

impl Backend for Aarch64 {
    fn lost(&self) -> bool {
        false
    }

    fn name(&self) -> &'static str {
        if !self.neon() {
            "aarch64-scalar"
        } else if self.dotprod() && self.fp16() {
            "aarch64-neon-dotprod-fp16"
        } else if self.dotprod() {
            "aarch64-neon-dotprod"
        } else if self.fp16() {
            "aarch64-neon-fp16"
        } else {
            "aarch64-neon"
        }
    }

    fn wants_wide_rows(&self, w: &WeightMatrix<'_>) -> bool {
        #[cfg(target_arch = "aarch64")]
        return self.neon() && w.ty() == GgmlType::Q4_0r4
            || x4_interleaved()
                && self.dotprod()
                && matches!(w.ty(), GgmlType::Q4_0x4 | GgmlType::Q8_0x4)
                && x4_il::fits(w.cols());
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = w;
            false
        }
    }

    fn matvec(
        &self,
        w: &WeightMatrix<'_>,
        x: &Activation<'_>,
        rows: Range<usize>,
        out: &mut [f32],
    ) {
        // Validate the frozen contract once for every path (the scalar
        // backend repeats these checks on fallback).
        assert_eq!(out.len(), rows.len());
        assert!(rows.end <= w.rows());
        assert_eq!(x.f32.len(), w.cols());

        #[cfg(target_arch = "aarch64")]
        if self.neon() {
            match w.ty() {
                GgmlType::F32 => {
                    // SAFETY: `features.neon` is true (runtime CPU detection);
                    // validation above guarantees the matrix and buffer shapes.
                    unsafe { neon::matvec_f32(w, x.f32, rows, out) };
                    return;
                }
                GgmlType::F16 => {
                    if self.fp16() {
                        // SAFETY: `neon` and `fp16` are set; shapes validated.
                        unsafe { neon::matvec_f16_fp16(w, x.f32, rows, out) };
                    } else {
                        // SAFETY: `neon` is set; shapes validated.
                        unsafe { neon::matvec_f16_neon(w, x.f32, rows, out) };
                    }
                    return;
                }
                GgmlType::Q8_0 | GgmlType::Q4_0 => {
                    let xq = x.q8.expect("quantized matvec requires q8 activation");
                    assert_eq!(xq.len(), w.cols() / QK * Q8_0_BLOCK_BYTES);
                    if self.dotprod() {
                        if w.ty() == GgmlType::Q8_0 {
                            // SAFETY: `neon` and `dotprod` are set; block
                            // lengths were validated above and in `w`.
                            unsafe { neon::matvec_q8_0_sdot(w, xq, rows, out) };
                        } else {
                            // SAFETY: as above, Q4_0 block layout.
                            unsafe { neon::matvec_q4_0_sdot(w, xq, rows, out) };
                        }
                    } else if w.ty() == GgmlType::Q8_0 {
                        // SAFETY: `neon` is set; block lengths validated.
                        unsafe { neon::matvec_q8_0_neon(w, xq, rows, out) };
                    } else {
                        // SAFETY: `neon` is set; block lengths validated.
                        unsafe { neon::matvec_q4_0_neon(w, xq, rows, out) };
                    }
                    return;
                }
                GgmlType::Q4_1 => {
                    let xq = x.q8.expect("quantized matvec requires q8 activation");
                    assert_eq!(xq.len(), w.cols() / QK * Q8_0_BLOCK_BYTES);
                    if self.dotprod() {
                        // SAFETY: `neon` and `dotprod` are set; block lengths
                        // were validated above and in `w`.
                        unsafe { q4_1::matvec(w, xq, rows, out) };
                    } else {
                        backend_scalar::Scalar.matvec(w, x, rows, out);
                    }
                    return;
                }
                GgmlType::Q4_0x4 => {
                    if self.dotprod() {
                        let xq = x.q8.expect("quantized matvec requires q8 activation");
                        assert_eq!(xq.len(), w.cols() / QK * Q8_0_BLOCK_BYTES);
                        // SAFETY: `neon` + `dotprod` are set; `w` is a
                        // validated Q4_0x4 matrix and `xq` has `cols / 32`
                        // Q8_0 blocks.
                        unsafe { neon::matvec_q4_0x4_sdot(w, xq, rows, out) };
                        return;
                    }
                    // Without DotProd: scalar gather path (same results).
                }
                GgmlType::Q4_0r4 => {
                    let xq = x.q8.expect("quantized matvec requires q8 activation");
                    // SAFETY: `neon` is set; the kernel checks the shapes.
                    unsafe { q4_rows::matmul(w, xq, 1, rows, out) };
                    return;
                }
                GgmlType::Q8_0x4 => {
                    if self.dotprod() {
                        let xq = x.q8.expect("quantized matvec requires q8 activation");
                        assert_eq!(xq.len(), w.cols() / QK * Q8_0_BLOCK_BYTES);
                        // SAFETY: `neon` + `dotprod` are set; `w` is a
                        // validated Q8_0x4 matrix and `xq` has `cols / 32`
                        // Q8_0 blocks.
                        unsafe { neon::matvec_q8_0x4_sdot(w, xq, rows, out) };
                        return;
                    }
                    // Without DotProd: scalar gather path (same results).
                }
                GgmlType::Q4_Kx4 | GgmlType::Q6_Kx4 => {
                    if self.dotprod() {
                        let xq = x.q8_k.expect("K-quant matvec requires Q8_K activation");
                        // SAFETY: `neon` + `dotprod` are set; the kernels
                        // check the layout and the shapes.
                        unsafe {
                            if w.ty() == GgmlType::Q4_Kx4 {
                                kquant_fast::matvec_q4_kx4(w, xq, rows, out);
                            } else {
                                kquant_fast::matvec_q6_kx4(w, xq, rows, out);
                            }
                        }
                        return;
                    }
                    // Without DotProd: scalar gather path (same results).
                }
                GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K => {
                    if self.dotprod() {
                        let xq = x.q8_k.expect("K-quant matvec requires Q8_K activation");
                        assert_eq!(
                            xq.len(),
                            w.cols() / compute::QK_K * compute::Q8_K_BLOCK_BYTES
                        );
                        match w.ty() {
                            GgmlType::Q4_K => {
                                // SAFETY: `neon` + `dotprod` are set; matrix
                                // and activation shapes validated above.
                                unsafe { neon::matvec_q4_k(w, xq, rows, out) };
                            }
                            GgmlType::Q5_K => {
                                // SAFETY: as above, Q5_K block layout.
                                unsafe { neon::matvec_q5_k(w, xq, rows, out) };
                            }
                            _ => {
                                // SAFETY: as above, Q6_K block layout.
                                unsafe { neon::matvec_q6_k(w, xq, rows, out) };
                            }
                        }
                        return;
                    }
                    // Without DotProd: scalar canonical K path.
                    backend_scalar::Scalar.matvec(w, x, rows, out);
                    return;
                }
                GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::TQ1_0 => {
                    let xq = x.q8_k.expect("K-quant matvec requires Q8_K activation");
                    assert_eq!(
                        xq.len(),
                        w.cols() / compute::QK_K * compute::Q8_K_BLOCK_BYTES
                    );
                    // SAFETY: `neon` is set, `dotprod` is passed through from
                    // detection; matrix, row range and buffers are validated.
                    unsafe { low_bit_matmul(self.dotprod(), w, xq, 1, rows, out) };
                    return;
                }
            }
        }

        backend_scalar::Scalar.matvec(w, x, rows, out);
    }

    fn quantize_row_q8_0(&self, x: &[f32], out: &mut [u8]) {
        #[cfg(target_arch = "aarch64")]
        if self.neon() {
            assert_eq!(x.len() % QK, 0);
            assert_eq!(out.len(), x.len() / QK * Q8_0_BLOCK_BYTES);
            // SAFETY: `neon` is set and the lengths match the contract.
            unsafe { neon::quantize_row_q8_0(x, out) };
            return;
        }
        backend_scalar::Scalar.quantize_row_q8_0(x, out);
    }

    fn quantize_row_q8_k(&self, x: &[f32], out: &mut [u8]) {
        #[cfg(target_arch = "aarch64")]
        if self.neon() {
            assert_eq!(x.len() % compute::QK_K, 0);
            assert_eq!(
                out.len(),
                x.len() / compute::QK_K * compute::Q8_K_BLOCK_BYTES
            );
            // SAFETY: `neon` is set and lengths match the contract.
            unsafe { neon::quantize_row_q8_k(x, out) };
            return;
        }
        backend_scalar::Scalar.quantize_row_q8_k(x, out);
    }

    fn rmsnorm(&self, out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
        assert!(out.len() == x.len() && x.len() == weight.len());
        #[cfg(target_arch = "aarch64")]
        if self.neon() {
            // SAFETY: `neon` is set and lengths are validated above.
            unsafe { neon::rmsnorm(out, x, weight, eps) };
            return;
        }
        backend_scalar::Scalar.rmsnorm(out, x, weight, eps);
    }

    fn softmax(&self, x: &mut [f32]) {
        #[cfg(target_arch = "aarch64")]
        if self.neon() {
            // SAFETY: `neon` is set; the slice is borrowed mutably.
            unsafe { neon::softmax(x) };
            return;
        }
        backend_scalar::Scalar.softmax(x);
    }

    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        #[cfg(target_arch = "aarch64")]
        if self.neon() {
            // SAFETY: `neon` is set and lengths match.
            return unsafe { neon::dot(a, b) };
        }
        backend_scalar::Scalar.dot(a, b)
    }

    fn axpy(&self, a: f32, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), y.len());
        // A NEON FMA axpy was implemented and benchmarked at 0.97-1.00x the
        // scalar backend (which LLVM auto-vectorises and which is memory
        // bandwidth bound), so the optimization was removed; this path is
        // the scalar loop.
        backend_scalar::Scalar.axpy(a, x, y);
    }

    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        assert_eq!(gate.len(), up.len());
        #[cfg(target_arch = "aarch64")]
        if self.neon() {
            // SAFETY: `neon` is set and lengths match.
            unsafe { neon::silu_mul(gate, up) };
            return;
        }
        backend_scalar::Scalar.silu_mul(gate, up);
    }

    fn conv_silu(&self, data: &mut [f32], state: &mut [f32], weights: &[f32], channels: usize) {
        assert!(channels > 0, "conv_silu: channels must be > 0");
        assert!(
            !weights.is_empty() && weights.len().is_multiple_of(channels),
            "conv_silu: weights must be channels * kernel"
        );
        let kernel = weights.len() / channels;
        let prev = kernel - 1;
        assert!(
            data.len() >= channels,
            "conv_silu: data shorter than channels"
        );
        assert!(
            state.len() >= channels * prev,
            "conv_silu: state shorter than channels * (kernel - 1)"
        );
        #[cfg(target_arch = "aarch64")]
        if self.neon() && kernel == 4 {
            // SAFETY: `neon` is set; shapes were validated above.
            unsafe { neon::conv_silu(data, state, weights, channels) };
            return;
        }
        backend_scalar::Scalar.conv_silu(data, state, weights, channels);
    }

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
        crate::matmul(self, w, x, xq, xq_k, tokens, rows, out);
    }

    fn kv_scores4(
        &self,
        codec: compute::kv::KvCodec,
        q: [&[f32]; 4],
        rows: &[u8],
        scale: f32,
        out: &mut [f32],
    ) {
        assert_eq!(out.len() % 4, 0);
        let n = out.len() / 4;
        #[cfg(target_arch = "aarch64")]
        if self.neon() && codec.is_valid() && kv::four_fit(q[0].len()) {
            // SAFETY: `neon` is set and the codec is valid; the kernel checks
            // the shapes before it reads.
            unsafe { kv::scores4(codec, q, rows, scale, out) };
            return;
        }
        for (i, q) in q.into_iter().enumerate() {
            self.kv_scores(codec, q, rows, scale, &mut out[i * n..(i + 1) * n]);
        }
    }

    fn kv_accumulate4(&self, codec: compute::kv::KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
        assert_eq!((p.len() % 4, out.len() % 4), (0, 0));
        let (n, d) = (p.len() / 4, out.len() / 4);
        #[cfg(target_arch = "aarch64")]
        if self.neon() && codec.is_valid() && kv::four_fit(d) {
            // SAFETY: as in `kv_scores4`.
            unsafe { kv::accumulate4(codec, p, rows, out) };
            return;
        }
        for i in 0..4 {
            let out = &mut out[i * d..(i + 1) * d];
            self.kv_accumulate(codec, &p[i * n..(i + 1) * n], rows, out);
        }
    }

    fn kv_weights(&self, logits: &mut [f32], floor: f32) -> (f32, f32) {
        #[cfg(target_arch = "aarch64")]
        if self.neon() {
            // SAFETY: `neon` is set.
            return unsafe { neon::weights(logits, floor) };
        }
        compute::kv::weights_scalar(logits, floor)
    }

    fn kv_scores(
        &self,
        codec: compute::kv::KvCodec,
        q: &[f32],
        rows: &[u8],
        scale: f32,
        out: &mut [f32],
    ) {
        #[cfg(target_arch = "aarch64")]
        if self.neon() && codec.is_valid() {
            // SAFETY: `neon` is set and the codec is valid; the kernel checks
            // the shapes before it reads.
            unsafe { kv::scores(codec, q, rows, scale, out) };
            return;
        }
        compute::kv::scores_scalar(codec, q, rows, scale, out);
    }

    fn kv_accumulate(&self, codec: compute::kv::KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
        #[cfg(target_arch = "aarch64")]
        if self.neon() && codec.is_valid() {
            // SAFETY: as in `kv_scores`.
            unsafe { kv::accumulate(codec, p, rows, out) };
            return;
        }
        compute::kv::accumulate_scalar(codec, p, rows, out);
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
        crate::attention_head(self, q, k, v, kv_len, head_dim, scale, scores, out);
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
        crate::attention_head_batch(
            self,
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
        crate::attention_head_f16(self, q, k, v, kv_len, head_dim, scale, scores, out);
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
        crate::attention_head_f16_batch(
            self,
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
        crate::attention_head_q8(self, q, k, v, kv_len, head_dim, scale, scores, out);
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
        let s = v.len();
        assert_eq!(state.len(), s * s);
        assert_eq!(q.len(), s);
        assert_eq!(k.len(), s);
        assert!(delta.len() >= s);
        assert!(out.len() >= s);
        #[cfg(target_arch = "aarch64")]
        if self.neon() {
            let step = if self.dotprod() {
                neon::delta_net_step::<false>
            } else {
                neon::delta_net_step::<true>
            };
            // SAFETY: `neon` is set and shapes were validated above.
            unsafe { step(state, q, k, v, beta, gate, delta, out) };
            return;
        }
        compute::delta_net_step_scalar(state, q, k, v, beta, gate, delta, out);
    }
}

/// Dispatch for the `Q2_K`, `Q3_K` and `TQ1_0` kernels.
///
/// # Safety
/// Requires `neon`, and `dotprod` when `dotprod` is true; `w` has one of the
/// three types, `rows.end <= w.rows()`, `xq` holds `tokens` Q8_K rows and
/// `out.len() == tokens * rows.len()`.
#[cfg(target_arch = "aarch64")]
unsafe fn low_bit_matmul(
    dotprod: bool,
    w: &WeightMatrix<'_>,
    xq: &[u8],
    tokens: usize,
    rows: Range<usize>,
    out: &mut [f32],
) {
    // SAFETY: the caller's contract is exactly that of each kernel entry.
    unsafe {
        match w.ty() {
            GgmlType::TQ1_0 => ternary::matmul_tq1_0(dotprod, w, xq, tokens, rows, out),
            GgmlType::Q3_K => kquant_low::matmul_q3_k(dotprod, w, xq, tokens, rows, out),
            GgmlType::Q2_K => kquant_low::matmul_q2_k(dotprod, w, xq, tokens, rows, out),
            ty => unreachable!("low_bit_matmul on {ty:?}"),
        }
    }
}

// ------------------------------------------------------ additive free fns

/// Batched matvec/matmul: `out[t * rows.len() + i] = Σ_c W[rows.start+i, c] *
/// x[t * cols + c]`, token-major output. `xq` holds one Q8_0-quantized
/// activation row per token; `xq_k` holds one Q8_K-quantized activation row
/// per token for K-quant weights (both ignored for F32/F16). Results are
/// numerically identical to calling [`Backend::matvec`] once per token (for
/// Q8_0/Q4_0, K quants and F32/F16 the per-token arithmetic order is
/// preserved, so outputs are bit-identical; K quants use NEON/SDOT token
/// tiles on `neon + dotprod` and the scalar canonical path otherwise).
/// Zero-copy: weights are streamed once per token tile.
#[allow(clippy::too_many_arguments)]
pub fn matmul(
    backend: &Aarch64,
    w: &WeightMatrix<'_>,
    x: &[f32],
    xq: Option<&[u8]>,
    xq_k: Option<&[u8]>,
    tokens: usize,
    rows: Range<usize>,
    out: &mut [f32],
) {
    // Every length check uses checked arithmetic (P231-Lb-3): a wrapped
    // product could match an empty slice and let the NEON kernels below,
    // which index `t * stride` with raw pointers, run out of bounds. Once
    // these equalities hold, every `(t0 + t) * stride` offset used below is
    // smaller than a real slice length and cannot overflow.
    let len = |a: usize, b: usize| a.checked_mul(b).expect("matmul: length overflows usize");
    let row_count = rows.len();
    assert_eq!(out.len(), len(tokens, row_count));
    assert!(rows.end <= w.rows());
    assert_eq!(x.len(), len(tokens, w.cols()));
    let cols = w.cols();
    let qrow = cols / QK * Q8_0_BLOCK_BYTES;
    let qrow_k = cols / compute::QK_K * compute::Q8_K_BLOCK_BYTES;
    if w.ty().is_q8_activated() {
        let q = xq.expect("quantized matmul requires q8 activations");
        assert_eq!(q.len(), len(tokens, qrow));
    }
    if w.ty().is_q8_k_activated() {
        let q = xq_k.expect("K-quant matmul requires Q8_K activations");
        assert_eq!(q.len(), len(tokens, qrow_k));
    }
    if tokens == 0 || row_count == 0 {
        return;
    }
    if tokens == 1 {
        let act = Activation {
            f32: x,
            q8: xq,
            q8_k: xq_k,
        };
        backend.matvec(w, &act, rows, out);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if backend.neon() {
        match w.ty() {
            GgmlType::F32 => {
                // SAFETY: `neon` is set and shapes are validated above.
                unsafe { neon::matmul_f32(w, x, tokens, rows, out) };
                return;
            }
            GgmlType::F16 => {
                if backend.fp16() {
                    // SAFETY: `neon` + `fp16` are set; shapes validated.
                    unsafe { neon::matmul_f16_fp16(w, x, tokens, rows, out) };
                } else {
                    // SAFETY: `neon` is set; shapes validated.
                    unsafe { neon::matmul_f16_neon(w, x, tokens, rows, out) };
                }
                return;
            }
            GgmlType::Q8_0 | GgmlType::Q4_0 => {
                let q = xq.expect("quantized matmul requires q8 activations");
                if backend.dotprod() {
                    if w.ty() == GgmlType::Q8_0 {
                        // SAFETY: `neon` + `dotprod` are set; shapes validated.
                        unsafe { neon::matmul_q8_0_sdot(w, q, tokens, rows, out) };
                    } else {
                        // SAFETY: `neon` + `dotprod` are set; shapes validated.
                        unsafe { neon::matmul_q4_0_sdot(w, q, tokens, rows, out) };
                    }
                } else if w.ty() == GgmlType::Q8_0 {
                    // SAFETY: `neon` is set; shapes validated.
                    unsafe { neon::matmul_q8_0_neon(w, q, tokens, rows, out) };
                } else {
                    // SAFETY: `neon` is set; shapes validated.
                    unsafe { neon::matmul_q4_0_neon(w, q, tokens, rows, out) };
                }
                return;
            }
            GgmlType::Q4_1 if backend.dotprod() => {
                let q = xq.expect("quantized matmul requires q8 activations");
                for t in 0..tokens {
                    let to = &mut out[t * row_count..(t + 1) * row_count];
                    // SAFETY: `neon` + `dotprod` are set; shapes validated.
                    unsafe { q4_1::matvec(w, &q[t * qrow..(t + 1) * qrow], rows.clone(), to) };
                }
                return;
            }
            // The scalar reference, below.
            GgmlType::Q4_1 => {}
            GgmlType::Q4_0x4 if backend.dotprod() => {
                let q = xq.expect("quantized matmul requires q8 activations");
                // SAFETY: `neon` + `dotprod` are set; shapes validated above.
                unsafe {
                    if x4_interleaved() && x4_il::fits(w.cols()) {
                        x4_il::matmul_q4_0x4(w, q, tokens, rows, out);
                    } else {
                        neon::matmul_q4_0x4_sdot(w, q, tokens, rows, out);
                    }
                };
                return;
            }
            GgmlType::Q4_0x4 => {}
            GgmlType::Q4_0r4 => {
                let q = xq.expect("quantized matmul requires q8 activations");
                // SAFETY: `neon` is set; the kernel checks the shapes.
                unsafe { q4_rows::matmul(w, q, tokens, rows, out) };
                return;
            }
            GgmlType::Q8_0x4 if backend.dotprod() => {
                let q = xq.expect("quantized matmul requires q8 activations");
                // SAFETY: `neon` + `dotprod` are set; shapes validated above.
                unsafe {
                    if x4_interleaved() && x4_il::fits(w.cols()) {
                        x4_il::matmul_q8_0x4(w, q, tokens, rows, out);
                    } else {
                        neon::matmul_q8_0x4_sdot(w, q, tokens, rows, out);
                    }
                };
                return;
            }
            GgmlType::Q8_0x4 => {}
            GgmlType::Q4_Kx4 | GgmlType::Q6_Kx4 if backend.dotprod() => {
                let q = xq_k.expect("K-quant matmul requires Q8_K activations");
                // SAFETY: `neon` + `dotprod` are set; the kernels check the
                // layout and the shapes.
                unsafe {
                    if w.ty() == GgmlType::Q4_Kx4 {
                        kquant_fast::matmul_q4_kx4(w, q, tokens, rows, out);
                    } else {
                        kquant_fast::matmul_q6_kx4(w, q, tokens, rows, out);
                    }
                }
                return;
            }
            GgmlType::Q4_Kx4 | GgmlType::Q6_Kx4 => {}
            GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K => {
                if backend.dotprod() {
                    let q = xq_k.expect("K-quant matmul requires Q8_K activations");
                    match w.ty() {
                        GgmlType::Q4_K if fast_kquant() => {
                            // SAFETY: `neon` + `dotprod` are set; matrix and
                            // activation shapes validated above.
                            unsafe { kquant_fast::matmul_q4_k(w, q, tokens, rows, out) };
                        }
                        GgmlType::Q6_K if fast_kquant() => {
                            // SAFETY: as above, Q6_K block layout.
                            unsafe { kquant_fast::matmul_q6_k(w, q, tokens, rows, out) };
                        }
                        GgmlType::Q4_K => {
                            // SAFETY: `neon` + `dotprod` are set; matrix and
                            // activation shapes validated above.
                            unsafe { neon::matmul_q4_k(w, q, tokens, rows, out) };
                        }
                        GgmlType::Q5_K => {
                            // SAFETY: as above, Q5_K block layout.
                            unsafe { neon::matmul_q5_k(w, q, tokens, rows, out) };
                        }
                        _ => {
                            // SAFETY: as above, Q6_K block layout.
                            unsafe { neon::matmul_q6_k(w, q, tokens, rows, out) };
                        }
                    }
                    return;
                }
                // Without DotProd: scalar canonical K path.
                backend_scalar::matmul(w, x, xq, xq_k, tokens, rows, out);
                return;
            }
            GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::TQ1_0 => {
                let q = xq_k.expect("K-quant matmul requires Q8_K activations");
                // SAFETY: `neon` is set, `dotprod` is passed through from
                // detection; matrix, row range and buffers are validated.
                unsafe { low_bit_matmul(backend.dotprod(), w, q, tokens, rows, out) };
                return;
            }
        }
    }
    backend_scalar::matmul(w, x, xq, xq_k, tokens, rows, out);
}

/// One-head attention over contiguous per-head `k`/`v` blocks (`kv_len *
/// head_dim` elements each). Writes `scores[..kv_len]` scratch and overwrites
/// `out` (length `head_dim`) with the weighted sum of V rows. QK dot and
/// softmax follow the scalar reference order, but V accumulation uses NEON
/// FMA instead of the reference mul+add; outputs are tolerance-equal
/// (`|diff| <= 1e-5 * max(1, |ref|) + 1e-6`), not bit-identical.
#[allow(clippy::too_many_arguments)]
pub fn attention_head(
    backend: &Aarch64,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    assert_eq!(q.len(), head_dim);
    assert_eq!(k.len(), kv_len * head_dim);
    assert_eq!(v.len(), kv_len * head_dim);
    assert!(scores.len() >= kv_len);
    assert_eq!(out.len(), head_dim);
    #[cfg(not(target_arch = "aarch64"))]
    let _ = backend;
    #[cfg(target_arch = "aarch64")]
    if backend.neon() {
        // SAFETY: `neon` is set and shapes are validated above.
        unsafe {
            neon::attention_head(q, k, v, kv_len, head_dim, scale, scores, out);
        }
        return;
    }
    backend_scalar::attention_head(q, k, v, kv_len, head_dim, scale, scores, out);
}

/// Multi-token F32-KV variant of [`attention_head`] for up to eight tokens of
/// one head. Token `i` reads the `kv_lens[i]`-row prefix of the shared `k`/`v`
/// blocks (`max(kv_lens) * head_dim` elements each), its query row starts at
/// `q[i * q_stride]`, its scores are written at `scores[i * scores_stride]`
/// and its output at `out[i * out_stride]`. Every token's result is
/// bit-identical to calling [`attention_head`] on its own prefix; on NEON
/// the shared prefix rows are loaded once for all tokens, while tails are
/// per token.
#[allow(clippy::too_many_arguments)]
pub fn attention_head_batch(
    backend: &Aarch64,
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
    assert_eq!(kv_lens.len(), n);
    assert!(n <= 8);
    // Checked: a wrapped length would let the unsafe kernel read or write
    // outside the slices in release builds.
    let need = |stride: usize, last: usize| {
        n.saturating_sub(1)
            .checked_mul(stride)
            .and_then(|x| x.checked_add(last))
            .expect("attention_head_batch: length overflow")
    };
    let max_kv = kv_lens.iter().copied().max().unwrap_or(0);
    let kv_len = max_kv
        .checked_mul(head_dim)
        .expect("attention_head_batch: length overflow");
    assert!(q.len() >= need(q_stride, head_dim));
    assert_eq!(k.len(), kv_len);
    assert_eq!(v.len(), kv_len);
    assert!(scores.len() >= need(scores_stride, max_kv));
    assert!(out.len() >= need(out_stride, head_dim));
    if n == 0 {
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = backend;
    #[cfg(target_arch = "aarch64")]
    if backend.neon() && n > 1 {
        // SAFETY: `neon` is set and the shapes were validated above.
        unsafe {
            neon::attention_head_batch(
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
        return;
    }
    for (i, &kv_len) in kv_lens.iter().enumerate() {
        let q_off = i * q_stride;
        let s_off = i * scores_stride;
        let o_off = i * out_stride;
        attention_head(
            backend,
            &q[q_off..q_off + head_dim],
            &k[..kv_len * head_dim],
            &v[..kv_len * head_dim],
            kv_len,
            head_dim,
            scale,
            &mut scores[s_off..s_off + kv_len],
            &mut out[o_off..o_off + head_dim],
        );
    }
}

/// F16-KV variant of [`attention_head`]: `k`/`v` are IEEE half (`u16`) rows.
/// On AArch64 with NEON + FEAT_FP16 the rows are widened with `FCVTL` and
/// accumulated with NEON FMA; otherwise the scalar reference runs. The
/// vectorised path is tolerance-equal to `backend_scalar::attention_head_f16`
/// (same contracts as `attention_head`), not bit-identical.
#[allow(clippy::too_many_arguments)]
pub fn attention_head_f16(
    backend: &Aarch64,
    q: &[f32],
    k: &[u16],
    v: &[u16],
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    assert_eq!(q.len(), head_dim);
    let elements = kv_len
        .checked_mul(head_dim)
        .expect("attention_head_f16: length overflow");
    assert_eq!(k.len(), elements);
    assert_eq!(v.len(), elements);
    assert!(scores.len() >= kv_len);
    assert_eq!(out.len(), head_dim);
    #[cfg(not(target_arch = "aarch64"))]
    let _ = backend;
    #[cfg(target_arch = "aarch64")]
    if backend.neon() && kv_len > 0 {
        // SAFETY: `neon` is set and shapes are validated above.
        unsafe {
            if gemm_attention() && neon::gemm_takes(head_dim) {
                neon::attention_f16_gemm_one(q, k, v, kv_len, head_dim, scale, scores, out);
                return;
            }
            neon::attention_f16_exact(1, q, 0, k, v, &[kv_len], head_dim, scale, scores, 0, out, 0);
        }
        return;
    }
    backend_scalar::attention_head_f16(q, k, v, kv_len, head_dim, scale, scores, out);
}

/// F16-KV variant of [`attention_head_batch`]: each token's result is
/// bit-identical to [`attention_head_f16`] on its own prefix, with either
/// setting of [`set_gemm_attention`].
#[allow(clippy::too_many_arguments)]
pub fn attention_head_f16_batch(
    backend: &Aarch64,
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
    assert_eq!(kv_lens.len(), n);
    assert!(n <= 8);
    let need = |stride: usize, last: usize| {
        n.saturating_sub(1)
            .checked_mul(stride)
            .and_then(|x| x.checked_add(last))
            .expect("attention_head_f16_batch: length overflow")
    };
    let max_kv = kv_lens.iter().copied().max().unwrap_or(0);
    let kv_len = max_kv
        .checked_mul(head_dim)
        .expect("attention_head_f16_batch: length overflow");
    assert!(q.len() >= need(q_stride, head_dim));
    assert_eq!(k.len(), kv_len);
    assert_eq!(v.len(), kv_len);
    assert!(scores.len() >= need(scores_stride, max_kv));
    assert!(out.len() >= need(out_stride, head_dim));
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if backend.neon() {
        // SAFETY: `neon` is set and shapes are validated above.
        unsafe {
            neon::attention_head_f16_batch(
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
        return;
    }
    for (i, &kv_len) in kv_lens.iter().enumerate() {
        let (q_off, s_off, o_off) = (i * q_stride, i * scores_stride, i * out_stride);
        attention_head_f16(
            backend,
            &q[q_off..q_off + head_dim],
            &k[..kv_len * head_dim],
            &v[..kv_len * head_dim],
            kv_len,
            head_dim,
            scale,
            &mut scores[s_off..s_off + kv_len],
            &mut out[o_off..o_off + head_dim],
        );
    }
}

/// Q8_0-KV variant of [`attention_head`]: `k`/`v` are GGML `Q8_0` rows
/// (`head_dim / 32` blocks per row). On AArch64 with NEON the i8 quantized
/// values are widened to f32 and accumulated with NEON FMA; otherwise the
/// scalar reference runs. The vectorised path is tolerance-equal to
/// `backend_scalar::attention_head_q8`, not bit-identical.
#[allow(clippy::too_many_arguments)]
pub fn attention_head_q8(
    backend: &Aarch64,
    q: &[f32],
    k: &[u8],
    v: &[u8],
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    assert_eq!(q.len(), head_dim);
    assert!(head_dim.is_multiple_of(QK));
    let row_bytes = head_dim / QK * compute::Q8_0_BLOCK_BYTES;
    assert_eq!(k.len(), kv_len * row_bytes);
    assert_eq!(v.len(), kv_len * row_bytes);
    assert!(scores.len() >= kv_len);
    assert_eq!(out.len(), head_dim);
    #[cfg(not(target_arch = "aarch64"))]
    let _ = backend;
    #[cfg(target_arch = "aarch64")]
    if backend.neon() {
        // SAFETY: `neon` is set and shapes are validated above.
        unsafe {
            neon::attention_head_q8(q, k, v, kv_len, head_dim, scale, scores, out);
        }
        return;
    }
    backend_scalar::attention_head_q8(q, k, v, kv_len, head_dim, scale, scores, out);
}
