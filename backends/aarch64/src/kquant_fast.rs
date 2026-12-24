//! Q4_K / Q6_K x Q8_K GEMM with fewer vector multiplies.
//!
//! On Cortex-A77 SDOT issues twice a cycle on either vector pipe, but a
//! 128-bit integer MLA issues once every two cycles on one pipe (Arm
//! Cortex-A77 Software Optimization Guide r1p1, tables 3.14/3.15). The older
//! kernels in `neon.rs` spent about as long on the multiplies after the dot
//! products as on the dot products. Here:
//!
//! * the Q4_K min/bsum term uses 16-bit `SMLAL` (as llama.cpp's 8x4 kernel
//!   does), which issues once a cycle;
//! * Q6_K weights are unpacked as signed `q - 32`, so the bsum correction
//!   disappears.
//!
//! Every integer sum is exact and the f32 operations are the scalar
//! reference's, in its order, so results are bit-identical.
//!
//! Four weight rows are unpacked once per block into a buffer in which each
//! 16-byte vector holds four columns of each of the four rows; up to
//! [`TILE`] tokens reuse it. Row tails below four use the one-row kernels of `neon`.

use crate::neon::{
    dot_row_q4_k_sdot, dot_row_q6_k_sdot, ld_u32, ld_u8x16, load_f32_le, load_scales4, sdot_lane,
    st_f32x4, st_s8x16, unpack_q4_k_block4, unpack_q6k_group,
};
use compute::{WeightMatrix, Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_K_BLOCK_BYTES, QK_K};
use core::arch::aarch64::*;
use core::ops::Range;

/// Most tokens that share one unpacking of four rows.
const TILE: usize = 64;

/// Unpacked weights of one block of four rows.
#[repr(C, align(64))]
struct Buf([u8; 1024]);

/// Per-block constants of four Q4_K rows; lane = row.
struct Q4Block {
    /// Sub-block scales.
    sc: [int32x4_t; 8],
    /// Sub-block mins.
    mn: [int16x4_t; 8],
    d: float32x4_t,
    dmin: float32x4_t,
}

/// Per-block constants of four Q6_K rows; lane = row.
struct Q6Block {
    sc: [int32x4_t; 16],
    d: float32x4_t,
}

/// Decodes the packed 6-bit scales and mins of four rows at once; `w[k]` holds
/// each row's k-th word of its 12 scale bytes.
#[inline]
#[target_feature(enable = "neon")]
fn decode_q4_scales(w: [uint32x4_t; 3]) -> ([int32x4_t; 8], [int16x4_t; 8]) {
    let m6 = vdupq_n_u32(0x3f3f_3f3f);
    let m4 = vdupq_n_u32(0x0f0f_0f0f);
    let m2 = vdupq_n_u32(0x0303_0303);
    let byte = vdupq_n_u32(0xff);
    let sc_lo = vandq_u32(w[0], m6);
    let mn_lo = vandq_u32(w[1], m6);
    let sc_hi = vorrq_u32(
        vandq_u32(w[2], m4),
        vshlq_n_u32::<4>(vandq_u32(vshrq_n_u32::<6>(w[0]), m2)),
    );
    let mn_hi = vorrq_u32(
        vandq_u32(vshrq_n_u32::<4>(w[2]), m4),
        vshlq_n_u32::<4>(vandq_u32(vshrq_n_u32::<6>(w[1]), m2)),
    );
    let split = |v: uint32x4_t| {
        [
            vreinterpretq_s32_u32(vandq_u32(v, byte)),
            vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32::<8>(v), byte)),
            vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32::<16>(v), byte)),
            vreinterpretq_s32_u32(vshrq_n_u32::<24>(v)),
        ]
    };
    let (a, b) = (split(sc_lo), split(sc_hi));
    let (c, d) = (split(mn_lo), split(mn_hi));
    let sc = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];
    let mn = [c[0], c[1], c[2], c[3], d[0], d[1], d[2], d[3]].map(|v| vmovn_s32(v));
    (sc, mn)
}

/// Where the kernel gets four Q4_K rows from.
trait Q4Rows {
    /// Unpacks block `b` into `buf` and returns its constants.
    ///
    /// # Safety
    /// Requires `neon`; block `b` must be inside all four rows.
    unsafe fn block(&self, b: usize, buf: &mut Buf) -> Q4Block;
}

/// Where the kernel gets four Q6_K rows from.
trait Q6Rows {
    /// # Safety
    /// As [`Q4Rows::block`].
    unsafe fn block(&self, b: usize, buf: &mut Buf) -> Q6Block;
}

/// Four rows in the GGUF layout.
struct Plain([*const u8; 4]);

impl Q4Rows for Plain {
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn block(&self, b: usize, buf: &mut Buf) -> Q4Block {
        let wb = b * Q4_K_BLOCK_BYTES;
        let rp = self.0;
        // SAFETY: the caller's block: d, dmin and 12 scale bytes at its start.
        unsafe {
            let mut words = [[0u32; 4]; 3];
            for (k, word) in words.iter_mut().enumerate() {
                for (r, v) in word.iter_mut().enumerate() {
                    *v = ld_u32(rp[r].add(wb + 4 + 4 * k));
                }
            }
            let (sc, mn) = decode_q4_scales(words.map(|w| vld1q_u32(w.as_ptr())));
            unpack_q4_k_block4(rp, wb, buf.0.as_mut_ptr());
            Q4Block {
                sc,
                mn,
                d: load_scales4(rp[0].add(wb), rp[1].add(wb), rp[2].add(wb), rp[3].add(wb)),
                dmin: load_scales4(
                    rp[0].add(wb + 2),
                    rp[1].add(wb + 2),
                    rp[2].add(wb + 2),
                    rp[3].add(wb + 2),
                ),
            }
        }
    }
}

impl Q6Rows for Plain {
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn block(&self, b: usize, buf: &mut Buf) -> Q6Block {
        let wb = b * Q6_K_BLOCK_BYTES;
        let rp = self.0;
        let dst = buf.0.as_mut_ptr().cast::<i8>();
        // SAFETY: every offset is inside the 210-byte block of each row (the
        // caller's), and every store inside the 1024-byte buffer.
        unsafe {
            for half in 0..2 {
                for lh in 0..2 {
                    let a = wb + half * 64 + lh * 16;
                    let h = wb + 128 + half * 32 + lh * 16;
                    let load4 = |o: usize| {
                        transpose4(
                            ld_u8x16(rp[0].add(o)),
                            ld_u8x16(rp[1].add(o)),
                            ld_u8x16(rp[2].add(o)),
                            ld_u8x16(rp[3].add(o)),
                        )
                    };
                    let (ta, tb, th) = (load4(a), load4(a + 32), load4(h));
                    for w in 0..4 {
                        let (q0, q1, q2, q3) = unpack_q6k_group(ta[w], tb[w], th[w]);
                        let base = half * 512 + lh * 64 + w * 16;
                        st_s8x16(dst.add(base), q0);
                        st_s8x16(dst.add(base + 128), q1);
                        st_s8x16(dst.add(base + 256), q2);
                        st_s8x16(dst.add(base + 384), q3);
                    }
                }
            }
            let mut scales = [0u8; 64];
            for r in 0..4 {
                for c in 0..16 {
                    scales[4 * c + r] = *rp[r].add(wb + 192 + c);
                }
            }
            Q6Block {
                sc: widen_q6_scales(scales.as_ptr()),
                d: load_scales4(
                    rp[0].add(wb + 208),
                    rp[1].add(wb + 208),
                    rp[2].add(wb + 208),
                    rp[3].add(wb + 208),
                ),
            }
        }
    }
}

/// 4x4 transpose of 32-bit words: output `w` is word `w` of the four inputs.
#[inline]
#[target_feature(enable = "neon")]
fn transpose4(a: uint8x16_t, b: uint8x16_t, c: uint8x16_t, d: uint8x16_t) -> [uint8x16_t; 4] {
    let (a, b) = (vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b));
    let (c, d) = (vreinterpretq_u32_u8(c), vreinterpretq_u32_u8(d));
    let t0 = vreinterpretq_u64_u32(vzip1q_u32(a, b));
    let t1 = vreinterpretq_u64_u32(vzip1q_u32(c, d));
    let t2 = vreinterpretq_u64_u32(vzip2q_u32(a, b));
    let t3 = vreinterpretq_u64_u32(vzip2q_u32(c, d));
    [
        vreinterpretq_u8_u64(vtrn1q_u64(t0, t1)),
        vreinterpretq_u8_u64(vtrn2q_u64(t0, t1)),
        vreinterpretq_u8_u64(vtrn1q_u64(t2, t3)),
        vreinterpretq_u8_u64(vtrn2q_u64(t2, t3)),
    ]
}

/// Sixteen scale vectors from 64 bytes ordered `[scale][row]`.
///
/// # Safety
/// Requires `neon`; `p` must be valid for 64 readable bytes.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn widen_q6_scales(p: *const u8) -> [int32x4_t; 16] {
    let mut sc = [vdupq_n_s32(0); 16];
    for (i, four) in sc.chunks_exact_mut(4).enumerate() {
        // SAFETY: i < 4, so the 16 bytes are inside the caller's 64.
        let v = vreinterpretq_s8_u8(unsafe { ld_u8x16(p.add(16 * i)) });
        let (lo, hi) = (vmovl_s8(vget_low_s8(v)), vmovl_high_s8(v));
        four[0] = vmovl_s16(vget_low_s16(lo));
        four[1] = vmovl_high_s16(lo);
        four[2] = vmovl_s16(vget_low_s16(hi));
        four[3] = vmovl_high_s16(hi);
    }
    sc
}

/// Four by-element SDOTs: 16 columns of four rows against one token.
///
/// # Safety
/// Requires `neon` + `dotprod`; operands are register values.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot16(acc: int32x4_t, w: [int8x16_t; 4], x: int8x16_t) -> int32x4_t {
    // SAFETY: register-only SDOTs.
    unsafe {
        let v = sdot_lane::<0>(acc, w[0], x);
        let v = sdot_lane::<1>(v, w[1], x);
        let v = sdot_lane::<2>(v, w[2], x);
        sdot_lane::<3>(v, w[3], x)
    }
}

/// # Safety
/// Requires `neon`; `p` must be valid for 64 readable bytes.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn weights16(p: *const u8) -> [int8x16_t; 4] {
    // SAFETY: the caller's 64 bytes.
    unsafe {
        [
            vreinterpretq_s8_u8(ld_u8x16(p)),
            vreinterpretq_s8_u8(ld_u8x16(p.add(16))),
            vreinterpretq_s8_u8(ld_u8x16(p.add(32))),
            vreinterpretq_s8_u8(ld_u8x16(p.add(48))),
        ]
    }
}

/// One Q4_K block of four rows against `N` tokens, added into `acc`.
///
/// # Safety
/// Requires `neon` + `dotprod`; `xp + t * qrow` must be a complete Q8_K block
/// for every `t < N`, and `acc` valid for `N` vectors.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q4_tokens<const N: usize>(
    k: &Q4Block,
    buf: &Buf,
    xp: *const u8,
    qrow: usize,
    acc: *mut float32x4_t,
) {
    let wp = buf.0.as_ptr();
    // SAFETY: the buffer holds 8 sub-blocks of 128 bytes; activation offsets
    // are inside the caller's 292-byte blocks.
    unsafe {
        let mut qsum = [vdupq_n_s32(0); N];
        for s in 0..8 {
            let w0 = weights16(wp.add(s * 128));
            let w1 = weights16(wp.add(s * 128 + 64));
            for t in 0..N {
                let x = xp.add(t * qrow + 4 + s * 32);
                let x0 = vreinterpretq_s8_u8(ld_u8x16(x));
                let x1 = vreinterpretq_s8_u8(ld_u8x16(x.add(16)));
                let v = dot16(dot16(vdupq_n_s32(0), w0, x0), w1, x1);
                qsum[t] = vmlaq_s32(qsum[t], v, k.sc[s]);
            }
        }
        for t in 0..N {
            let xb = xp.add(t * qrow);
            // Sums of 32 activations: at most 32 * 128 in magnitude.
            let bs = vpaddq_s16(
                vreinterpretq_s16_u8(ld_u8x16(xb.add(260))),
                vreinterpretq_s16_u8(ld_u8x16(xb.add(276))),
            );
            let m = &k.mn;
            let bias = vmull_laneq_s16::<0>(m[0], bs);
            let bias = vmlal_laneq_s16::<1>(bias, m[1], bs);
            let bias = vmlal_laneq_s16::<2>(bias, m[2], bs);
            let bias = vmlal_laneq_s16::<3>(bias, m[3], bs);
            let bias = vmlal_laneq_s16::<4>(bias, m[4], bs);
            let bias = vmlal_laneq_s16::<5>(bias, m[5], bs);
            let bias = vmlal_laneq_s16::<6>(bias, m[6], bs);
            let bias = vmlal_laneq_s16::<7>(bias, m[7], bs);
            let yd = load_f32_le(xb);
            let wd = vmulq_n_f32(k.d, yd);
            let wmin = vmulq_n_f32(k.dmin, yd);
            let a = vaddq_f32(*acc.add(t), vmulq_f32(wd, vcvtq_f32_s32(qsum[t])));
            *acc.add(t) = vsubq_f32(a, vmulq_f32(wmin, vcvtq_f32_s32(bias)));
        }
    }
}

/// One Q6_K block of four rows against `N` tokens, added into `acc`.
///
/// # Safety
/// As [`q4_tokens`].
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q6_tokens<const N: usize>(
    k: &Q6Block,
    buf: &Buf,
    xp: *const u8,
    qrow: usize,
    acc: *mut float32x4_t,
) {
    let wp = buf.0.as_ptr();
    // SAFETY: as `q4_tokens`, with 16 groups of 64 bytes.
    unsafe {
        let mut qsum = [vdupq_n_s32(0); N];
        for c in 0..16 {
            let w = weights16(wp.add(c * 64));
            for t in 0..N {
                let x = vreinterpretq_s8_u8(ld_u8x16(xp.add(t * qrow + 4 + c * 16)));
                qsum[t] = vmlaq_s32(qsum[t], dot16(vdupq_n_s32(0), w, x), k.sc[c]);
            }
        }
        for t in 0..N {
            let wd = vmulq_n_f32(k.d, load_f32_le(xp.add(t * qrow)));
            *acc.add(t) = vaddq_f32(*acc.add(t), vmulq_f32(wd, vcvtq_f32_s32(qsum[t])));
        }
    }
}

/// A block kernel for a fixed number of tokens.
type Kernel<B> = unsafe fn(&B, &Buf, *const u8, usize, *mut float32x4_t);

/// All blocks of four rows against `tokens <= TILE` tokens, storing the four
/// results of token `t` at `out + t * stride`.
///
/// # Safety
/// Requires `neon` + `dotprod`; `rows` has `nb` blocks, `xp` holds `tokens`
/// activation rows of `nb` blocks, and every `out + t * stride` is valid for
/// four f32.
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn tile<B>(
    nb: usize,
    xp: *const u8,
    tokens: usize,
    out: *mut f32,
    stride: usize,
    buf: &mut Buf,
    mut block: impl FnMut(usize, &mut Buf) -> B,
    four: Kernel<B>,
    rest: [Kernel<B>; 3],
) {
    let qrow = nb * Q8_K_BLOCK_BYTES;
    let mut acc = [vdupq_n_f32(0.0); TILE];
    let acc = &mut acc[..tokens];
    for b in 0..nb {
        let k = block(b, buf);
        let mut t = 0;
        // SAFETY: tokens t.. are inside `acc` and `xp`, block `b` inside each
        // activation row (the caller's).
        unsafe {
            let x = xp.add(b * Q8_K_BLOCK_BYTES);
            while t + 4 <= tokens {
                four(&k, buf, x.add(t * qrow), qrow, acc.as_mut_ptr().add(t));
                t += 4;
            }
            if t < tokens {
                rest[tokens - t - 1](&k, buf, x.add(t * qrow), qrow, acc.as_mut_ptr().add(t));
            }
        }
    }
    for (t, &v) in acc.iter().enumerate() {
        // SAFETY: the caller's four values of token t.
        unsafe { st_f32x4(out.add(t * stride), v) };
    }
}

/// Q4_K x Q8_K GEMM over plain (GGUF) rows.
///
/// # Safety
/// Requires `neon` + `dotprod`; `w` validated Q4_K, `rows.end <= w.rows()`,
/// `xq.len() == tokens * cols / 256 * 292`, `out.len() == tokens * rows.len()`.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn matmul_q4_k(
    w: &WeightMatrix<'_>,
    xq: &[u8],
    tokens: usize,
    rows: Range<usize>,
    out: &mut [f32],
) {
    let nb = w.cols() / QK_K;
    let qrow = nb * Q8_K_BLOCK_BYTES;
    let n = rows.len();
    let mut buf = Buf([0; 1024]);
    for t0 in (0..tokens).step_by(TILE) {
        let count = TILE.min(tokens - t0);
        let mut i = 0;
        while i + 4 <= n {
            let src = Plain(core::array::from_fn(|r| w.row(rows.start + i + r).as_ptr()));
            // SAFETY: four rows of `nb` blocks; `count` tokens from `t0` are
            // inside `xq` and `out`.
            unsafe {
                tile(
                    nb,
                    xq.as_ptr().add(t0 * qrow),
                    count,
                    out.as_mut_ptr().add(t0 * n + i),
                    n,
                    &mut buf,
                    |b, buf| Q4Rows::block(&src, b, buf),
                    q4_tokens::<4>,
                    [q4_tokens::<1>, q4_tokens::<2>, q4_tokens::<3>],
                );
            }
            i += 4;
        }
        for i in i..n {
            let row = w.row(rows.start + i);
            for t in t0..t0 + count {
                // SAFETY: a whole row of `nb` blocks against token `t` < tokens.
                out[t * n + i] =
                    unsafe { dot_row_q4_k_sdot(row.as_ptr(), xq.as_ptr().add(t * qrow), nb) };
            }
        }
    }
}

/// Q6_K x Q8_K GEMM over plain (GGUF) rows.
///
/// # Safety
/// As [`matmul_q4_k`], for Q6_K.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn matmul_q6_k(
    w: &WeightMatrix<'_>,
    xq: &[u8],
    tokens: usize,
    rows: Range<usize>,
    out: &mut [f32],
) {
    let nb = w.cols() / QK_K;
    let qrow = nb * Q8_K_BLOCK_BYTES;
    let n = rows.len();
    let mut buf = Buf([0; 1024]);
    for t0 in (0..tokens).step_by(TILE) {
        let count = TILE.min(tokens - t0);
        let mut i = 0;
        while i + 4 <= n {
            let src = Plain(core::array::from_fn(|r| w.row(rows.start + i + r).as_ptr()));
            // SAFETY: as in `matmul_q4_k`.
            unsafe {
                tile(
                    nb,
                    xq.as_ptr().add(t0 * qrow),
                    count,
                    out.as_mut_ptr().add(t0 * n + i),
                    n,
                    &mut buf,
                    |b, buf| Q6Rows::block(&src, b, buf),
                    q6_tokens::<4>,
                    [q6_tokens::<1>, q6_tokens::<2>, q6_tokens::<3>],
                );
            }
            i += 4;
        }
        for i in i..n {
            let row = w.row(rows.start + i);
            for t in t0..t0 + count {
                // SAFETY: a whole row of `nb` blocks against token `t` < tokens.
                out[t * n + i] =
                    unsafe { dot_row_q6_k_sdot(row.as_ptr(), xq.as_ptr().add(t * qrow), nb) };
            }
        }
    }
}

// ------------------------------------------- interleaved rows (Q4_Kx4, Q6_Kx4)
//
// The group block layouts are described in `compute`. Their 16-byte vectors
// already hold four rows' next four columns, so nothing is transposed.

const Q4X4_BYTES: usize = 4 * Q4_K_BLOCK_BYTES;
const Q6X4_BYTES: usize = 4 * Q6_K_BLOCK_BYTES;

/// A `Q4_Kx4` row group.
struct Q4x4(*const u8);

/// A `Q6_Kx4` row group.
struct Q6x4(*const u8);

/// Scales and mins of block `p` of a `Q4_Kx4` group (no weights).
///
/// # Safety
/// Requires `neon`; `p` must be a whole group block.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn q4x4_consts(p: *const u8) -> Q4Block {
    // SAFETY: bytes 0..64 of the caller's block.
    unsafe {
        let words = [16, 32, 48].map(|o| vreinterpretq_u32_u8(ld_u8x16(p.add(o))));
        let (sc, mn) = decode_q4_scales(words);
        Q4Block {
            sc,
            mn,
            d: load_scales4(p, p.add(2), p.add(4), p.add(6)),
            dmin: load_scales4(p.add(8), p.add(10), p.add(12), p.add(14)),
        }
    }
}

impl Q4Rows for Q4x4 {
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn block(&self, b: usize, buf: &mut Buf) -> Q4Block {
        let dst = buf.0.as_mut_ptr().cast::<i8>();
        let m4 = vdupq_n_u8(0x0f);
        // SAFETY: the caller's block `b`: 512 packed bytes from offset 64,
        // unpacked into the 1024-byte buffer.
        unsafe {
            let p = self.0.add(b * Q4X4_BYTES);
            for c in 0..4 {
                for k in 0..8 {
                    let v = ld_u8x16(p.add(64 + 16 * (8 * c + k)));
                    let at = 256 * c + 16 * k;
                    st_s8x16(dst.add(at), vreinterpretq_s8_u8(vandq_u8(v, m4)));
                    st_s8x16(dst.add(at + 128), vreinterpretq_s8_u8(vshrq_n_u8::<4>(v)));
                }
            }
            q4x4_consts(p)
        }
    }
}

/// The four 6-bit weight vectors (values 0..64) of one 48-byte group: the
/// low bits of the three bytes, and their three pairs of top bits together.
///
/// # Safety
/// Requires `neon`; `p` must be valid for 48 readable bytes.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn unpack_q6x4(p: *const u8) -> [uint8x16_t; 4] {
    // SAFETY: the caller's 48 bytes.
    let (a, b, c) = unsafe { (ld_u8x16(p), ld_u8x16(p.add(16)), ld_u8x16(p.add(32))) };
    let m6 = vdupq_n_u8(63);
    // Bits 4-7 of `high` are c's and b's top pairs.
    let high = vshrq_n_u8::<2>(vsriq_n_u8::<2>(c, b));
    let last = vbslq_u8(vdupq_n_u8(3), vshrq_n_u8::<6>(a), high);
    [vandq_u8(a, m6), vandq_u8(b, m6), vandq_u8(c, m6), last]
}

impl Q6Rows for Q6x4 {
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn block(&self, b: usize, buf: &mut Buf) -> Q6Block {
        let dst = buf.0.as_mut_ptr().cast::<i8>();
        let bias = vdupq_n_s8(32);
        // SAFETY: the caller's block `b`: 16 groups of 48 bytes from offset
        // 72, unpacked into the 1024-byte buffer.
        unsafe {
            let p = self.0.add(b * Q6X4_BYTES);
            for c in 0..16 {
                for (w, q) in unpack_q6x4(p.add(72 + 48 * c)).into_iter().enumerate() {
                    st_s8x16(
                        dst.add(64 * c + 16 * w),
                        vsubq_s8(vreinterpretq_s8_u8(q), bias),
                    );
                }
            }
            Q6Block {
                sc: widen_q6_scales(p.add(8)),
                d: load_scales4(p, p.add(2), p.add(4), p.add(6)),
            }
        }
    }
}

/// One token against all blocks of a `Q4_Kx4` group, unpacking on the way.
///
/// # Safety
/// Requires `neon` + `dotprod`; `gp` is a group of `nb` blocks and `xp` a
/// `Q8_K` row of `nb` blocks.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemv_q4x4(gp: *const u8, xp: *const u8, nb: usize) -> float32x4_t {
    let m4 = vdupq_n_u8(0x0f);
    let mut acc = vdupq_n_f32(0.0);
    for b in 0..nb {
        // SAFETY: block `b` of the group and of the activation row.
        unsafe {
            let p = gp.add(b * Q4X4_BYTES);
            let xb = xp.add(b * Q8_K_BLOCK_BYTES);
            let k = q4x4_consts(p);
            let mut sub = [vdupq_n_s32(0); 8];
            for c in 0..4 {
                for h in 0..2 {
                    let x0 = vreinterpretq_s8_u8(ld_u8x16(xb.add(4 + 64 * c + 16 * h)));
                    let x1 = vreinterpretq_s8_u8(ld_u8x16(xb.add(36 + 64 * c + 16 * h)));
                    macro_rules! lane {
                        ($l:literal) => {
                            let v = ld_u8x16(p.add(64 + 16 * (8 * c + 4 * h + $l)));
                            let lo = vreinterpretq_s8_u8(vandq_u8(v, m4));
                            let hi = vreinterpretq_s8_u8(vshrq_n_u8::<4>(v));
                            sub[2 * c] = sdot_lane::<$l>(sub[2 * c], lo, x0);
                            sub[2 * c + 1] = sdot_lane::<$l>(sub[2 * c + 1], hi, x1);
                        };
                    }
                    lane!(0);
                    lane!(1);
                    lane!(2);
                    lane!(3);
                }
            }
            let mut qsum = vmulq_s32(sub[0], k.sc[0]);
            for s in 1..8 {
                qsum = vmlaq_s32(qsum, sub[s], k.sc[s]);
            }
            let bs = vpaddq_s16(
                vreinterpretq_s16_u8(ld_u8x16(xb.add(260))),
                vreinterpretq_s16_u8(ld_u8x16(xb.add(276))),
            );
            let bias = vmull_laneq_s16::<0>(k.mn[0], bs);
            let bias = vmlal_laneq_s16::<1>(bias, k.mn[1], bs);
            let bias = vmlal_laneq_s16::<2>(bias, k.mn[2], bs);
            let bias = vmlal_laneq_s16::<3>(bias, k.mn[3], bs);
            let bias = vmlal_laneq_s16::<4>(bias, k.mn[4], bs);
            let bias = vmlal_laneq_s16::<5>(bias, k.mn[5], bs);
            let bias = vmlal_laneq_s16::<6>(bias, k.mn[6], bs);
            let bias = vmlal_laneq_s16::<7>(bias, k.mn[7], bs);
            let yd = load_f32_le(xb);
            let wd = vmulq_n_f32(k.d, yd);
            let wmin = vmulq_n_f32(k.dmin, yd);
            acc = vaddq_f32(acc, vmulq_f32(wd, vcvtq_f32_s32(qsum)));
            acc = vsubq_f32(acc, vmulq_f32(wmin, vcvtq_f32_s32(bias)));
        }
    }
    acc
}

/// As [`gemv_q4x4`] for `Q6_Kx4`: the weights stay unsigned and the bsums
/// take out the 32.
///
/// # Safety
/// As [`gemv_q4x4`].
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemv_q6x4(gp: *const u8, xp: *const u8, nb: usize) -> float32x4_t {
    let mut acc = vdupq_n_f32(0.0);
    for b in 0..nb {
        // SAFETY: block `b` of the group and of the activation row.
        unsafe {
            let p = gp.add(b * Q6X4_BYTES);
            let xb = xp.add(b * Q8_K_BLOCK_BYTES);
            let sc = widen_q6_scales(p.add(8));
            let mut qsum = vdupq_n_s32(0);
            for c in 0..16 {
                let w = unpack_q6x4(p.add(72 + 48 * c)).map(|q| vreinterpretq_s8_u8(q));
                let x = vreinterpretq_s8_u8(ld_u8x16(xb.add(4 + 16 * c)));
                qsum = vmlaq_s32(qsum, dot16(vdupq_n_s32(0), w, x), sc[c]);
            }
            let b0 = vreinterpretq_s16_u8(ld_u8x16(xb.add(260)));
            let b1 = vreinterpretq_s16_u8(ld_u8x16(xb.add(276)));
            let mut corr = vdupq_n_s32(0);
            macro_rules! corr8 {
                ($($l:literal),*) => {$(
                    corr = vmlal_laneq_s16::<$l>(corr, vmovn_s32(sc[$l]), b0);
                    corr = vmlal_laneq_s16::<$l>(corr, vmovn_s32(sc[8 + $l]), b1);
                )*};
            }
            corr8!(0, 1, 2, 3, 4, 5, 6, 7);
            let qsum = vsubq_s32(qsum, vshlq_n_s32::<5>(corr));
            let wd = vmulq_n_f32(
                load_scales4(p, p.add(2), p.add(4), p.add(6)),
                load_f32_le(xb),
            );
            acc = vaddq_f32(acc, vmulq_f32(wd, vcvtq_f32_s32(qsum)));
        }
    }
    acc
}

/// What of an interleaved matrix's row range lies where.
struct Parts {
    /// Row groups the range touches.
    groups: Range<usize>,
    /// Rows of the range after the last whole group, plain GGUF rows.
    tail: Range<usize>,
}

fn parts(w: &WeightMatrix<'_>, rows: &Range<usize>) -> Parts {
    let whole = w.rows() / 4 * 4;
    let end = rows.end.min(whole);
    Parts {
        groups: rows.start / 4..if rows.start < end { end.div_ceil(4) } else { 0 },
        tail: rows.start.max(whole)..rows.end,
    }
}

/// Row `r` after the last whole group of an interleaved matrix.
fn tail_row<'a>(w: &WeightMatrix<'a>, r: usize) -> &'a [u8] {
    assert!(r >= w.rows() / 4 * 4);
    let rb = w.row_bytes();
    &w.data()[r * rb..(r + 1) * rb]
}

/// Prompt GEMM over an interleaved matrix: whole groups through `group`
/// (which stores the four results of token `t` at `out + t * stride`), a
/// group the range only partly covers through a buffer, and rows after the
/// last group through `row`.
fn matmul_x4(
    w: &WeightMatrix<'_>,
    tokens: usize,
    rows: &Range<usize>,
    out: &mut [f32],
    mut group: impl FnMut(*const u8, usize, usize, *mut f32, usize),
    row: impl Fn(&[u8], usize) -> f32,
) {
    let n = rows.len();
    assert_eq!(out.len(), tokens * n);
    assert!(rows.end <= w.rows());
    let gbytes = 4 * w.row_bytes();
    let p = parts(w, rows);
    for t0 in (0..tokens).step_by(TILE) {
        let count = TILE.min(tokens - t0);
        for g in p.groups.clone() {
            let gp = w.data()[g * gbytes..(g + 1) * gbytes].as_ptr();
            if 4 * g >= rows.start && 4 * g + 4 <= rows.end {
                let at = t0 * n + 4 * g - rows.start;
                // In bounds: the four rows are inside the range.
                let o = out[at..at + (count - 1) * n + 4].as_mut_ptr();
                group(gp, t0, count, o, n);
            } else {
                let mut four = [0f32; 4 * TILE];
                group(gp, t0, count, four.as_mut_ptr(), 4);
                for r in rows.start.max(4 * g)..rows.end.min(4 * g + 4) {
                    for t in 0..count {
                        out[(t0 + t) * n + r - rows.start] = four[4 * t + r - 4 * g];
                    }
                }
            }
        }
        for r in p.tail.clone() {
            let data = tail_row(w, r);
            for t in t0..t0 + count {
                out[t * n + r - rows.start] = row(data, t);
            }
        }
    }
}

/// One-token GEMV over an interleaved matrix.
fn matvec_x4(
    w: &WeightMatrix<'_>,
    rows: &Range<usize>,
    out: &mut [f32],
    group: impl Fn(*const u8) -> float32x4_t,
    row: impl Fn(&[u8]) -> f32,
) {
    assert_eq!(out.len(), rows.len());
    assert!(rows.end <= w.rows());
    let gbytes = 4 * w.row_bytes();
    let p = parts(w, rows);
    for g in p.groups.clone() {
        let v = group(w.data()[g * gbytes..(g + 1) * gbytes].as_ptr());
        if 4 * g >= rows.start && 4 * g + 4 <= rows.end {
            let o = &mut out[4 * g - rows.start..4 * g - rows.start + 4];
            // SAFETY: a slice of four.
            unsafe { st_f32x4(o.as_mut_ptr(), v) };
        } else {
            let mut four = [0f32; 4];
            // SAFETY: an array of four.
            unsafe { st_f32x4(four.as_mut_ptr(), v) };
            for r in rows.start.max(4 * g)..rows.end.min(4 * g + 4) {
                out[r - rows.start] = four[r - 4 * g];
            }
        }
    }
    for r in p.tail.clone() {
        out[r - rows.start] = row(tail_row(w, r));
    }
}

macro_rules! x4_kernels {
    ($matmul:ident, $matvec:ident, $ty:ident, $rows:ident, $src:ident, $tokens:ident,
     $gemv:ident, $row:ident) => {
        /// Prompt GEMM over interleaved rows.
        ///
        /// # Safety
        /// Requires `neon` + `dotprod`; `w` has the interleaved layout, shapes
        /// as for [`matmul_q4_k`].
        #[target_feature(enable = "neon,dotprod")]
        pub(crate) unsafe fn $matmul(
            w: &WeightMatrix<'_>,
            xq: &[u8],
            tokens: usize,
            rows: Range<usize>,
            out: &mut [f32],
        ) {
            assert_eq!(w.ty(), compute::GgmlType::$ty);
            let nb = w.cols() / QK_K;
            let qrow = nb * Q8_K_BLOCK_BYTES;
            assert_eq!(xq.len(), tokens * qrow);
            let mut buf = Buf([0; 1024]);
            matmul_x4(
                w,
                tokens,
                &rows,
                out,
                |gp, t0, count, out, stride| {
                    let src = $src(gp);
                    // SAFETY: a whole group of `nb` blocks; `count` tokens
                    // from `t0` are inside `xq`, and `out` takes their rows.
                    unsafe {
                        tile(
                            nb,
                            xq.as_ptr().add(t0 * qrow),
                            count,
                            out,
                            stride,
                            &mut buf,
                            |b, buf| $rows::block(&src, b, buf),
                            $tokens::<4>,
                            [$tokens::<1>, $tokens::<2>, $tokens::<3>],
                        );
                    }
                },
                // SAFETY: a whole plain row and one token's blocks.
                |row, t| unsafe { $row(row.as_ptr(), xq[t * qrow..].as_ptr(), nb) },
            );
        }

        /// One-token GEMV over interleaved rows.
        ///
        /// # Safety
        /// As the GEMM, with one token.
        #[target_feature(enable = "neon,dotprod")]
        pub(crate) unsafe fn $matvec(
            w: &WeightMatrix<'_>,
            xq: &[u8],
            rows: Range<usize>,
            out: &mut [f32],
        ) {
            assert_eq!(w.ty(), compute::GgmlType::$ty);
            let nb = w.cols() / QK_K;
            assert_eq!(xq.len(), nb * Q8_K_BLOCK_BYTES);
            matvec_x4(
                w,
                &rows,
                out,
                // SAFETY: a whole group of `nb` blocks against `nb` of `xq`.
                |gp| unsafe { $gemv(gp, xq.as_ptr(), nb) },
                // SAFETY: a whole plain row against `xq`.
                |row| unsafe { $row(row.as_ptr(), xq.as_ptr(), nb) },
            );
        }
    };
}

x4_kernels!(
    matmul_q4_kx4,
    matvec_q4_kx4,
    Q4_Kx4,
    Q4Rows,
    Q4x4,
    q4_tokens,
    gemv_q4x4,
    dot_row_q4_k_sdot
);
x4_kernels!(
    matmul_q6_kx4,
    matvec_q6_kx4,
    Q6_Kx4,
    Q6Rows,
    Q6x4,
    q6_tokens,
    gemv_q6x4,
    dot_row_q6_k_sdot
);
