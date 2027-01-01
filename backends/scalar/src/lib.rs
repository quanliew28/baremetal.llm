//! Portable scalar reference backend. Defines the numerical semantics every
//! optimized backend is tested against. `no_std`, no `unsafe`.
#![no_std]
#![forbid(unsafe_code)]

use compute::f16::{f16_to_f32, f32_to_f16};
use compute::{
    q3_k_quants, q3_k_scales, read_f32, tq1_0_trits, Activation, Backend, GgmlType, WeightMatrix,
    Q2_K_BLOCK_BYTES, Q3_K_BLOCK_BYTES, Q4_0_BLOCK_BYTES, Q4_1_BLOCK_BYTES, Q4_K_BLOCK_BYTES,
    Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, Q8_K_BLOCK_BYTES, QK, QK_K,
    TQ1_0_BLOCK_BYTES,
};
use core::ops::Range;

pub use compute::math::{expf, sqrtf};
pub use compute::{
    dequantize_row_q2_k, dequantize_row_q3_k, dequantize_row_q4_k, dequantize_row_q5_k,
    dequantize_row_q6_k, dequantize_row_tq1_0, get_scale_min_k4,
};

#[derive(Debug, Default, Clone, Copy)]
pub struct Scalar;

/// Dot product of one weight block with one Q8_0 activation block.
type BlockDot = fn(&[u8], &[u8]) -> f32;

/// Scale of a GGML block (`f16` little-endian in bytes 0..2).
#[inline]
pub fn block_scale(b: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

/// Integer dot of one Q8_0 weight block with one Q8_0 activation block.
#[inline]
pub fn dot_block_q8_0(w: &[u8], x: &[u8]) -> f32 {
    let mut s: i32 = 0;
    for i in 0..QK {
        s += i32::from(w[2 + i] as i8) * i32::from(x[2 + i] as i8);
    }
    s as f32 * (block_scale(w) * block_scale(x))
}

/// Integer dot of one Q4_0 weight block with one Q8_0 activation block.
#[inline]
pub fn dot_block_q4_0(w: &[u8], x: &[u8]) -> f32 {
    let mut s: i32 = 0;
    for j in 0..QK / 2 {
        let q = w[2 + j];
        let lo = i32::from(q & 0x0F) - 8;
        let hi = i32::from(q >> 4) - 8;
        s += lo * i32::from(x[2 + j] as i8) + hi * i32::from(x[2 + j + QK / 2] as i8);
    }
    s as f32 * (block_scale(w) * block_scale(x))
}

/// One Q4_1 weight block with one Q8_0 activation block, as llama.cpp defines
/// it: the integer dot of the unsigned 4-bit values times both scales, plus
/// the block's minimum times the sum of the activation.
#[inline]
pub fn dot_block_q4_1(w: &[u8], x: &[u8]) -> f32 {
    let (mut s, mut sum) = (0i32, 0i32);
    for j in 0..QK / 2 {
        let q = w[4 + j];
        let (a, b) = (
            i32::from(x[2 + j] as i8),
            i32::from(x[2 + j + QK / 2] as i8),
        );
        s += i32::from(q & 0x0F) * a + i32::from(q >> 4) * b;
        sum += a + b;
    }
    let min = f16_to_f32(u16::from_le_bytes([w[2], w[3]]));
    let dx = block_scale(x);
    (block_scale(w) * dx) * s as f32 + min * (dx * sum as f32)
}

/// Exact integer partials of one `Q4_K` x `Q8_K` super-block:
/// `(qsum, bias)` where `qsum` is the scale-weighted sub-block dot and
/// `bias = Σ bsums[g] * mins[g/2]` (both exact in `i32` for valid blocks).
pub fn dot_block_q4_k_integers(w: &[u8], x: &[u8]) -> (i32, i32) {
    assert_eq!(w.len(), Q4_K_BLOCK_BYTES);
    assert_eq!(x.len(), Q8_K_BLOCK_BYTES);
    let scales = &w[4..4 + compute::K_SCALE_SIZE];
    let qs = &w[16..Q4_K_BLOCK_BYTES];
    let xq = &x[4..4 + QK_K];
    let bsums = &x[4 + QK_K..];
    let mut sc = [0i32; 8];
    let mut mins = [0i32; 8];
    for j in 0..8 {
        let (s, m) = get_scale_min_k4(j, scales);
        sc[j] = i32::from(s);
        mins[j] = i32::from(m);
    }
    let mut bias = 0i32;
    for g in 0..16 {
        let b = i16::from_le_bytes([bsums[2 * g], bsums[2 * g + 1]]);
        bias += i32::from(b) * mins[g / 2];
    }
    let mut qsum = 0i32;
    for j in 0..8 {
        let q = &qs[(j / 2) * 32..(j / 2) * 32 + 32];
        let base = j * 32;
        let mut dot = 0i32;
        for l in 0..32 {
            let qv = if j.is_multiple_of(2) {
                q[l] & 0x0F
            } else {
                q[l] >> 4
            };
            dot += i32::from(qv) * i32::from(xq[base + l] as i8);
        }
        qsum += sc[j] * dot;
    }
    (qsum, bias)
}

/// Exact integer partials of one `Q5_K` x `Q8_K` super-block:
/// `(qsum, bias)` (same layout as [`dot_block_q4_k_integers`]).
pub fn dot_block_q5_k_integers(w: &[u8], x: &[u8]) -> (i32, i32) {
    assert_eq!(w.len(), Q5_K_BLOCK_BYTES);
    assert_eq!(x.len(), Q8_K_BLOCK_BYTES);
    let scales = &w[4..4 + compute::K_SCALE_SIZE];
    let qh = &w[16..16 + QK_K / 8];
    let qs = &w[16 + QK_K / 8..Q5_K_BLOCK_BYTES];
    let xq = &x[4..4 + QK_K];
    let bsums = &x[4 + QK_K..];
    let mut sc = [0i32; 8];
    let mut mins = [0i32; 8];
    for j in 0..8 {
        let (s, m) = get_scale_min_k4(j, scales);
        sc[j] = i32::from(s);
        mins[j] = i32::from(m);
    }
    let mut bias = 0i32;
    for g in 0..16 {
        let b = i16::from_le_bytes([bsums[2 * g], bsums[2 * g + 1]]);
        bias += i32::from(b) * mins[g / 2];
    }
    let mut qsum = 0i32;
    for j in 0..8 {
        let q = &qs[(j / 2) * 32..(j / 2) * 32 + 32];
        let base = j * 32;
        let mask = 1u8 << (2 * (j / 2) + (j % 2));
        let mut dot = 0i32;
        for l in 0..32 {
            let lo = if j.is_multiple_of(2) {
                q[l] & 0x0F
            } else {
                q[l] >> 4
            };
            let qv = lo + if qh[l] & mask != 0 { 16 } else { 0 };
            dot += i32::from(qv) * i32::from(xq[base + l] as i8);
        }
        qsum += sc[j] * dot;
    }
    (qsum, bias)
}

/// Exact signed integer sum of one `Q6_K` x `Q8_K` super-block (the `-32`
/// bias is folded into the unpacked 6-bit values, so there is no min term).
pub fn dot_block_q6_k_integers(w: &[u8], x: &[u8]) -> i32 {
    assert_eq!(w.len(), Q6_K_BLOCK_BYTES);
    assert_eq!(x.len(), Q8_K_BLOCK_BYTES);
    let ql = &w[..QK_K / 2];
    let qh = &w[QK_K / 2..QK_K / 2 + QK_K / 4];
    let scales = &w[QK_K / 2 + QK_K / 4..QK_K / 2 + QK_K / 4 + QK_K / 16];
    let xq = &x[4..4 + QK_K];
    let mut qsum = 0i32;
    for half in 0..2 {
        let qlh = &ql[half * 64..half * 64 + 64];
        let qhh = &qh[half * 32..half * 32 + 32];
        let sch = &scales[half * 8..half * 8 + 8];
        let xh = &xq[half * 128..half * 128 + 128];
        for l in 0..32 {
            let is = l / 16;
            let q1 = i32::from((qlh[l] & 0x0F) | ((qhh[l] & 3) << 4)) - 32;
            let q2 = i32::from((qlh[l + 32] & 0x0F) | (((qhh[l] >> 2) & 3) << 4)) - 32;
            let q3 = i32::from((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32;
            let q4 = i32::from((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32;
            qsum += i32::from(sch[is] as i8) * q1 * i32::from(xh[l] as i8);
            qsum += i32::from(sch[is + 2] as i8) * q2 * i32::from(xh[l + 32] as i8);
            qsum += i32::from(sch[is + 4] as i8) * q3 * i32::from(xh[l + 64] as i8);
            qsum += i32::from(sch[is + 6] as i8) * q4 * i32::from(xh[l + 96] as i8);
        }
    }
    qsum
}

/// Canonical `Q4_K` x `Q8_K` dot for one super-block (no FMA).
pub fn dot_block_q4_k(w: &[u8], x: &[u8]) -> f32 {
    let (qsum, bias) = dot_block_q4_k_integers(w, x);
    let yd = read_f32(x, 0);
    let wd = f16_to_f32(u16::from_le_bytes([w[0], w[1]])) * yd;
    let wmin = f16_to_f32(u16::from_le_bytes([w[2], w[3]])) * yd;
    let mut sumf = 0.0f32;
    sumf += wd * (qsum as f32);
    sumf -= wmin * (bias as f32);
    sumf
}

/// Canonical `Q5_K` x `Q8_K` dot for one super-block (no FMA).
pub fn dot_block_q5_k(w: &[u8], x: &[u8]) -> f32 {
    let (qsum, bias) = dot_block_q5_k_integers(w, x);
    let yd = read_f32(x, 0);
    let wd = f16_to_f32(u16::from_le_bytes([w[0], w[1]])) * yd;
    let wmin = f16_to_f32(u16::from_le_bytes([w[2], w[3]])) * yd;
    let mut sumf = 0.0f32;
    sumf += wd * (qsum as f32);
    sumf -= wmin * (bias as f32);
    sumf
}

/// Canonical `Q6_K` x `Q8_K` dot for one super-block (no FMA).
pub fn dot_block_q6_k(w: &[u8], x: &[u8]) -> f32 {
    let qsum = dot_block_q6_k_integers(w, x);
    let yd = read_f32(x, 0);
    let wd = f16_to_f32(u16::from_le_bytes([w[208], w[209]])) * yd;
    let mut sumf = 0.0f32;
    sumf += wd * (qsum as f32);
    sumf
}

/// Canonical `Q4_K` row x `Q8_K` row dot, processing super-blocks in memory
/// order with the no-FMA order of `docs/phase21/k-quants.md` §3.1.
pub fn dot_row_q4_k(w: &[u8], x: &[u8]) -> f32 {
    assert_eq!(w.len() % Q4_K_BLOCK_BYTES, 0);
    let nb = w.len() / Q4_K_BLOCK_BYTES;
    assert_eq!(x.len(), nb * Q8_K_BLOCK_BYTES);
    let mut sumf = 0.0f32;
    for b in 0..nb {
        let wb = &w[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
        let xb = &x[b * Q8_K_BLOCK_BYTES..(b + 1) * Q8_K_BLOCK_BYTES];
        add_block_q4_k(&mut sumf, wb, xb);
    }
    sumf
}

/// One `Q4_K` super-block's two f32 updates of a row's sum.
fn add_block_q4_k(sumf: &mut f32, wb: &[u8], xb: &[u8]) {
    let (qsum, bias) = dot_block_q4_k_integers(wb, xb);
    let yd = read_f32(xb, 0);
    let wd = f16_to_f32(u16::from_le_bytes([wb[0], wb[1]])) * yd;
    let wmin = f16_to_f32(u16::from_le_bytes([wb[2], wb[3]])) * yd;
    *sumf += wd * (qsum as f32);
    *sumf -= wmin * (bias as f32);
}

/// One `Q6_K` super-block's f32 update of a row's sum.
fn add_block_q6_k(sumf: &mut f32, wb: &[u8], xb: &[u8]) {
    let qsum = dot_block_q6_k_integers(wb, xb);
    let yd = read_f32(xb, 0);
    let wd = f16_to_f32(u16::from_le_bytes([wb[208], wb[209]])) * yd;
    *sumf += wd * (qsum as f32);
}

/// Row `r` of a `Q4_Kx4` or `Q6_Kx4` matrix against one `Q8_K` row: each
/// block is put back into the GGUF layout, then summed as for the plain type.
fn dot_row_kx4(w: &WeightMatrix<'_>, r: usize, x: &[u8]) -> f32 {
    let mut sumf = 0.0f32;
    for (b, xb) in x.chunks_exact(Q8_K_BLOCK_BYTES).enumerate() {
        if w.ty() == GgmlType::Q4_Kx4 {
            let mut wb = [0u8; Q4_K_BLOCK_BYTES];
            w.k_block(r, b, &mut wb);
            add_block_q4_k(&mut sumf, &wb, xb);
        } else {
            let mut wb = [0u8; Q6_K_BLOCK_BYTES];
            w.k_block(r, b, &mut wb);
            add_block_q6_k(&mut sumf, &wb, xb);
        }
    }
    sumf
}

/// Canonical `Q5_K` row x `Q8_K` row dot, super-blocks in memory order.
pub fn dot_row_q5_k(w: &[u8], x: &[u8]) -> f32 {
    assert_eq!(w.len() % Q5_K_BLOCK_BYTES, 0);
    let nb = w.len() / Q5_K_BLOCK_BYTES;
    assert_eq!(x.len(), nb * Q8_K_BLOCK_BYTES);
    let mut sumf = 0.0f32;
    for b in 0..nb {
        let wb = &w[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES];
        let xb = &x[b * Q8_K_BLOCK_BYTES..(b + 1) * Q8_K_BLOCK_BYTES];
        let (qsum, bias) = dot_block_q5_k_integers(wb, xb);
        let yd = read_f32(xb, 0);
        let wd = f16_to_f32(u16::from_le_bytes([wb[0], wb[1]])) * yd;
        let wmin = f16_to_f32(u16::from_le_bytes([wb[2], wb[3]])) * yd;
        sumf += wd * (qsum as f32);
        sumf -= wmin * (bias as f32);
    }
    sumf
}

/// Canonical `Q6_K` row x `Q8_K` row dot, super-blocks in memory order.
pub fn dot_row_q6_k(w: &[u8], x: &[u8]) -> f32 {
    assert_eq!(w.len() % Q6_K_BLOCK_BYTES, 0);
    let nb = w.len() / Q6_K_BLOCK_BYTES;
    assert_eq!(x.len(), nb * Q8_K_BLOCK_BYTES);
    let mut sumf = 0.0f32;
    for b in 0..nb {
        let wb = &w[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
        let xb = &x[b * Q8_K_BLOCK_BYTES..(b + 1) * Q8_K_BLOCK_BYTES];
        add_block_q6_k(&mut sumf, wb, xb);
    }
    sumf
}

/// `Q2_K` row x `Q8_K` row dot in the order of GGML's generic reference:
/// per super-block `sum += dall * isum - dmin * msum` (no FMA), where both
/// integer sums are exact.
pub fn dot_row_q2_k(w: &[u8], x: &[u8]) -> f32 {
    assert_eq!(w.len() % Q2_K_BLOCK_BYTES, 0);
    assert_eq!(x.len(), w.len() / Q2_K_BLOCK_BYTES * Q8_K_BLOCK_BYTES);
    let mut sumf = 0.0f32;
    for (wb, xb) in w
        .chunks_exact(Q2_K_BLOCK_BYTES)
        .zip(x.chunks_exact(Q8_K_BLOCK_BYTES))
    {
        let scales = &wb[..16];
        let qs = &wb[16..80];
        let xq = &xb[4..4 + QK_K];
        let bsums = &xb[4 + QK_K..];
        let mut msum = 0i32;
        for (&sc, b) in scales.iter().zip(bsums.chunks_exact(2)) {
            msum += i32::from(i16::from_le_bytes([b[0], b[1]])) * i32::from(sc >> 4);
        }
        let mut isum = 0i32;
        for (n, &v) in xq.iter().enumerate() {
            let q = (qs[(n / 128) * 32 + n % 32] >> (2 * ((n / 32) % 4))) & 3;
            isum += i32::from(scales[n / 16] & 0x0F) * i32::from(q) * i32::from(v as i8);
        }
        let yd = read_f32(xb, 0);
        let dall = yd * f16_to_f32(u16::from_le_bytes([wb[80], wb[81]]));
        let dmin = yd * f16_to_f32(u16::from_le_bytes([wb[82], wb[83]]));
        sumf += dall * isum as f32 - dmin * msum as f32;
    }
    sumf
}

/// `Q3_K` row x `Q8_K` row dot in the order of GGML's generic reference.
/// Eight f32 lanes (element index modulo 8) accumulate across the whole row,
/// each adding `d * isum[lane]` per super-block; the lanes are summed in
/// order at the end. The result is therefore not a sum of per-block dots.
pub fn dot_row_q3_k(w: &[u8], x: &[u8]) -> f32 {
    assert_eq!(w.len() % Q3_K_BLOCK_BYTES, 0);
    assert_eq!(x.len(), w.len() / Q3_K_BLOCK_BYTES * Q8_K_BLOCK_BYTES);
    let mut lanes = [0.0f32; 8];
    for (wb, xb) in w
        .chunks_exact(Q3_K_BLOCK_BYTES)
        .zip(x.chunks_exact(Q8_K_BLOCK_BYTES))
    {
        let scales = q3_k_scales(&wb[96..108]);
        let quants = q3_k_quants(wb);
        let xq = &xb[4..4 + QK_K];
        let mut isum = [0i32; 8];
        for (n, (&q, &v)) in quants.iter().zip(xq).enumerate() {
            isum[n % 8] += (i32::from(scales[n / 16]) - 32) * i32::from(q) * i32::from(v as i8);
        }
        let d = f16_to_f32(u16::from_le_bytes([wb[108], wb[109]])) * read_f32(xb, 0);
        for (lane, &s) in lanes.iter_mut().zip(&isum) {
            *lane += d * s as f32;
        }
    }
    let mut sumf = 0.0f32;
    for lane in lanes {
        sumf += lane;
    }
    sumf
}

/// `TQ1_0` row x `Q8_K` row dot, super-blocks in memory order:
/// `acc += isum * (d_w * d_x)` with an exact integer `isum` and no FMA.
pub fn dot_row_tq1_0(w: &[u8], x: &[u8]) -> f32 {
    assert_eq!(w.len() % TQ1_0_BLOCK_BYTES, 0);
    assert_eq!(x.len(), w.len() / TQ1_0_BLOCK_BYTES * Q8_K_BLOCK_BYTES);
    let mut sumf = 0.0f32;
    for (wb, xb) in w
        .chunks_exact(TQ1_0_BLOCK_BYTES)
        .zip(x.chunks_exact(Q8_K_BLOCK_BYTES))
    {
        let mut isum = 0i32;
        for (&t, &v) in tq1_0_trits(wb).iter().zip(&xb[4..4 + QK_K]) {
            isum += i32::from(t) * i32::from(v as i8);
        }
        let d = f16_to_f32(u16::from_le_bytes([wb[52], wb[53]])) * read_f32(xb, 0);
        sumf += isum as f32 * d;
    }
    sumf
}

/// GGML `nearest_int`: adds the 1.5·2^23 magic constant and reads the
/// mantissa bits, i.e. ties-to-even under the default FPU rounding mode.
#[inline]
fn nearest_int(v: f32) -> i32 {
    let bits = (v + 12_582_912.0f32).to_bits() as i32;
    (bits & 0x007f_ffff) - 0x0040_0000
}

/// GGML `quantize_row_q8_K_ref`.
///
/// Rounding is ties-to-even via [`nearest_int`], with the exact operation
/// order `iscale = -127.0 / max`, `d = 1.0 / iscale`, `qs = min(127,
/// nearest_int(iscale * x))`. Zero blocks write `d = 0`, `qs = 0` and
/// `bsums = 0` (llama.cpp leaves `bsums` unwritten on that branch; the dot
/// contribution is zero because `d` is zero).
pub fn quantize_row_q8_k(x: &[f32], out: &mut [u8]) {
    assert_eq!(x.len() % QK_K, 0);
    assert_eq!(out.len(), x.len() / QK_K * Q8_K_BLOCK_BYTES);
    for (xb, ob) in x
        .chunks_exact(QK_K)
        .zip(out.chunks_exact_mut(Q8_K_BLOCK_BYTES))
    {
        let mut amax = 0f32;
        let mut signed_max = 0f32;
        for &v in xb {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                signed_max = v;
            }
        }
        if amax == 0.0 {
            ob.fill(0);
            continue;
        }
        let iscale = -127.0f32 / signed_max;
        let (d_bytes, rest) = ob.split_at_mut(4);
        let (qs, bsums) = rest.split_at_mut(QK_K);
        for (q, &v) in qs.iter_mut().zip(xb) {
            let n = nearest_int(iscale * v).min(127);
            *q = n as i8 as u8;
        }
        for g in 0..16 {
            let mut sum = 0i32;
            for i in 0..16 {
                sum += i32::from(qs[g * 16 + i] as i8);
            }
            let bytes = (sum as i16).to_le_bytes();
            bsums[2 * g] = bytes[0];
            bsums[2 * g + 1] = bytes[1];
        }
        let d = 1.0f32 / iscale;
        d_bytes.copy_from_slice(&d.to_le_bytes());
    }
}

/// GGML `quantize_row_q8_0_reference`.
pub fn quantize_row_q8_0(x: &[f32], out: &mut [u8]) {
    assert_eq!(x.len() % QK, 0);
    assert_eq!(out.len(), x.len() / QK * Q8_0_BLOCK_BYTES);
    for (xb, ob) in x
        .chunks_exact(QK)
        .zip(out.chunks_exact_mut(Q8_0_BLOCK_BYTES))
    {
        let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        ob[..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for (o, &v) in ob[2..].iter_mut().zip(xb) {
            // roundf: half away from zero, as in GGML.
            *o = libm_round(v * id) as i8 as u8;
        }
    }
}

#[inline]
fn libm_round(v: f32) -> f32 {
    // `f32::round` is not in core on all toolchains; implement it.
    let t = v as i32 as f32; // trunc (|v| <= 127 here)
    let frac = v - t;
    if frac >= 0.5 {
        t + 1.0
    } else if frac <= -0.5 {
        t - 1.0
    } else {
        t
    }
}

impl Backend for Scalar {
    fn lost(&self) -> bool {
        false
    }

    fn name(&self) -> &'static str {
        "scalar"
    }

    fn matvec(
        &self,
        w: &WeightMatrix<'_>,
        x: &Activation<'_>,
        rows: Range<usize>,
        out: &mut [f32],
    ) {
        assert_eq!(out.len(), rows.len());
        assert!(rows.end <= w.rows());
        assert_eq!(x.f32.len(), w.cols());
        match w.ty() {
            GgmlType::F32 => {
                for (o, r) in out.iter_mut().zip(rows) {
                    let row = w.row(r);
                    let mut s = 0f32;
                    for (c, &xv) in x.f32.iter().enumerate() {
                        s += read_f32(row, c) * xv;
                    }
                    *o = s;
                }
            }
            GgmlType::F16 => {
                for (o, r) in out.iter_mut().zip(rows) {
                    let row = w.row(r);
                    let mut s = 0f32;
                    for (h, &xv) in row.chunks_exact(2).zip(x.f32) {
                        s += f16_to_f32(u16::from_le_bytes([h[0], h[1]])) * xv;
                    }
                    *o = s;
                }
            }
            GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q4_1 => {
                let xq = x.q8.expect("quantized matvec requires q8 activation");
                assert_eq!(xq.len(), w.cols() / QK * Q8_0_BLOCK_BYTES);
                let (bb, f): (usize, BlockDot) = match w.ty() {
                    GgmlType::Q8_0 => (Q8_0_BLOCK_BYTES, dot_block_q8_0),
                    GgmlType::Q4_1 => (Q4_1_BLOCK_BYTES, dot_block_q4_1),
                    _ => (Q4_0_BLOCK_BYTES, dot_block_q4_0),
                };
                for (o, r) in out.iter_mut().zip(rows) {
                    let mut s = 0f32;
                    for (wb, xb) in w
                        .row(r)
                        .chunks_exact(bb)
                        .zip(xq.chunks_exact(Q8_0_BLOCK_BYTES))
                    {
                        s += f(wb, xb);
                    }
                    *o = s;
                }
            }
            GgmlType::Q4_0x4 | GgmlType::Q4_0r4 => {
                // Same per-block math as Q4_0 on the gathered GGUF blocks.
                let xq = x.q8.expect("quantized matvec requires q8 activation");
                assert_eq!(xq.len(), w.cols() / QK * Q8_0_BLOCK_BYTES);
                for (o, r) in out.iter_mut().zip(rows) {
                    let mut s = 0f32;
                    for (b, xb) in xq.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
                        s += dot_block_q4_0(&w.q4_0_block(r, b), xb);
                    }
                    *o = s;
                }
            }
            GgmlType::Q8_0x4 => {
                // Same per-block math as Q8_0 on the gathered GGUF blocks.
                let xq = x.q8.expect("quantized matvec requires q8 activation");
                assert_eq!(xq.len(), w.cols() / QK * Q8_0_BLOCK_BYTES);
                for (o, r) in out.iter_mut().zip(rows) {
                    let mut s = 0f32;
                    for (b, xb) in xq.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
                        s += dot_block_q8_0(&w.q8_0_block(r, b), xb);
                    }
                    *o = s;
                }
            }
            GgmlType::Q4_Kx4 | GgmlType::Q6_Kx4 => {
                let xq = x.q8_k.expect("K-quant matvec requires Q8_K activation");
                assert_eq!(xq.len(), w.cols() / QK_K * Q8_K_BLOCK_BYTES);
                for (o, r) in out.iter_mut().zip(rows) {
                    *o = dot_row_kx4(w, r, xq);
                }
            }
            GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::Q2_K
            | GgmlType::Q3_K
            | GgmlType::TQ1_0 => {
                let xq = x.q8_k.expect("K-quant matvec requires Q8_K activation");
                assert_eq!(xq.len(), w.cols() / QK_K * Q8_K_BLOCK_BYTES);
                for (o, r) in out.iter_mut().zip(rows) {
                    let row = w.row(r);
                    *o = match w.ty() {
                        GgmlType::Q4_K => dot_row_q4_k(row, xq),
                        GgmlType::Q5_K => dot_row_q5_k(row, xq),
                        GgmlType::Q6_K => dot_row_q6_k(row, xq),
                        GgmlType::Q2_K => dot_row_q2_k(row, xq),
                        GgmlType::Q3_K => dot_row_q3_k(row, xq),
                        GgmlType::TQ1_0 => dot_row_tq1_0(row, xq),
                        _ => unreachable!(),
                    };
                }
            }
        }
    }

    fn quantize_row_q8_0(&self, x: &[f32], out: &mut [u8]) {
        quantize_row_q8_0(x, out);
    }

    fn quantize_row_q8_k(&self, x: &[f32], out: &mut [u8]) {
        quantize_row_q8_k(x, out);
    }

    fn rmsnorm(&self, out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
        assert!(out.len() == x.len() && x.len() == weight.len());
        let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let scale = 1.0 / sqrtf(ss + eps);
        for ((o, &v), &g) in out.iter_mut().zip(x).zip(weight) {
            *o = v * scale * g;
        }
    }

    fn softmax(&self, x: &mut [f32]) {
        let max = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
        let mut sum = 0f32;
        for v in x.iter_mut() {
            *v = expf(*v - max);
            sum += *v;
        }
        let inv = 1.0 / sum;
        for v in x.iter_mut() {
            *v *= inv;
        }
    }

    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    fn axpy(&self, a: f32, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), y.len());
        for (yv, &xv) in y.iter_mut().zip(x) {
            *yv += a * xv;
        }
    }

    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        assert_eq!(gate.len(), up.len());
        for (g, &u) in gate.iter_mut().zip(up) {
            *g = *g / (1.0 + expf(-*g)) * u;
        }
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
        crate::matmul(w, x, xq, xq_k, tokens, rows, out);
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
        crate::attention_head(q, k, v, kv_len, head_dim, scale, scores, out);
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
        crate::attention_head_f16(q, k, v, kv_len, head_dim, scale, scores, out);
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
        crate::attention_head_q8(q, k, v, kv_len, head_dim, scale, scores, out);
    }
}

/// Batched matvec reference: `out[t * rows.len() + i] =
/// Σ_c W[rows.start + i, c] · x[t * cols + c]` for `t in 0..tokens`.
///
/// `xq` is required for quantized weights and holds one Q8_0 activation row
/// per token (`tokens * cols / 32 * Q8_0_BLOCK_BYTES` bytes); it is ignored
/// for F32/F16. This is the reference semantics for `Backend::matmul`; it
/// evaluates each token independently with the same arithmetic order as
/// [`Backend::matvec`], so results are bit-identical to token-by-token
/// matvec.
#[allow(clippy::too_many_arguments)]
pub fn matmul(
    w: &WeightMatrix<'_>,
    x: &[f32],
    xq: Option<&[u8]>,
    xq_k: Option<&[u8]>,
    tokens: usize,
    rows: Range<usize>,
    out: &mut [f32],
) {
    let row_count = rows.len();
    assert_eq!(out.len(), tokens * row_count);
    assert_eq!(x.len(), tokens * w.cols());
    assert!(rows.end <= w.rows());
    let cols = w.cols();
    let qrow = cols / QK * Q8_0_BLOCK_BYTES;
    let qrow_k = cols / QK_K * Q8_K_BLOCK_BYTES;
    if w.ty().is_q8_activated() {
        let xq = xq.expect("quantized matmul requires q8 activations");
        assert_eq!(xq.len(), tokens * qrow);
    }
    if w.ty().is_q8_k_activated() {
        let xq_k = xq_k.expect("K-quant matmul requires Q8_K activations");
        assert_eq!(xq_k.len(), tokens * qrow_k);
    }
    for t in 0..tokens {
        let act = Activation {
            f32: &x[t * cols..(t + 1) * cols],
            q8: xq.map(|q| &q[t * qrow..(t + 1) * qrow]),
            q8_k: xq_k.map(|q| &q[t * qrow_k..(t + 1) * qrow_k]),
        };
        Scalar.matvec(
            w,
            &act,
            rows.clone(),
            &mut out[t * row_count..(t + 1) * row_count],
        );
    }
}

/// One-head attention reference: fills `scores` with scaled `q · K[t]`,
/// applies stable softmax, then writes `out = Σ_t prob[t] · V[t]`. `k` and
/// `v` are contiguous per-head blocks of `kv_len * head_dim` elements
/// (`k[t * head_dim..]`, `v[t * head_dim..]`); `out` has `head_dim` elements
/// and is overwritten.
///
/// Arithmetic order matches the original token-by-token loop in
/// `inference-core`: sequential dot, scalar softmax, then `out += prob*v`
/// over increasing `t`.
#[allow(clippy::too_many_arguments)]
pub fn attention_head(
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
    for t in 0..kv_len {
        let kr = &k[t * head_dim..(t + 1) * head_dim];
        let mut s = 0f32;
        for d in 0..head_dim {
            s += q[d] * kr[d];
        }
        scores[t] = s * scale;
    }
    Scalar.softmax(&mut scores[..kv_len]);
    out.fill(0.0);
    for t in 0..kv_len {
        let p = scores[t];
        let vr = &v[t * head_dim..(t + 1) * head_dim];
        for d in 0..head_dim {
            out[d] += p * vr[d];
        }
    }
}

/// F16-KV reference for one-head attention: `k` and `v` are IEEE half
/// (`u16`) rows widened with `compute::f16::f16_to_f32` on read. Arithmetic
/// order matches [`attention_head`]: sequential widening dot, scalar softmax,
/// then `out += prob * widened(v)` over increasing `t`.
#[allow(clippy::too_many_arguments)]
pub fn attention_head_f16(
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
    assert_eq!(k.len(), kv_len * head_dim);
    assert_eq!(v.len(), kv_len * head_dim);
    assert!(scores.len() >= kv_len);
    assert_eq!(out.len(), head_dim);
    for t in 0..kv_len {
        let kr = &k[t * head_dim..(t + 1) * head_dim];
        let mut s = 0f32;
        for d in 0..head_dim {
            s += q[d] * f16_to_f32(kr[d]);
        }
        scores[t] = s * scale;
    }
    Scalar.softmax(&mut scores[..kv_len]);
    out.fill(0.0);
    for t in 0..kv_len {
        let p = scores[t];
        let vr = &v[t * head_dim..(t + 1) * head_dim];
        for d in 0..head_dim {
            out[d] += p * f16_to_f32(vr[d]);
        }
    }
}

/// Q8_0-KV reference for one-head attention: `k` and `v` are rows of GGML
/// `Q8_0` blocks (`f16 d` + `i8[32]`, `head_dim / 32` blocks per row).
/// Arithmetic order matches [`attention_head`]: sequential widening dot over
/// each block's elements, scalar softmax, then V accumulation in block order.
#[allow(clippy::too_many_arguments)]
pub fn attention_head_q8(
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
    let row_bytes = head_dim / QK * Q8_0_BLOCK_BYTES;
    assert_eq!(k.len(), kv_len * row_bytes);
    assert_eq!(v.len(), kv_len * row_bytes);
    assert!(scores.len() >= kv_len);
    assert_eq!(out.len(), head_dim);
    for t in 0..kv_len {
        let kr = &k[t * row_bytes..(t + 1) * row_bytes];
        let mut s = 0f32;
        for (b, blk) in kr.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for i in 0..QK {
                s += q[b * QK + i] * (d * f32::from(blk[2 + i] as i8));
            }
        }
        scores[t] = s * scale;
    }
    Scalar.softmax(&mut scores[..kv_len]);
    out.fill(0.0);
    for t in 0..kv_len {
        let p = scores[t];
        let vr = &v[t * row_bytes..(t + 1) * row_bytes];
        for (b, blk) in vr.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for i in 0..QK {
                out[b * QK + i] += p * (d * f32::from(blk[2 + i] as i8));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::vec;

    /// With scales that are powers of two nothing rounds, so the kernel must
    /// equal the sum over the dequantized values exactly.
    #[test]
    fn q4_1_is_the_dot_of_the_dequantized_values() {
        let mut seed = 0x9E37_79B9u32;
        let mut byte = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 24) as u8
        };
        for round in 0..200 {
            let mut w = [0u8; Q4_1_BLOCK_BYTES];
            let mut x = [0u8; Q8_0_BLOCK_BYTES];
            w.iter_mut().for_each(|b| *b = byte());
            x.iter_mut().for_each(|b| *b = byte());
            // d = 2^-2, min = -2^1 or +2^-1; activation scale 2^-3.
            let min: u16 = if round % 2 == 0 { 0xC000 } else { 0x3800 };
            w[..2].copy_from_slice(&0x3400u16.to_le_bytes());
            w[2..4].copy_from_slice(&min.to_le_bytes());
            x[..2].copy_from_slice(&0x3000u16.to_le_bytes());
            let mut wf = [0f32; QK];
            compute::dequantize_row(GgmlType::Q4_1, &w, &mut wf);
            let want: f32 = (0..QK)
                .map(|j| wf[j] * (0.125 * f32::from(x[2 + j] as i8)))
                .sum();
            assert_eq!(dot_block_q4_1(&w, &x), want, "round {round}");
        }
    }

    #[test]
    fn math_helpers() {
        for &v in &[0.25f32, 1.0, 2.0, 1e-6, 12345.0] {
            assert!((sqrtf(v) - v.sqrt()).abs() <= v.sqrt() * 1e-6);
        }
        for i in -800..800 {
            let v = i as f32 / 10.0;
            let r = v.exp();
            assert!((expf(v) - r).abs() <= r * 3e-7, "exp({v})");
        }
    }

    #[test]
    fn nearest_int_ties_to_even_and_zero_q8_k_contract() {
        for (v, want) in [
            (0.5f32, 0i32),
            (1.5, 2),
            (2.5, 2),
            (3.5, 4),
            (-0.5, 0),
            (-1.5, -2),
            (-2.5, -2),
            (-3.5, -4),
            (126.5, 126),
            (-126.5, -126),
        ] {
            assert_eq!(nearest_int(v), want, "nearest_int({v})");
        }
        let mut out = std::vec![0xffu8; Q8_K_BLOCK_BYTES];
        quantize_row_q8_k(&std::vec![-0.0f32; QK_K], &mut out);
        assert!(out.iter().all(|&b| b == 0), "zero block bytes");
    }

    #[test]
    fn q8_roundtrip_matvec() {
        let cols = 64;
        let x: std::vec::Vec<f32> = (0..cols).map(|i| (i as f32 - 30.0) / 7.0).collect();
        let w: std::vec::Vec<f32> = (0..2 * cols)
            .map(|i| ((i * 37 % 19) as f32 - 9.0) / 5.0)
            .collect();
        let mut wq = vec![0u8; 2 * cols / QK * Q8_0_BLOCK_BYTES];
        quantize_row_q8_0(&w, &mut wq);
        let mut xq = vec![0u8; cols / QK * Q8_0_BLOCK_BYTES];
        quantize_row_q8_0(&x, &mut xq);
        let wm = WeightMatrix::new(GgmlType::Q8_0, 2, cols, &wq).unwrap();
        let mut out = [0f32; 2];
        Scalar.matvec(
            &wm,
            &Activation {
                f32: &x,
                q8: Some(&xq),
                q8_k: None,
            },
            0..2,
            &mut out,
        );
        for r in 0..2 {
            let exact: f32 = (0..cols).map(|c| w[r * cols + c] * x[c]).sum();
            assert!(
                (out[r] - exact).abs() < 0.05 * exact.abs().max(1.0),
                "{} vs {}",
                out[r],
                exact
            );
        }
    }
}
